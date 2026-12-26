// Unit tests run with Node and require no browser or network.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const raster = require("../src/returnmap/viewer/raster.js");
const test = require("node:test");
const state = {view:"camera",yaw:0,pitch:0,offset:[0,0],zoom:1};
const event = {
  pose:[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
  camera:{width:100,height:100,fx:70,fy:70,cx:49.5,cy:49.5}
};
const points = Float32Array.of(0,0,2, 22,201,50,.05,4,0, 0,0,4, 209,1,0,.2,1,2);
const bounds = raster.bounds(points,[event]);
const project = raster.projector(100,100,state,bounds,event);

test("projection, occlusion, unknown pixels and finite allocations", () => {
  assert.deepEqual(project(0,0,2),[50,50,2,35]);
  assert.equal(project(0,0,-2),null);
  assert.equal(raster.projector(100,100,state,bounds,null),null);
  const pixels = raster.draw(points,100,100,project,"rgb");
  assert.deepEqual([...pixels.slice(5050*4,5051*4)],[22,201,50,255]);
  assert.equal(pixels[3],0);
  assert.throws(()=>raster.draw(points,2048,2048,project,"rgb"),/budget/);
  assert.throws(()=>raster.cloud("AQID"),/Invalid/);
});

test("each layer encodes the sample's evidence", () => {
  const samples = ["rgb","coverage","uncertainty","conflict"].map(layer=>
    raster.draw(points,100,100,project,layer).slice(5050*4,5051*4).join(","));
  assert.equal(new Set(samples).size,4);
  assert.equal(samples.at(-1),"77,83,94,255");
  const conflicts=raster.draw(points.slice(9),100,100,project,"conflict");
  assert.deepEqual([...conflicts.slice(5050*4,5051*4)],[255,105,127,255]);
});

if (process.argv[2]) test("project a real exported snapshot in all views",()=>{
  const snapshot=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
  const p=raster.cloud(snapshot.points), box=raster.bounds(p,snapshot.events);
  const e=snapshot.events.find(e=>e.pose);
  assert.ok(e && p.length>0);
  for (const view of ["orbit","plan","camera"]) {
    const proj=raster.projector(800,480,{...state,view,yaw:view==="orbit"?-.36:0,
      pitch:view==="plan"?Math.PI/2:.38},box,e);
    if (view !== "camera") {
      for(let i=0;i<p.length;i+=9) {
        const [x,y]=proj(p[i],p[i+1],p[i+2]);
        assert.ok(x>=0 && x<800 && y>=0 && y<480, "sample clipped on initial fit");
      }
    }
    const pix=raster.draw(p,800,480,proj,"rgb");
    let hits=0;
    for(let i=3;i<pix.length;i+=4) if (pix[i]) hits++;
    assert.ok(hits>5, "no measured pixels for "+view);
    if(process.argv[3]) fs.writeFileSync(process.argv[3]+"-"+view+".rgba",pix);
  }
});
// Test the exported viewer event handlers with an in-memory canvas sink. This covers state
// transitions and payload handling. It deliberately makes no claim about CSS or browser layout.
if (process.argv[2]) test("inspector follows exported losses, cold returns and selected frames",()=>{
  const vm=require("node:vm");
  const payload=fs.readFileSync(process.argv[2],"utf8"), data=JSON.parse(payload);
  if(!data.frames) return;
  const assets=__dirname+"/../src/returnmap/viewer/";
  const html=fs.readFileSync(assets+"index.html","utf8");
  const ids=new Map();
  const context={
    putImageData(){},fillRect(){},clearRect(){},beginPath(){},stroke(){},arc(){},fill(){},
    moveTo(){},lineTo(){},fillText(){},measureText(text){return {width:text.length*6}}
  };
  const node=()=>({
    dataset:{},style:{},attrs:{},checked:true,childNodes:[],clientWidth:360,clientHeight:230,
    getContext(){return context},setAttribute(k,v){this.attrs[k]=v},
    replaceChildren(){this.childNodes=[]},append(...nodes){this.childNodes.push(...nodes)}
  });
  for(const [,id] of html.matchAll(/\bid="([^"]+)"/g))ids.set(id,node());
  const get=k=>ids.get(k);
  get("data").textContent=payload;
  const roles={"[data-view]":[],"[data-layer]":[]};
  for(const [,key,val] of html.matchAll(/data-(view|layer)="([^"]+)"/g)){
    const el=node();el.dataset[key]=val;roles["[data-"+key+"]"].push(el);
  }
  const document={getElementById:get,createElement:node,querySelectorAll:expr=>roles[expr]};
  let pending;
  const sandbox={document,atob,Raster:raster,ImageData:class {},ResizeObserver:class{observe(){}},
    requestAnimationFrame:cb=>{pending=cb;return 1},clearTimeout,devicePixelRatio:1};
  vm.runInNewContext(fs.readFileSync(assets+"map.js","utf8"),sandbox);
  assert.equal(get("selected").textContent,"Frame "+data.frames.toLocaleString("en-US"));
  pending();
  const lost=data.events.find(e=>e.status==="lost");
  if(lost) {
    get("lost").onclick();
    assert.equal(get("selected").textContent,"Frame "+lost.frame.toLocaleString("en-US"));
    assert.equal(get("status").textContent,"Tracking lost");
    roles["[data-view]"][2].onclick();pending();
    assert.match(get("empty").textContent,/No verified pose/);
  }
  if (data.events.some(e=>e.cold && ["loop","relocalized"].includes(e.status))) {
    get("return").onclick();pending();
    assert.equal(get("status").textContent,"Cold return");
    assert.equal(get("empty").textContent,"");
  }
  for(const layer of roles["[data-layer]"]) {
    layer.onclick();pending();
    assert.equal(layer.attrs["aria-pressed"],"true");
  }
  get("scrub").value=0;get("scrub").oninput();pending();
  assert.equal(get("selected").textContent,"Frame 1");
  assert.equal(get("counter").textContent,"1 / "+data.frames.toLocaleString("en-US"));
  get("closer").onclick();get("farther").onclick();get("fit").onclick();pending();
});
