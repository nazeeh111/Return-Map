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

test("memory overlay separates resident, evicted, selected and future samples",()=>{
  const ranges=[[1,0,1,1],[2,1,1,3],[3,2,2,4],[4,4,1,9]];
  const page=raster.membership(5,ranges,{page:3,frame:8,resident_ids:[2,3]});
  assert.deepEqual([...page],[1,2,3,3,0]);
  assert.equal(raster.membership(5,ranges,{page:3,frame:8}),null);
  const sample=points.slice(0,9);
  function pixel(code,ram=false,layer="memory") {
    return [...raster.draw(sample,100,100,project,layer,[code],ram).slice(5050*4,5051*4)];
  }
  assert.equal(pixel(0)[3],0);
  assert.equal(pixel(1,true,"rgb")[3],0);
  assert.equal(pixel(1)[3],255);
  assert.notDeepEqual(pixel(1),pixel(2));
  assert.notDeepEqual(pixel(2,true),pixel(3,true));
  assert.deepEqual(pixel(3,true,"rgb"),[22,201,50,255]);
});

const source=process.argv[2] && fs.readFileSync(process.argv[2],"utf8");
const payload=source?.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)?.[1]??source;
if (payload) test("project a real exported snapshot in all views",()=>{
  const snapshot=JSON.parse(payload);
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
  const data=JSON.parse(payload);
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
  assert.equal(get("scrub").max,data.frames-1);
  if(data.activity) {
    get("scrub").onkeydown({key:"ArrowRight",preventDefault(){}});
    pending();
    assert.equal(get("selected").textContent,"Frame "+data.events[1].frame.toLocaleString("en-US"));
    get("scrub").value=0;get("scrub").oninput();pending();
  }
  const evicted=data.events.find(e=>e.evicted);
  assert.equal(get("eviction").disabled,!evicted);
  if(evicted && data.ranges && evicted.resident_ids) {
    get("eviction").onclick();pending();
    assert.equal(get("selected").textContent,"Frame "+evicted.frame.toLocaleString("en-US"));
    assert.ok(!evicted.resident_ids.includes(evicted.evicted));
    const memory=roles["[data-layer]"].find(b=>b.dataset.layer==="memory");
    assert.equal(memory.disabled,false);
    memory.onclick();pending();
    assert.match(get("key").textContent,/disk/);
    get("residentOnly").checked=true;get("residentOnly").onchange();pending();
    assert.doesNotMatch(get("key").textContent,/disk/);
    assert.ok(get("match").childNodes.some(n=>n.textContent==="RAM pages"));
  }
  const wrong=data.events.findIndex(e=>!e.pose && e.evidence && e.reason==="conflict");
  if(wrong!==-1) {
    get("scrub").value=data.events[wrong].frame-1;get("scrub").oninput();pending();
    assert.match(get("detail").textContent,/Rejected page/);
    assert.ok(get("pose").childNodes.some(n=>n.textContent==="Rejected inliers"));
  }
  const loop=data.events.find(e=>e.correction);
  assert.equal(get("loop").hidden,!loop);
  if(loop){
    get("scrub").value=0;get("scrub").oninput();pending();
    roles["[data-view]"][0].onclick();pending();
    get("loop").onclick();pending();
    assert.equal(get("selected").textContent,"Frame "+loop.frame.toLocaleString("en-US"));
    assert.equal(get("proof").open,true);
    assert.ok(get("match").childNodes.some(n=>n.textContent==="Position change"));
    assert.match(get("detail").textContent,/Corrected/);
    for (const event of data.events.filter(e=>e.correction)) {
      assert.ok(event.prediction?.length===3 && event.pose);
      const offset=event.prediction.map((v,i)=>v-event.pose[i*4+3]);
      const residual=Math.hypot(...offset);
      assert.ok(Math.abs(residual-event.correction.translation_m)<1e-6,event.frame);
    }
    assert.match(get("cameraName").textContent,/predicted/);
  }
  const warning=data.events.find(e=>e.depth_warning);
  if(warning){
    get("scrub").value=warning.frame-1;get("scrub").oninput();pending();
    assert.equal(get("status").textContent,"Motion uncertain");
    assert.match(get("detail").textContent,/no geometry update/);
    assert.ok(get("match").childNodes.some(n=>n.textContent==="Motion support"));
  }
  get("closer").onclick();get("farther").onclick();get("fit").onclick();pending();
});
