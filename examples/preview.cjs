// Draw a static evidence figure from an exported challenge. The scene, the path, cache
// counts, frame numbers and both sets of measurements all come from the offline view.
// Usage: node examples/preview.cjs station.html station.svg
"use strict";
const {writeFileSync} = require("node:fs");
const {load,png} = require("./render.cjs");
const Raster = require("../src/returnmap/viewer/raster.js");
const [source,output] = process.argv.slice(2);
const {data,points} = load(source);
const rows = data.events;
const good = rows.findLast(e=>e.cold && e.pose && e.evidence);
const wrong = rows.findLast(e=>!e.pose && e.reason==="conflict" && e.evidence && e.frame<good?.frame);
if (!wrong || !good || data.stride !== 1) throw Error("Need the full recorded challenge with match evidence");
const W=900,H=440;
const box=Raster.bounds(points,rows);
const state={view:"orbit",yaw:-.36,pitch:.38,zoom:1.08,offset:[.039,-.007]};
const project=Raster.projector(W,H,state,box,good);
const big=Raster.projector(W*2,H*2,state,box,good);
const image=png(W*2,H*2,Raster.draw(points,W*2,H*2,big,"rgb")).toString("base64");
const color={green:"#88dfb6",blue:"#7cbcff",pink:"#ff8b9c",gold:"#f0bd68",gray:"#b2b5bf"};
const pos=p=>[p[3],p[7],p[11]];
const xy=p=>p[0].toFixed(1)+" "+p[1].toFixed(1);
let path="",prev;
for(const row of rows) {
  if(row.pose) {
    const line=prev?.pose && prev.segment===row.segment && row.status!=="relocalized";
    path+=(line?"L":"M")+xy(project(...pos(row.pose)));
  }
  prev=row;
}
const m=good.pose,origin=pos(m),cam=project(...origin);
const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([dx,dy])=>project(...origin.map((v,k)=>
  v+box.size*.069*(.55*dx*m[k*4]+.38*dy*m[k*4+1]+m[k*4+2]))));
const frustum=corners.map((q,i)=>"M"+xy(cam)+"L"+xy(q)+"L"+xy(corners[(i+1)%4])).join("");
const slices=rows.map((r,i)=>{
  const x=34+i*(1252/rows.length);
  const w=Math.max(1,1252/rows.length-3.3);
  const fill=r.status==="lost"?color.pink:r.cold?color.green:"#616770";
  return `<rect x="${x}" y="489" width="${w}" height="20" fill="${fill}"/>`+
    (r.evicted?`<rect x="${x}" y="480" width="${w}" height="4" fill="${color.gold}"/>`:"");
}).join("");
function evidence(event,offset,tint,title) {
  const d=event.evidence;
  return `<g transform="translate(943,${offset})">
    <text y="0" font-size="17" fill="${color.gray}">Frame ${event.frame}   ·   ${d.inliers} inliers</text>
    <text y="43" font-size="32" font-weight="600" fill="${tint}">${title}</text>
    <text y="84" font-size="18" fill="#d6d7dc">Depth disagreement</text>
    <text x="337" y="84" font-size="21" text-anchor="end">${(d.conflict*100).toFixed(1)}%</text>
    <rect y="101" width="337" height="7" fill="#32343c"/>
    <rect y="101" width="${337*d.conflict}" height="7" fill="${tint}"/>
  </g>`;
}
const legend=[["Tracked","#616770",709],["Eviction",color.gold,842],["Lost",color.pink,983],["Cold return",color.green,1088]];
const evictions=rows.filter(e=>e.evicted).length;
const svg=`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1320 540" width="1320" height="540" role="img">
  <title>Station walk. Reject a lookalike and return to a page that left memory.</title>
  <rect width="1320" height="540" fill="#111217"/>
  <g fill="#f4f5fa" font-family="Arial, Helvetica, sans-serif">
    <image width="${W}" height="${H}" xlink:href="data:image/png;base64,${image}"/>
    <path d="${path}" stroke="#0a121d" stroke-width="7" fill="none"/>
    <path d="${path}" stroke="${color.blue}" stroke-width="3" fill="none"/>
    <path d="${frustum}" stroke="#f5f6f8" stroke-width="1.6" fill="none"/>
    <circle cx="${cam[0]}" cy="${cam[1]}" r="6" fill="${color.green}"/>
    <g transform="translate(34,19)" stroke="#ecedf4" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.7" fill="none">
      <path d="M5 26V9l10-5 12 6v12l-6 3M12 23V13l4-2 5 2v5l-9 5 5 4"/>
      <path d="m5 26 3-2" stroke="${color.blue}"/>
    </g>
    <text x="84" y="42" font-size="23" font-weight="600">Station walk</text>
    <text x="257" y="42" font-size="18" fill="${color.gray}">${good.camera.baseline?"Stereo":"RGB-D"}   /   ${data.pages} pages   /   ${data.capacity} in RAM</text>
    <path d="M903 31V408 M943 213H1280 M34 426H1286" stroke="#353841"/>
    ${evidence(wrong,70,color.pink,"Pose withheld")}
    ${evidence(good,267,color.green,"Page "+good.page+" reloaded")}
    <text x="34" y="461" font-size="18" fill="#e7e9ef">${data.frames} frames   /   ${evictions} evictions</text>
    ${legend.map(([label,fill,x])=>`<rect x="${x}" y="448" width="12" height="12" fill="${fill}"/><text x="${x+22}" y="460" font-size="17" fill="${color.gray}">${label}</text>`).join("")}
    ${slices}
  </g>
</svg>`;
writeFileSync(output,svg+"\n",{flag:"wx"});
