// Write the offline viewer's actual 3D framebuffer to a transparent PNG with Node 22+.
// Usage: node examples/render.cjs station.html orbit.png [orbit|camera|plan] [rgb|memory|coverage|uncertainty|conflict]
"use strict";
const { readFileSync, writeFileSync } = require("node:fs");
const { crc32, deflateSync } = require("node:zlib");
const Raster = require("../src/returnmap/viewer/raster.js");

function uint32(value) {
  const bytes = Buffer.alloc(4);
  bytes.writeUInt32BE(value);
  return bytes;
}
function chunk(type, data) {
  const body = Buffer.concat([Buffer.from(type),data]);
  return Buffer.concat([uint32(data.length),body,uint32(crc32(body))]);
}
function png(width,height,pixels) {
  const rgba = Buffer.from(pixels.buffer);
  const rows = Array.from({length:height},(_,i) => Buffer.concat([
    Buffer.from([0]),rgba.subarray(width*i*4,width*(i+1)*4)
  ]));
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a","hex"),
    chunk("IHDR",Buffer.concat([uint32(width),uint32(height),Buffer.from([8,6,0,0,0])])),
    chunk("IDAT",deflateSync(Buffer.concat(rows))),
    chunk("IEND",Buffer.alloc(0))
  ]);
}

function load(source) {
  // Only parse the data. Never execute code in an HTML file.
  const html=readFileSync(source,"utf8");
  const embedded=html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/);
  if(!embedded) throw Error("Missing Return Map payload");
  const data=JSON.parse(embedded[1]),points=Raster.cloud(data.points);
  if(!points.length) throw Error("No measured appearance in the snapshot");
  return {data,points};
}

module.exports={load,png};

if (require.main===module) {
  const [source,output,view="orbit",layer="rgb"]=process.argv.slice(2);
  if (!["orbit","camera","plan"].includes(view) ||
      !["rgb","memory","coverage","uncertainty","conflict"].includes(layer))
    throw Error("Unknown view or layer");
  const {data,points}=load(source);
  const box=Raster.bounds(points,data.events);
  const state={view,layer,yaw:view==="plan"?0:-.36,pitch:view==="plan"?Math.PI/2:.38,zoom:1,offset:[0,0]};
  const width=1200,height=650;
  const project=Raster.projector(width,height,state,box,data.events.at(-1));
  if (!project) throw Error("No verified pose for the selected camera");
  const pages=layer==="memory" ? Raster.membership(points.length/9,data.ranges,data.events.at(-1)) : null;
  if(layer==="memory" && !pages) throw Error("No recorded cache history");
  const pixels=Raster.draw(points,width,height,project,layer,pages);
  writeFileSync(output,png(width,height,pixels),{flag:"wx"});
}
