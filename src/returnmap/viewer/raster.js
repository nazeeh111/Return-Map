// Return Map's original software renderer. All large arrays are bounded by the display budget.
"use strict";
const Raster = (() => {
  function cloud(base64) {
    const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0));
    if (bytes.length % 36 || bytes.length > 150000 * 36) throw Error("Invalid preview data");
    return new Float32Array(bytes.buffer);
  }

  function bounds(points, events) {
    const low = [Infinity, Infinity, Infinity], high = low.map(() => -Infinity);
    function include(x, y, z) {
      for (const [i, v] of [x, y, z].entries()) {
        low[i] = Math.min(low[i], v);
        high[i] = Math.max(high[i], v);
      }
    }
    for (let i = 0; i < points.length; i += 9) include(points[i], points[i+1], points[i+2]);
    for (const {pose:p} of events) if (p) include(p[3], p[7], p[11]);
    if (!Number.isFinite(low[0])) return {center:[0,0,0], size:1};
    return {center: low.map((x,i) => (x+high[i])/2),
            extent:low.map((x,i) => high[i]-x), size: Math.max(.2, ...low.map((x,i) => high[i]-x))};
  }

  function projector(width, height, state, box, event) {
    const {yaw, pitch, zoom, view, offset} = state;
    const [a,b,c] = box.center;
    const m = event?.pose, cam = event?.camera;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(pitch), st = Math.sin(pitch);
    // Fit the projected box, including its near corners, so an elevated orbit cannot clip it.
    const [ex,ey,ez]=box.extent||[1,1,1];
    let spanX=.05, spanY=.05;
    for(const x of [-ex/2,ex/2]) for(const y of [-ey/2,ey/2]) for(const z of [-ez/2,ez/2]) {
      const w=cy*z-sy*x, d=ct*w+st*y;
      const k=view==="plan"?1:3*box.size/(3*box.size+d);
      spanX=Math.max(spanX,Math.abs((cy*x+sy*z)*k));
      spanY=Math.max(spanY,Math.abs((ct*y-st*w)*k));
    }
    const scale=Math.min(width*.455/spanX, height*.425/spanY)*zoom;
    const midX = width/2+offset[0]*width, midY = height/2+offset[1]*height;
    if (view === "camera") {
      if (!m || !cam) return null;
      const fit = Math.min(width/cam.width, height/cam.height)*zoom;
      return (x,y,z) => {
        x-=m[3]; y-=m[7]; z-=m[11];
        const u=x*m[0]+y*m[4]+z*m[8], v=x*m[1]+y*m[5]+z*m[9], d=x*m[2]+y*m[6]+z*m[10];
        if (d<=.04) return null;
        const px = u*cam.fx/d+cam.cx+.5, py = v*cam.fy/d+cam.cy+.5;
        if (px<0 || py<0 || px>=cam.width || py>=cam.height) return null;
        return [midX+(px-cam.width*.5)*fit,midY+(py-cam.height*.5)*fit,d,fit*cam.fx/d];
      };
    }
    return (x,y,z) => {
      x-=a; y-=b; z-=c;
      const u=cy*x+sy*z, w=cy*z-sy*x;
      const v=ct*y-st*w, d=ct*w+st*y;
      const k=view==="plan" ? scale : scale*3*box.size/(3*box.size+d);
      return [midX+u*k, midY+v*k, d, k];
    };
  }

  // Membership is historical. Geometry stays in the final corrected coordinates.
  function membership(length, ranges, event) {
    if (!event?.resident_ids || !ranges) return null;
    const resident=new Set(event.resident_ids);
    const pages=new Uint8Array(length);
    for(const [id,start,count,created] of ranges) {
      if (created>event.frame) continue;
      pages.fill(id===event.page ? 3 : resident.has(id) ? 2 : 1, start, start+count);
    }
    return pages;
  }

  // Add truncated 2D Gaussian contributions on the nearest visible surface.
  function draw(points, width, height, project, layer, pages=null, residentOnly=false) {
    const n = width*height;
    if (n > 2200000 || n < 1) throw Error("Pixel budget exceeded");
    const output=new Uint8ClampedArray(n*4);
    if (!project) return output;
    const depth=new Float32Array(n).fill(Infinity), weights=new Float32Array(n);
    const rgb=new Float32Array(n*3);
    for (let i=0; i<points.length; i+=9) {
      const state=pages?.[i/9];
      if(pages && (state===0 || (residentOnly && state===1))) continue;
      const hit=project(points[i],points[i+1],points[i+2]);
      if (!hit) continue;
      const [u,v,z,k] = hit;
      const sigma=Math.max(.62,Math.min(6,points[i+6]*k));
      const radius=sigma*2.15, inverse=.5/(sigma*sigma);
      const startX=Math.max(0,Math.ceil(u-radius)), endX=Math.min(width-1,Math.floor(u+radius));
      const startY=Math.max(0,Math.ceil(v-radius)), endY=Math.min(height-1,Math.floor(v+radius));
      if (endX<startX || endY<startY) continue;
      const hits=points[i+7], conflicts=points[i+8], spread=points[i+6]*1.5;
      let r=points[i+3],g=points[i+4],b=points[i+5];
      if (layer === "memory" && pages) {
        const light=.42+.58*(r+g+b)/765;
        const tint=state===3 ? [147,239,205] : state===2 ? [104,184,249] : [105,107,119];
        r=light*tint[0];g=light*tint[1];b=light*tint[2];
      } else if (layer === "coverage") {
        const intensity = Math.min(1, Math.log2(1+hits)*.32);
        r=49+130*intensity; g=79+161*intensity; b=122+131*intensity;
      } else if (layer === "uncertainty") {
        const risk=Math.min(1,(1+conflicts)/(hits+conflicts+1)*1.8);
        r=62+184*risk; g=180-26*risk; b=178-109*risk;
      } else if (layer === "conflict") {
        [r,g,b] = conflicts ? [255,105,127] : [77,83,94];
      }
      for (let y=startY; y<=endY; y++) {
        const dy=(y-v)**2;
        for (let x=startX; x<=endX; x++) {
          const p=y*width+x, d2=dy+(x-u)**2;
          if (d2>radius*radius || z>depth[p]+spread) continue;
          if (z<depth[p]-spread) {
            weights[p]=0; rgb[3*p]=rgb[3*p+1]=rgb[3*p+2]=0;
          }
          depth[p]=Math.min(depth[p],z);
          const weight=Math.exp(-d2*inverse);
          weights[p]+=weight;
          rgb[3*p]+=r*weight; rgb[3*p+1]+=g*weight; rgb[3*p+2]+=b*weight;
        }
      }
    }
    for (let p=0;p<n;p++) {
      const w=weights[p];
      if (w===0) continue;
      for (let j=0;j<3;j++) output[4*p+j]=rgb[3*p+j]/w;
      output[4*p+3]=255*Math.min(1,w*1.45);
    }
    return output;
  }
  return {cloud,bounds,projector,membership,draw};
})();
if (typeof module !== "undefined") module.exports = Raster;
