"use strict";
(() => {
  const el=id=>document.getElementById(id);
  const write=(id,value)=>{el(id).textContent=value};
  const num=n=>n.toLocaleString("en-US"), pct=n=>n==null?"—":(100*n).toFixed(1)+"%";
  const mib=bytes=>(bytes/1048576).toFixed(2)+" MiB";
  const ms=n=>n==null?"—":n.toFixed(1)+" ms";
  const fields=(id,values)=>{
    const root=el(id);
    root.replaceChildren();
    for (const [k,v] of values) {
      const key=document.createElement("dt"), val=document.createElement("dd");
      key.textContent=k; val.textContent=v??"—"; root.append(key,val);
    }
  };
  el("help").onclick=()=>document.querySelector("dialog").showModal();
  const data=JSON.parse(el("data").textContent);
  const events=data.events, cloud=Raster.cloud(data.points), box=Raster.bounds(cloud,events);
  const canvas=el("map"), ctx=canvas.getContext("2d"), scrub=el("scrub");
  const state={view:"orbit",layer:"rgb",zoom:1,yaw:-.36,pitch:.38,offset:[0,0]};
  let index=events.length-1, timer, pending, cached, cacheKey;
  const frame=()=>events[index];
  const hasHistory=Boolean(data.ranges && events.length && events.every(e=>Array.isArray(e.resident_ids)));
  el("residentOnly").disabled=!hasHistory;
  el("residentOnly").checked=false;
  const residency=()=>hasHistory && (state.layer==="memory" || el("residentOnly").checked);
  const pos=m=>[m[3],m[7],m[11]];
  const returned=e=>e.cold && ["loop","relocalized"].includes(e.status);
  const lost=e=>e.status==="lost";
  const cap=(v,min,max)=>Math.max(min,Math.min(max,v));
  function fit() {
    state.offset=[0,0]; state.zoom=1; state.yaw=state.view==="plan"?0:-.36;
    state.pitch=state.view==="plan"?Math.PI/2:.38; schedule();
  }
  function zoom(x) {
    state.zoom=cap(state.zoom*x,.1,25);
    schedule();
  }
  function schedule() {
    if (!pending) pending=requestAnimationFrame(()=>{pending=null;paint()});
  }
  function paint() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const ratio=Math.min(devicePixelRatio||1,Math.sqrt(2000000/(w*h)),1.5);
    canvas.width=Math.max(1,Math.round(w*ratio)); canvas.height=Math.max(1,Math.round(h*ratio));
    const W=canvas.width,H=canvas.height, event=frame();
    const project=Raster.projector(W,H,state,box,event);
    // Frame changes only move the trajectory marker in world views. Keep one background.
    const memory=residency();
    const key=JSON.stringify([W,H,state,state.view==="camera"||memory?index:null,el("residentOnly").checked]);
    if(cacheKey!==key){
      cached=null;
      const pages=memory ? Raster.membership(cloud.length/9,data.ranges,event) : null;
      cached=new ImageData(Raster.draw(cloud,W,H,project,state.layer,pages,el("residentOnly").checked),W,H);
      const shown=pages?pages.reduce((n,v)=>n+Number(v>(el("residentOnly").checked?1:0)),0):cloud.length/9;
      write("shown",num(shown)+" displayed splats");
      cacheKey=key;
    }
    ctx.putImageData(cached,0,0);
    const camera=state.view==="camera";
    const legend={rgb:"Blank · no displayed measurement",memory:el("residentOnly").checked?
      "Mint · selected   Blue · in RAM":"Mint · selected   Blue · in RAM   Grey · disk",coverage:"Dim to bright · fewer to more observations",
      uncertainty:"Teal to amber · lower to higher", conflict:"Rose · conflicting depths"};
    write("key",project && data.pages ? legend[state.layer] : "");
    write("empty",!data.pages?"No measured map yet":!project?"No verified pose at this frame":
          !cloud.length?"Sparse map · no appearance samples":"");
    write("cameraName",camera?"Selected camera":state.view==="plan"?"Top view":"Drag to orbit · scroll to zoom");
    write("scale","");
    if (!project) return;
    if (!camera) {
      const px=project(...box.center)[3]/ratio;
      const base=10**Math.floor(Math.log10(80/px));
      const unit=[5,2,1].find(x=>x*base*px<=95)*base;
      el("scale").style.width=(px*unit)+"px";
      write("scale",num(+unit.toPrecision(3))+" m");
    }
    ctx.lineJoin="round"; ctx.lineCap="round";
    if (el("path").checked && !camera) {
      ctx.beginPath();
      let last=null;
      for(const e of events) {
        if (memory && e.frame>event.frame) break;
        if (e.pose) {
          const p=project(...pos(e.pose));
          if (!last?.pose || e.break_before || last.segment!==e.segment || e.status==="relocalized")
            ctx.moveTo(p[0],p[1]);
          else ctx.lineTo(p[0],p[1]);
        }
        last=e;
      }
      ctx.strokeStyle="#0d1825";ctx.lineWidth=5*ratio;ctx.stroke();
      ctx.strokeStyle="#74b9ff";ctx.lineWidth=2.3*ratio;ctx.stroke();
      if(event?.pose) {
        const m=event.pose, start=pos(m), p=project(...start);
        if(event.prediction) {
          const q=project(...event.prediction);
          ctx.strokeStyle="#ffc979";ctx.lineWidth=2*ratio;
          ctx.beginPath();ctx.moveTo(q[0],q[1]);ctx.lineTo(p[0],p[1]);ctx.stroke();
          ctx.beginPath();ctx.arc(q[0],q[1],6*ratio,0,Math.PI*2);ctx.stroke();
          write("cameraName","Amber · predicted   Mint · corrected");
        }
        const size=box.size*.06;
        const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([dx,dy])=>project(
          ...start.map((v,k)=>v+size*(.55*dx*m[k*4]+.38*dy*m[k*4+1]+m[k*4+2]))));
        ctx.beginPath();
        corners.forEach((q,i)=>{
          ctx.moveTo(p[0],p[1]); ctx.lineTo(q[0],q[1]);
          ctx.lineTo(corners[(i+1)%4][0],corners[(i+1)%4][1]);
        });
        ctx.lineWidth=1.3*ratio;ctx.strokeStyle="#fff";ctx.stroke();
        ctx.beginPath();ctx.arc(p[0],p[1],4.5*ratio,0,2*Math.PI);
        ctx.fillStyle=returned(event)||event.correction?"#5fc39c":"#fff";ctx.fill();
      }
    }
    if (el("notes").checked) {
      ctx.font='600 '+(12*ratio)+'px "Public Sans",sans-serif';
      const drawn=[];
      for (const note of data.notes) {
        if (memory) {
          const range=data.ranges.find(r=>r[0]===note.page);
          if(!range || range[3]>event.frame || (el("residentOnly").checked && !event.resident_ids.includes(note.page))) continue;
        }
        const p=project(...note.world);
        if(!p || p[0]<0 || p[1]<0 || p[0]>W || p[1]>H) continue;
        const text=note.label.length>32?note.label.slice(0,29)+"…":note.label;
        const tw=ctx.measureText(text).width+16*ratio;
        const x=cap(p[0]+15*ratio,2,W-tw-2),y=cap(p[1]-36*ratio,3,H-52*ratio);
        if(drawn.some(([a,b,t])=>Math.abs(b-y)<25*ratio && x<a+t && a<x+tw)) continue;
        drawn.push([x,y,tw]);
        ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(x+8*ratio,y+17*ratio);
        ctx.lineWidth=ratio;ctx.strokeStyle="#fff";ctx.stroke();
        ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(p[0],p[1],3*ratio,0,Math.PI*2);ctx.fill();
        ctx.fillStyle="#101013";ctx.fillRect(x,y,tw,23*ratio);
        ctx.fillStyle="white";ctx.fillText(text,x+8*ratio,y+16*ratio);
      }
    }
  }

  function charts(){
    const strip=el("strip"), q=el("queue");
    for(const c of [strip,q]) c.width=Math.max(1,c.clientWidth);
    strip.height=36;q.height=46;
    const s=strip.getContext("2d"), b=q.getContext("2d");
    b.fillStyle="#39393d";
    for(const y of [0,22,45]) b.fillRect(0,y,q.width,1);
    // Aggregate narrow bins at device width. A long stretch of tracked frames must
    // not cover up a one-frame loss or a return in the same on-screen column.
    const count=data.activity?.length||events.length;
    const step=strip.width/count,qs=q.width/count;
    const cols=new Uint8Array(strip.width), peaks=new Uint16Array(q.width);
    for(let i=0;i<count;i++){
      const x=Math.min(strip.width-1,Math.floor(i*step));
      const u=Math.min(q.width-1,Math.floor(i*qs));
      const e=events[i], summary=data.activity?.[i];
      const flags=summary ? summary[0] : Number(lost(e)) | (Number(Boolean(returned(e)))<<1);
      const eviction=summary ? summary[1] : Boolean(e.evicted);
      cols[x]|=8|flags|(eviction?4:0);
      peaks[u]=Math.max(peaks[u],summary?summary[2]:e.backlog);
    }
    for(let x=0;x<cols.length;x++) {
      const flags=cols[x];
      if (!flags) continue;
      const width=Math.max(1,step-(step>4?2:0));
      s.fillStyle=flags&1?"#ff788d":flags&2?"#5fc39c":"#85878d";
      s.fillRect(x,7,width,22);
      if((flags&3)===3){s.fillStyle="#5fc39c";s.fillRect(x,18,width,11)}
      if(flags&4){s.fillStyle="#e8b44d";s.fillRect(x,1,width,4)}
    }
    b.fillStyle="#619fe6";
    for(let x=0;x<peaks.length;x++) {
      const depth=45*peaks[x]/data.queue;
      b.fillRect(x,45-depth,Math.max(1,qs-1),depth);
    }
    b.fillStyle="#fff";b.fillRect(Math.min(q.width-1,q.width*(frame().frame-.5)/data.frames),0,1,q.height);
  }

  function select(i) {
    index=cap(i,0,events.length-1);
    const e=frame();
    if(!e) return;
    scrub.value=e.frame-1;
    scrub.setAttribute("aria-valuetext","Frame "+num(e.frame)+" of "+num(data.frames));
    write("counter",num(e.frame)+" / "+num(data.frames));
    write("selected","Frame "+num(e.frame));
    write("page",e.page?"Page "+num(e.page):"No page");
    write("time",e.time.toFixed(2)+" s");
    write("valid",pct(e.observed));
    const status={origin:"Origin",tracked:"Tracked",loop:"Loop corrected",relocalized:"Relocalized",lost:"Tracking lost"};
    write("status",returned(e)?"Cold return":status[e.status]);
    el("status").style.color=returned(e)?"var(--good)":lost(e)?"var(--bad)":"var(--text)";
    let detail=e.reason.replaceAll("_"," ");
    if (lost(e) && e.evidence) detail="Rejected page "+e.evidence.page+" · "+e.reason;
    else if (e.correction) detail="Corrected "+num(e.correction.affected)+" page poses";
    else if (returned(e)) detail="Verified and reloaded page "+num(e.page);
    else if (e.candidate_rejected) detail="Rejected match · "+e.candidate_rejected.replaceAll("_"," ");
    else if (e.evicted) detail="Evicted page "+num(e.evicted);
    if(e.depth_warning){
      write("status","Motion uncertain");
      el("status").style.color="var(--bad)";
      detail="Depth conflict · pose only, no geometry update";
    }
    write("detail",detail[0].toUpperCase()+detail.slice(1));
    const proof=e.evidence;
    fields("pose",[[lost(e)&&proof?"Rejected inliers":"Inliers",num(lost(e)&&proof?proof.inliers:e.inliers)],
         ["Pose uncertainty",e.pose?pct(e.uncertainty):"—"],
         ["Depth disagreement",pct(lost(e)&&proof?proof.conflict:e.conflict)],["Conflicting splats",num(e.conflicts)]]);
    const evidence=[["World XYZ (m)",e.pose ? pos(e.pose).map(x=>x.toFixed(2)).join(" / ") : "—"],
       ["Candidates checked",e.searched??"—"],["Proposed page",proof?.page??"—"],
       ["Depth overlap",pct(proof?.overlap)],["Depth + color support",pct(proof?.support)],
       ["Reprojection error",proof?proof.median_px.toFixed(2)+" px":"—"]];
    if(e.depth_warning) evidence.push(["Motion support",pct(e.motion_support)],["Range overlap",pct(e.motion_overlap)],
      ["Nearer samples",pct(e.motion_nearer)],["Farther samples",pct(e.motion_farther)]);
    if(e.guided_checks) evidence.push(["Guided checks",e.guided_checks]);
    if(proof?.projected) evidence.push(["Final fit","Projected features"]);
    if(proof?.occluded!=null) evidence.push(["Nearer depth",pct(proof.occluded)],["Missing surface",pct(proof.missing)]);
    if(e.alignment) evidence.push(["Local alignment",e.alignment.applied ?
       (1000*e.alignment.translation_m).toFixed(1)+" mm" : "Kept seed pose"]);
    if(e.alignment?.applied) evidence.push(["Aligned disagreement",pct(e.alignment.conflict)]);
    if(e.rival) evidence.push(["Ambiguous with","Page "+e.rival.page]);
    if(e.correction){
      const c=e.correction;
      evidence.push(["Position change",c.translation_m.toFixed(3)+" m"]);
      if(c.rotation_rad!=null) evidence.push(["Angle change",(c.rotation_rad*180/Math.PI).toFixed(2)+"°"]);
      if(c.fixed!=null) evidence.push(["Fixed page",num(c.fixed)]);
      if(c.last!=null) evidence.push(["Last corrected anchor",num(c.last)]);
    }
    if(e.fidelity) evidence.push(["Render coverage",pct(e.fidelity.coverage)],
       ["Covered PSNR",e.fidelity.psnr_db==null?"—":e.fidelity.psnr_db.toFixed(1)+" dB"]);
    if(e.resident_ids) evidence.push(["RAM pages",e.resident_ids.join(", ")||"—"]);
    if(e.coarse_ids?.length) evidence.push(["Coarse pages",e.coarse_ids.join(", ")]);
    fields("match",evidence);
    fields("workload",[["Compute",ms(e.compute_ms)],["Queue wait",ms(e.wait_ms)],
         ["Dropped so far",num(e.dropped)],["Pressure",["Normal","Coarse","Tracking first"][e.pressure]]]);
    write("maxQueue",e.backlog+" / "+data.queue);
    fields("storage",[["Resident pages",num(e.resident_pages)+" / "+num(data.capacity)],
            ["Appearance",mib(e.appearance_bytes)],["Total on disk",mib(data.disk)],
            ["Corrections",num(data.loops)]]);
    const mask=el("mask").getContext("2d");
    mask.clearRect(0,0,128,96);
    const bits=atob(e.support_mask);
    mask.fillStyle="#79aed4";
    for(let j=0;j<768;j++) if(bits.charCodeAt(j>>3)&(128>>(j%8)))
      mask.fillRect(4*(j%32),4*Math.floor(j/32),3,3);
    charts();schedule();
  }

  function stop(){
    clearTimeout(timer); timer=null;
    el("play").setAttribute("aria-label","Play");
    el("playSymbol").setAttribute("d","M6 4v16l13-8z");
  }
  function play(){
    if(index>=events.length-1){stop();return}
    const delay=1000*(events[index+1].time-frame().time);
    timer=setTimeout(()=>{select(index+1);play()},cap(delay,30,750));
  }
  el("play").onclick=()=>{
    if(timer){stop();return}
    if(index>=events.length-1) select(0);
    el("play").setAttribute("aria-label","Pause");
    el("playSymbol").setAttribute("d","M6 4h4v16H6zm8 0h4v16h-4z");play();
  };
  scrub.oninput=()=>{
    stop();
    const target=Number(scrub.value)+1;
    let lo=0,hi=events.length-1;
    while(lo<hi){
      const mid=(lo+hi)>>1;
      if(events[mid].frame<target)lo=mid+1;else hi=mid;
    }
    if(lo && target-events[lo-1].frame<events[lo].frame-target)lo--;
    select(lo);
  };
  scrub.onkeydown=e=>{
    const step={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[e.key];
    if(step){e.preventDefault();stop();select(index+step)}
  };
  for(const [name,test] of [["lost",lost],["return",returned],["eviction",e=>e.evicted!=null],["loop",e=>e.correction]]) {
    el(name).disabled=!events.some(test);
    if(name==="loop") el(name).hidden=el(name).disabled;
    el(name).onclick=()=>{
      stop();
      for(let j=1;j<=events.length;j++) {
        const target=(index+j)%events.length;
        if(test(events[target])){
          if(name==="loop") el("proof").open=true;
          select(target);return;
        }
      }
    };
  }
  for(const role of ["view","layer"]) {
    const group=document.querySelectorAll("[data-"+role+"]");
    for (const button of group) button.onclick=()=>{
      for (const other of group) other.setAttribute("aria-pressed",String(other===button));
      state[role]=button.dataset[role];
      if(role==="view") fit(); else schedule();
    };
  }
  for(const tab of document.querySelectorAll("[data-layer]")) if(tab.dataset.layer==="memory") tab.disabled=!hasHistory;
  el("path").onchange=el("notes").onchange=el("residentOnly").onchange=schedule;
  el("notes").disabled=data.notes.length===0;
  el("closer").onclick=()=>zoom(1.25);
  el("farther").onclick=()=>zoom(.8);
  el("fit").onclick=fit;
  let drag;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
  canvas.onlostpointercapture=()=>{drag=null};
  canvas.onpointermove=e=>{
    if(!drag)return;
    const x=e.clientX-drag[0],y=e.clientY-drag[1];
    drag=[e.clientX,e.clientY];
    if(e.shiftKey || state.view!=="orbit"){
      state.offset[0]+=x/canvas.clientWidth;state.offset[1]+=y/canvas.clientHeight;
    }else{
      state.yaw+=x*.008;state.pitch=cap(state.pitch-y*.008,-1.56,1.56);
    }
    schedule();
  };
  canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0015))};
  canvas.onkeydown=e=>{
    if(e.key==="+"||e.key==="=") zoom(1.25);
    else if(e.key==="-") zoom(.8);
    else if(e.key==="Home") fit();
    else if(e.key.startsWith("Arrow")){
      const x=Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft");
      const y=Number(e.key==="ArrowUp")-Number(e.key==="ArrowDown");
      if(state.view==="orbit"){
        state.yaw+=.08*x;state.pitch=cap(state.pitch+.08*y,-1.56,1.56);
      }else{state.offset[0]+=.05*x;state.offset[1]-=.05*y}
      schedule();
    }else return;
    e.preventDefault();
  };
  write("name",data.name);
  write("scope",num(data.frames)+" frames · "+num(data.pages)+" pages · "+data.policy+" snapshot");
  write("budget","Working reservations "+mib(data.plan.total)+" of "+data.memory_mib+
        " MiB. Process memory includes native libraries and runtime overhead. This viewer has a separate display budget.");
  write("shown",num(cloud.length/9)+" displayed splats");
  write("sampling",data.frames>events.length?num(events.length)+" selectable frames":"");
  scrub.max=Math.max(0,data.frames-1);
  if(events.length) {
    write("first","Frame "+events[0].frame);
    write("last","Frame "+num(data.frames));
    select(index);
    new ResizeObserver(()=>{charts();schedule()}).observe(canvas);
  } else {
    write("empty","No measured frames");
    for(const node of document.querySelectorAll("button:not(#help):not(dialog button),input")) node.disabled=true;
  }
})();
