"use strict";
const byId=id=>document.getElementById(id);
const replay=JSON.parse(byId("replay-data").textContent);
const {grid,arms,labels}=replay.data;
const decisionData=replay.decisions, equivalentData=replay.equivalents;
const range=byId("timeline"),arm=byId("arm"),powerLayer=byId("layer");
const truth=byId("truth").getContext("2d"),belief=byId("belief").getContext("2d"),equivalent=byId("equivalent").getContext("2d");
const palette = [[25,49,67],[38,88,107],[40,146,132],[234,213,120],[241,117,75],[180,53,62]];
let timer = null;
const endX = (grid.cols - 1) * grid.spacing, endY = (grid.rows - 1) * grid.spacing;
const xy = (ctx, point) => [point[0] * ctx.canvas.width / endX, (1 - point[1] / endY) * ctx.canvas.height];
const fmt = (value, digits=2) => Number.isFinite(value) ? value.toFixed(digits) : "—";
function color(value, min, max) {
  const scaled = Math.max(0, Math.min(value - min, max - min)) / (max - min) * (palette.length - 1);
  const index = Math.min(Math.floor(scaled), palette.length - 2);
  return `rgb(${palette[index].map((component, channel) => Math.round(component + (palette[index+1][channel] - component) * (scaled-index))).join(",")})`;
}
function heat(ctx, values, support, limit, isStd) {
  const stepX = ctx.canvas.width / (grid.cols - 1), stepY = ctx.canvas.height / (grid.rows - 1);
  for (let cell=0; cell<values.length; cell++) {
    const px = cell % grid.cols * stepX - stepX/2, py = (grid.rows-1-Math.floor(cell/grid.cols))*stepY-stepY/2;
    ctx.fillStyle = color(values[cell], isStd ? 0 : -105, isStd ? 15 : -65);
    ctx.fillRect(px,py,stepX+1,stepY+1);
    if (support && support[cell] > limit) {
      ctx.fillStyle="rgba(22,36,43,.38)";ctx.fillRect(px,py,stepX+1,stepY+1);
      ctx.strokeStyle="rgba(220,233,234,.43)";ctx.lineWidth=1;ctx.beginPath();
      ctx.moveTo(px,py+stepY);ctx.lineTo(px+stepX,py);ctx.stroke();
    }
  }
  for (const [left,bottom,right,top] of grid.obstacles) {
    const [px,py]=xy(ctx,[left,top]), [qx,qy]=xy(ctx,[right,bottom]);
    ctx.fillStyle="#465257";ctx.fillRect(px,py,qx-px,qy-py);
    ctx.strokeStyle="#dce7e0";ctx.lineWidth=1.5;ctx.strokeRect(px,py,qx-px,qy-py);
  }
  for (const outline of grid.buildings) {
    ctx.beginPath();ctx.moveTo(...xy(ctx, outline[0]));
    for (const point of outline.slice(1)) ctx.lineTo(...xy(ctx, point));
    ctx.closePath();ctx.fillStyle="#465257";ctx.fill();ctx.strokeStyle="#dce7e0";ctx.lineWidth=1.5;ctx.stroke();
  }
}
function path(ctx, points, ink, width, dashed=false) {
  if (points.length<2) return;
  ctx.save();ctx.lineCap="round";ctx.lineJoin="round";ctx.setLineDash(dashed?[10,7]:[]);ctx.beginPath();
  ctx.moveTo(...xy(ctx,points[0]));for(const point of points.slice(1)) ctx.lineTo(...xy(ctx,point));
  ctx.strokeStyle="#202b33";ctx.lineWidth=width+2;ctx.stroke();ctx.strokeStyle=ink;ctx.lineWidth=width;ctx.stroke();ctx.restore();
}
function dot(ctx, point, radius, fill) {
  ctx.beginPath();ctx.arc(...xy(ctx,point),radius,0,2*Math.PI);ctx.fillStyle=fill;ctx.fill();
  ctx.strokeStyle="#263234";ctx.lineWidth=1.4;ctx.stroke();
}
function text(ctx, point, label, x=10, y=-10) {
  const [px,py]=xy(ctx,point);ctx.font="bold 15px system-ui";ctx.strokeStyle="#243139";ctx.lineWidth=3;
  ctx.strokeText(label,px+x,py+y);ctx.fillStyle="#fff";ctx.fillText(label,px+x,py+y);
}
function endpoints(ctx) {
  dot(ctx,grid.start,5,"#f4f7f6");dot(ctx,grid.goal,7,"#85e6c8");text(ctx,grid.start,"S",-23,-9);text(ctx,grid.goal,"G");
}

const decisionTime=byId("decision-time"),routeFocus=byId("decision-route"),worldSelect=byId("world");
let shownMode=null,shownSnapshot=null,shownWorldSnapshot=null;
const lastAt=(values,t)=>(values??[]).filter(v=>v.t<=t+1e-8).at(-1);
const stops={arrived:"到达",time_limit:"到时限",compute_budget:"计算资源耗尽",resource_exhausted:"资源耗尽",llm_incomplete:"LLM事件未完成",error:"运行停止"};
function warningEvents(mode){
  const log=arms[mode].log;
  const marks=replay.data.warning_marks?.[mode];
  return (marks??decisionData[mode]??[]).map(s=>{
    const f=log.frames.find(f=>Math.abs(f.t-s.t)<1e-7);
    return {...s,isWarning:Boolean(marks)||s.t>0||Boolean(f?.alert?.evidence?.review),xy:s.xy??f?.xy,
      reason:f?.alert?.evidence?.reason??f?.alert?.state??"预警复核"};
  }).filter(e=>e.isWarning);
}
function updateControls(mode,snapshot,worldSnapshot){
  if(shownMode!==mode){
    shownMode=mode;shownSnapshot=null;shownWorldSnapshot=null;
    const events=decisionData[mode]??[];
    decisionTime.replaceChildren(...events.map(e=>new Option(`${fmt(e.t,1)} s · ${e.failed_proposal?"提议未通过":e.routes.length+" 条"}`,e.t)));
    decisionTime.disabled=!events.length;
    const duration=arms[mode].log.frames.at(-1).t;
    byId("event-markers").replaceChildren(...warningEvents(mode).map(e=>{
      const b=document.createElement("button");b.type="button";b.dataset.time=e.t;
      // Keep adjacent 1s events individually clickable when controls wrap.
      b.style.width="10px";b.style.height="10px";b.style.minHeight="10px";
      b.style.left=`${100*e.t/duration}%`;b.title=`${fmt(e.t,1)} s · ${e.reason}`;
      b.setAttribute("aria-label",b.title);b.addEventListener("click",()=>{pause();configure(e.t);});return b;
    }));
  }
  if(shownSnapshot!==snapshot){
    shownSnapshot=snapshot;decisionTime.value=snapshot?.t??"";
    routeFocus.replaceChildren(new Option("无",""),...(snapshot?.routes??[]).map(r=>new Option(`R${r.id}${r.id===snapshot.selected?(snapshot.selected_by==="llm"?" · LLM选中":" · 数值选中"):""}`,r.id)));
    routeFocus.disabled=!snapshot?.routes.length;
  }
  if(shownWorldSnapshot!==worldSnapshot){
    shownWorldSnapshot=worldSnapshot;
    worldSelect.replaceChildren(...(worldSnapshot?.worlds??[]).map((w,i)=>new Option(`W${i+1} · ${w.theta?.[0]??w.parameters.length} 峰`,i)));
    worldSelect.disabled=!worldSnapshot?.worlds.length;
  }
}
function bases(world,t){
  if(!world?.theta)return world?.parameters??[];
  const p=world.theta,result=[];
  for(let i=0;i<p[0];i++){
    const b=p.slice(1+8*i,9+8*i);result.push([b[0]+b[6]*t,b[1]+b[7]*t,b[2],b[3],b[4],b[5]]);
  }
  return result;
}
function equivalentPower(world,t){
  const peaks=bases(world,t),values=[];
  for(let row=0;row<grid.rows;row++)for(let col=0;col<grid.cols;col++){
    const x=col*grid.spacing,y=row*grid.spacing;let power=1e-10;
    for(const [cx,cy,sx,sy,a,p] of peaks){
      const dx=x-cx,dy=y-cy,c=Math.cos(a),s=Math.sin(a),u=c*dx+s*dy,v=-s*dx+c*dy;
      power+=Math.pow(10,p/10)*Math.exp(-.5*((u/sx)**2+(v/sy)**2));
    }values.push(10*Math.log10(power));
  }return values;
}
function warningDots(ctx,mode,t){
  for(const e of warningEvents(mode).filter(e=>e.t<=t+1e-8))if(e.xy){
    dot(ctx,e.xy,5.5,"#ce5269");text(ctx,e.xy,`${fmt(e.t,1)}s`,8,17);
  }
}
function draw(){
  const mode=arm.value,{log,evaluation}=arms[mode],index=Number(range.value),frame=log.frames[index],current=evaluation.trajectory[index];
  const snapshot=lastAt(decisionData[mode],frame.t),decision=lastAt(log.decisions,frame.t),worldSnapshot=lastAt(equivalentData[mode],frame.t);
  updateControls(mode,snapshot,worldSnapshot);
  const flown=log.frames.slice(0,index+1).flatMap(f=>f.moved??[f.xy]);
  heat(truth,current.dbm);endpoints(truth);path(truth,flown,"#a0f5e5",3);
  for(const source of current.sources??[]){dot(truth,source.position_m,8,"#ffd169");text(truth,source.position_m,`✚ ${source.id}`,11,-9);}
  dot(truth,frame.xy,7,"#fff");
  byId("time").value=`${fmt(frame.t,1)} / ${fmt(log.frames.at(-1).t,1)} s`;
  const metrics=evaluation.metrics,objective=metrics.display_objective??"T+Q",score=metrics.display_value??metrics.T_plus_Q;
  byId("stats").textContent=`${labels[mode]} · 已飞 ${fmt(frame.flown_m,1)} m · ${metrics.legal&&metrics.stop==="arrived"?"全程":"未到达 · 前缀"} ${objective} ${fmt(score)} · ${stops[metrics.stop]??metrics.stop}${frame.alert?.evidence?.review?" · ● 预警复核":""}`;
  const events=warningEvents(mode);
  byId("previous").disabled=!events.some(e=>e.t<frame.t-1e-8);byId("next").disabled=!events.some(e=>e.t>frame.t+1e-8);
  for(const b of byId("event-markers").children)b.dataset.current=String(Math.abs(Number(b.dataset.time)-frame.t)<1e-7);
  const gp=frame.gp??decision?.gp,std=powerLayer.value==="std";
  belief.clearRect(0,0,belief.canvas.width,belief.canvas.height);
  if(gp)heat(belief,std?gp.std_db:gp.dbm,gp.support,1,std);
  endpoints(belief);
  if(byId("candidate-layer").checked)for(const edge of snapshot?.edges??[])path(belief,edge,"#d6e0e3",1.6,true);
  if(byId("graph-layer")?.checked&&snapshot?.graph){
    const inks=["#d9bdff","#9ab7ff","#ffd169","#ffb4ca","#a9dc95","#b3dce3"],seen=new Set();
    for(const r of snapshot.routes){
      for(let i=0;i<r.xy.length-1;i++){
        const a=r.xy[i],b=r.xy[i+1],key=[JSON.stringify(a),JSON.stringify(b)].sort().join("|");
        if(!seen.has(key)){path(belief,[a,b],inks[r.id%inks.length],1.8);seen.add(key);}
      }
      const y=52+21*r.id;
      belief.strokeStyle=inks[r.id%inks.length];belief.lineWidth=3;belief.beginPath();belief.moveTo(17,y-5);belief.lineTo(37,y-5);belief.stroke();
      belief.font="14px system-ui";belief.lineWidth=3;belief.strokeStyle="#243139";belief.fillStyle="#fff";
      const label=`R${r.id} ${(snapshot.graph.paths.find(p=>p.id===r.id)?.node_ids??[]).join("→")}`;
      belief.strokeText(label,44,y);belief.fillText(label,44,y);
    }
  }
  const repair=decision?.repair;
  if(repair){path(belief,repair.replaced,"#f28698",3,true);path(belief,repair.replacement,"#a0f5e5",2,true);}
  const selected=snapshot?.routes.find(r=>r.id===snapshot.selected),remaining=frame.remaining??selected?.xy??[];
  path(belief,remaining,"#a0f5e5",4,true);
  const preview=routeFocus.value===""?null:snapshot?.routes.find(r=>String(r.id)===routeFocus.value);
  if(preview)path(belief,preview.xy,"#ffc268",3,true);
  path(belief,flown,"#a0f5e5",4);warningDots(belief,mode,frame.t);
  const highlighted=new Set((preview??selected)?.waypoints);
  if(byId("points-layer").checked)for(const [id,point] of (snapshot?.vertices??[]).entries()){
    dot(belief,point,3.5,snapshot?.failed_proposal?"#f28698":highlighted.has(id)?(preview?"#ffc268":"#a0f5e5"):snapshot?.vertex_origins?.[id]==="llm"?"#ffd169":"#d6e0e3");
    if(highlighted.has(id)||!preview)text(belief,point,snapshot?.vertex_labels?.[id]??`W${id}`,8,-5);
  }
  if(repair?.waypoint&&byId("points-layer").checked){dot(belief,repair.waypoint,6,"#ffd169");text(belief,repair.waypoint,"引导点",10,14);}
  const visiblePoints=log.points.filter(p=>p.time_seconds<=frame.t+1e-8);
  for(const p of visiblePoints)dot(belief,p.position_m,3.5,color(p.interference_dbm,-105,-65));
  dot(belief,frame.xy,7,"#fff");
  if(snapshot?.graph){belief.font="bold 17px system-ui";belief.lineWidth=4;belief.strokeStyle="#243139";belief.fillStyle="#fff";
    const label=`${snapshot.selected_by==="llm"?"LLM":"数值"}选 R${snapshot.selected} · ${snapshot.routes.length} 条完整路线`;
    belief.strokeText(label,16,27);belief.fillText(label,16,27);}
  belief.canvas.title=snapshot?.failed_proposal?`原始提议未通过校验：${snapshot.rejection_reason??"未提交路线"}`:snapshot?.common_window_s?`共同GP计价窗 ${fmt(snapshot.common_window_s,2)} s；窗外I未计价，未知不填0`:"仅当时公开信息";
  if(snapshot?.decision_reason)belief.canvas.title+=`\n8B选路理由：${snapshot.decision_reason}\n引用：${(snapshot.reason_evidence??[]).join(", ")}`;
  if(snapshot?.vertex_origins)belief.canvas.title+="\n金色节点：8B优先/新增；灰色节点：公共数值；高亮节点属于当前/预览路线。";
  const world=worldSnapshot?.worlds[Number(worldSelect.value)];
  equivalent.clearRect(0,0,equivalent.canvas.width,equivalent.canvas.height);
  if(world){
    heat(equivalent,equivalentPower(world,frame.t));endpoints(equivalent);
    path(equivalent,remaining,"#a0f5e5",4,true);if(preview)path(equivalent,preview.xy,"#ffc268",3,true);
    path(equivalent,flown,"#a0f5e5",3);
    for(const [i,b] of bases(world,frame.t).entries()){dot(equivalent,b,7,"#ffd169");text(equivalent,b,`E${i+1}`,10,-9);}
    for(const p of visiblePoints)dot(equivalent,p.position_m,3.5,color(p.interference_dbm,-105,-65));
    dot(equivalent,frame.xy,7,"#fff");
    byId("world-kind").textContent=`${replay.role==="posthoc"?"事后拟合 · 仅用触发前点测":"当时决策实际保存"} · t=${fmt(worldSnapshot.t,1)} s · fitness ${fmt(world.fitness)}`;
  }else{
    const empty=(replay.data.no_equivalent_arms??[]).includes(mode)?"无等效源 · GP分岔":"尚无等效源";
    endpoints(equivalent);equivalent.font="18px system-ui";equivalent.fillStyle="#dce7e0";equivalent.fillText(empty,28,40);
    byId("world-kind").textContent=empty;
  }
  // Small audit hook for real-browser checks; no tools, simulation or fitting.
  window.replayState={mode,t:frame.t,snapshotTime:snapshot?.t??null,worldTime:worldSnapshot?.t??null,
    worldCount:worldSnapshot?.worlds.length??0,visiblePointTimes:visiblePoints.map(p=>p.time_seconds),
    vertices:byId("points-layer").checked?(snapshot?.vertices??[]):[],remaining,
    previewId:preview?.id??null,worldGrid:world?equivalentPower(world,frame.t):null,
    graphPaths:byId("graph-layer")?.checked?(snapshot?.routes??[]).length:0,
    selectedBy:snapshot?.selected_by??null,selectedId:snapshot?.selected??null,
    decisionReason:snapshot?.decision_reason??null,vertexOrigins:snapshot?.vertex_origins??[]};
}
function pause(){if(timer!==null)clearInterval(timer);timer=null;byId("play").textContent="▶";byId("play").title="播放";byId("play").setAttribute("aria-label","播放");}
function configure(t=0){const frames=arms[arm.value].log.frames;range.max=frames.length-1;const i=frames.findIndex(f=>f.t>=t-1e-8);range.value=i<0?frames.length-1:i;draw();}
function jump(forward){pause();const t=arms[arm.value].log.frames[Number(range.value)].t,events=warningEvents(arm.value);const e=forward?events.find(e=>e.t>t+1e-8):events.filter(e=>e.t<t-1e-8).at(-1);if(e)configure(e.t);}
byId("play").addEventListener("click",()=>{if(timer!==null){pause();return;}if(range.value===range.max)range.value=0;draw();byId("play").textContent="Ⅱ";byId("play").title="暂停";byId("play").setAttribute("aria-label","暂停");timer=setInterval(()=>{if(range.value===range.max){pause();return;}range.value=Number(range.value)+1;draw();},240);});
range.addEventListener("input",()=>{pause();draw();});powerLayer.addEventListener("change",draw);
arm.addEventListener("change",()=>{pause();configure(Number(byId("time").value.split(" / ")[0]));});
byId("previous").addEventListener("click",()=>jump(false));byId("next").addEventListener("click",()=>jump(true));
decisionTime.addEventListener("change",()=>{pause();configure(Number(decisionTime.value));});
routeFocus.addEventListener("change",draw);worldSelect.addEventListener("change",draw);
byId("points-layer").addEventListener("change",draw);byId("candidate-layer").addEventListener("change",draw);
byId("graph-layer")?.addEventListener("change",draw);
byId("scenario").addEventListener("change",()=>{location.href=byId("scenario").value;});
byId("belief").addEventListener("click",event=>{
  const snapshot=shownSnapshot;if(!snapshot)return;
  const box=belief.canvas.getBoundingClientRect(),point=[(event.clientX-box.left)/box.width*endX,(1-(event.clientY-box.top)/box.height)*endY];
  const distances=(snapshot.vertices??[]).map((v,i)=>({i,d:Math.hypot(v[0]-point[0],v[1]-point[1])})).sort((a,b)=>a.d-b.d);
  if(!distances.length||distances[0].d>12*endX/box.width)return;
  const routes=snapshot.routes.filter(r=>(r.waypoints??[]).includes(distances[0].i));
  if(routes.length){const i=routes.findIndex(r=>String(r.id)===routeFocus.value);routeFocus.value=String(routes[(i+1)%routes.length].id);draw();}
});
configure(0);
