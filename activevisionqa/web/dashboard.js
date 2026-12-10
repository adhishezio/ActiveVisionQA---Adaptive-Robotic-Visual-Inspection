"use strict";
let token = "", lastRun = "", lastImages = "", lastSelection = "", lastSequence = -1, learnedDomain="diagnostic";
const $ = id => document.getElementById(id);
const human = value => String(value ?? "").replaceAll("_", " ");
const node = (tag, text, cls) => {const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;};
const number = (value, digits=2) => typeof value === "number" ? value.toFixed(digits) : "—";
function drawLayout(layout, selected) {
  if(!layout)return;
  const c=$("layout-map").getContext("2d"),w=760,h=350,scale=520;
  c.clearRect(0,0,w,h);const [tx,ty]=layout.target;
  const point=position=>[170+(position[0]-tx)*scale,175-(position[1]-ty)*scale];
  c.font="11px system-ui";c.lineWidth=1;
  for(let i=-5;i<=5;i++){c.strokeStyle="#253341";c.beginPath();c.moveTo(40,175+i*26);c.lineTo(300,175+i*26);c.stroke();c.beginPath();c.moveTo(170+i*26,45);c.lineTo(170+i*26,305);c.stroke();}
  for(const box of layout.boxes){const [x,y]=point(box.position),sx=box.size[0]*scale,sy=box.size[1]*scale;
    c.fillStyle=box.name==="inspection_table"?"#26333e":box.name==="inspection_part"?"#627786":"#c18a51";
    if(box.name.includes("brace")||box.name.includes("cover")){c.globalAlpha=.6;c.fillStyle="#cf6570";}
    c.fillRect(x-sx/2,y-sy/2,sx,sy);c.globalAlpha=1;c.strokeStyle="#0b1219";c.strokeRect(x-sx/2,y-sy/2,sx,sy);}
  for(const goal of layout.goals){const [x,y]=point(goal.position);c.beginPath();c.arc(x,y,goal.name===selected?5:3,0,Math.PI*2);c.fillStyle=goal.name===selected?"#69e0b0":"#afc2d1";c.fill();
    if(goal.name===selected){c.strokeStyle="#69e0b0";c.beginPath();c.moveTo(x,y);c.lineTo(170,175);c.stroke();}}
  c.fillStyle="#edf6ff";c.fillText("Label",155,179);c.fillStyle="#91a1b3";c.fillText("x →",275,330);c.fillText("y ↑",20,42);
  c.fillText("Target ("+number(tx,3)+", "+number(ty,3)+") m",340,34);
  const obstacles=layout.boxes.filter(box=>!["inspection_table","inspection_part"].includes(box.name));
  obstacles.forEach((box,i)=>{c.fillStyle=box.name.includes("brace")||box.name.includes("cover")?"#e897a1":"#dfb887";c.fillText(human(box.name)+" · height "+number(box.size[2],3),340,62+i*24);});
  c.fillStyle="#91a1b3";c.fillText("Dots: camera goals   ·   Green: selected next view",340,325);
}
async function control(route, payload={}) {
  $("control-error").textContent="";
  try {const response=await fetch("/api/"+route,{method:"POST",headers:{"Content-Type":"application/json","X-AVQA-Token":token},body:JSON.stringify(payload)});
    const data=await response.json();if(!response.ok)throw Error(data.error||"Request failed");await poll();
  } catch(error){$("control-error").textContent=error.message;}
}
$("start").addEventListener("click",()=>control("start",{scenario:$("scenario").value,learned:$("learned").checked,gui:$("gui").checked,scene_seed:Number($("scene-seed").value),wrong_part:$("wrong-part").checked}));
$("stop").addEventListener("click",()=>control("stop"));
$("scenario").addEventListener("change",()=>{const tray=$("scenario").value.startsWith('tray_');$("wrong-part").disabled=!tray;$("scene-seed").disabled=!tray;if(!tray){$("wrong-part").checked=false;if(learnedDomain==="incoming_part_ID_in_transport_tray"){$("learned").checked=false;$("learned").disabled=true;}}});
async function poll(){
  try {
    const response=await fetch("/api/state");if(!response.ok)throw Error("Dashboard unavailable");const state=await response.json();token=state.token;
    $("connection").textContent="Connected";$("connection-dot").className="online";
    const busy=["starting","running","finishing","stopping"].includes(state.status);
    $("start").disabled=busy;$("stop").disabled=!busy;$("scenario").disabled=busy;
    $("scene-seed").disabled=busy||!$("scenario").value.startsWith('tray_');
    $("wrong-part").disabled=busy||!$("scenario").value.startsWith('tray_');
    if(!$("scenario").value.startsWith('tray_'))$("wrong-part").checked=false;
    learnedDomain=state.learned_domain;
    const compatible=learnedDomain!=="incoming_part_ID_in_transport_tray"||$("scenario").value.startsWith('tray_');
    $("learned").disabled=busy||!state.learned_available||!compatible;if(!state.learned_available||!compatible)$("learned").checked=false;
    $("gui").disabled=busy;$("status").textContent=human(state.status);
    if(lastRun!==state.run_id){lastRun=state.run_id;lastImages="";lastSelection="";lastSequence=-1;$("timeline").replaceChildren();}
    $("run-id").textContent=state.run_id||"No recording";
    $("scene-summary").textContent=state.run_id?state.barriers+" registered barriers · layout seed "+state.scene_seed:"Choose a tray difficulty; the seed makes its layout repeatable.";
    $("expected-label").textContent="Expected part ID: "+state.expected_identifier;
    drawLayout(state.layout,state.selected);
    $("views").textContent=state.images.length+" / "+state.limits.max_views;
    $("decision-requirements").textContent=state.limits.min_confirmations+" matching observations from distinct viewpoints. At most "+state.limits.max_views+" observations per task.";
    const consensus=[...state.events].reverse().find(e=>e.stage==="EVIDENCE_CONSENSUS");
    $("agreement").textContent=(consensus?.consensus.confirmations||0)+" / "+(consensus?.consensus.required||state.limits.min_confirmations);
    $("outcome").textContent=state.result?.outcome||"Pending";$("outcome").className=(state.result?.outcome||"").toLowerCase();
    $("decision-reason").textContent=human(state.result?.reason||consensus?.consensus.reason||state.events.at(-1)?.stage||"Start an inspection to collect evidence.");
    if(state.live_image){$("camera-image").src=state.live_image+"?t="+encodeURIComponent(state.live_stamp);$("camera-image").classList.remove("hidden");$("camera-empty").classList.add("hidden");}
    else {$("camera-image").classList.add("hidden");$("camera-empty").classList.remove("hidden");}
    $("camera-status").textContent=state.live_image?(busy?"Live · 2 Hz":"Last frame"):"Waiting for camera";
    $("camera-frame").textContent=typeof state.live_stamp==="number"?"Optical camera · sim "+number(state.live_stamp,2)+" s":"";
    const imageKey=JSON.stringify(state.images);
    if(imageKey!==lastImages){lastImages=imageKey;$("observations").replaceChildren();
      for(const image of state.images){const card=node("article",undefined,"observation-card");const img=node("img");img.src=image.roi||image.path;img.alt="Recorded view "+image.viewpoint;
        card.append(img,node("p",image.evidence.text||"No readable identifier"),node("small",image.viewpoint+" · "+human(image.evidence.reason)));$("observations").append(card);}
      if(!state.images.length)$("observations").append(node("p","No observations yet.","muted"));}
    const selectionKey=JSON.stringify(state.candidates)+state.selected;
    if(selectionKey!==lastSelection){lastSelection=selectionKey;$("candidate-rows").replaceChildren();$("selected").textContent=state.selected?"Selected "+state.selected:"No useful goal selected";
      for(const c of state.candidates){const row=node("tr");if(c.viewpoint===state.selected)row.className="selected";
        const values=[c.viewpoint,c.predicted_visible_fraction===undefined?"—":number(100*c.predicted_visible_fraction,0)+"%",number(c.readability_score_uncalibrated),number(c.preview?.checks?.planned_duration_s)+" s",number(c.score),human(c.reason)+(c.model_status?" · "+human(c.model_status):"")];
        for(const value of values)row.append(node("td",value));$("candidate-rows").append(row);}}
    const sequence=state.events.at(-1)?.sequence??-1;
    if(sequence!==lastSequence){lastSequence=sequence;$("timeline").replaceChildren();for(const e of [...state.events].reverse()){
      const row=node("li");row.append(node("span",String(e.sequence).padStart(3,"0")),node("span",human(e.stage)),node("span",human(e.reason||e.evidence?.reason||e.motion?.reason||e.consensus?.reason||"")));$("timeline").append(row);}}
    $("report").classList.toggle("hidden",!state.report);if(state.report)$("report").href=state.report;
    if(state.error)$("control-error").textContent=state.error;
  }catch(error){$("connection").textContent="Disconnected";$("connection-dot").className="";$("control-error").textContent=error.message;}
}
poll();setInterval(poll,700);
