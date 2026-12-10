"use strict";
let token = "", lastRun = "", lastImages = "", lastSelection = "", lastSequence = -1;
const $ = id => document.getElementById(id);
const human = value => String(value ?? "").replaceAll("_", " ");
const node = (tag, text, cls) => {const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;};
const number = (value, digits=2) => typeof value === "number" ? value.toFixed(digits) : "—";
async function control(route, payload={}) {
  $("control-error").textContent="";
  try {const response=await fetch("/api/"+route,{method:"POST",headers:{"Content-Type":"application/json","X-AVQA-Token":token},body:JSON.stringify(payload)});
    const data=await response.json();if(!response.ok)throw Error(data.error||"Request failed");await poll();
  } catch(error){$("control-error").textContent=error.message;}
}
$("start").addEventListener("click",()=>control("start",{scenario:$("scenario").value,learned:$("learned").checked,gui:$("gui").checked}));
$("stop").addEventListener("click",()=>control("stop"));
async function poll(){
  try {
    const response=await fetch("/api/state");if(!response.ok)throw Error("Dashboard unavailable");const state=await response.json();token=state.token;
    $("connection").textContent="Connected";$("connection-dot").className="online";
    const busy=["starting","running","finishing","stopping"].includes(state.status);
    $("start").disabled=busy;$("stop").disabled=!busy;$("scenario").disabled=busy;
    $("learned").disabled=busy||!state.learned_available;if(!state.learned_available)$("learned").checked=false;
    $("gui").disabled=busy;$("status").textContent=human(state.status);
    if(lastRun!==state.run_id){lastRun=state.run_id;lastImages="";lastSelection="";lastSequence=-1;$("timeline").replaceChildren();}
    $("run-id").textContent=state.run_id||"No recording";
    $("views").textContent=state.images.length+" / "+state.limits.max_views;
    $("decision-requirements").textContent=state.limits.min_confirmations+" matching observations from distinct viewpoints. At most "+state.limits.max_views+" observations per task.";
    const consensus=[...state.events].reverse().find(e=>e.stage==="EVIDENCE_CONSENSUS");
    $("agreement").textContent=(consensus?.consensus.confirmations||0)+" / "+(consensus?.consensus.required||state.limits.min_confirmations);
    $("outcome").textContent=state.result?.outcome||"Pending";$("outcome").className=(state.result?.outcome||"").toLowerCase();
    $("decision-reason").textContent=human(state.result?.reason||consensus?.consensus.reason||state.events.at(-1)?.stage||"Start an inspection to collect evidence.");
    if(state.live_image){$("camera-image").src=state.live_image+"?t="+encodeURIComponent(state.live_stamp);$("camera-image").classList.remove("hidden");$("camera-empty").classList.add("hidden");}
    else {$("camera-image").classList.add("hidden");$("camera-empty").classList.remove("hidden");}
    $("camera-status").textContent=state.live_image?(busy?"Live · 2 Hz":"Last frame"):"Waiting for camera";
    $("camera-frame").textContent=state.live_stamp?"Optical camera · sim "+number(state.live_stamp,2)+" s":"";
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
