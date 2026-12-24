'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let state, role, socket, currentPage = 'monitor', personSignature = '', historySession;
let roiPoints = [], roiImage, recordingTimer;
const statusClass = text => ({'DONE':'done','COMPLIANT':'done','Capture Completed':'done','IN PROGRESS':'progress','PENDING':'pending','SKIPPED':'skipped','FAILED':'failed','ALERT':'alert','NON-COMPLIANT':'alert','REVIEW REQUIRED':'review','CANCELLED':'cancelled'}[text] || 'pending');
const badge = text => `<span class="badge ${statusClass(text)}">${esc(text)}</span>`;
const duration = seconds => {const n=Math.max(0,Math.floor(seconds||0));return [Math.floor(n/3600),Math.floor(n/60)%60,n%60].map(x=>String(x).padStart(2,'0')).join(':');};
function message(text){$('message').textContent=text;}
async function api(path, method='GET', data){
  const response=await fetch('/api/'+path,{method,headers:data?{'Content-Type':'application/json'}:{},body:data?JSON.stringify(data):undefined});
  if(!response.ok){let text=await response.text();try{text=JSON.parse(text).detail||text;}catch{}throw new Error(typeof text==='string'?text:JSON.stringify(text));}
  return response.json();
}
function evidenceUrl(ref){return '/api/evidence?reference='+encodeURIComponent(ref);}
function thumb(ref){return ref&&role!=='viewer'?`<img class="thumb" src="${esc(evidenceUrl(ref))}" data-evidence="${esc(ref)}" alt="Captured evidence">`:'—';}
function timeline(events, pending=true){
  let html=(events||[]).map(e=>`<div class="event"><time title="${esc(e.timestamp)}">${esc(new Date(e.timestamp).toLocaleTimeString())}</time><span>${e.step}. ${esc(e.activity)}${e.person?' · '+esc(e.person):''}${e.evidence&&role!=='viewer'?` <button data-evidence="${esc(e.evidence)}">Evidence</button>`:''}</span>${badge(e.status)}${e.reason?`<small>${esc(e.reason)}</small>`:''}</div>`).join('');
  if(pending)html+='<div class="event"><time>--:--:--</time><span>Exit confirmation / Session closure</span>'+badge('PENDING')+'</div>';
  return html;
}
function personRows(persons){return persons.map(p=>`<tr><td>${esc(p.id)}</td><td>${thumb(p.person_image)}</td>${['id_card','face'].map(k=>`<td>${thumb(p[k]?.evidence)} ${badge(p[k]?'DONE':'PENDING')}${p[k]&&role!=='viewer'&&!historySession?` <button data-retake="${esc(p.id)}:${k}">Retake</button>`:''}</td>`).join('')}<td>${badge(p.quality)}</td></tr>`).join('');}
function render(data){
  state=data;role=data.role;
  $('adminNav').hidden=role!=='admin';
  $('branch').textContent=data.branch_name+' · '+data.device_id;
  $('system').textContent=data.readiness.length?'CONFIGURATION REQUIRED':data.system;
  const s=data.session;
  $('sessionId').textContent=s?.id||'Waiting for person';$('sessionState').textContent=s?.state||'IDLE';
  $('compliance').textContent='SOP: '+(s?.compliance||'NOT APPLICABLE');
  const cards=[['Persons observed',s?.persons.length||0],['ID cards captured',s?.persons.filter(p=>p.id_card).length||0],['Faces captured',s?.persons.filter(p=>p.face).length||0],['Persons entered',s?.entries||0],['Currently inside',s?.occupancy??0],['Persons exited',s?.exits||0],['Session duration',duration(s?.elapsed)],['Vault occupied',duration(s?.occupied_seconds)],['Active alerts',s?.alerts.length||0],['Session start',s?new Date(s.start).toLocaleTimeString():'—']];
  $('summary').innerHTML=cards.map(([label,value])=>`<div class="card">${esc(label)}<strong>${esc(value)}</strong></div>`).join('');
  for(const [i,prefix] of ['entrance','vault'].entries()){
    const cid=data.camera_ids[i];$(''+prefix+'Status').textContent=data.cameras[cid]?'● Live':'○ Unavailable';
    $(prefix+'Count').textContent=`Visible: ${data.visible[cid]||0} · Door: UNKNOWN · ${data.signal_status?.[cid]||'Waiting for camera'}`;
  }
  if($('instruction').textContent!==data.instruction)$('instruction').textContent=data.instruction;
  $('captureInstruction').textContent=data.capture_instruction||'';
  const events=s?.events||data.last_closed?.events||[];
  const sig=JSON.stringify(events);
  if($('timeline').dataset.signature!==sig){$('timeline').innerHTML=timeline(events,Boolean(s));$('timeline').dataset.signature=sig;$('timeline').scrollTop=$('timeline').scrollHeight;}
  $('alerts').innerHTML=(s?.alerts||[]).map(a=>`<div class="warning">${badge(a.review?'REVIEW REQUIRED':'ALERT')}<p>${esc(a.message)}</p></div>`).join('')||'<p class="muted">No active SOP alerts.</p>';
  $('readiness').innerHTML=(data.readiness.length?`<p>Configure: ${esc(data.readiness.join(', '))}</p>`:'')+Object.entries(data.capture_models).filter(([,v])=>v!=='READY').map(([k,v])=>`<p>${esc(k)}: ${esc(v)}</p>`).join('');
  const psig=JSON.stringify(s?.persons||[])+role;
  if(psig!==personSignature){personSignature=psig;const previous=historySession;historySession=null;$('persons').innerHTML=personRows(s?.persons||[]);historySession=previous;}
}
function connect(){
  if(socket)socket.close();
  // EventSource works with base Uvicorn, including offline installations without
  // optional WebSocket transport packages. The API also exposes /ws.
  socket=new EventSource('/api/events');
  socket.onmessage=e=>render(JSON.parse(e.data));
  socket.onerror=()=>{if(!$('workspace').hidden){$('system').textContent='Connection interrupted';api('state').then(render).catch(()=>signoutView());}};
}
function signoutView(){
  $('workspace').hidden=true;$('login').hidden=false;$('logout').hidden=true;state=null;
  if(socket)socket.close();clearInterval(recordingTimer);historySession=null;personSignature='';
  for(const id of ['historyRows','historyDetail','persons','timeline'])$(id).replaceChildren();
  $('settingsJson').value='';$('reviewReason').value='';$('preview').close();$('previewImage').removeAttribute('src');
  for(const id of ['entranceFeed','vaultFeed'])$(id).removeAttribute('src');
  currentPage='monitor';document.querySelectorAll('.page').forEach(p=>p.hidden=p.id!=='monitor');
  document.querySelectorAll('[data-page]').forEach(b=>b.classList.toggle('selected',b.dataset.page==='monitor'));
}
async function signedIn(){render(await api('state'));$('workspace').hidden=false;$('login').hidden=true;$('logout').hidden=false;connect();}
$('loginForm').addEventListener('submit',async e=>{e.preventDefault();try{await api('login','POST',{token:$('token').value});$('token').value='';await signedIn();}catch(err){$('loginError').textContent=err.message;}});
$('logout').onclick=async()=>{await api('logout','POST');signoutView();};
document.querySelectorAll('[data-page]').forEach(button=>button.onclick=async()=>{
  currentPage=button.dataset.page;document.querySelectorAll('.page').forEach(p=>p.hidden=p.id!==currentPage);
  document.querySelectorAll('[data-page]').forEach(b=>b.classList.toggle('selected',b===button));
  try{if(currentPage==='settings')$('settingsJson').value=JSON.stringify(await api('settings'),null,2);if(currentPage==='history')await loadHistory();}catch(e){message(e.message);}
});
document.querySelectorAll('[data-full]').forEach(b=>b.onclick=()=>$(b.dataset.full).requestFullscreen());
setInterval(()=>{$('clock').textContent=new Date().toLocaleString();},1000);
setInterval(()=>{if(!state||currentPage!=='monitor'||document.hidden)return;['entranceFeed','vaultFeed'].forEach((id,i)=>{const img=$(id);if(img.complete)img.src='/api/frame/'+state.camera_ids[i]+'?t='+Date.now();});},350);
document.addEventListener('click',async e=>{
  const evidence=e.target.closest('[data-evidence]');if(evidence){$('previewImage').src=evidenceUrl(evidence.dataset.evidence);$('preview').showModal();}
  const retake=e.target.closest('[data-retake]');if(retake){const [person,kind]=retake.dataset.retake.split(':');try{await api('retake','POST',{person,kind});message('Retake requested; previous evidence remains in the audit.');}catch(err){message(err.message);}}
  const detail=e.target.closest('[data-session]');if(detail)await showDetail(detail.dataset.session);
});
$('closePreview').onclick=()=>{$('preview').close();$('previewImage').removeAttribute('src');};
async function loadHistory(){
  const params=new URLSearchParams(new FormData($('filters')));
  const rows=await api('history?'+params);
  $('historyRows').innerHTML=rows.map(s=>`<div class="historyrow"><div><strong>${esc(s.id)}</strong><p>${esc(new Date(s.start).toLocaleString())} · ${esc(s.state)}</p></div><span>${badge(s.compliance)}</span><button data-session="${esc(s.id)}">View session</button></div>`).join('')||'No matching sessions.';
}
$('filters').onsubmit=async e=>{e.preventDefault();try{await loadHistory();}catch(err){message(err.message);}};
async function showDetail(sid){
  try{
    const s=await api('history/'+encodeURIComponent(sid));historySession=s;
    $('historyDetail').innerHTML=`<section class="panel"><h2>${esc(s.id)}</h2><p>${badge(s.compliance)} · ${esc(s.state)}</p><p>Start: ${esc(s.start)} · End: ${esc(s.end||'Active')}</p><p>Entered: ${s.entries} · Exited: ${s.exits} · Occupancy: ${s.occupancy} · Session: ${duration(s.elapsed)} · Vault occupied: ${duration(s.occupied_seconds)}</p>${s.report&&role!=='viewer'?`<a href="${esc(evidenceUrl(s.report))}" download="${esc(s.id)}.pdf">Download PDF report</a>`:`<span>Report: ${esc(s.report_status)}</span>`}${s.end&&role!=='viewer'?'<button id="reportRetry">Generate / retry report</button><button id="playRecording">Recorded frames</button>':''}<div id="playback"></div><table><tbody>${personRows(s.persons)}</tbody></table><h3>SOP timeline</h3>${timeline(s.events,!s.end)}</section>`;
    if($('reportRetry'))$('reportRetry').onclick=async()=>{await api('history/'+encodeURIComponent(sid)+'/report','POST');message('Report queued. Reopen this session to download when ready.');};
    if($('playRecording'))$('playRecording').onclick=async()=>{
      clearInterval(recordingTimer);const refs=await api('history/'+encodeURIComponent(sid)+'/recordings');
      if(!refs.length){$('playback').textContent='Recording was disabled or no recorded frames are available.';return;}
      $('playback').innerHTML='<p>Recorded time-lapse (1 frame/second per camera)</p><select id="playCamera"></select><button id="stopPlayback">Stop playback</button><img id="recordedFrame" class="feed" alt="Recorded frame">';
      const cameras=[...new Set(refs.map(r=>r.split('/')[3]))];$('playCamera').innerHTML=cameras.map(c=>`<option>${esc(c)}</option>`).join('');let n=0;
      recordingTimer=setInterval(()=>{const list=refs.filter(r=>r.split('/')[3]===$('playCamera').value);$('recordedFrame').src=evidenceUrl(list[n++%list.length]);},1000);
      $('stopPlayback').onclick=()=>clearInterval(recordingTimer);
    };
  }catch(err){message(err.message);}
}
$('saveSettings').onclick=async()=>{try{const saved=await api('settings','PUT',JSON.parse($('settingsJson').value));$('settingsJson').value=JSON.stringify(saved,null,2);message('Configuration saved.');}catch(e){message(e.message);}};
$('cameraForm').onsubmit=async e=>{e.preventDefault();try{
  const id=Number($('cameraId').value);const cameras=await api('cameras');const old=cameras.find(c=>c.id===id)||{};
  await api('cameras/'+id,'PUT',{id,name:old.name||'Camera '+id,role:old.role||'GENERAL_MONITORING',rtsp_url:$('cameraSource').value,username:old.username||'',keep_existing_password:true,resolution_width:Number($('cameraWidth').value),resolution_height:Number($('cameraHeight').value),fps:Number($('cameraFps').value),enabled:true});
  $('cameraSource').value='';message('Camera configuration saved.');
}catch(err){message(err.message);}};
$('finalizeReview').onclick=async()=>{try{await api('finalize-review','POST',{reason:$('reviewReason').value});message('Session finalized for review; original counts retained.');}catch(e){message(e.message);}};
const canvas=$('roiCanvas'),ctx=canvas.getContext('2d');
function drawRoi(){ctx.clearRect(0,0,canvas.width,canvas.height);if(roiImage)ctx.drawImage(roiImage,0,0,canvas.width,canvas.height);ctx.strokeStyle='#51e2bd';ctx.fillStyle='#51e2bd';ctx.lineWidth=3;ctx.beginPath();roiPoints.forEach(([x,y],i)=>{if(i)ctx.lineTo(x*canvas.width,y*canvas.height);else ctx.moveTo(x*canvas.width,y*canvas.height);});if(roiPoints.length>2)ctx.closePath();ctx.stroke();roiPoints.forEach(([x,y],i)=>{ctx.beginPath();ctx.arc(x*canvas.width,y*canvas.height,5,0,7);ctx.fill();ctx.fillText(String(i+1),x*canvas.width+8,y*canvas.height);});}
$('roiLoad').onclick=async()=>{try{const cfg=JSON.parse($('settingsJson').value);const cid=$('roiCamera').value==='entrance'?cfg.entrance_camera:cfg.vault_camera;const response=await fetch('/api/frame/'+cid);if(!response.ok)throw Error('Camera frame unavailable');const url=URL.createObjectURL(await response.blob());roiImage=new Image();roiImage.onload=()=>{canvas.height=Math.round(canvas.width*roiImage.height/roiImage.width);drawRoi();URL.revokeObjectURL(url);};roiImage.src=url;roiPoints=cfg[$('roiField').value]||[];}catch(e){message(e.message);}};
canvas.onclick=e=>{const r=canvas.getBoundingClientRect();roiPoints.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);drawRoi();};
$('roiUndo').onclick=()=>{roiPoints.pop();drawRoi();};$('roiClear').onclick=()=>{roiPoints=[];drawRoi();};
$('roiApply').onclick=()=>{try{const cfg=JSON.parse($('settingsJson').value);cfg[$('roiField').value]=roiPoints;$('settingsJson').value=JSON.stringify(cfg,null,2);message('Drawing added. Save configuration to apply.');}catch(e){message(e.message);}};
signedIn().catch(()=>signoutView());
