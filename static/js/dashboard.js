const state = { image:null, imageBytes:null, shares:[], recovered:null };

function el(id) { return document.getElementById(id); }
function addHistory(action, detail, status="success") {
  const now=new Date();
  const entry={time:now.toLocaleTimeString(),action,detail,status};
  state.history=state.history||[];
  state.history.unshift(entry);
  const list=el("historyList");
  list.innerHTML=state.history.map(e=>`<div class="history-item"><span>${e.time}</span><span>${e.action}</span><span>${e.detail}</span><strong class="${e.status}">${e.status.toUpper?e.status.toUpperCase():e.status}</strong></div>`).join("");
}
function toast(message,error=false) { const t=el("toast");t.textContent=message;t.className="toast"+(error?" error":"");setTimeout(()=>t.classList.add("hidden"),4200); }
function loading(show) { el("loader").classList.toggle("hidden",!show); }

document.querySelectorAll(".nav-item").forEach(button=>{
  button.addEventListener("click",()=>{
    document.querySelectorAll(".nav-item").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p=>p.classList.remove("active"));
    button.classList.add("active");el(button.dataset.tab).classList.add("active");
    el("pageTitle").textContent={protect:"Protect Image",reconstruct:"Reconstruct Image",benchmark:"Benchmark Dashboard",history:"Session Log"}[button.dataset.tab];
  });
});

function syncThreshold() {
  const threshold=Number(el("thresholdInput").value);
  let shares=Number(el("sharesInput").value);
  if(threshold>shares){ shares=threshold;el("sharesInput").value=String(shares); }
  el("thresholdValue").textContent=threshold;el("sharesValue").textContent=shares;
  el("thresholdFormula").textContent=`${threshold} / ${shares}`;
  el("shareCount").textContent=`0 / ${threshold}`;
}
el("thresholdInput").addEventListener("input",syncThreshold);
el("sharesInput").addEventListener("input",syncThreshold);

el("imageInput").addEventListener("change",async()=>{
  const file=el("imageInput").files[0];if(!file)return;
  const form=new FormData();form.append("image",file);loading(true);
  try {
    const response=await fetch("/api/inspect",{method:"POST",body:form});const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.error||"Inspection failed");
    state.image=file;
    el("imagePreview").src=data.preview;el("imagePreviewWrap").classList.remove("hidden");
    el("sourceStatus").textContent="READY";el("sourceStatus").className="tag success";
    el("imageMetadata").innerHTML=[
      ["Filename",data.filename],["Dimensions",`${data.width} × ${data.height}`],["Format",data.format],
      ["Size",`${data.bytes} bytes`],["Mode",data.mode],["SHA-256",data.sha256]
    ].map(([a,b])=>`<div class="metadata"><small>${a}</small><strong>${b}</strong></div>`).join("");
    el("imageMetadata").classList.remove("hidden");el("generateBtn").disabled=false;
    addHistory("Inspect",`${data.filename} • ${data.width}×${data.height} • ${data.sha256.slice(0,12)}...`);
  } catch(error){ toast(error.message,true);addHistory("Inspect",error.message,"error");el("generateBtn").disabled=true; }
  finally{ loading(false); }
});

function downloadBytes(name,base64Data) {
  const bytes=atob(base64Data);const arr=new Uint8Array(bytes.length);
  for(let i=0;i<bytes.length;i++)arr[i]=bytes.charCodeAt(i);
  const url=URL.createObjectURL(new Blob([arr]));const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
el("generateBtn").addEventListener("click",async()=>{
  if(!state.image)return;
  const form=new FormData();form.append("image",state.image);form.append("shares",el("sharesInput").value);form.append("threshold",el("thresholdInput").value);
  loading(true);
  try {
    const response=await fetch("/api/generate",{method:"POST",body:form});const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.error||"Share generation failed");
    const result=el("generateResult");result.classList.remove("hidden");
    result.innerHTML=`<strong>${data.k}-of-${data.n} shares generated</strong><div style="margin-top:6px;font-size:12px;color:#91a2b7">SHA-256 ${data.sha256}</div><div class="share-downloads">${data.shares.map(s=>`<button class="share-download" data-name="${s.name}" data-data="${s.base64}">${s.name}</button>`).join("")}</div>`;
    const zipBtn=document.createElement("button");zipBtn.className="secondary-btn";zipBtn.textContent="Download all shares (.zip)";
    zipBtn.addEventListener("click",()=>downloadBytes(data.zip.name,data.zip.base64));result.appendChild(zipBtn);
    result.querySelectorAll(".share-download").forEach(button=>button.addEventListener("click",()=>downloadBytes(button.dataset.name,button.dataset.data)));
    addHistory("Generate",`${data.k}-of-${data.n} shares • ${data.filename}`);
    toast("Protected shares generated.");
  } catch(error){toast(error.message,true);addHistory("Generate",error.message,"error");}
  finally{loading(false);}
});

el("shareInput").addEventListener("change",()=>{
  state.shares=Array.from(el("shareInput").files);
  el("shareCount").textContent=`${state.shares.length} / ${el("thresholdInput").value}`;
  el("shareList").innerHTML=state.shares.map(f=>`<div class="share-item"><span>${f.name}</span><span>${f.size} bytes</span></div>`).join("");
  el("recoverBtn").disabled=state.shares.length<Number(el("thresholdInput").value);
});
el("recoverBtn").addEventListener("click",async()=>{
  if(!state.shares.length)return;
  const form=new FormData();state.shares.forEach(file=>form.append("shares",file));loading(true);
  try {
    const response=await fetch("/api/reconstruct",{method:"POST",body:form});const data=await response.json();
    if(!response.ok||!data.success)throw new Error(data.error||"Reconstruction failed");
    const preview=el("recoverPreview");preview.innerHTML="";
    const blobData=atob(data.data);const arr=new Uint8Array(blobData.length);for(let i=0;i<blobData.length;i++)arr[i]=blobData.charCodeAt(i);
    const blob=new Blob([arr]);const url=URL.createObjectURL(blob);const img=document.createElement("img");
    if(data.filename.match(/\.(png|jpg|jpeg|bmp|webp)$/i)){img.src=url;preview.appendChild(img);}else{preview.textContent="Exact file recovered";preview.appendChild(document.createTextNode(` • ${data.filename}`));}
    state.recovered={name:data.filename,blob};
    el("integrityTag").textContent="VERIFIED";el("integrityTag").className="tag success";
    el("downloadRecovered").classList.remove("hidden");
    addHistory("Reconstruct",`${data.filename} • SHA-256 ${data.sha256.slice(0,12)}... • VERIFIED`);
    toast("Exact image recovered. Integrity verified.");
  } catch(error){el("integrityTag").textContent="FAILED";el("integrityTag").className="tag error";el("recoverPreview").innerHTML="<span>Recovery rejected</span>";toast(error.message,true);addHistory("Reconstruct",error.message,"error");}
  finally{loading(false);}
});
el("downloadRecovered").addEventListener("click",()=>{if(!state.recovered)return;const url=URL.createObjectURL(state.recovered.blob);const a=document.createElement("a");a.href=url;a.download=state.recovered.name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});

async function loadBenchmark() {
  try {
    const response=await fetch("/api/benchmark");const data=await response.json();
    if(!response.ok)throw new Error(data.error);
    const rows=data.report.results||[];
    const lossless=rows.filter(r=>r.architecture==="phase2_lossless");
    const baseline=rows.filter(r=>r.architecture==="phase1_original_baseline");
    const avg=(arr,key)=>arr.length?arr.reduce((s,r)=>s+(r[key]?.mean||0),0)/arr.length:0;
    el("metricCards").innerHTML=[
      ["Generation mean",`${avg(lossless,"generation").toFixed(4)} s`],["Recovery mean",`${avg(lossless,"reconstruction").toFixed(4)} s`],
      ["Lossless integrity",lossless.length&&lossless.every(r=>r.exact_file_bytes_verified)?"VERIFIED":"NO DATA"],["Configurations",rows.length.toString()]
    ].map(([a,b])=>`<div class="metric-card"><small>${a}</small><strong>${b}</strong></div>`).join("");
    el("benchmarkTable").innerHTML=`<table class="benchmark-table"><thead><tr><th>Image</th><th>Architecture</th><th>Gen mean</th><th>Recover mean</th><th>Share storage</th><th>Integrity</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${r.image_type||""} ${r.image_size}</td><td>${r.architecture==="phase2_lossless"?"Lossless":"Baseline"}</td><td>${r.generation?.mean?.toFixed(6)||"—"} s</td><td>${r.reconstruction?.mean?.toFixed(6)||"—"} s</td><td>${Math.round(r.share_storage_bytes?.mean||0).toLocaleString()} B</td><td>${r.recovered_file_integrity}</td></tr>`).join("")}</tbody></table>`;
  } catch(error){ el("metricCards").innerHTML="";el("benchmarkTable").innerHTML=`<div class="empty-state">${error.message}</div>`; }
}
el("runBenchmark").addEventListener("click",async()=>{
  loading(true);try{const response=await fetch("/api/benchmark/run",{method:"POST",headers:{"Content-Type":"application/json"},body:'{"runs":1}'});const data=await response.json();if(!response.ok||!data.success)throw new Error(data.error||"Benchmark failed");await loadBenchmark();addHistory("Benchmark","One default trial completed");toast("Benchmark updated.");}catch(error){toast(error.message,true);addHistory("Benchmark",error.message,"error");}finally{loading(false);}
});
el("clearHistory").addEventListener("click",()=>{state.history=[];el("historyList").innerHTML='<div class="empty-state">No operations recorded this session.</div>';});
loadBenchmark();
