const RANKS=["A","2","3","4","5","6","7","8","9","10","J","Q","K"],SUITS=[["S","♠"],["H","♥"],["D","♦"],["C","♣"]];
const CLASSES=[];for(const [s,sym] of SUITS)for(const r of RANKS)CLASSES.push({id:r+s,name:`${r} OF ${sym}`});
const DATA_KEY="cv-training-v2", MODEL_KEY="indexeddb://card-vision-v2", META_KEY="cv-model-meta-v2";
let samples=loadData(),model=null,stream=null,perfStream=null,running=false,capturing=false,lastPrediction=-1,lastPredictionAt=0;

const $=id=>document.getElementById(id);
for(const c of CLASSES){let o=document.createElement("option");o.value=c.id;o.textContent=c.name;$("cardSelect").appendChild(o)}
function loadData(){try{return JSON.parse(localStorage.getItem(DATA_KEY)||"{}")}catch(e){return {}}}
function saveData(){localStorage.setItem(DATA_KEY,JSON.stringify(samples))}
function log(x){$("log").textContent=(x+"\n"+$("log").textContent).slice(0,3000)}
function refresh(){
 let total=0,classes=0;$("classGrid").innerHTML="";
 for(const c of CLASSES){let n=(samples[c.id]||[]).length;total+=n;if(n)classes++;let b=document.createElement("button");b.textContent=`${c.name}${n?" · "+n:""}`;if(n)b.className="done";b.onclick=()=>{$("cardSelect").value=c.id};$("classGrid").appendChild(b)}
 $("totalSamples").textContent=total;$("classesCount").textContent=classes;$("coverage").textContent=Math.round(classes/52*100)+"%";
}
refresh();

async function startCamera(){
 if(stream)stopCamera();
 try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:1280},height:{ideal:1920}},audio:false});$("video").srcObject=stream;await $("video").play();running=true;$("captureBtn").disabled=false;$("message").textContent="Camera ready. Hold the selected card's index inside the guide.";log("Camera started")}
 catch(e){$("message").textContent="Camera failed: "+e.message;log("Camera error "+e.message)}
}
function stopCamera(){running=false;$("captureBtn").disabled=true;if(stream){stream.getTracks().forEach(t=>t.stop());stream=null}$("video").srcObject=null;$("message").textContent="Camera off.";log("Camera stopped")}
$("cameraBtn").onclick=startCamera;$("stopBtn").onclick=stopCamera;

function getImage(video,canvas){
 const w=video.videoWidth,h=video.videoHeight;if(!w||!h)return null;
 const cw=Math.floor(w*.22),ch=Math.floor(h*.30),sx=Math.floor(w*.20),sy=Math.floor(h*.13);
 canvas.width=64;canvas.height=64;const c=canvas.getContext("2d",{willReadFrequently:true});c.fillStyle="#fff";c.fillRect(0,0,64,64);c.drawImage(video,sx,sy,cw,ch,0,0,64,64);return c.getImageData(0,0,64,64)
}
function toArray(img){const a=new Float32Array(4096);for(let i=0;i<a.length;i++){let j=i*4;a[i]=(0.299*img.data[j]+.587*img.data[j+1]+.114*img.data[j+2])/255}return a}

async function captureSamples(){
 if(capturing||!running)return;capturing=true;$("captureBtn").disabled=true;
 const label=$("cardSelect").value,n=+$("sampleCount").value;samples[label]=samples[label]||[];
 for(let i=0;i<n;i++){const img=getImage($("video"),$("capture"));if(img)samples[label].push(Array.from(toArray(img)));$("captureBar").style.width=((i+1)/n*100)+"%";$("message").textContent=`Capturing ${CLASSES.find(x=>x.id===label).name}: ${i+1}/${n}`;await new Promise(r=>setTimeout(r,150))}
 saveData();refresh();$("captureBar").style.width="0";$("captureBtn").disabled=false;capturing=false;$("message").textContent="Capture complete. Training data is saved on this device.";log("Captured "+n+" samples for "+label)
}
$("captureBtn").onclick=captureSamples;

function dataset(){let xs=[],ys=[];for(let i=0;i<52;i++){for(const s of (samples[CLASSES[i].id]||[])){xs.push(s);ys.push(i)}}return{xs,ys}}

async function train(){
 const {xs,ys}=dataset(),unique=new Set(ys);
 if(xs.length<40||unique.size<2){$("message").textContent="Need at least 40 samples across 2+ cards.";return}
 $("trainBtn").disabled=true;$("testBtn").disabled=true;$("trainBar").style.width="0";
 try{
  if(model){model.dispose();model=null}
  const x=tf.tensor4d(xs,[xs.length,64,64,1]),y=tf.oneHot(tf.tensor1d(ys,"int32"),52);
  model=tf.sequential({layers:[
   tf.layers.conv2d({inputShape:[64,64,1],filters:12,kernelSize:5,strides:2,activation:"relu"}),
   tf.layers.maxPooling2d({poolSize:2,strides:2}),
   tf.layers.conv2d({filters:24,kernelSize:3,activation:"relu"}),
   tf.layers.globalAveragePooling2d({}),
   tf.layers.dense({units:52,activation:"softmax"})
  ]});
  model.compile({optimizer:tf.train.adam(.0008),loss:"categoricalCrossentropy",metrics:["accuracy"]});
  const epochs=25;
  await model.fit(x,y,{epochs,batchSize:Math.min(32,xs.length),shuffle:true,validationSplit:unique.size>=4?.15:0,callbacks:{
   onEpochEnd:(e,l)=>{$("trainBar").style.width=((e+1)/epochs*100)+"%";$("message").textContent=`Training ${e+1}/${epochs} · accuracy ${((l.acc??l.accuracy)*100).toFixed(1)}%`;return null}
  }});
  const saveResult=await model.save(MODEL_KEY);
  localStorage.setItem(META_KEY,JSON.stringify({samples:xs.length,classes:[...unique],trainedAt:Date.now(),saveResult}));
  $("statusBadge").textContent="Model Ready";$("testBtn").disabled=false;
  $("message").textContent="Model trained and saved. You can turn off the camera and close the app.";log("Model saved successfully");
  x.dispose();y.dispose();
 }catch(e){console.error(e);log("TRAIN ERROR: "+e.stack);$("message").textContent="Training failed: "+e.message}
 $("trainBtn").disabled=false;
}

async function loadSavedModel(){
 $("reloadBtn").disabled=true;$("statusBadge").textContent="Loading…";
 try{if(model)model.dispose();model=await tf.loadLayersModel(MODEL_KEY);$("statusBadge").textContent="Model Ready";$("testBtn").disabled=false;$("message").textContent="Saved model loaded.";log("Saved model loaded");return true}
 catch(e){$("statusBadge").textContent="No Model";$("testBtn").disabled=true;log("LOAD ERROR: "+e.message);$("message").textContent="No saved model found. Capture data and train one.";return false}
 finally{$("reloadBtn").disabled=false}
}
$("trainBtn").onclick=train;$("reloadBtn").onclick=loadSavedModel;

async function predictFrom(video,canvas){
 if(!model)return null;const img=getImage(video,canvas);if(!img)return null;const x=tf.tensor4d(toArray(img),[1,64,64,1]);const p=model.predict(x);const vals=await p.data();x.dispose();p.dispose();let best=0;for(let i=1;i<52;i++)if(vals[i]>vals[best])best=i;return{index:best,confidence:vals[best]}
}
async function test(){const r=await predictFrom($("video"),$("capture"));if(r)$("prediction").textContent=`${CLASSES[r.index].name} · ${(r.confidence*100).toFixed(0)}%`}
$("testBtn").onclick=test;

function switchMode(mode){
 $("trainingTab").classList.toggle("active",mode==="training");$("performanceTab").classList.toggle("active",mode==="performance");
 $("trainingView").classList.toggle("hidden",mode!=="training");$("performanceView").classList.toggle("hidden",mode!=="performance");
 if(mode==="performance")stopCamera();
}
$("trainingTab").onclick=()=>switchMode("training");$("performanceTab").onclick=()=>switchMode("performance");

async function startPerformance(){
 if(!model){$("message").textContent="Train or load a model first.";return}
 if(perfStream)stopPerformance();
 try{perfStream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:1280},height:{ideal:1920}},audio:false});$("perfVideo").srcObject=perfStream;await $("perfVideo").play();$("normalUI").classList.add("hidden");$("perfScreen").classList.remove("hidden");requestAnimationFrame(perfLoop)}
 catch(e){alert("Camera failed: "+e.message)}
}
function stopPerformance(){if(perfStream){perfStream.getTracks().forEach(t=>t.stop());perfStream=null}$("perfVideo").srcObject=null}
async function perfLoop(t){
 if(!perfStream)return;
 if(t-(perfLoop.last||0)>180){perfLoop.last=t;try{const r=await predictFrom($("perfVideo"),$("perfCanvas"));if(r&&r.confidence>.72){$("lastCard").textContent=CLASSES[r.index].name;$("perfConfidence").textContent=`${Math.round(r.confidence*100)}% confidence`}}catch(e){log("PREDICT ERROR "+e.message)}}
 requestAnimationFrame(perfLoop)
}
$("perfStart").onclick=startPerformance;$("perfBack").onclick=()=>{stopPerformance();$("perfScreen").classList.add("hidden");$("normalUI").classList.remove("hidden");switchMode("training")};$("perfStop").onclick=()=>{$("perfScreen").classList.add("hidden");$("normalUI").classList.remove("hidden");stopPerformance()};

$("exportBtn").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(samples)],{type:"application/json"}));a.download="card-training-data.json";a.click()};
$("clearBtn").onclick=async()=>{if(!confirm("Delete all training data and the saved model?"))return;samples={};saveData();try{await tf.io.removeModel(MODEL_KEY)}catch{};localStorage.removeItem(META_KEY);if(model){model.dispose();model=null}$("statusBadge").textContent="No Model";$("testBtn").disabled=true;refresh();$("message").textContent="Everything cleared."};

window.addEventListener("pagehide",()=>{stopCamera();stopPerformance()});
document.addEventListener("visibilitychange",()=>{if(document.hidden){stopCamera();stopPerformance()}});

loadSavedModel();
