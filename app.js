const RANKS=["A","2","3","4","5","6","7","8","9","10","J","Q","K"];
const SUITS=[["S","♠"],["H","♥"],["D","♦"],["C","♣"]];
const CLASSES=[];
for(const [s,sym] of SUITS) for(const r of RANKS) CLASSES.push({id:r+s,name:`${r} OF ${sym}`,key:r+s});
const KEY="card-training-v1";

const video=document.querySelector("#video"), canvas=document.querySelector("#capture"), ctx=canvas.getContext("2d");
const cardSelect=document.querySelector("#cardSelect"), sampleCount=document.querySelector("#sampleCount");
const cameraBtn=document.querySelector("#cameraBtn"), captureBtn=document.querySelector("#captureBtn");
const trainBtn=document.querySelector("#trainBtn"), testBtn=document.querySelector("#testBtn");
const msg=document.querySelector("#message"), modelStatus=document.querySelector("#modelStatus");
const totalEl=document.querySelector("#totalSamples"), classesEl=document.querySelector("#classesCount"), coverageEl=document.querySelector("#coverage");
const classGrid=document.querySelector("#classGrid"), capBar=document.querySelector("#captureBar"), trainBar=document.querySelector("#trainBar");
const prediction=document.querySelector("#prediction");
let stream=null, running=false, samples=loadSamples(), model=null;

for(const c of CLASSES){const o=document.createElement("option");o.value=c.id;o.textContent=c.name;cardSelect.appendChild(o)}
function loadSamples(){try{return JSON.parse(localStorage.getItem(KEY)||"{}")}catch{return {}}}
function saveSamples(){localStorage.setItem(KEY,JSON.stringify(samples))}
function refresh(){
  let total=0, classes=0;
  classGrid.innerHTML="";
  for(const c of CLASSES){
    const n=(samples[c.id]||[]).length; total+=n;if(n)classes++;
    const b=document.createElement("button");b.textContent=`${c.name} ${n?`· ${n}`:""}`;if(n)b.className="done";
    b.onclick=()=>{cardSelect.value=c.id;window.scrollTo({top:0,behavior:"smooth"})};classGrid.appendChild(b);
  }
  totalEl.textContent=total;classesEl.textContent=classes;coverageEl.textContent=Math.round(classes/52*100)+"%";
}
refresh();

async function startCamera(){
 try{
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:1280},height:{ideal:1920}},audio:false});
  video.srcObject=stream;await video.play();running=true;cameraBtn.textContent="Camera Ready";captureBtn.disabled=false;
  msg.textContent="Hold the selected card with its index inside the guide. Move it slightly between samples.";
 }catch(e){msg.textContent="Camera failed. Use HTTPS and allow camera access.";console.error(e)}
}
cameraBtn.onclick=startCamera;

function getIndexCrop(){
 const w=video.videoWidth,h=video.videoHeight;
 if(!w||!h)return null;
 // Portrait index region: upper-left corner of the central card guide.
 const cw=Math.floor(w*.20), ch=Math.floor(h*.27);
 const sx=Math.floor(w*.22), sy=Math.floor(h*.17);
 canvas.width=64;canvas.height=64;
 ctx.fillStyle="#fff";ctx.fillRect(0,0,64,64);
 ctx.drawImage(video,sx,sy,cw,ch,0,0,64,64);
 return ctx.getImageData(0,0,64,64);
}
function imageToArray(img,augment=false){
 const a=new Float32Array(64*64);
 for(let i=0;i<a.length;i++){
   const j=i*4,r=img.data[j],g=img.data[j+1],b=img.data[j+2];
   a[i]=(0.299*r+0.587*g+0.114*b)/255;
 }
 return a;
}
function capture(){
 if(!running)return;
 const label=cardSelect.value,n=Number(sampleCount.value);
 samples[label]=samples[label]||[];
 let i=0;
 const timer=setInterval(()=>{
   const img=getIndexCrop();if(!img)return;
   samples[label].push(Array.from(imageToArray(img)));
   i++;capBar.style.width=(i/n*100)+"%";msg.textContent=`Capturing ${CLASSES.find(x=>x.id===label).name}: ${i}/${n}`;
   if(i>=n){clearInterval(timer);saveSamples();refresh();capBar.style.width="0";msg.textContent="Capture complete. Move to another card or train the model."}
 },180);
}
captureBtn.onclick=capture;

function tensors(){
 const xs=[],ys=[];
 for(let ci=0;ci<CLASSES.length;ci++){
   const arr=samples[CLASSES[ci].id]||[];
   for(const s of arr){xs.push(s);ys.push(ci)}
 }
 return {xs,ys};
}

async function train(){
 const {xs,ys}=tensors();
 if(xs.length<52 || new Set(ys).size<2){msg.textContent="Capture at least two classes before training.";return}
 trainBtn.disabled=true;testBtn.disabled=true;
 msg.textContent=`Training on ${xs.length} samples across ${new Set(ys).size} classes…`;
 const x=tf.tensor2d(xs,[xs.length,4096]).reshape([xs.length,64,64,1]);
 const y=tf.oneHot(tf.tensor1d(ys,"int32"),52);
 model=tf.sequential();
 model.add(tf.layers.conv2d({inputShape:[64,64,1],filters:8,kernelSize:5,activation:"relu",strides:2}));
 model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
 model.add(tf.layers.conv2d({filters:16,kernelSize:3,activation:"relu"}));
 model.add(tf.layers.globalAveragePooling2d({}));
 model.add(tf.layers.dense({units:52,activation:"softmax"}));
 model.compile({optimizer:tf.train.adam(.001),loss:"categoricalCrossentropy",metrics:["accuracy"]});
 await model.fit(x,y,{epochs:18,batchSize:32,shuffle:true,callbacks:{
   onEpochEnd:(epoch,logs)=>{trainBar.style.width=((epoch+1)/18*100)+"%";msg.textContent=`Epoch ${epoch+1}/18 · accuracy ${(logs.acc*100).toFixed(1)}%`}
 }});
 await model.save("indexeddb://card-vision-model");
 modelStatus.textContent="Model ready";testBtn.disabled=false;trainBtn.disabled=false;
 x.dispose();y.dispose();msg.textContent="Model saved on this device. You can close and reopen the app.";
}

async function loadModel(){
 try{model=await tf.loadLayersModel("indexeddb://card-vision-model");modelStatus.textContent="Model ready";testBtn.disabled=false;return true}catch{return false}
}
trainBtn.onclick=train;

async function recognize(){
 if(!model){msg.textContent="Train a model first.";return}
 const img=getIndexCrop();if(!img)return;
 const arr=imageToArray(img);
 const x=tf.tensor4d(arr,[1,64,64,1]);
 const p=model.predict(x);const vals=await p.data();x.dispose();p.dispose();
 let best=0;for(let i=1;i<vals.length;i++)if(vals[i]>vals[best])best=i;
 prediction.textContent=`${CLASSES[best].name} · ${(vals[best]*100).toFixed(0)}%`;
}
testBtn.onclick=recognize;

document.querySelector("#exportBtn").onclick=()=>{
 const blob=new Blob([JSON.stringify(samples)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="card-training-data.json";a.click();
};
document.querySelector("#clearBtn").onclick=()=>{
 if(confirm("Delete all captured training samples?")){samples={};saveSamples();refresh();msg.textContent="Training data cleared."}
};

loadModel();
if("serviceWorker"in navigator)navigator.serviceWorker.register("sw.js").catch(()=>{});
