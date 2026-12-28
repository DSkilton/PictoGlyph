(() => {
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const {fits,graph,model:m,examples,samples} = data;
const names = m.names, f = fits.full, s = fits.selected;
const pct = v => v == null ? "—" : (100*v).toFixed(2) + "%";
const num = v => v.toLocaleString("en-GB");
const unpack = src => Uint8Array.from(atob(src), c=>c.charCodeAt(0));
const ranked = a=>Array.from(a.keys()).sort((i,j)=>a[j]-a[i]);
const label = k => k.replace(/^character(\d+)$/, "Character $1");
const methods = {combined:"Calibrated blend",scratch:"Standard CNN",residual:"Residual CNN",resnet18:"ResNet-18¹",shared:"Denoising + CNN",
    pixels:"Pixel similarity",retrieval:"Embedding similarity",hard:"Hard routing",soft:"Soft routing",adaptive:"Adaptive routing",known:"Alphabet supplied"};
const make = (tag,text,cls) => {
  const node = document.createElement(tag);
  if(text !== undefined) node.textContent = text;
  if(cls) node.className = cls;
  return node;
};
function options(id,values,chosen) {
  for (const [key,name] of Object.entries(values)) $(id).add(new Option(name,key));
  if(chosen) $(id).value=chosen;
}
function paint(c,tile) {
  const ink=document.createElement("canvas");
  ink.width=ink.height=24;
  const ctx=ink.getContext("2d"), g=c.getContext("2d");
  const img=ctx.createImageData(24,24);
  for(let i=0;i<576;i++){
    const b=tile[i]/255;
    img.data.set([255-236*b,255-211*b,255-214*b,255],4*i);
  }
  ctx.putImageData(img,0,0);
  g.imageSmoothingQuality="high";
  g.drawImage(ink,0,0,c.width,c.height);
}
function preview(tile) {
  const c=make("canvas");
  c.width=c.height=96;
  paint(c,tile);
  return c;
}
const ctx=$("ink").getContext("2d",{willReadFrequently:true});
let source="example", pos=0, current, input, exposed=false, tracing=false;
const families=m.order.map((_,a)=>m.order.map((_,b)=>graph.family[a]===graph.family[b]));
function infer(tile,method){
  const predicted=pgInfer(m,tile,method==="residual"?m.chosen:method,$("known").value);
  if(method==="residual")predicted.probs=pgResidual(data.residual,tile);
  return predicted;
}
function companion(p,q,ordered){
  const prev=ranked(q.probs)[0], counts=ordered?graph.edges[prev]:null;
  const total=counts?Object.values(counts).reduce((a,b)=>a+b,4):4;
  const votes=families.map(mask=>q.scripts.reduce((a,b,i)=>a+(mask[i]?b:0),0));
  const weighted=p.map((v,i)=>{
    const w=(.02+votes[graph.owner[i]])*(1+8*((counts&&counts[i])||0)/total);
    return v*Math.pow(w,graph.weight);
  });
  const sum=weighted.reduce((a,b)=>a+b,0);
  return weighted.map(v=>v/sum);
}
function render(){
  const mode=$("method").value;
  $("knownRow").hidden=mode!=="known";
  $("error").textContent="";
  $("pair").disabled=!(current && current.neighbour && mode===m.chosen);
  if($("pair").disabled) $("pair").checked=false;
  $("pairLabel").hidden=$("pair").disabled;
  $("pairHint").hidden=!$("pair").checked;
  $("truth").textContent="";
  $("reveal").disabled=!current;
  $("reveal").textContent=exposed?"Hide answer":"Reveal answer";
  $("ranking").replaceChildren();
  $("votes").replaceChildren();
  $("reference").textContent="";
  if(!input){
    $("policy").textContent="Waiting for a sign.";
    $("note").textContent="Use one clear symbol in the drawing area.";
    return;
  }
  const tile=input.slice();
  if($("cut").checked)for(let y=8;y<16;y++)tile.fill(0,y*24+8,y*24+16);
  if(source!=="draw")paint($("ink"),tile);
  if(!tile.some(x=>x>0)){
    $("note").textContent="No visible ink remains.";
    $("policy").textContent="Try again without masking.";
    return;
  }
  const result=infer(tile,mode);
  let p=result.probs;
  if($("pair").checked){
    const img=unpack(current.neighbour);
    paint($("mini"),img);
    $("pairText").textContent=current.ordered?"The previous annotated crop on this line.":"A random sign from the same collection. This simulates shared context.";
    p=companion(p,infer(img,mode),current.ordered);
  }
  const order=ranked(p).filter(i=>p[i]>0).slice(0,3);
  const best=graph.nodes[order[0]];
  $("note").textContent=mode==="known"?"Restricted to your chosen alphabet.":mode==="residual"?"Residual CNN scores are uncalibrated. Router votes below come from the shared CNN.":"Ranked across "+m.order.length+" collections. Each ID is local to its collection.";
  for(const i of order){
    const n=graph.nodes[i], row=make("div",undefined,"match"), glyphs=make("div",undefined,"glyphs");
    for(const t of samples[i]) glyphs.append(preview(unpack(t)));
    const content=make("div"), line=make("div",undefined,"row");
    line.append(make("b",names[n.alphabet]),make("strong",pct(p[i])));
    const track=make("div",undefined,"track"), bar=make("div");
    bar.style.width=100*p[i]+"%"; track.append(bar);
    content.append(line,make("small",label(n.token)+" · "+num(n.n)+" training images"),track);
    row.append(glyphs,content);
    $("ranking").append(row);
  }
  if(exposed && current){
    const truth=graph.nodes[current.target];
    $("truth").textContent=truth?(order[0]===current.target?"Correct · ":"Label · ")+names[truth.alphabet]+" / "+label(truth.token):"Outside the training vocabulary";
  }
  const idx=ranked(result.scripts);
  for(const i of idx.slice(0,3)){
    const line=make("div",undefined,"row");
    line.append(make("span",names[m.order[i]]),make("strong",pct(result.scripts[i])));
    $("votes").append(line);
  }
  const ref=graph.scripts[best.alphabet];
  $("reference").textContent=ref?"P99 reference · "+ref.label+(ref.languages.length?" · "+ref.languages.join(", "):""):"No P99 language link displayed for this collection.";
  const active=mode==="adaptive"?(result.scripts[idx[0]]>=m.calibration.threshold?"hard":"soft"):mode;
  const note={
    combined:Object.entries(m.calibration.weights).filter(([,v])=>v>0).map(([k,v])=>Math.round(100*v)+"% "+methods[k]).join(" · "),
    scratch:"One shared CNN learns the character and alphabet from labelled images.",
    shared:"The CNN practised restoring missing pixels before it learnt the labels.",
    retrieval:"Compares the learned visual features with each class average.",
    hard:"Uses only the highest-ranked specialist.",
    soft:"Weights predictions from the two leading specialists.",
    known:"Uses the supplied alphabet, regardless of the router vote.",
    pixels:"Compares the ink pattern with each class average.",
    residual:"Three residual blocks learn corrections to the features passed forward."
  };
  $("policy").textContent=($("pair").checked?"Companion added. ":"")+(mode==="adaptive"?"Adaptive choice · ":"")+note[active];
}
function changeSource(kind){
  source=kind;
  for(const id of ["example","draw","upload"]) $(id).setAttribute("aria-pressed",kind===id);
  $("exampleTools").hidden=kind!=="example";
  $("sketchTools").hidden=kind==="example";
  $("clear").hidden=kind!=="draw";
  $("help").textContent=kind==="draw"?"Draw one sign with a finger or mouse.":"Single sign · PNG or JPEG";
  $("ink").style.touchAction=kind==="draw"?"none":"auto";
  $("ink").style.cursor=kind==="draw"?"crosshair":"default";
  $("counter").textContent="";
  $("cut").checked=$("pair").checked=exposed=false;
  $("cut").disabled=kind==="draw";
  input=current=null;
  ctx.fillStyle="white";ctx.fillRect(0,0,384,384);
}
function example(n){
  changeSource("example");
  const pool=examples.filter(a=>!$("collection").value||a.script===$("collection").value);
  pos=n%pool.length;
  current=pool[pos];
  $("counter").textContent=String(pos+1).padStart(2,"0")+" / "+pool.length;
  input=unpack(current.tile);
  render();
}
function extract(canvas){
  const w=canvas.width,h=canvas.height;
  const pixels=canvas.getContext("2d").getImageData(0,0,w,h).data;
  let l=w,t=h,r=-1,b=-1;
  for(let i=0;i<w*h;i++){
    if(pixels[4*i]*.3+pixels[4*i+1]*.59+pixels[4*i+2]*.11<178){
      const x=i%w,y=Math.floor(i/w);
      l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y);
    }
  }
  if(r<l||b<t) return null;
  const small=make("canvas");small.width=small.height=24;
  const g=small.getContext("2d"),size=Math.max(r-l+1,b-t+1),scale=20/size;
  g.fillStyle="white";g.fillRect(0,0,24,24);
  g.imageSmoothingQuality="high";
  g.drawImage(canvas,l,t,r-l+1,b-t+1,2+Math.floor((size-r+l-1)/2)*scale,2+Math.floor((size-b+t-1)/2)*scale,(r-l+1)*scale,(b-t+1)*scale);
  const p=g.getImageData(0,0,24,24).data;
  return Uint8Array.from({length:576},(_,i)=>255-Math.round(.299*p[4*i]+.587*p[4*i+1]+.114*p[4*i+2]));
}
$("ink").onpointerdown=e=>{
  if(source!=="draw")return;
  e.preventDefault();e.target.setPointerCapture(e.pointerId);
  ctx.lineWidth=14;ctx.lineCap="round";ctx.lineJoin="round";ctx.strokeStyle="#101917";
  ctx.beginPath();tracing=true;stroke(e);
};
function stroke(e){
  if(!tracing)return;
  const b=$("ink").getBoundingClientRect(),x=(e.clientX-b.left)*384/b.width,y=(e.clientY-b.top)*384/b.height;
  ctx.lineTo(x,y);ctx.lineTo(x+.01,y+.01);ctx.stroke();
}
$("ink").onpointermove=stroke;
$("ink").onlostpointercapture=()=>{if(tracing){tracing=false;input=extract($("ink"));render();}};
$("collection").onchange=()=>example(0);
$("example").onclick=()=>example(pos);
$("next").onclick=()=>example(pos+1);
$("draw").onclick=$("clear").onclick=()=>{changeSource("draw");render();};
$("upload").onclick=()=>$("file").click();
$("file").onchange=async e=>{
  const file=e.target.files[0];e.target.value="";
  if(!file)return;
  try{
    if(!["image/png","image/jpeg"].includes(file.type)||file.size>8388608)throw Error();
    const img=await createImageBitmap(file);
    if(img.width>4096||img.height>4096){img.close();throw Error();}
    const can=make("canvas");can.width=img.width;can.height=img.height;
    const g=can.getContext("2d");g.fillStyle="white";g.fillRect(0,0,img.width,img.height);g.drawImage(img,0,0);img.close();
    const t=extract(can);if(!t)throw Error();
    changeSource("upload");input=t;render();
  }catch{$("error").textContent="Use a dark sign on white, PNG or JPEG up to 8 MiB and 4,096 px per side.";}
};
$("reveal").onclick=()=>{exposed=!exposed;render();};
for(const id of ["pair","cut","known","method"])$(id).onchange=render;
for(const btn of document.querySelectorAll("nav button"))btn.onclick=()=>{
  for(const other of document.querySelectorAll("nav button")){
    other.setAttribute("aria-pressed",other===btn);
    $(other.dataset.panel).hidden=btn!==other;
  }
};


function table(id,cells,highlight){
  const row=make("tr",undefined,highlight?"best":"");
  for (const c of cells)row.append(make("td",c));
  $(id).append(row);
}
function compare(){
  const scope=$("scope").value;
  const stats=(fit,key)=>scope?fit.metrics[key].by_script[scope]:fit.metrics[key];
  $("table").replaceChildren();
  for(const key of f.methods){
    const v=stats(f,key);
    table("table",[methods[key],pct(stats(s,key).top1),pct(v.top1),pct(v.top3),num(v.fixed),num(v.broken)],key===m.chosen);
  }
  $("sampleSize").textContent=num(stats(f,"scratch").n)+" images. Highlighted method chosen during calibration from the original methods. Residual models were added separately."+(f.metrics.resnet18?" ¹Adapted for small grayscale inputs.":"");
}
function sequences(){
  const vals=data.sequence.filter(v=>v.corpus===$("corpus").value);
  $("seqtable").replaceChildren();
  const labels={frequency:"Most frequent",left_counts:"Left context counts",gru:"GRU · left only",both_counts:"Two-sided counts",bigru:"BiGRU · both sides"};
  for(const row of vals.filter(v=>v.arm==="full")){
    const selected=vals.find(v=>v.arm==="selected"&&v.method===row.method);
    table("seqtable",[labels[row.method],num(row.n),pct(selected.top1),pct(row.top1),pct(row.top3)]);
  }
}
for(const [value,title] of [[m.order.length,"collections"],[graph.nodes.length,"classes"],[num(f.context.image.n),"validation images"]]){
  const item=make("div");item.append(make("b",value),title);$("brief").append(item);
}
options("collection",{"":"Mixed examples",...names});
options("known",names,"greek");
options("method",Object.fromEntries(Object.entries(methods).filter(([k])=>k!=="resnet18")),m.chosen);
options("scope",{"":"All collections",...names});
$("scope").onchange=compare;
$("run").textContent=num(s.n_train)+" selected and "+num(f.n_train)+" full training images · "+num(f.n_calibration)+" calibration images · "+f.epochs+" supervised epochs · "+data.device.toUpperCase();
$("explanation").textContent="These controls use the full validation panel and the method chosen for each fit. An unordered companion comes from the same collection by design. Only traces with documented positions can use a previous sign.";
const conditions={image:"Image alone",context:"With companion where available",shuffled:"Shuffled companions",ordered_image:"Ordered subset · image",ordered_context:"Ordered subset · previous sign",ordered_shuffled:"Ordered subset · shuffled",simulated_image:"Simulated subset · image",simulated_context:"Simulated subset · same collection",simulated_shuffled:"Simulated subset · shuffled",high_score:"Higher-scoring images only",missing_centre:"Centre removed"};
for(const [key,name] of Object.entries(conditions)){
  const v=f.context[key];
  if(!v.n || (key.startsWith("simulated")&&v.n===f.context.image.n))continue;
  table("evidence",[name,num(v.n),pct(s.context[key].top1),pct(v.top1),pct(v.top3)]);
}
if(data.sequence?.length){
  $("sequence").hidden=false;
  options("corpus",Object.fromEntries(data.sequence.map(v=>[v.corpus,v.corpus==="all"?"All streams":v.corpus])),"all");
  $("corpus").onchange=sequences;sequences();
}
const dropped=Object.values(data.duplicates).flatMap(a=>Object.values(a)).reduce((a,b)=>a+b,0);
$("scopeInfo").textContent="Training, calibration and validation are separate. "+dropped+" earlier copies of repeated tiles were removed. "+f.diagnostics.unseen+" validation labels lacked training support and count as misses. Omniglot uses image suffixes, so writer independence is unverified. The reserved test remains untouched.";
$("selection").textContent="Collections · "+Object.values(names).join(" · ")+(data.skipped.length?". Skipped during local preflight · "+data.skipped.join(", "):"")+". One seed per fit. Collection and scanning style may influence recognition. A companion can come from the correct collection even when the router is wrong about the query.";
$("credit").textContent=data.credit;
compare();
example(Math.max(0,examples.findIndex(x=>x.script==="greek")));
})();
