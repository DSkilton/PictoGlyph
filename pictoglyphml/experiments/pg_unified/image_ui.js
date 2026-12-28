(() => {
'use strict';
const $=id=>document.getElementById(id);
const node=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};
const pct=n=>n>0&&n<.00005?'<0.005%':(100*n).toFixed(2)+'%';
const dataset=()=>$('image-dataset').value;
const experiment=()=>vision[dataset()];
const source=corpus=>experiment().names[corpus];
const sequence=$('sequence-panel');
const style=node('style',`
#views{max-width:360px;background:#deebe5;margin-bottom:0}
#image-mode{flex-wrap:wrap}
#image-mode button{flex:1 1 74px}
#image-panel h3{font-size:15px;margin:18px 0 6px}
#image-panel .note{background:var(--soft);padding:10px 12px;border-radius:9px;color:#244d41}
#image-panel .warning{background:#fff4d8;color:#74450a}
#image-input{font-size:14px;padding:6px;cursor:pointer}
#image-input::file-selector-button{border:0;padding:7px 10px;background:#145648;color:white;border-radius:5px;cursor:pointer}
#samples{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}
#samples button{padding:7px 2px;font-size:12px}
#samples button[aria-pressed=true]{border-color:var(--green);box-shadow:inset 0 0 0 1px var(--green);background:var(--soft);color:var(--green)}
#image-panel canvas{display:block;image-rendering:pixelated;max-width:100%;width:48px;margin:0 auto 4px}
#image-panel #pixels{width:120px;border:1px solid var(--line);border-radius:8px;margin:0}
#preview{display:grid;grid-template-columns:min(36%,120px) 1fr;gap:14px;align-items:center;margin:16px 0 0}
#preview summary{color:var(--green);padding:6px 0}
#preview small{display:block}
#metrics{border-top:1px solid var(--line);margin-top:12px}
#metrics .line{font-size:14px;padding:3px 0}
#scripts .line{font-size:14px;display:grid;grid-template-columns:1fr auto auto;margin-bottom:4px}
#scripts strong{color:var(--green);font-size:12px;letter-spacing:.05em}
#matches article{border-top:1px solid var(--line);padding:10px 0}
#matches bdi{font-size:19px;font-weight:700}
#matches strong{color:var(--green)}
#matches button{font-size:13px;min-height:40px;padding:5px 8px;color:var(--green);border-color:#8fb9ab}
.ref-examples{display:flex;align-items:center;gap:7px;margin-top:6px}
#image-panel .ref-examples canvas{width:38px;border-radius:5px;border:1px solid var(--line);margin:0}
#matches p{margin:4px 0 0}
#matches .bar{height:6px;border-radius:3px;background:#e4eee9;overflow:hidden;margin-top:6px}
#matches .bar div{background:var(--green);height:100%}
`);
document.head.append(style);
sequence.insertAdjacentHTML('beforebegin',`
<div class="choice" id="views" role="group" aria-label="Input">
  <button id="show-sequence" aria-controls="sequence-panel">Sequence</button>
  <button id="show-image" aria-controls="image-panel">Image</button>
</div>
<div id="image-panel" class="layout" hidden>
  <section>
    <h2>Try a single sign</h2>
    <label>Experiment<select id="image-dataset"></select></label>
    <p class="note" id="image-note"></p>
    <h3>Choose a held-out example</h3>
    <div id="samples" role="group" aria-label="Held-out examples"></div>
    <h3><label for="image-input">Or open your own crop</label></h3>
    <input id="image-input" type="file" accept="image/png,image/jpeg" aria-describedby="file-help">
    <p id="file-help">One dark sign on a light background. PNG or JPEG up to 8 MiB and 4,096 pixels per side. Your file stays on this device.</p>
    <div id="preview">
      <canvas id="pixels" width="24" height="24" role="img" aria-label="The 24 by 24 image seen by the model"></canvas>
      <div><b id="input-name"></b><small>Model input · 24 × 24</small>
      <details id="reveal"><summary>Reveal original</summary><div id="answer"></div></details></div>
    </div>
    <details id="metrics"><summary>Evaluation and source</summary><div id="scores"></div><p id="credit"></p></details>
  </section>
  <section>
    <h2>Visual matches</h2>
    <div id="image-mode" class="choice" role="group" aria-label="Image routing">
      <button value="shared">Universal</button><button value="combined">Combined</button>
      <button value="adaptive">Adaptive</button><button value="hard">Hard</button><button value="soft">Soft</button>
    </div>
    <p id="image-status" class="note" role="status"></p>
    <div id="routes">
      <h3>Script estimates</h3>
      <div id="scripts"></div>
      <p id="active-note"></p>
    </div>
    <div id="candidates">
      <h3>Ranked candidates</h3>
      <p id="ranking-info"></p>
      <p id="handoff">Use a candidate as an assumed left neighbour to predict what follows. This cannot confirm its identity.</p>
      <div id="matches"></div>
    </div>
  </section>
</div>`);

function show(image){
    $('image-panel').hidden=!image;
    sequence.hidden=image;
    $('show-sequence').setAttribute('aria-pressed',!image);
    $('show-image').setAttribute('aria-pressed',image);
}
function switchTo(image){
    location.hash=image?'image':'sequence';
    show(image);
}
$('show-image').onclick=()=>switchTo(true);
$('show-sequence').onclick=()=>switchTo(false);
window.addEventListener('hashchange',()=>show(location.hash==='#image'));

let mode='combined', pixels=null, version=0;
const modes=$('image-mode').querySelectorAll('button');
function paint(canvas,values){
    canvas.width=canvas.height=24;
    const ctx=canvas.getContext('2d');
    const img=ctx.createImageData(24,24);
    values.forEach((ink,i)=>{
        img.data.fill(255-ink,i*4,i*4+3);
        img.data[i*4+3]=255;
    });
    ctx.putImageData(img,0,0);
}
function candidate(item){
    const row=node('article',''),top=node('div',''),meter=node('div',''),fill=node('div','');
    top.className='line';
    top.append(node('bdi',item.token),node('strong',pct(item.score)));
    meter.className='bar';
    fill.style.width=(100*item.score)+'%';
    meter.append(fill);
    const bottom=node('div','');
    bottom.className='line';
    bottom.append(node('small',source(item.corpus)));
    if(dataset()==='rendered'&&model.streams[item.corpus]?.tokens.includes(item.token)){
        const use=node('button','Use as neighbour →');
        use.setAttribute('aria-label','Use '+item.token+' from '+source(item.corpus)+' as left neighbour in Sequence');
        use.onclick=()=>{
            switchTo(false);
            sequence.dispatchEvent(new CustomEvent('use-neighbour',{detail:item}));
        };
        bottom.append(use);
    }
    const within=item.active?'Script '+pct(item.script_probability)+' · Within script '+pct(item.visual):'Outside the shortlist';
    const label=mode==='shared'?'Universal model':mode==='combined'?'Universal '+pct(item.shared)+' · '+within:within;
    row.append(top,meter,node('p',label),bottom);
    const refs=experiment().references?.[item.corpus]?.[item.token];
    if(refs?.length){
        const line=node('div','');
        line.className='ref-examples';
        for(const ref of refs){
            const c=node('canvas','');
            paint(c, Uint8Array.from(atob(ref),ch=>ch.charCodeAt(0)));
            line.append(c);
        }
        line.append(node('small','Training examples'));
        row.append(line);
    }
    return row;
}
function message(text,warning){
    $('image-status').textContent=text;
    $('image-status').classList.toggle('warning',warning);
}
function rank(){
    modes.forEach(b=>b.setAttribute('aria-pressed',b.value===mode));
    if(!pixels)return;
    const r=routeImage(pixels,mode,dataset());
    const scripts=r.scripts||[];
    $('routes').hidden=!scripts.length;
    $('scripts').replaceChildren(...scripts.map(s=>{
        const line=node('div','');
        line.className='line';
        line.append(node('span',source(s.corpus)),node('strong',s.active?'ACTIVE':''),node('span',pct(s.probability)));
        return line;
    }));
    const ranked=r.status==='ranked'&&r.predictions?.length;
    $('candidates').hidden=!ranked;
    $('matches').replaceChildren(...(ranked?r.predictions:[]).map(candidate));
    const data=experiment(), w=Math.round(100*data.weight);
    const notes={shared:'One model ranks all script and sign pairs.',combined:'Blend · '+(100-w)+'% universal + '+w+'% from the two shortlisted specialists.',
        adaptive:'Use one specialist at '+Math.round(100*data.threshold)+'% script confidence or above, otherwise two.',hard:'Only the most likely script is used.',soft:'The two most likely scripts contribute.'};
    $('active-note').textContent=mode==='shared'?'These estimates sum the scores for all characters in each script. No specialists are active.':'Active specialists scored the sign. The others were skipped.';
    $('ranking-info').textContent=mode==='shared'?'Scores come from one image classifier trained across all four inventories.':mode==='combined'?'Every candidate keeps a universal score. We blend it with the script-weighted scores, normalised across the shortlist.':'The ranking score multiplies the script estimate by the specialist’s probability within that script.';
    const warning=r.uncertain?'Weak evidence. Treat these matches cautiously. ':'';
    message(ranked?warning+notes[mode]:'No reliable match. '+(r.reason||'Try another crop.'),!ranked||r.uncertain);
}
modes.forEach(b=>b.onclick=()=>{mode=b.value;rank()});

function display(values,name,sample){
    pixels=values;
    $('preview').hidden=false;
    $('input-name').textContent=name;
    paint($('pixels'),values);
    $('reveal').open=false;
    $('reveal').hidden=!sample;
    $('answer').textContent=sample?source(sample.corpus)+' · '+sample.token:'';
    $('samples').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',sample===experiment().samples[i]));
    rank();
}
function thumbnail(sample){
    const b=node('button',sample.label),thumb=node('canvas','');
    paint(thumb,sample.pixels);
    thumb.setAttribute('aria-hidden','true');
    b.prepend(thumb);
    b.onclick=()=>{
        version++;
        $('image-input').value='';
        display(sample.pixels,sample.label,sample);
    };
    return b;
}
function loadDataset(){
    const data=experiment(),m=data.metrics;
    $('image-input').value='';
    const rendered=dataset()==='rendered';
    $('image-note').textContent=rendered?'Experimental model trained on rendered Noto glyphs with simulated damage. Unverified for photographs and handwritten signs.':'Omniglot handwriting · source character IDs only · same collection. Not validated on historic manuscripts.';
    $('handoff').hidden=!rendered;
    $('credit').textContent=data.credit;
    $('samples').replaceChildren(...data.samples.map(thumbnail));
    $('scores').replaceChildren(node('p',m.n.toLocaleString('en-GB')+' evaluation images'));
    const metrics={script_top1:'Script · top 1',script_top2:'Script · top 2',known:'Sign with correct script supplied',shared:'Universal classifier',hard:'Hard routing',soft:'Soft routing',adaptive:'Adaptive routing',combined:'Combined'};
    for(const [key,title] of Object.entries(metrics)){
        const line=node('div','');
        line.className='line';
        line.append(node('span',title),node('b',pct(m[key])));
        $('scores').append(line);
        if(key==='known')$('scores').append(node('h3','Joint script and sign accuracy'));
    }
    const note=rendered?'Held-out variations of the same fonts.':'Held-out samples. Writer separation is unverified.';
    $('scores').append(node('p',note+' All modes assume one of these four scripts. Scores do not rule out another script.'));
    for(const [key,r] of Object.entries(m.by_script)){
        $('scores').append(node('h3',source(key)+' · '+r.n+' images'));
        $('scores').append(node('p','Universal '+pct(r.shared)+' · Combined '+pct(r.combined)+' · Hard '+pct(r.hard)+' · Soft '+pct(r.soft)));
    }
    $('samples').firstElementChild.click();
}

function dimensions(bytes){
    const data=new DataView(bytes);
    if(data.byteLength>=24&&data.getUint32(0)===0x89504e47&&data.getUint32(4)===0x0d0a1a0a&&data.getUint32(12)===0x49484452)
        return [data.getUint32(16),data.getUint32(20)];
    if(data.byteLength>=4&&data.getUint16(0)===0xffd8){
        let i=2;
        while(i+9<data.byteLength&&data.getUint8(i)===255){
            i++;
            if(data.getUint8(i)===255)continue;
            const marker=data.getUint8(i++),size=data.getUint16(i);
            if(size<2||i+size>data.byteLength)break;
            if([0xc0,0xc1,0xc2].includes(marker))return [data.getUint16(i+5),data.getUint16(i+3)];
            i+=size;
        }
    }
    throw Error('Choose a valid PNG or JPEG.');
}
function checkSize(w,h){
    if(!w||!h||Math.max(w,h)>4096)throw Error('Crop the image to 4,096 pixels per side or smaller.');
}
async function decode(file){
    if(file.size>8*1024*1024)throw Error('Choose an image of 8 MiB or less.');
    if(!['image/png','image/jpeg'].includes(file.type))throw Error('Choose a PNG or JPEG.');
    checkSize(...dimensions(await file.arrayBuffer()));
    const url=URL.createObjectURL(file);
    try{
        const img=new Image();
        img.src=url;
        await img.decode();
        const w=img.naturalWidth,h=img.naturalHeight;
        checkSize(w,h);
        const canvas=document.createElement('canvas');
        canvas.width=canvas.height=24;
        const ctx=canvas.getContext('2d');
        ctx.fillStyle='white';
        ctx.fillRect(0,0,24,24);
        ctx.imageSmoothingQuality='high';
        const k=20/Math.max(w,h);
        ctx.drawImage(img,(24-w*k)/2,(24-h*k)/2,w*k,h*k);
        const data=ctx.getImageData(0,0,24,24).data;
        return Array.from({length:576},(_,i)=>255-Math.round(.299*data[i*4]+.587*data[i*4+1]+.114*data[i*4+2]));
    }finally{URL.revokeObjectURL(url)}
}
$('image-input').onchange=async e=>{
    const file=e.target.files[0];
    if(!file)return;
    const id=++version;
    pixels=null;
    $('routes').hidden=$('candidates').hidden=$('preview').hidden=true;
    $('samples').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',false));
    message('Preparing the image…',false);
    let values;
    try{values=await decode(file)}
    catch(err){
        if(id===version)message(err instanceof DOMException?'Image unreadable. Try another PNG or JPEG.':err.message,true);
        return;
    }
    if(id===version)display(values,file.name);
};
show(location.hash==='#image');
for(const [id,title] of Object.entries({handwriting:'Omniglot handwriting',rendered:'Rendered Noto glyphs'})){
    if(vision[id])$('image-dataset').add(new Option(title,id));
}
$('image-dataset').onchange=loadDataset;
loadDataset();
})();
