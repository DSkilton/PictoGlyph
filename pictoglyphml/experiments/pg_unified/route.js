"use strict";

const unpacked = new WeakMap();

function imageLayers(net) {
  function floats(s) {
    const bytes = Uint8Array.from(atob(s), c=>c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length:bytes.length / 4}, (_,i)=>view.getFloat32(i*4,true));
  }
  if (!unpacked.has(net)) unpacked.set(net, net.layers.map(l=>({w:floats(l.w), b:floats(l.b)})));
  return unpacked.get(net);
}

function imageConv(x, l, size, k, stride) {
  const channels = x.length/(size*size), side = size/stride, pad = Math.floor(k/2);
  const out = new Float32Array(l.b.length*side*side);
  for (let o=0; o<l.b.length; ++o) {
    for (let y=0; y<side; ++y) for (let z=0; z<side; ++z) {
      let v = l.b[o];
      for (let c=0; c<channels; ++c) {
        for (let p=0; p<k; ++p) {
          const row = y*stride+p-pad;
          if (row<0 || row>=size) continue;
          const start = (c*size+row)*size;
          const w = ((o*channels+c)*k+p)*k;
          for (let j=0; j<k; ++j) {
            const a = z*stride+j-pad;
            if (a>=0 && a<size) v += x[start+a]*l.w[w+j];
          }
        }
      }
      out[(o*side+y)*side+z] = Math.max(v,0);
    }
  }
  return out;
}

function imageDense(x, l, relu) {
  return l.b.map((b,i)=>{
    let v=b;
    for(let j=0; j<x.length; ++j) v+=x[j]*l.w[i*x.length+j];
    return relu ? Math.max(0,v) : v;
  });
}

function imagePredict(net, pixels) {
  const [a,b,c,d]=imageLayers(net);
  const maps=imageConv(imageConv(Float32Array.from(pixels,v=>v/255),a,24,5,2),b,12,3,1);
  const hidden=Float32Array.from({length:576},(_,i)=>{
    const j=Math.floor(i/6)*24+(i%6)*2;
    return Math.max(maps[j],maps[j+1],maps[j+12],maps[j+13]);
  });
  const logits=imageDense(imageDense(hidden,c,true),d,false);
  const peak=Math.max(...logits);
  const values=Array.from(logits,l=>Math.exp((l-peak)/net.temperature));
  const sum=values.reduce((a,b)=>a+b);
  return values.map(x=>x/sum);
}

function routeImage(pixels,mode,dataset) {
  const data=vision[dataset];
  if(!data || !["soft","hard","adaptive","shared","combined"].includes(mode)) throw Error("Invalid image mode");
  if(pixels.length!==576 || pixels.some(v=>!Number.isFinite(v) || v<0 || v>255)) throw Error("Invalid crop");
  if(Math.max(...pixels)-Math.min(...pixels)<20 || pixels.filter(x=>x>40).length<3 || pixels.filter(x=>x>127).length>475)
    return {status:"abstain", reason:"Check contrast and use one dark mark on a light background."};
  const names=Object.keys(data.names);
  const useJoint=mode==="shared" || mode==="combined";
  const joint=useJoint ? imagePredict(data.universal,pixels) : [];
  const offsets={};
  let offset=0;
  for(const name of names) {
    offsets[name]=offset;
    offset+=data.tokens[name].length;
  }
  const scriptScores=mode==="shared" ? names.map(name=>
    joint.slice(offsets[name], offsets[name]+data.tokens[name].length).reduce((a,b)=>a+b)
  ) : imagePredict(data.router,pixels);
  const scripts=scriptScores.map((probability,i)=>({corpus:names[i],probability,active:false}));
  scripts.sort((a,b)=>b.probability-a.probability);
  const n=mode==="shared" ? 0 : mode==="hard" || (mode==="adaptive" && scripts[0].probability>=data.threshold) ? 1 : 2;
  const candidates=[];
  const mass=scripts.slice(0,n).reduce((sum,s)=>sum+s.probability,0);
  scripts.forEach((s,j)=>{
    s.active=j<n;
    if(!s.active && !useJoint)return;
    const corpus=s.corpus;
    const probs=s.active ? imagePredict(data.experts[corpus],pixels) : [];
    data.tokens[corpus].forEach((token,i)=>{
      const visual=probs[i]||0;
      const routed=visual*s.probability;
      const shared=joint[offsets[corpus]+i]||0;
      const score=mode==="shared" ? shared : mode==="combined" ? (1-data.weight)*shared+data.weight*routed/mass : routed;
      candidates.push({corpus,token,score,visual,shared,active:s.active,script_probability:s.probability});
    });
  });
  const predictions=candidates.sort((a,b)=>b.score-a.score).slice(0,5);
  const uncertain=scripts[0].probability<.60 || predictions[0].score<.35;
  return {status:"ranked",scripts,predictions,uncertain};
}
