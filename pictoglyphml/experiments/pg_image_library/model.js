"use strict";

const {pgInfer, pgPredict} = (() => {
  const cache = new WeakMap();
  function decode(s) {
    const bytes = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: bytes.length/4}, (_, i) => view.getFloat32(i*4, true));
  }
  const layer = x => ({w:decode(x.w), b:decode(x.b)});
  const network = x => ({layers:x.layers.map(layer), sign:layer(x.sign), router:layer(x.router)});
  function unpack(data) {
    if (!cache.has(data)) {
      const classes = data.order.flatMap(script => data.tokens[script].map(token => ({script,token})));
      cache.set(data, {classes, shared:network(data.shared), scratch:network(data.scratch),
        experts:layer(data.experts), centres:decode(data.centres), pixels:decode(data.pixels)});
    }
    return cache.get(data);
  }
  function conv(x, layer, size, kernel, step) {
    const channels = x.length/(size*size), side = size/step, pad = Math.floor(kernel/2);
    const out = new Float32Array(layer.b.length * side * side);
    for (let o = 0; o < layer.b.length; o++) {
      for (let y = 0; y < side; y++) for (let j = 0; j < side; j++) {
        let v = layer.b[o];
        for (let c = 0; c < channels; c++) for (let p = 0; p < kernel; p++) {
          const row = y*step + p - pad;
          if (row < 0 || row >= size) continue;
          const start = (c*size + row)*size;
          const w = ((o*channels + c)*kernel + p)*kernel;
          for (let k = 0; k < kernel; k++) {
            const col = j*step + k - pad;
            if (col >= 0 && col < size) v += x[start + col]*layer.w[w + k];
          }
        }
        out[(o*side + y)*side + j] = Math.max(v, 0);
      }
    }
    return out;
  }
  function pool(x, side) {
    return Float32Array.from({length:x.length / 4}, (_, i) => {
      const j = Math.floor(2*i / side)*2*side + (2*i % side);
      return Math.max(x[j], x[j+1], x[j+side], x[j+side+1]);
    });
  }
  function dot(x, w, i) {
    let sum = 0;
    for (let j=0; j<x.length; ++j) sum += x[j]*w[i*x.length+j];
    return sum;
  }
  const dense = (x, l) => l.b.map((b, i) => b + dot(x, l.w, i));
  function forward(x, model) {
    const [a,b,c,d] = model.layers;
    const stage1 = conv(x, a, 24, 5, 2);
    const stage2 = pool(conv(stage1, b, 12, 3, 1), 12);
    const stage3 = pool(conv(stage2, c, 6, 3, 1), 6);
    return dense(stage3, d).map(x => Math.max(x,0));
  }
  function norm(x) {
    const scale = Math.max(Math.hypot(...x), 1e-12);
    return Array.from(x, v => v/scale);
  }
  function softmax(logits, temp) {
    const peak = Math.max(...logits);
    const weights = Array.from(logits, x => Math.exp((x-peak)/temp));
    const total = weights.reduce((a, b) => a+b, 0);
    return weights.map(x => x/total);
  }
  const order = p => Array.from(p.keys()).sort((i,j) => p[j]-p[i]);
  function infer(data, tile, method="combined", script=null) {
    if (tile.length !== 576 || !tile.every(v => Number.isInteger(v) && v >= 0 && v <= 255)) throw Error("Invalid image tile");
    if (method === "chosen") method = data.chosen;
    const model = unpack(data);
    const {temperatures:t, threshold, weights} = data.calibration;
    const pixels = Float32Array.from(tile, x => x/255);
    const zShared = forward(pixels, model.shared), zScratch = forward(pixels, model.scratch);
    const z = data.backbone === "scratch" ? zScratch : zShared;
    const embedding = norm(z);
    const scripts = softmax(dense(z, model[data.backbone].router), t.router);
    const [best, next] = order(scripts);
    const scores = model.classes.map((_,i) => dot(embedding, model.centres, i));
    const shared = softmax(dense(zShared, model.shared.sign), t.shared);
    const scratch = softmax(dense(zScratch, model.scratch.sign), t.scratch);
    const retrieval = softmax(scores, t.retrieval);
    const active = method === "known" ? data.order.indexOf(script) : best;
    if (active < 0) throw Error("Supply a known script");
    const raw = dense(z, model.experts);
    const hard=[], soft=[];
    for (const [i,key] of data.order.entries()) {
      const n = data.tokens[key].length;
      const probs = softmax(raw.subarray(hard.length, hard.length+n), t.experts);
      for (const p of probs) {
        hard.push(i === active ? p : 0);
        soft.push(i === best || i === next ? p*scripts[i]/(scripts[best]+scripts[next]) : 0);
      }
    }
    let probs;
    switch (method) {
      case "pixels": {
        const unit = norm(pixels);
        probs = softmax(model.classes.map((_,i) => dot(unit, model.pixels, i)), t.pixels);
        break;
      }
      case "scratch": probs = scratch; break;
      case "shared": probs = shared; break;
      case "retrieval": probs = retrieval; break;
      case "hard": case "known": probs = hard; break;
      case "soft": probs = soft; break;
      case "adaptive": probs = scripts[best] >= threshold ? hard : soft; break;
      case "combined": probs = shared.map((p,i) => weights.shared*p + weights.retrieval*retrieval[i] + weights.soft*soft[i] + weights.scratch*scratch[i]); break;
      default: throw Error("Unknown method");
    }
    return {probs, embedding, scripts, scores};
  }
  function predict(data, tile, method="combined", topk=5, script=null) {
    const {probs, scripts, scores} = infer(data, tile, method, script);
    const {classes} = unpack(data);
    return {
      candidates:order(probs).slice(0,topk).filter(i => probs[i] > 0).map(i => ({...classes[i],score:probs[i]})),
      scripts:order(scripts).map(i => ({script:data.order[i],score:scripts[i]})),
      neighbours:order(scores).slice(0,topk).map(i => ({...classes[i],score:scores[i],index:i}))
    };
  }
  return {pgInfer:infer, pgPredict:predict};
})();
