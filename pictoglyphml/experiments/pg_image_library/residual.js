"use strict";

const pgResidual = (() => {
  const cache = new WeakMap();
  function decode(s) {
    const bytes = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: bytes.length/4}, (_, i) => view.getFloat32(i*4, true));
  }
  const layer = x => ({w: decode(x.w), b: decode(x.b)});
  function unpack(data) {
    if (!cache.has(data)) {
      const blocks = data.blocks.map(b => ({
        first: layer(b.first), second: layer(b.second), shortcut: b.shortcut && layer(b.shortcut)
      }));
      cache.set(data, {stem:layer(data.stem), blocks, dense:layer(data.dense), sign:layer(data.sign)});
    }
    return cache.get(data);
  }
  function conv(x, layer, size, kernel, stride, relu) {
    const channels = x.length/(size*size), side = size/stride, pad = Math.floor(kernel/2);
    const out = new Float32Array(layer.b.length * side * side);
    for (let o = 0; o < layer.b.length; o++) {
      for (let y = 0; y < side; y++) for (let j = 0; j < side; j++) {
        let v = layer.b[o];
        for (let c = 0; c < channels; c++) for (let p = 0; p < kernel; p++) {
          const row = y*stride + p - pad;
          if (row < 0 || row >= size) continue;
          const start = (c*size + row)*size;
          const w = ((o*channels + c)*kernel + p)*kernel;
          for (let k = 0; k < kernel; k++) {
            const col = j*stride + k - pad;
            if (col >= 0 && col < size) v += x[start + col]*layer.w[w + k];
          }
        }
        out[(o*side + y)*side + j] = relu ? Math.max(v, 0) : v;
      }
    }
    return out;
  }
  function dense(x, layer) {
    return layer.b.map((b, i) => {
      let value = b;
      for (let j = 0; j < x.length; ++j) value += x[j] * layer.w[i*x.length+j];
      return value;
    });
  }
  return function pgResidual(data, tile) {
    if (tile.length !== 576 || !tile.every(v => Number.isInteger(v) && v >= 0 && v <= 255)) throw Error("Invalid image tile");
    const model = unpack(data);
    let x = conv(Float32Array.from(tile, v => v/255), model.stem, 24, 5, 2, true);
    let size = 12;
    for (const block of model.blocks) {
      const stride = block.shortcut ? 2 : 1;
      const shortcut = block.shortcut ? conv(x, block.shortcut, size, 1, stride, false) : x;
      const first = conv(x, block.first, size, 3, stride, true);
      size /= stride;
      const second = conv(first, block.second, size, 3, 1, false);
      x = second.map((v, i) => Math.max(0, v + shortcut[i]));
    }
    const features = dense(x, model.dense).map(v => Math.max(0, v));
    const logits = dense(features, model.sign);
    const peak = Math.max(...logits);
    const scores = Array.from(logits, v => Math.exp(v-peak));
    const total = scores.reduce((a,b) => a+b, 0);
    return scores.map(v => v/total);
  };
})();
