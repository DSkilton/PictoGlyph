"use strict";

const memoryIndexes = new Map();

function lookupRows(name, memory, keys) {
  if (!memoryIndexes.has(name)) {
    memoryIndexes.set(name, new Map(memory.entries.map(([key, size, sparse]) => [JSON.stringify(key), [size, sparse]])));
  }
  const index = memoryIndexes.get(name);
  return keys.map(key => {
    const [size, pairs] = index.get(JSON.stringify(key)) || [0, []];
    const row = new Float64Array(memory.tokens.length);
    for (let j = 0; j < pairs.length; j += 2) row[pairs[j]] = pairs[j+1];
    return {size, row};
  });
}

function probabilities(net, features) {
  const scores = features.map(x => {
    let result = x[0] + x[5] + x[7];
    for (let h = 0; h < net.bias.length; h++) {
      let z = net.bias[h];
      for (let j = 0; j < x.length; j++) z += x[j] * net.weight[h][j];
      result += net.output[h] * z / (1 + Math.exp(-z));
    }
    return result;
  });
  const best = Math.max(...scores);
  const exp = scores.map(v => Math.exp(v - best));
  const total = exp.reduce((a,b) => a + b);
  return exp.map(v => v / total);
}

function suggest(corpus, left, right, metadata={}, mode="soft") {
  const stream = model.streams[corpus];
  if (!stream || !left.length || left.length > 2 || right.length > 2) throw Error("Check the input context");
  const task = right.length ? "missing" : "next";
  const gate = stream.gates[task];
  const fields = ["site", "period", "object_type", "motif"];
  const keys = [["after",left.at(-1)], right.length ? ["before",right[0]] : null,
    left.length === 2 ? ["prefix",...left] : null, right.length === 2 ? ["suffix",...right] : null,
    right.length ? ["frame",left.at(-1),right[0]] : null,
    ...fields.map(k => metadata[k] ? [k,metadata[k]] : null)];
  const rows = lookupRows(corpus, stream, keys);
  const total = stream.frequency.reduce((a,b) => a + b);
  const x = stream.tokens.map((token,i) => {
    const p = stream.frequency[i] / total;
    const v = [Math.log(p * stream.tokens.length), Math.log1p(stream.frequency[i]) / 5,
      +(token === left.at(-1)), +(token === right[0]), +(right.length > 0)];
    rows.forEach(({size,row}, j) => {
      const prior = j < 5 ? 4 : 32;
      v.push(Math.log((row[i] + prior*p) / ((size + prior)*p)), Math.log1p(size) / 5);
    });
    return v;
  });
  const shared = probabilities(model.shared, x);
  const expert = probabilities(model.specialists[stream.script], x);
  const method = mode === "hard" ? gate.route : mode;
  const w = method === "soft" ? gate.weight : +(method === "specialist");
  const scores = shared.map((value,i) => (1 - w)*value + w*expert[i]);
  const order = stream.tokens.map((_,i) => i).sort((a,b) => scores[b]-scores[a]);
  const predictions = order.slice(0,5).map(i => ({
    token:stream.tokens[i], probability:scores[i], shared:shared[i], specialist:expert[i],
    tied:scores.filter(s => s === scores[i]).length, frequency:stream.frequency[i],
    after_left:rows[0].row[i], before_right:rows[1].row[i], frame:rows[4].row[i],
    metadata:Object.fromEntries(fields.flatMap((k,j) => rows[5+j].size ? [[k,rows[5+j].row[i]]] : []))
  }));
  return {status:"ranked", corpus, script:stream.script, unit:stream.unit, task, mode, left, right,
    metadata, predictions, hard_choice:gate.route, soft_specialist_weight:gate.weight, gate_basis:gate.reason,
    supported_calibration_queries:gate.calibration_n, unknown_context:[]};
}
