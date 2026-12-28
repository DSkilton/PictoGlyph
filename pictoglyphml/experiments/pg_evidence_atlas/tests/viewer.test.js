const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const scope = vm.createContext({});
for (const file of ["model.js", "space.js"]) {
  vm.runInContext(fs.readFileSync(path.join(__dirname, "..", file), "utf8"), scope);
}

Object.assign(scope, vm.runInContext("({fold,sameId})", scope));
const nodes = ["KU-RO", "HT 18", "Haghia Triada"].map((label, i) => ({
  id: String(i),
  label,
  type: ["pattern", "object", "site"][i],
}));
const first = { source: "0", target: "1", relation: "on" };
const second = { source: "1", target: "2", relation: "at" };
const graph = (edges = [first, second], rows = nodes) => scope.graphModel({ title: "Test", nodes: rows, edges }, 0);

test("incoming and outgoing links and two-hop traversal", () => {
  const g = graph();
  const direct = scope.neighbourhood(g, g.nodes[0], 1);
  assert.equal(direct.nodes.length, 2);
  assert.equal(direct.edges.length, 1);
  assert.equal(g.nodes[1].links[0].out, false);
  const deeper = scope.neighbourhood(g, g.nodes[2], 2);
  assert.equal(deeper.hops.get(g.nodes[0]), 2);
  assert.equal(deeper.edges.length, 2);
  assert.ok(deeper.points.every((p) => Number.isFinite(p.z)));
  assert.equal(scope.fold("SA-RA₂"), scope.fold("SA → RA2"));
});

test("parallel edges, changed attributes, directions and shared IDs", () => {
  const a = graph([first, first, { ...second, directed: false }]);
  const b = graph([
    { ...first, evidence: "new" },
    { ...first, source: "1", target: "0" },
    { ...second, source: "2", target: "1", directed: false },
  ]);
  const diff = scope.diffGraphs(a, b);
  assert.equal(diff.common, 2);
  assert.equal(diff.modified, 1);
  assert.equal(diff.shared.length, 3);
  assert.equal(
    scope.diffGraphs(
      a,
      graph(
        [],
        nodes.map((n) => ({ ...n, type: "other" })),
      ),
    ).shared.length,
    0,
  );
  assert.equal(scope.sameId({ ...nodes[0], corpus: "A" }, { ...nodes[0], corpus: "B" }), false);
  const edited = graph(
    [first, second],
    nodes.map((n) => ({ ...n, period: "unknown" })),
  );
  assert.equal(scope.diffGraphs(a, edited).changed.length, 3);
});

test("reject malformed and reserved inputs", () => {
  assert.throws(() => scope.checkGraph({ nodes, edges: [], reserved_test_evaluated: true }));
  assert.throws(() => graph([{ ...first, target: "missing" }]));
  assert.throws(() => graph([], nodes.concat(nodes)));
  assert.throws(() => graph([{ ...first, directed: "no" }]));
});

test("seeded layout is reproducible and stores three coordinates", () => {
  const a = scope.spaceLayout(graph()),
    b = scope.spaceLayout(graph());
  assert.deepEqual(a, b);
  assert.ok(a.every((p) => [p.x, p.y, p.z].every(Number.isFinite)));
  assert.ok(a.some((p) => p.z !== 0));
});
