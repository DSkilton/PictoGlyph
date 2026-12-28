const palette = [
  "#54e6cb",
  "#ad98ff",
  "#f2af62",
  "#68baff",
  "#ff839e",
  "#70dea1",
  "#ef8ef3",
  "#e9d36d",
  "#7c9ff6",
  "#8ad9eb",
];
const human = (t) => String(t).replaceAll("_", " ");
const fmt = (n) => n.toLocaleString("en-GB");
const cut = (s, n = 35) => (s.length > n ? s.slice(0, n - 1) + "…" : s);
const fold = (s) =>
  String(s)
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[\s_→–\-:]+/g, "");
const order = (a, b) => a.localeCompare(b, "en", { numeric: true });
const titleCase = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const readout = (v) =>
  Array.isArray(v)
    ? v.map(readout).join(", ")
    : v && typeof v === "object"
      ? Object.entries(v)
          .map(([k, v]) => human(k) + " · " + readout(v))
          .join("\n")
      : String(v ?? "—");
const sortKeys = (v) =>
  Array.isArray(v)
    ? v.map(sortKeys)
    : v && typeof v === "object"
      ? Object.fromEntries(
          Object.keys(v)
            .sort()
            .map((k) => [k, sortKeys(v[k])]),
        )
      : v;
const same = (a, b) => JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));
const sameId = (a, b) =>
  !!a && !!b && a.id === b.id && a.type === b.type && (!a.corpus || !b.corpus || a.corpus === b.corpus);
const phases = {
  P75: "KU-RO totals",
  P76: "List hierarchy",
  P77: "Goods",
  P78: "Transcriptions",
  P79: "Indus endings",
  P80: "Sign frames",
  P81: "Metadata",
  P82: "Cross-script checks",
  P83: "List boundaries",
  P84: "Interleaved quantities",
  P85: "Fractions",
  P86: "Missing amounts",
  P87: "Subtotals",
  P88: "Scribal hands",
  P89: "Item markers",
  P90: "Blind search",
  P91: "Recurring sequences",
  P92: "Boundaries",
  P93: "Substitutions",
  P94: "Metadata and prediction",
  P95: "Amounts and markers",
  P96: "Transfer controls",
  P97: "Learning and forgetting",
  P98: "Replication",
};
function shortLabel(n) {
  if (n.type === "pattern" && typeof n.catalogue === "string" && n.catalogue)
    return n.catalogue.startsWith("fraction") ? n.label : n.catalogue.replaceAll(" → ", "-");
  if (n.type === "object") return n.label.replace(/^[a-z-]+:/, "");
  if (n.type === "audit")
    return n.label
      .split("/")
      .pop()
      .replace(/\.json$/, "");
  if (n.type === "metadata" && n.label.length < 4) return n.label.toUpperCase();
  return n.label;
}
function checkGraph(g) {
  if (
    !g ||
    !Array.isArray(g.nodes) ||
    !Array.isArray(g.edges) ||
    (g.reserved_test_evaluated !== undefined && g.reserved_test_evaluated !== false)
  )
    throw Error("Choose development or reference graph JSON.");
  if (g.directed != null && typeof g.directed !== "boolean") throw Error("Use true or false for edge direction.");
  if (!g.nodes.length || g.nodes.length > 25000 || g.edges.length > 80000)
    throw Error("Use 1–25,000 nodes and up to 80,000 edges per graph.");
  const ids = new Set();
  for (const n of g.nodes) {
    if (
      !n ||
      (n.phase != null && typeof n.phase !== "string") ||
      !["label", "type", "id"].every((k) => typeof n[k] === "string" && n[k].trim()) ||
      ids.has(n.id)
    )
      throw Error("A node is missing its label, type or unique string ID.");
    ids.add(n.id);
  }
  for (const e of g.edges) {
    if (
      !e ||
      (e.directed != null && typeof e.directed !== "boolean") ||
      !ids.has(e.source) ||
      !ids.has(e.target) ||
      typeof (e.relation ?? e.type) !== "string" ||
      !(e.relation ?? e.type).trim()
    )
      throw Error("A link has an invalid endpoint or relation.");
  }
  return g;
}
function kindName(raw) {
  const list = raw.nodes
    .map((n) => n.phase)
    .filter((k) => /^P[0-9]+$/.test(k))
    .sort(order);
  if (list.length) return list[0] + (list[0] === list.at(-1) ? "" : "–" + list.at(-1));
  return "JSON";
}
function graphModel(raw, index) {
  checkGraph(raw);
  const g = {
    raw,
    index,
    title: String(raw.title || "Graph " + (index + 1))
      .replace(/^P\d+\s*·\s*/, "")
      .replace(/^PictoGlyph · /, ""),
    badge: String(raw.badge || String(raw.title || "").match(/^P\d+/)?.[0] || kindName(raw)),
    category: String(raw.category || "Imported"),
    nodes: [],
    ids: new Map(),
    edges: [],
    groups: [],
    layout: null,
  };
  g.nodes = raw.nodes.map((r, i) => {
    const name = shortLabel(r);
    const v = {
      id: r.id,
      i,
      raw: r,
      name,
      links: [],
      type: r.type,
      caption: titleCase(human(r.type)),
      phase: r.phase || null,
      text: fold([name, r.label, r.catalogue, r.corpus, r.id, r.phase, r.type, r.details?.aliases].join(" ")),
    };
    g.ids.set(v.id, v);
    return v;
  });
  g.edges = raw.edges.map((e, i) => {
    const a = g.ids.get(e.source),
      b = g.ids.get(e.target);
    const link = { i, a, b, raw: e, rel: e.relation ?? e.type, directed: e.directed ?? raw.directed ?? true };
    a.links.push({ link, other: b, out: true });
    if (a !== b) b.links.push({ link, other: a, out: false });
    return link;
  });
  const byPhase = new Set(g.nodes.filter((n) => n.phase).map((n) => n.phase));
  g.phased = byPhase.size > 1 && byPhase.size <= 12;
  if (g.phased) {
    for (const v of g.nodes) if (v.type === "audit") v.phase = v.raw.label.match(/^P\d+/)?.[0];
    for (let j = 0; j < 4; j++) {
      const set = [];
      for (const v of g.nodes)
        if (!v.phase) {
          const counts = new Map();
          for (const { other } of v.links) if (other.phase) counts.set(other.phase, (counts.get(other.phase) || 0) + 1);
          if (counts.size) set.push([v, [...counts].sort((a, b) => b[1] - a[1] || order(a[0], b[0]))[0][0]]);
        }
      for (const [v, k] of set) v.phase = k;
    }
  }
  const counts = new Map();
  for (const v of g.nodes) {
    v.group = g.phased ? v.phase || "Other" : v.caption;
    counts.set(v.group, 1 + (counts.get(v.group) || 0));
    v.size = v.links.length;
  }
  g.groups = [...counts.keys()].sort((a, b) => (g.phased ? order(a, b) : counts.get(b) - counts.get(a) || order(a, b)));
  if (g.groups.length > 12) {
    g.groups = g.groups
      .slice(0, 11)
      .filter((k) => k !== "Other")
      .concat("Other");
    for (const v of g.nodes) if (!g.groups.includes(v.group)) v.group = "Other";
  }
  for (const v of g.nodes) {
    v.bin = g.groups.indexOf(v.group);
    v.color = palette[v.bin % palette.length];
    const preferred = [
      "object",
      "subject",
      "pattern",
      "artefact",
      "script",
      "language",
      "sign",
      "section",
      "site",
    ].includes(v.type);
    v.priority =
      (preferred ? 36 : 0) +
      (v.type === "pattern" ? 20 : 0) +
      Math.min(17, Math.sqrt(v.size) * 2.1) +
      (v.type === "subject" || v.type === "pattern" ? 12 : 0) +
      (Number.isFinite(v.raw.rank) && v.raw.rank > 0 && v.type === "pattern" ? 10 / v.raw.rank : 0) -
      (v.name.length > 33 ? 18 : 0);
    v.radius = Math.min(8, (preferred ? 3.4 : 1.85) + Math.sqrt(v.size) * 0.56);
    if (v.type === "pattern") v.radius = 8;
    if (v.type === "observation") v.radius = 1.75;
  }
  g.ordered = [...g.nodes].sort((a, b) => b.priority - a.priority || order(a.name, b.name));
  return g;
}
function neighbours(v) {
  return [...v.links].sort(
    (a, b) =>
      order(a.link.rel, b.link.rel) ||
      (b.link.raw.weight || 0) - (a.link.raw.weight || 0) ||
      order(a.other.name, b.other.name),
  );
}
function diffGraphs(now, old) {
  const shared = [],
    added = [],
    missing = [],
    changed = [];
  for (const n of now.nodes) {
    const p = old.ids.get(n.id);
    if (sameId(n.raw, p?.raw)) {
      shared.push(n);
      if (!same(n.raw, p.raw)) changed.push(n);
    } else added.push(n);
  }
  const ids = new Set(shared.map((n) => n.id));
  for (const n of old.nodes) if (!ids.has(n.id)) missing.push(n);
  const keys = (g) => {
    const counts = new Map();
    for (const e of g.edges) {
      if (!ids.has(e.a.id) || !ids.has(e.b.id)) continue;
      const endpoints = [e.a.id, e.b.id];
      if (!e.directed) endpoints.sort();
      const key = JSON.stringify([e.directed, e.rel, ...endpoints]);
      if (!counts.has(key)) counts.set(key, []);
      const { source, target, type, relation, directed, ...attrs } = e.raw;
      counts.get(key).push(JSON.stringify(sortKeys(attrs)));
    }
    return counts;
  };
  const left = keys(now),
    right = keys(old);
  let common = 0,
    modified = 0;
  for (const [k, rows] of left) {
    const before = right.get(k) || [];
    const count = Math.min(rows.length, before.length);
    common += count;
    const attrs = new Map();
    for (const t of before) attrs.set(t, (attrs.get(t) || 0) + 1);
    let unchanged = 0;
    for (const t of rows)
      if (attrs.get(t)) {
        unchanged++;
        attrs.set(t, attrs.get(t) - 1);
      }
    modified += count - unchanged;
  }
  return { added, missing, shared, changed, common, modified };
}
