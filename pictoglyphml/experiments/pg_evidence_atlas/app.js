const pristine = document.documentElement.cloneNode(true);
const byId = (id) => document.getElementById(id);
const diagrams = JSON.parse(byId("graphs").textContent).map(graphModel);
const icons = {
  close: "M6 6l12 12M6 18 18 6",
  plus: "M12 4v16M4 12h16",
  minus: "M4 12h16",
  menu: "M3 5h18M3 12h18M3 19h18",
  list: "M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0zm-2 5 6 6",
  compare: "M4 7h16l-4-4m4 14H4l4 4M4 7l4 4m12 6-4-4",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0zM12 11v5m0-9v.5",
  back: "M20 12H4m7-7-7 7 7 7",
  reset: "M3 5v6h6M3 11a9 9 0 1 1 2 7",
  orbit: "M12 3a9 9 0 1 0 9 9M4 13c-6 6 1 8 11 1 9-6 8-12 2-9m0-3-1 4 4 1",
  fit: "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
};
const icon = (name) =>
  '<svg aria-hidden="true" height="17" width="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  icons[name] +
  '"/></svg>';
document.querySelectorAll("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
function el(tag, cls, text) {
  const node = document.createElement(tag);
  node.className = cls || "";
  if (text !== undefined) node.textContent = text;
  return node;
}
function button(cls, label, action, tip) {
  const node = el("button", cls, label);
  node.onclick = action;
  if (tip) node.title = tip;
  return node;
}
function dot(color) {
  const node = el("i", "dot");
  node.style.setProperty("--tone", color);
  return node;
}
function item(v, description, action) {
  const node = button("item", undefined, action);
  const block = el("span");
  block.append(el("b", null, v.name), el("small", null, description));
  node.append(dot(v.color), block);
  return node;
}
function attributes(data, omitted = []) {
  const table = el("dl");
  for (const [key, value] of Object.entries(data)) {
    if (omitted.includes(key) || value == null || value === "") continue;
    table.append(el("dt", null, titleCase(human(key))), el("dd", null, readout(value)));
  }
  return table;
}
function more(title, data, omit) {
  const pane = el("details");
  pane.append(el("summary", null, title), attributes(data, omit));
  return pane;
}
function stats(counts) {
  const row = el("div", "stats");
  for (const [name, count] of Object.entries(counts)) {
    const cell = el("div");
    cell.append(el("b", null, fmt(count)), name);
    row.append(cell);
  }
  return row;
}
let timer;
function toast(text) {
  const box = byId("toast");
  clearTimeout(timer);
  box.textContent = text;
  box.hidden = false;
  timer = setTimeout(() => (box.hidden = true), 4800);
}
const drawer = byId("details"),
  search = byId("search"),
  matches = byId("matches");
let graph = diagrams[0],
  focal = null,
  depth = 1,
  group = null,
  baseline = 1;
const stack = [];
const space = new Space(byId("scene"), (v) => openNode(v), tooltip);
const linkCount = (n) => fmt(n) + (n === 1 ? " edge" : " edges");
const nodeCount = (n) => fmt(n) + (n === 1 ? " node" : " nodes");
function tooltip(v, x, y) {
  const tip = byId("tip");
  tip.hidden = !v;
  if (!v) return;
  const key = el("span", "micro", v.caption + (graph.phased ? " · " + v.group : ""));
  key.prepend(dot(v.color));
  tip.replaceChildren(
    key,
    el("p", null, cut(v.name, 165)),
    el("small", null, linkCount(v.size) + "  ·  Click to explore"),
  );
  tip.style.left = Math.max(5, Math.min(x + 16, space.w - tip.offsetWidth - 7)) + "px";
  tip.style.top = Math.max(5, y + tip.offsetHeight + 26 > space.h ? y - tip.offsetHeight - 12 : y + 16) + "px";
}
function menu(open) {
  document.body.classList.toggle("menu", open);
}
function show(kind, title) {
  menu(false);
  matches.hidden = true;
  byId("drawer").hidden = false;
  document.body.classList.add("inspect");
  byId("kind").textContent = kind;
  drawer.replaceChildren(el("h2", null, title));
  drawer.scrollTop = 0;
}
function closeDetails() {
  byId("drawer").hidden = true;
  document.body.classList.remove("inspect");
}
function graphName(g) {
  const repeat = diagrams.filter((t) => t.title === g.title);
  return g.title + (repeat.length > 1 ? " · " + (repeat.indexOf(g) + 1) : "");
}
function library() {
  const box = byId("library");
  box.replaceChildren();
  byId("amount").textContent = diagrams.length;
  for (const category of new Set(diagrams.map((g) => g.category))) {
    box.append(el("div", "section-label", category));
    for (const g of diagrams.filter((t) => t.category === category)) {
      const node = button("graph-item", undefined, () => switchTo(g), g.raw.origin || g.title);
      node.dataset.index = g.index;
      const canvas = el("canvas");
      canvas.width = canvas.height = 88;
      canvas.setAttribute("aria-hidden", "true");
      const label = el("span");
      label.append(el("b", null, graphName(g)), el("small", null, g.badge + "  ·  " + nodeCount(g.nodes.length)));
      if (diagrams.some((t) => t !== g && t.title === g.title) && g.raw.origin)
        label.append(el("small", null, g.raw.origin));
      node.append(canvas, label);
      box.append(node);
      preview(canvas, g);
    }
  }
  byId("compare").disabled = diagrams.length < 2;
}
function legend() {
  const bar = byId("legend"),
    prev = bar.scrollLeft;
  bar.replaceChildren();
  graph.groups.forEach((label, i) => {
    const active = group === label;
    const node = button(
      active ? "chosen" : group ? "muted" : "",
      label,
      () => {
        group = active ? null : label;
        space.group = group;
        space.drawSoon();
        legend();
        byId("hint").textContent = group
          ? "Spotlight  ·  " + (Object.hasOwn(phases, group) ? phases[group] : group) + "  ·  Click again to clear"
          : hint();
      },
      Object.hasOwn(phases, label) ? label + " · " + phases[label] : "Spotlight " + label,
    );
    node.setAttribute("aria-pressed", String(active));
    node.prepend(dot(palette[i % palette.length]));
    bar.append(node);
  });
  bar.scrollLeft = prev;
}
function hint() {
  if (matchMedia("(pointer:coarse)").matches) return "Drag to rotate  ·  Pinch to zoom  ·  Tap a node";
  return "Drag to rotate   ·   Scroll to zoom   ·   Click a node to explore";
}
function remember() {
  stack.push({ index: graph.index, id: focal?.id, depth, group, camera: { ...space.cam } });
  if (stack.length > 100) stack.shift();
}
function visit(state, record = true) {
  if (record) remember();
  const next = diagrams[state.index];
  if (graph !== next) baseline = graph.index;
  graph = next;
  focal = graph.ids.get(state.id) || null;
  depth = state.depth || 1;
  group = state.group || null;
  search.value = "";
  search.blur();
  matches.hidden = true;
  menu(false);
  space.orbit(false);
  if (focal) inspectNode();
  else closeDetails();
  space.set(graph, focal, depth, group, state.camera);
  byId("back").disabled = stack.length === 0;
  byId("title").textContent = cut(graphName(graph), 48);
  byId("eyebrow").textContent = graph.category + "   /   " + graph.badge;
  const layout = space.layout;
  byId("counts").replaceChildren(
    el("span", null, nodeCount(layout.nodes.length)),
    "·",
    el("span", null, linkCount(layout.edges.length)),
  );
  byId("hint").textContent = hint();
  byId("list").title = "Browse " + graphName(graph);
  byId("trail").replaceChildren();
  if (focal) {
    const crumb = button(null, focal.name, inspectNode, "See node details");
    crumb.prepend(dot(focal.color));
    byId("trail").append(crumb);
  }
  for (const row of document.querySelectorAll(".graph-item")) {
    const active = Number(row.dataset.index) === graph.index;
    row.classList.toggle("active", active);
    row.setAttribute("aria-current", String(active));
  }
  legend();
}
function openNode(v, g = graph) {
  if (focal === v && g === graph) {
    search.value = "";
    search.blur();
    return inspectNode();
  }
  visit({ index: g.index, id: v.id });
}
function switchTo(g) {
  menu(false);
  if (g === graph) return;
  const other = focal && g.ids.get(focal.id);
  const keep = focal && sameId(focal.raw, other?.raw);
  visit({ index: g.index, id: keep ? other.id : null, depth: keep ? depth : 1 });
  if (keep) toast("Same node in " + graphName(g));
}
function back() {
  if (stack.length) visit(stack.pop(), false);
}
function reset() {
  visit({ index: graph.index });
}
function paged(container, rows, view, description, match) {
  const filter = el("input", "filter"),
    list = el("div");
  filter.placeholder = description;
  filter.setAttribute("aria-label", description);
  function update() {
    const term = fold(filter.value);
    const filtered = term ? rows.filter((r) => match(r).includes(term)) : rows;
    let cursor = 0;
    list.replaceChildren();
    function loadMore() {
      const end = Math.min(cursor + 40, filtered.length);
      for (; cursor < end; cursor++) list.append(view(filtered[cursor]));
      if (end < filtered.length) {
        const next = button("more", "Load more · " + fmt(filtered.length - end) + " remaining", () => {
          next.remove();
          loadMore();
        });
        list.append(next);
      }
    }
    if (!filtered.length) list.append(el("p", null, "No matching entries."));
    loadMore();
  }
  if (rows.length > 8) container.append(filter);
  filter.oninput = update;
  container.append(list);
  update();
}
function edgeRow({ link, other, out }) {
  const rel = (link.directed ? (out ? "→ " : "← ") : "↔ ") + human(link.rel);
  const row = el("div", "itemrow"),
    wrap = el("div");
  const data = attributes(link.raw, ["source", "target", "relation", "type", "directed"]);
  row.append(
    item(
      other,
      rel + " · " + (graph.category === "Discovery" && link.raw.evidence ? link.raw.evidence : other.caption),
      () => openNode(other),
    ),
  );
  if (data.children.length) {
    const b = button(
      "icon",
      undefined,
      () => {
        data.hidden = !data.hidden;
        b.setAttribute("aria-expanded", String(!data.hidden));
      },
      "Show edge evidence",
    );
    b.setAttribute("aria-label", "Show edge evidence");
    b.setAttribute("aria-expanded", "false");
    b.innerHTML = icon("info");
    row.append(b);
    data.hidden = true;
  }
  wrap.append(row, data);
  return wrap;
}
function inspectNode() {
  const v = focal;
  show(v.caption + (graph.phased ? "  /  " + v.group : ""), v.name);
  const others = diagrams.filter((g) => g !== graph && sameId(v.raw, g.ids.get(v.id)?.raw));
  const choices = el("div", "duo");
  for (const d of [1, 2]) {
    const choice = button(d === depth ? "selected" : "", d === 1 ? "Direct links" : "Two hops", () => {
      if (depth !== d) visit({ index: graph.index, id: v.id, depth: d });
    });
    choice.setAttribute("aria-pressed", String(d === depth));
    choices.append(choice);
  }
  drawer.append(choices);
  if (v.type === "pattern") {
    drawer.append(
      stats({ Rank: v.raw.rank ?? "—", Training: v.raw.train ?? "—", Validation: v.raw.validation ?? "—" }),
    );
    if (v.raw.controls) drawer.append(el("p", "leading", v.raw.controls));
    if (v.raw.word_spans) drawer.append(el("p", null, v.raw.word_spans + "."));
    if (v.raw.sites && graph.raw.site_check) {
      const site = more("Site check", v.raw.sites);
      site.append(el("p", null, graph.raw.site_check));
      drawer.append(site);
    }
  }
  if (v.raw.period?.length && Array.isArray(v.raw.period))
    drawer.append(
      el(
        "p",
        null,
        [(Array.isArray(v.raw.typology) ? v.raw.typology : []).join(", "), v.raw.period.join(", ")]
          .filter(Boolean)
          .join(" · "),
      ),
    );
  if (v.raw.followup) drawer.append(el("p", null, v.raw.followup));
  if (v.raw.split || v.raw.corpus)
    drawer.append(el("p", "sub", [v.raw.corpus, v.raw.split].filter(Boolean).join(" · ")));
  drawer.append(more("Node data & provenance", v.raw));
  for (const next of others)
    drawer.append(button("more", "View here too  →  " + graphName(next), () => switchTo(next)));
  drawer.append(el("h3", null, "Connections  ·  " + fmt(v.size)));
  paged(drawer, neighbours(v), edgeRow, "Filter by node or relationship", (r) => r.other.text + fold(r.link.rel));
}
function showList() {
  const nodes = graph.ordered.filter((v) => !group || v.group === group);
  show("Browse  /  " + graph.badge, (group ? group + " · " : "") + nodeCount(nodes.length));
  paged(
    drawer,
    nodes,
    (v) => item(v, v.caption + " · " + linkCount(v.size), () => openNode(v)),
    "Filter nodes",
    (v) => v.text,
  );
}
function showAbout() {
  show("About this graph", graphName(graph));
  const info = graph.raw;
  if (info.origin) drawer.append(el("p", "sub", info.origin));
  if (info.note) drawer.append(el("p", null, info.note));
  if (info.verification) drawer.append(el("p", null, info.verification));
  if (info.site_check) drawer.append(el("p", null, info.site_check));
  if (info.credit) drawer.append(more("Source credits", { credit: info.credit }));
  drawer.append(more("Source details", info, ["nodes", "edges", "title", "note", "credit"]));
  drawer.append(
    el("h3", null, "Explore in 3D"),
    el(
      "p",
      null,
      "Drag to rotate. Hold Shift and drag to pan. Pinch or scroll to zoom. Hover for a label, or tap a node to follow connections. Choose Two hops to see the next layer.",
    ),
  );
  drawer.append(
    el(
      "p",
      null,
      "Use / to search all graphs. With the graph focused, arrow keys rotate and + or − zoom. Back retraces your steps. Reset view shows the entire graph.",
    ),
  );
  drawer.append(
    el(
      "p",
      null,
      "Colours group nodes by " +
        (graph.phased ? "study phase, inferred from links where needed" : "type") +
        ". Position is for navigation. Proximity alone carries no evidence.",
    ),
  );
  drawer.append(
    el("h3", null, "Offline collection"),
    el(
      "p",
      null,
      "Import graph JSON locally. Save atlas creates a new HTML file containing the entire collection. Keep private research on your own device.",
    ),
  );
  if (graph.phased)
    drawer.append(
      attributes(Object.fromEntries(graph.groups.map((k) => [k, Object.hasOwn(phases, k) ? phases[k] : "Other"]))),
    );
}
function compare() {
  if (!diagrams[baseline] || baseline === graph.index) return;
  const old = diagrams[baseline],
    diff = diffGraphs(graph, old);
  show("Compare graphs", graphName(graph));
  const select = el("select");
  select.setAttribute("aria-label", "Comparison graph");
  for (const g of diagrams) if (g !== graph) select.add(new Option(graphName(g), g.index, false, g.index === baseline));
  select.onchange = () => {
    baseline = Number(select.value);
    compare();
  };
  drawer.append(el("h3", null, "Compare with"), select);
  drawer.append(
    el("h3", null, "Nodes"),
    stats({ Shared: diff.shared.length, "This only": diff.added.length, "Other only": diff.missing.length }),
  );
  drawer.append(
    el("h3", null, "Edges"),
    stats({
      Shared: diff.common,
      "This only": graph.edges.length - diff.common,
      "Other only": old.edges.length - diff.common,
    }),
  );
  drawer.append(
    el(
      "p",
      null,
      fmt(diff.changed.length) +
        " shared nodes and " +
        fmt(diff.modified) +
        " shared edges have different fields. Scope and sampling can change which records appear.",
    ),
  );
  const tabs = el("select"),
    panel = el("div");
  tabs.setAttribute("aria-label", "Show comparison nodes");
  const views = [
    ["Shared nodes", diff.shared, graph],
    ["Changed fields", diff.changed, graph],
    ["Only in this graph", diff.added, graph],
    ["Only in other graph", diff.missing, old],
  ];
  for (const [i, [name, vs]] of views.entries()) tabs.add(new Option(name + " (" + fmt(vs.length) + ")", i));
  tabs.onchange = () => {
    panel.replaceChildren();
    const [, vs, g] = views[Number(tabs.value)];
    paged(
      panel,
      vs,
      (r) => {
        const count = old.ids.get(r.id)?.size;
        const label =
          Number(tabs.value) < 2
            ? linkCount(r.size) + " here · " + fmt(count) + " there"
            : linkCount(r.size) + " in " + graphName(g);
        const row = el("div");
        row.append(item(r, label, () => openNode(r, g)));
        if (tabs.value === "1") {
          const a = r.raw,
            b = old.ids.get(r.id).raw;
          const delta = Object.fromEntries(
            [...new Set([...Object.keys(a), ...Object.keys(b)])]
              .filter((k) => !same(a[k], b[k]))
              .map((k) => [k, { here: a[k], there: b[k] }]),
          );
          row.append(more("Show differences", delta));
        }
        return row;
      },
      "Filter compared nodes",
      (v) => v.text,
    );
  };
  drawer.append(tabs, panel);
  tabs.onchange();
  drawer.append(
    el(
      "p",
      null,
      "Matched by ID and type, with a corpus check where available. A shared edge has the same endpoints, direction and relationship.",
    ),
  );
}
function findNodes() {
  const q = fold(search.value);
  matches.replaceChildren();
  matches.hidden = !q;
  if (!q) return;
  const hits = [];
  for (const g of [graph, ...diagrams.filter((g) => g !== graph)]) {
    for (const v of g.ordered)
      if (v.text.includes(q)) {
        const key = fold(v.name);
        hits.push({ v, g, rank: key === q ? 0 : key.startsWith(q) ? 1 : 2 });
      }
  }
  hits.sort((a, b) => a.rank - b.rank);
  matches.append(
    el("div", "section-label", hits.length ? fmt(hits.length) + " matches  ·  All graphs" : "No matches in this atlas"),
  );
  for (const { v, g } of hits.slice(0, 40))
    matches.append(
      item(v, graphName(g) + " · " + v.caption + " · " + (v.raw.arm || linkCount(v.size)), () => openNode(v, g)),
    );
  if (hits.length > 40) matches.append(el("div", "section-label", "Showing the first 40 · Refine your search"));
  matches.scrollTop = 0;
}
search.oninput = findNodes;
search.onfocus = findNodes;
search.onkeydown = (e) => {
  const first = matches.querySelector("button");
  if (e.key === "Enter") first?.click();
  if (e.key === "ArrowDown") {
    e.preventDefault();
    first?.focus();
  }
};
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest(".searchbox")) matches.hidden = true;
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!matches.hidden) {
      matches.hidden = true;
      search.blur();
    } else if (document.body.classList.contains("menu")) menu(false);
    else if (!byId("drawer").hidden) closeDetails();
    else if (focal) back();
  }
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.matches("input,select")) {
    e.preventDefault();
    menu(false);
    search.focus();
    search.select();
  }
});
async function importFiles() {
  const files = [...byId("files").files];
  byId("files").value = "";
  if (!files.length) return;
  const additions = [];
  try {
    for (const file of files) {
      if (file.size > 24 * 1024 ** 2) throw Error("Choose graph files up to 24 MiB each.");
      const raw = checkGraph(JSON.parse(await file.text()));
      const g = graphModel(
        {
          ...raw,
          title: raw.title || file.name.replace(/\.json$/i, ""),
          origin: file.name,
          category: "Imported",
          verification: "Browser import. File structure checked. Study checksums have not been verified.",
        },
        diagrams.length + additions.length,
      );
      additions.push(g);
    }
  } catch (error) {
    toast(error instanceof SyntaxError ? "Could not read the graph JSON." : error.message);
    return;
  }
  diagrams.push(...additions);
  library();
  switchTo(additions[0]);
  toast("Added " + additions.length + " locally. Save atlas to keep the new collection.");
}
function saveCopy() {
  pristine.querySelector("#graphs").textContent = JSON.stringify(diagrams.map((g) => g.raw)).replaceAll("<", "\\u003c");
  const doc = "<!doctype html>\n" + pristine.outerHTML;
  const url = URL.createObjectURL(new Blob([doc], { type: "text/html;charset=utf-8" }));
  const link = el("a");
  link.download = "PictoGlyph-Atlas-" + new Date().toISOString().slice(0, 10) + ".html";
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
const actions = {
  about: showAbout,
  compare,
  back,
  reset,
  close: closeDetails,
  list: showList,
  fit: () => {
    space.cam = { yaw: 0, pitch: 0, zoom: 1, px: 0, py: 0 };
    space.drawSoon();
  },
  spin: () => space.orbit(!space.spinning),
  plus: () => space.zoom(1.25),
  minus: () => space.zoom(0.8),
  openRail: () => menu(true),
  closeRail: () => menu(false),
  veil: () => menu(false),
  import: () => byId("files").click(),
  save: saveCopy,
};
for (const [id, action] of Object.entries(actions)) byId(id).onclick = action;
byId("files").onchange = importFiles;
library();
visit({ index: 0 }, false);
