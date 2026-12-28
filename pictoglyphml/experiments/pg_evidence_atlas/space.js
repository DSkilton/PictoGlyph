function randomStream(seed) {
  let value = seed >>> 0;
  return () => (value = (Math.imul(value, 1664525) + 1013904223) >>> 0) / 4294967296;
}
function spaceLayout(g) {
  if (g.layout) return g.layout;
  const n = g.nodes.length,
    rand = randomStream(83),
    noise = () => rand() + rand() + rand() - 1.5;
  const groups = g.groups.length,
    centres = g.groups.map((_, i) => {
      const angle = (i * Math.PI * 2) / groups - 0.92;
      const spread = groups < 2 ? 0 : g.phased ? 0.69 : 0.35;
      return [Math.cos(angle) * spread, Math.sin(angle) * spread * 0.83, Math.sin(angle * 2 + 0.1) * spread * 0.63];
    });
  const points = g.nodes.map((v) => {
    const [a, b, c] = centres[v.bin];
    const w = groups === 1 ? 0.91 : 0.52;
    return { x: a + w * noise(), y: b + w * noise(), z: c + w * noise(), a, b, c, dx: 0, dy: 0, dz: 0 };
  });
  const edges = g.edges.map((e) => [
    points[e.a.i],
    points[e.b.i],
    (e.a.bin === e.b.bin ? 0.08 : 0.025) / Math.pow(Math.max(e.a.size, e.b.size, 1), 0.53),
  ]);
  const scale = Math.min(1, Math.pow(200 / n, 0.35));
  const loops = n > 5000 ? 54 : n > 400 ? 90 : 125;
  for (let t = 0; t < loops; t++) {
    for (const [p, q, w] of edges) {
      const a = (p.x - q.x) * w,
        b = (p.y - q.y) * w,
        c = (p.z - q.z) * w;
      p.dx -= a;
      p.dy -= b;
      p.dz -= c;
      q.dx += a;
      q.dy += b;
      q.dz += c;
    }
    const k = Math.min(n, 26);
    for (let i = 0; i < n; i++) {
      const p = points[i];
      for (let j = 0; j < k; j++) {
        const q = points[n <= 26 ? j : Math.floor(rand() * n)];
        const x = p.x - q.x,
          y = p.y - q.y,
          z = p.z - q.z;
        const d = x * x + y * y + z * z + 0.003;
        const f = (0.014 * scale) / (k * d * Math.sqrt(d));
        p.dx += x * f;
        p.dy += y * f;
        p.dz += z * f;
      }
      const s = (1 - t / loops) * 0.9 + 0.08,
        r = g.phased ? 0.053 : 0.021;
      p.x += s * (p.dx + r * (p.a - p.x));
      p.y += s * (p.dy + r * (p.b - p.y));
      p.z += s * (p.dz + r * (p.c - p.z));
      p.dx = p.dy = p.dz = 0;
    }
  }
  let mx = 0,
    my = 0,
    mz = 0;
  for (const p of points) {
    mx += p.x / n;
    my += p.y / n;
    mz += p.z / n;
  }
  for (const p of points) {
    p.x -= mx;
    p.y -= my;
    p.z -= mz;
  }
  const limit = (field) =>
    Math.max(0.02, points.map((p) => Math.abs(p[field])).sort((a, b) => a - b)[Math.floor(n * 0.998)]);
  const X = limit("x"),
    Y = limit("y"),
    Z = limit("z");
  for (const p of points) {
    p.x /= X;
    p.y /= Y;
    p.z /= Z;
  }
  g.layout = points;
  return points;
}
function neighbourhood(g, focus, depth) {
  if (!focus) return { nodes: g.nodes, edges: g.edges, points: spaceLayout(g), hops: null };
  const hops = new Map([[focus, 0]]),
    nodes = [focus],
    parents = new Map();
  const points = [];
  points[focus.i] = { x: 0, y: 0, z: 0 };
  for (let layer = 1; layer <= depth; layer++) {
    const open = nodes.filter((v) => hops.get(v) === layer - 1);
    for (const parent of open)
      for (const { other } of neighbours(parent)) {
        if (hops.has(other)) continue;
        hops.set(other, layer);
        nodes.push(other);
        parents.set(other, parent);
      }
  }
  const inner = nodes.filter((v) => hops.get(v) === 1),
    outer = nodes.filter((v) => hops.get(v) === 2);
  const ring = outer.length ? 0.59 : 0.83;
  inner.forEach((v, i) => {
    const n = inner.length,
      angle = n <= 15 ? ((i + 0.35) * Math.PI * 2) / n : i * 2.399963 + 0.4;
    const r = ring * (n <= 15 ? 1 : Math.sqrt(0.1 + (0.95 * (i + 0.4)) / n));
    points[v.i] = { x: r * Math.cos(angle), y: r * Math.sin(angle), z: 0.44 * Math.cos(angle * 2.3 + i) };
  });
  const sub = new Map();
  for (const v of outer) {
    const a = parents.get(v);
    if (!sub.has(a)) sub.set(a, []);
    sub.get(a).push(v);
  }
  for (const [a, list] of sub) {
    const p = points[a.i],
      angle = Math.atan2(p.y, p.x);
    list.forEach((v, i) => {
      const radius = 0.17 + 0.32 * Math.sqrt((i + 0.2) / list.length),
        da = angle + Math.sin(i * 2.4) * 1.25;
      points[v.i] = {
        x: p.x + Math.cos(da) * radius,
        y: p.y + Math.sin(da) * radius,
        z: p.z + 0.35 * Math.cos(i * 2.4),
      };
    });
  }
  return { nodes, edges: g.edges.filter((e) => hops.has(e.a) && hops.has(e.b)), points, hops };
}
function preview(canvas, g) {
  const c = canvas.getContext("2d");
  c.scale(2, 2);
  const pos = new Map();
  const selected = g.ordered.slice(0, 60);
  const rand = randomStream(72);
  for (const v of selected) {
    const angle = ((v.bin + rand() * 0.8) * Math.PI * 2) / g.groups.length;
    const r = 2 + rand() * 16;
    pos.set(v, [22 + Math.cos(angle) * r, 22 + Math.sin(angle) * r]);
  }
  let links = 0;
  for (const { a, b } of g.edges) {
    if (!pos.has(a) || !pos.has(b)) continue;
    c.strokeStyle = a.color + "35";
    c.beginPath();
    c.moveTo(...pos.get(a));
    c.lineTo(...pos.get(b));
    c.stroke();
    if (++links > 100) break;
  }
  for (const [v, point] of pos) {
    c.fillStyle = v.color;
    c.beginPath();
    c.arc(...point, Math.max(0.55, Math.min(1.25, v.radius / 5)), 0, Math.PI * 2);
    c.fill();
  }
}
class Space {
  constructor(canvas, select, tip) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.select = select;
    this.tip = tip;
    this.pointers = new Map();
    this.glows = new Map();
    this.listen();
    this.observer = new ResizeObserver(() => this.drawSoon());
    this.observer.observe(canvas);
  }
  set(graph, focus, depth, group, camera) {
    this.graph = graph;
    this.focus = focus;
    this.depth = depth;
    this.group = group;
    this.hover = null;
    this.rendered = null;
    this.labels = [];
    this.tip(null);
    this.layout = neighbourhood(graph, focus, depth);
    this.ranked = [...this.layout.nodes].sort((a, b) => b.priority - a.priority);
    this.cam = camera ? { ...camera } : { yaw: 0, pitch: 0, zoom: 1, px: 0, py: 0 };
    this.drawSoon();
  }
  orbit(on) {
    this.spinning = on;
    this.last = 0;
    document.getElementById("spin").setAttribute("aria-pressed", String(on));
    this.drawSoon();
  }
  zoom(amount, x = this.w / 2, y = this.h / 2) {
    if (!this.w || !this.h) return;
    const c = this.cam,
      k = Math.min(12, Math.max(0.22, c.zoom * amount)) / c.zoom;
    c.px = x - this.cx + (c.px + this.cx - x) * k;
    c.py = y - this.cy + (c.py + this.cy - y) * k;
    c.zoom *= k;
    this.point(null);
    this.drawSoon();
  }
  point(v, x, y) {
    if (v === this.hover) return;
    this.labelsBefore = v ? this.labels?.find((b) => b.v === v) : null;
    this.hover = v;
    this.canvas.style.cursor = v ? "pointer" : "grab";
    this.tip(v, x, y);
    this.drawSoon();
  }
  pick(x, y) {
    const label = this.labels.find((r) => x >= r.x && y >= r.y && x < r.x + r.w && y < r.y + r.h);
    if (label) return label.v;
    let nearest = null,
      best = Infinity;
    for (const p of this.rendered) {
      if (this.group && p.group !== this.group && this.focus !== p) continue;
      const d = Math.hypot(x - p.sx, y - p.sy);
      const hit = this.mobile ? Math.max(14, p.rr + 4) : Math.max(6, p.rr + 3);
      if (d < hit && d / hit < best) {
        best = d / hit;
        nearest = p;
      }
    }
    return nearest;
  }
  listen() {
    const cv = this.canvas,
      active = this.pointers;
    const dist = () => {
      const [a, b] = [...active.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    cv.addEventListener("pointerdown", (e) => {
      cv.setPointerCapture(e.pointerId);
      this.downHit = this.rendered && this.pick(e.offsetX, e.offsetY);
      this.orbit(false);
      this.point(null);
      active.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
      this.start = [e.offsetX, e.offsetY];
      this.drag = active.size > 1;
      if (active.size === 2) this.pinch = dist();
    });
    cv.addEventListener("pointermove", (e) => {
      if (!this.rendered) return;
      const x = e.offsetX,
        y = e.offsetY;
      if (!active.has(e.pointerId)) {
        if (!active.size && e.pointerType === "mouse") this.point(this.pick(x, y), x, y);
        return;
      }
      const prev = active.get(e.pointerId);
      if (Math.hypot(x - this.start[0], y - this.start[1]) > 4) this.drag = true;
      if (!this.drag) return;
      const dx = x - prev.x,
        dy = y - prev.y;
      prev.x = x;
      prev.y = y;
      if (active.size === 2) {
        const d = dist();
        if (this.pinch > 0 && d > 0) this.zoom(d / this.pinch);
        this.pinch = d;
      } else if (e.shiftKey || e.buttons === 2) {
        this.cam.px += dx;
        this.cam.py += dy;
      } else {
        this.cam.yaw += dx * 0.007;
        this.cam.pitch -= dy * 0.007;
      }
      cv.style.cursor = "grabbing";
      this.drawSoon();
    });
    cv.addEventListener("pointerleave", () => this.point(null));
    cv.addEventListener("pointercancel", (e) => {
      active.delete(e.pointerId);
      this.drag = true;
    });
    cv.addEventListener("pointerup", (e) => {
      if (!active.delete(e.pointerId)) return;
      cv.style.cursor = "grab";
      if (!this.drag && e.button === 0 && this.rendered) {
        const v = this.downHit;
        if (v) this.select(v);
      }
    });
    cv.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom(
          Math.exp(-Math.sign(e.deltaY) * Math.min(0.3, Math.abs(e.deltaY) * (e.deltaMode ? 0.06 : 0.0016))),
          e.offsetX,
          e.offsetY,
        );
      },
      { passive: false },
    );
    cv.addEventListener("keydown", (e) => {
      const directions = { ArrowLeft: [-0.13, 0], ArrowRight: [0.13, 0], ArrowUp: [0, 0.13], ArrowDown: [0, -0.13] };
      if (Object.hasOwn(directions, e.key)) {
        e.preventDefault();
        const [y, p] = directions[e.key];
        this.cam.yaw += y;
        this.cam.pitch += p;
        this.drawSoon();
      } else if (e.key === "+" || e.key === "=") this.zoom(1.22);
      else if (e.key === "-") this.zoom(0.82);
    });
  }
  drawSoon() {
    if (this.pending) return;
    this.pending = requestAnimationFrame((t) => {
      this.pending = null;
      this.draw(t);
    });
  }
  glow(color) {
    if (!this.glows.has(color)) {
      const surface = document.createElement("canvas");
      surface.width = surface.height = 80;
      const c = surface.getContext("2d"),
        rad = c.createRadialGradient(40, 40, 0, 40, 40, 40);
      rad.addColorStop(0, color + "d0");
      rad.addColorStop(0.27, color + "46");
      rad.addColorStop(0.6, color + "13");
      rad.addColorStop(1, color + "00");
      c.fillStyle = rad;
      c.fillRect(0, 0, 80, 80);
      this.glows.set(color, surface);
    }
    return this.glows.get(color);
  }
  draw(t) {
    if (!this.layout) return;
    const cv = this.canvas,
      c = this.ctx,
      w = (this.w = cv.clientWidth),
      h = (this.h = cv.clientHeight);
    if (!w || !h) return;
    this.mobile = w < 600;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    if (this.spinning) {
      if (!this.hover) this.cam.yaw += Math.min(40, t - (this.last || t)) * 0.00013;
      this.last = t;
      this.drawSoon();
    }
    const { nodes, edges, points, hops } = this.layout;
    const small = nodes.length < 100,
      big = nodes.length > 3200;
    const { yaw, pitch, px, py, zoom } = this.cam;
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    const width = Math.max(135, w - (w < 600 ? 45 : 134)),
      height = Math.max(125, h - (h < 430 ? 104 : 154));
    const ratio = Math.min(1.48, Math.max(0.75, width / height));
    const ry = Math.min(width / ratio, height) * zoom * (this.focus ? 0.47 : 0.455),
      rx = ry * ratio;
    this.cx = w * 0.49;
    this.cy = h * 0.515 + Math.min(31, h * 0.045);
    this.rendered = [];
    const near = new Set(this.hover?.links.map((x) => x.other) || []);
    for (const v of nodes) {
      const p = points[v.i],
        x = p.x * cy + p.z * sy,
        z = p.z * cy - p.x * sy;
      const y = p.y * cp - z * sp;
      v.z = z * cp + p.y * sp;
      v.depth = 1 / (1 - v.z * 0.205);
      v.sx = this.cx + px + x * rx * v.depth;
      v.sy = this.cy + py + y * ry * v.depth;
      v.vis =
        (!this.group || this.group === v.group || v === this.focus) && (!this.hover || near.has(v) || this.hover === v);
      v.rr =
        (small ? Math.max(4, v.radius * 1.25) : big ? Math.min(4.4, v.radius * 0.65) : v.radius) *
        v.depth *
        Math.min(1.7, Math.pow(zoom, 0.38));
      if (hops && hops.get(v) === 1) v.rr = Math.max(v.rr, 4.4);
      if (this.focus === v) v.rr = 10;
      if (v.sx >= -20 && v.sx <= w + 20 && v.sy >= -20 && v.sy <= h + 20) this.rendered.push(v);
    }
    const dense = edges.length > nodes.length * 6;
    const alpha = big ? 0.09 : dense ? 0.075 : small ? 0.33 : 0.17;
    c.lineWidth = small ? 1 : 0.75;
    for (const e of edges) {
      const a = e.a,
        b = e.b;
      if ((a.sx < 0 && b.sx < 0) || (a.sx > w && b.sx > w) || (a.sy < 0 && b.sy < 0) || (a.sy > h && b.sy > h))
        continue;
      const hot = this.hover
        ? a === this.hover || b === this.hover
        : this.focus && (a === this.focus || b === this.focus);
      const muted = this.hover ? !hot : this.group && a.group !== this.group && b.group !== this.group;
      c.globalAlpha = hot
        ? 0.74
        : muted
          ? alpha * 0.13
          : Math.min(0.54, alpha * (a.depth + b.depth - 1) * (0.65 + Math.min(0.95, (e.raw.weight ?? 0.27) * 1.4)));
      c.strokeStyle = hot
        ? a === this.hover || a === this.focus
          ? b.color
          : a.color
        : a.group === b.group
          ? a.color
          : "#99adc9";
      c.lineWidth = hot ? 1.55 : small ? 0.95 : 0.77;
      c.beginPath();
      c.moveTo(a.sx, a.sy);
      c.lineTo(b.sx, b.sy);
      c.stroke();
      if (hot && e.directed && (!this.hover || this.hover.size < 90)) {
        const angle = Math.atan2(b.sy - a.sy, b.sx - a.sx);
        if (Math.hypot(a.sx - b.sx, a.sy - b.sy) > 38) {
          const x = b.sx - (b.rr + 3) * Math.cos(angle),
            y = b.sy - (b.rr + 3) * Math.sin(angle);
          c.beginPath();
          c.moveTo(x - 6 * Math.cos(angle + 0.45), y - 6 * Math.sin(angle + 0.45));
          c.lineTo(x, y);
          c.lineTo(x - 6 * Math.cos(angle - 0.45), y - 6 * Math.sin(angle - 0.45));
          c.stroke();
        }
      }
    }
    this.rendered.sort((a, b) => a.z - b.z);
    for (const v of this.rendered) {
      const r = v.rr,
        x = v.sx,
        y = v.sy,
        highlight = this.hover === v || this.focus === v;
      c.globalAlpha = highlight ? 1 : v.vis ? Math.min(1, 0.85 + v.z * 0.36) : 0.123;
      if (v.vis && (r > 2 || highlight)) {
        const size = r * 4.8;
        c.drawImage(this.glow(v.color), x - size, y - size, size * 2, size * 2);
      }
      c.fillStyle = v.color;
      c.beginPath();
      c.arc(x, y, r, 0, Math.PI * 2);
      c.fill();
      if (r >= 3.35 && v.vis) {
        c.fillStyle = "#ffffff9a";
        c.beginPath();
        c.arc(x - r * 0.2, y - r * 0.24, r * 0.45, 0, Math.PI * 2);
        c.fill();
      }
      if (highlight) {
        c.strokeStyle = "#f8fcff";
        c.lineWidth = 1.4;
        c.beginPath();
        c.arc(x, y, r + 4.2, 0, Math.PI * 2);
        c.stroke();
      }
    }
    c.globalAlpha = 1;
    this.names(w, h, small);
  }
  names(w, h, small) {
    const c = this.ctx,
      limit = this.mobile ? 6 : small ? 21 : 15;
    const reserved = [
      { x: 0, y: 0, w: w < 600 ? w : w * 0.5, h: this.focus ? 134 : 103 },
      { x: w - 214, y: 0, w: 214, h: 78 },
      { x: w - 74, y: h - 210, w: 74, h: 210 },
      { x: 0, y: h - 53, w: Math.min(w, 360), h: 53 },
    ];
    this.labels = [];
    const centres = small
      ? this.rendered.filter((v) => v.vis).map((v) => ({ x: v.sx - v.rr, y: v.sy - v.rr, w: v.rr * 2, h: v.rr * 2 }))
      : [];
    const set = this.focus
      ? [this.focus, ...this.ranked.filter((v) => this.layout.hops.get(v) === 1), ...this.ranked]
      : this.ranked;
    if (this.hover && this.labelsBefore) {
      this.labels.push(this.labelsBefore);
      reserved.push(this.labelsBefore);
    }
    const written = new Set(this.labels.map((b) => b.v.name));
    for (const v of set) {
      if (this.labels.length >= limit) break;
      if (written.has(v.name) || (!v.vis && v !== this.focus) || v.sx < 0 || v.sx > w || v.sy < 0 || v.sy > h) continue;
      if (!this.focus && !small && v.priority < 28 && !this.group && !this.hover) continue;
      const selected = v === this.focus;
      c.font = (selected ? "bold " : "") + (this.mobile ? "11px" : "12px") + " Arial, sans-serif";
      const label = cut(v.name, this.mobile ? 17 : 29),
        width = c.measureText(label).width + 15,
        height = 21;
      const gap = v.rr + 5;
      for (const [x, y] of [
        [v.sx + gap, v.sy - 10],
        [v.sx - width - gap, v.sy - 10],
        [v.sx - width / 2, v.sy + gap],
        [v.sx - width / 2, v.sy - gap - height],
      ]) {
        if (x < 3 || y < 3 || x + width > w - 3 || y + height > h - 3) continue;
        const pad = small ? 4 : this.mobile ? 12 : 22;
        if (!selected && centres.some((r) => r.x < x + width && r.x + r.w > x && r.y < y + height && r.y + r.h > y))
          continue;
        if (
          reserved.some(
            (r) => r.x < x + width + pad && r.x + r.w + pad > x && r.y < y + height + pad && r.y + r.h + pad > y,
          )
        )
          continue;
        const box = { x, y, w: width, h: height, v };
        this.labels.push(box);
        reserved.push(box);
        written.add(v.name);
        c.fillStyle = "#0b1424e6";
        c.strokeStyle = v.color + "70";
        c.lineWidth = 0.85;
        c.beginPath();
        c.roundRect(x, y, width, height, 5);
        c.fill();
        c.stroke();
        c.fillStyle = "#eef6ff";
        c.fillText(label, x + 7.5, y + 14.5);
        break;
      }
    }
  }
}
