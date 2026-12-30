// Draws a plan (data/map.js, or one of data/maps/) into an SVG, layer by layer. Used by the interactive map
// and by the pipeline's per-stage plan plots, so both draw the same way.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const SURF = { lawn: "#b9cf9c", grass: "#c2d3a6", verge_grass: "#b4c995", mulch: "#9c7d5f", concrete: "#dcd8cf",
    granite: "#bdb8ad", asphalt: "#7d7a75", bluestone: "#8f9aa3", brick: "#b97b62", flagstone: "#a99f8c",
    gravel: "#cfc5ae", pavers: "#b8a48a", water: "#86c0dc" };
  const mk = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const pts = (p) => p.map((q) => q[0] + "," + q[1]).join(" ");

  // A camera's view cone in plan: from the lens, along its aim, ±hfov/2, out to `reach` metres.
  function cone(c, parent, cls, reach = 14) {
    const a = Math.atan2(c.target[1] - c.pos[1], c.target[0] - c.pos[0]);
    const h = (c.hfov * Math.PI) / 360, n = 16, p = [[c.pos[0], c.pos[1]]];
    for (let i = 0; i <= n; i++) {
      const t = a - h + (2 * h * i) / n;
      p.push([c.pos[0] + reach * Math.cos(t), c.pos[1] + reach * Math.sin(t)]);
    }
    return mk("polygon", { class: "cone " + cls, points: pts(p) }, parent);
  }

  // Layers, bottom to top. `draw` makes one <g> per requested layer, in this order.
  const LAYERS = {
    ground: (M, g) => M.ground.forEach((x) => mk("polygon", { points: pts(x.p), fill: SURF[x.k] || "#c8d3b5" }, g)),
    blocks: (M, g) => M.lots.forEach((l) => mk("polygon", { points: pts(l.p), fill: "#c9d5b4" }, g)),
    zones: (M, g) => M.lots.forEach((l) => l.zones.forEach((z) => mk("polygon", { points: pts(z.p), fill: SURF[z.k] || "#c8d3b5" }, g))),
    roads: (M, g) => {
      M.roads.forEach((r) => mk(r.closed ? "polygon" : "polyline", { class: "road", points: pts(r.pts), "stroke-width": r.w }, g));
      M.bulbs.forEach((b) => mk("circle", { cx: b[0], cy: b[1], r: M.bulb_r, fill: "#77746e" }, g));
    },
    lotlines: (M, g) => M.lots.forEach((l) => mk("polygon", { class: "lotline", points: pts(l.p) }, g)),
    placement: (M, g) => M.lots.forEach((l) => {
      if (!l.place) return;
      mk("polygon", { class: "placefp", points: pts(l.place.fp) }, g);
      if (l.place.drive.length > 1) mk("polyline", { class: "placedrive", points: pts(l.place.drive) }, g);
    }),
    houses: (M, g) => M.lots.forEach((l) => { if (l.house && l.house.fp) mk("polygon", { class: "house", points: pts(l.house.fp) }, g); }),
    trees: (M, g) => M.trees.forEach((t) => mk("circle", { class: "tree", cx: t[0], cy: t[1], r: t[2] }, g)),
    agents: (M, g) => (M.agents || []).forEach(([x, y, hd, k]) => {
      if (k[0] === "p") mk("circle", { class: "person", cx: x, cy: y, r: 0.6 }, g);
      else mk("rect", { class: k === "cd" ? "car moving" : "car", x: -2.3, y: -0.95, width: 4.6, height: 1.9, rx: 0.4,
        transform: `translate(${x} ${y}) rotate(${hd})` }, g);
    }),
    cameras: (M, g) => M.lots.forEach((l) => l.cameras.forEach((c) => cone(c, g, c.covered ? "ok" : "miss", 9))),
  };

  // Draw `layers` into `svg` (world Z-up metres; SVG y is flipped once in a root group).
  // view: [x, y, w, h] in world metres (x, y = lower-left), default the whole map.
  function draw(svg, M, layers, view) {
    const W = M.map.w, D = M.map.d;
    const v = view || [-W / 2, -D / 2, W, D];
    svg.setAttribute("viewBox", [v[0], -(v[1] + v[3]), v[2], v[3]].join(" "));
    svg.setAttribute("preserveAspectRatio", "xMidYMid slice");
    const root = mk("g", { transform: "scale(1,-1)" }, svg);
    mk("rect", { x: -W / 2, y: -D / 2, width: W, height: D, fill: "#d3dcc2" }, root);
    const groups = {};
    layers.forEach((name) => { groups[name] = mk("g", { "data-layer": name }, root); LAYERS[name](M, groups[name]); });
    return { root, groups };
  }

  window.NBHDPlan = { draw, cone, mk, pts };
})();
