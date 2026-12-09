// Interactive plan of the neighborhood, with controls that change one setting at a time from the base
// (seed 7, mainline). Data: data/map_index.js and data/maps/<key>.js, one file per plan, loaded when
// picked (scripts/site/build_map_variants.py). Without them it falls back to data/map.js (the base only).
(function () {
  "use strict";
  const svg = document.getElementById("map-svg");
  const panel = document.getElementById("map-panel");
  if (!svg) return;
  const { draw, cone, mk, pts } = window.NBHDPlan;
  const IDX = window.SITE_MAP_INDEX;
  const STYLE = { stone_colonial: "Stone colonial", tudor_revival: "Tudor revival",
    clapboard_colonial: "Clapboard colonial", stone_ranch: "Stone ranch" };
  const WORDS = { culdesac: "cul-de-sac", street_front: "street-front" };
  const nice = (s) => (s == null || s === "" ? "none" : WORDS[s] || String(s).replace(/_/g, " "));
  const HINT = panel.innerHTML;

  // Plan files store outlines as whole-decimetre steps [x0, y0, dx, dy, ...]; unpack to [[x, y], ...].
  function unring(a) {
    const out = [];
    let x = 0, y = 0;
    for (let i = 0; i < a.length; i += 2) { x += a[i]; y += a[i + 1]; out.push([x / 10, y / 10]); }
    return out;
  }
  function unpack(M) {
    if (!M.packed) return M;
    M.ground.forEach((g) => (g.p = unring(g.p)));
    M.lots.forEach((l) => {
      l.p = unring(l.p);
      l.zones.forEach((z) => (z.p = unring(z.p)));
      if (l.house && l.house.fp) l.house.fp = unring(l.house.fp);
      if (l.place) l.place.fp = unring(l.place.fp);
    });
    M.packed = false;
    return M;
  }

  // Load one plan file with a <script> tag (fetch() is not allowed on file://).
  const loading = {};
  function load(key) {
    const have = window.NBHDMaps && window.NBHDMaps[key];
    if (have) return Promise.resolve(unpack(have));
    return (loading[key] = loading[key] || new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = `data/maps/${key}.js`;
      s.onload = () => (window.NBHDMaps && window.NBHDMaps[key] ? ok(unpack(window.NBHDMaps[key])) : fail(new Error(key)));
      s.onerror = () => { delete loading[key]; fail(new Error(key)); };
      document.head.append(s);
    }));
  }

  // --- drawing one plan ---------------------------------------------------------------------------
  let M = null, W = 0, D = 0, full = [0, 0, 0, 0], view = full;
  let lotEls = new Map(), gTrees, gCones, gCams, gAll, allDrawn = false, selected = null;
  const setView = (v) => { view = v; svg.setAttribute("viewBox", v.join(" ")); };
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  // The whole map, padded out to the viewport's own shape (so pan and zoom map pixels 1:1).
  function fitted() {
    const a = svg.clientWidth / Math.max(1, svg.clientHeight) || W / D;
    return W / D > a ? [-W / 2, -W / a / 2, W, W / a] : [-(D * a) / 2, -D / 2, D * a, D];
  }
  new ResizeObserver(() => { if (M) { const atFull = view === full; full = fitted(); if (atFull) setView(full); } }).observe(svg);

  function render(plan) {
    const keepLot = selected;
    M = plan; W = M.map.w; D = M.map.d;
    while (svg.firstChild) svg.firstChild.remove();
    const { groups } = draw(svg, M, ["ground", "zones", "roads", "houses", "trees"]);
    const root = groups.ground.parentNode;
    gTrees = groups.trees;
    gTrees.style.display = document.getElementById("map-trees").checked ? "" : "none";
    const gLots = mk("g", {}, root);
    gCones = mk("g", {}, root); gCams = mk("g", {}, root);
    gAll = mk("g", { style: "display:none" }, gCones); allDrawn = false;
    full = fitted();
    setView(full);   // every plan opens showing the whole map

    lotEls = new Map();
    M.lots.forEach((l) => {
      const name = l.house ? STYLE[l.house.style] || nice(l.house.style) : "no house";
      const el = mk("polygon", { class: "lot", points: pts(l.p), tabindex: "0", role: "button",
        "aria-label": `Lot ${l.id}, ${name}` }, gLots);
      mk("title", {}, el).textContent = `Lot ${l.id} · ${name}`;
      el.addEventListener("click", () => { if (!moved) select(l.id, true); });
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(l.id, true); } });
      lotEls.set(l.id, el);
    });
    const cams = M.lots.flatMap((l) => l.cameras);
    document.getElementById("map-allcams-n").textContent = cams.length;
    showAll(document.getElementById("map-allcams").checked);
    stats(cams);
    selected = null;
    if (keepLot != null && lotEls.has(keepLot)) select(keepLot, false);
    else panel.innerHTML = HINT;
  }

  function showAll(on) {
    if (on && !allDrawn) {
      M.lots.forEach((l) => l.cameras.forEach((c) => cone(c, gAll, c.covered ? "ok" : "miss")));
      allDrawn = true;
    }
    gAll.style.display = on ? "" : "none";
  }
  document.getElementById("map-allcams").addEventListener("change", (e) => showAll(e.target.checked));
  document.getElementById("map-trees").addEventListener("change", (e) => { gTrees.style.display = e.target.checked ? "" : "none"; });

  function select(id, zoom) {
    if (selected != null && lotEls.has(selected)) lotEls.get(selected).classList.remove("sel");
    selected = id;
    const l = M.lots.find((q) => q.id === id);
    lotEls.get(id).classList.add("sel");
    while (gCams.firstChild) gCams.firstChild.remove();
    [...gCones.querySelectorAll(":scope > .cone")].forEach((n) => n.remove());
    const cones = l.cameras.map((c) => cone(c, gCones, c.covered ? "ok" : "miss"));
    const dots = l.cameras.map((c, i) => {
      const d = mk("circle", { class: "cam", cx: c.pos[0], cy: c.pos[1], r: 0.9 }, gCams);
      mk("title", {}, d).textContent = `${c.name}: ${c.coverage}% of ${c.guards.join(" + ")} seen`;
      d.addEventListener("mouseenter", () => hot(i, true));
      d.addEventListener("mouseleave", () => hot(i, false));
      return d;
    });
    function hot(i, on) {
      dots[i].classList.toggle("hot", on);
      cones.forEach((c, j) => (c.style.opacity = on && j !== i ? 0.15 : ""));
      const row = panel.querySelectorAll(".camrow")[i];
      if (row) row.style.background = on ? "var(--band)" : "";
    }
    renderPanel(l, hot);
    if (zoom) {
      const xs = l.p.map((q) => q[0]), ys = l.p.map((q) => q[1]);
      const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
      const span = Math.max(90, 2.4 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)));
      const h = span * view[3] / view[2];
      setView([cx - span / 2, -cy - h / 2, span, h]);
    }
  }

  function renderPanel(l, hot) {
    const h = l.house, p = l.program || {}, hh = l.household || {};
    const row = (k, v) => `<dt>${k}</dt><dd>${v}</dd>`;
    let html = `<h3>Lot ${l.id}</h3><p class="sub">${nice(l.kind)} lot · ${Math.round(l.area)} m² · ${nice(M.blocks[l.block]?.pattern)} block</p>`;
    if (h) {
      html += `<dl>${row("House", `${STYLE[h.style] || nice(h.style)}, ${h.storeys} ${h.storeys > 1 ? "stories" : "story"}`)}${row("Size", `${h.w} × ${h.d} m, ${h.h} m tall`)}${row("Garage", nice(h.garage))}${row("Setback", h.setback + " m")}`;
    } else html += "<dl>" + row("House", "none");
    html += `${row("Frontage", nice(p.frontage))}${row("Drive", nice(p.drive))}${row("Walk", `${nice(p.walk_shape)}, ${nice(p.walk_surface)}`)}${row("Back", [p.patio && "patio", p.pool && "pool", p.back_boundary && nice(p.back_boundary)].filter(Boolean).join(", ") || "lawn")}`;
    if (hh.people != null) html += row("Household", `${hh.people} people, ${hh.cars} car${hh.cars === 1 ? "" : "s"} (${hh.cars_home} home)`);
    html += "</dl>";
    html += l.cameras.map((c) => `<div class="camrow" tabindex="0"><b>${c.name}</b> guards ${c.guards.join(" + ")}<br>
      <span class="sub">${c.coverage}% of ${Math.round(c.area)} m² seen · ${c.pos[2]} m up · ${Math.round(c.hfov)}° FOV</span>
      <div class="bar"><i style="width:${Math.min(100, c.coverage)}%;background:${c.covered ? "rgba(47,93,74,.7)" : "rgba(196,96,48,.7)"}"></i></div></div>`).join("");
    html += `<p class="sub" style="margin-top:12px">${l.cameras[0] ? l.cameras[0].sensor : ""}</p>`;
    panel.innerHTML = html;
    panel.querySelectorAll(".camrow").forEach((r, i) => {
      r.addEventListener("mouseenter", () => hot(i, true));
      r.addEventListener("mouseleave", () => hot(i, false));
      r.addEventListener("focus", () => hot(i, true));
      r.addEventListener("blur", () => hot(i, false));
    });
  }

  // Headline numbers, per plan.
  function stats(cams) {
    const el = document.getElementById("map-stats");
    if (!el) return;
    const ok = cams.filter((c) => c.covered).length;
    el.innerHTML = [[M.lots.length, "lots"], [M.counts.houses, "houses"], [cams.length, "cameras"],
      [cams.length ? Math.round((100 * ok) / cams.length) + "%" : "–", "cameras see ≥ half their area"], [M.trees.length, "trees"],
      [M.counts.parked_cars + M.counts.driving_cars, "cars"]]
      .map(([n, t]) => `<div><b>${n}</b>${t}</div>`).join("");
  }

  // Pan (drag) and zoom (wheel); double-click resets.
  let drag = null, moved = false;
  svg.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, v: view.slice() }; moved = false; });
  svg.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const s = view[2] / svg.clientWidth, dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { moved = true; svg.classList.add("dragging"); }
    if (moved) setView([drag.v[0] - dx * s, drag.v[1] - dy * s, drag.v[2], drag.v[3]]);
  });
  window.addEventListener("pointerup", () => { drag = null; svg.classList.remove("dragging"); });
  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = svg.getBoundingClientRect(), k = Math.exp(e.deltaY * 0.0015);
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    const w = Math.min(full[2], Math.max(30, view[2] * k)), h = w * view[3] / view[2];
    setView([view[0] + (view[2] - w) * fx, view[1] + (view[3] - h) * fy, w, h]);
  }, { passive: false });
  svg.addEventListener("dblclick", () => setView(full));
  const reset = document.createElement("button");
  reset.type = "button"; reset.textContent = "Reset view"; reset.className = "linkbtn";
  reset.addEventListener("click", () => setView(full));
  document.querySelector(".map-tools").prepend(reset);

  // --- controls: one setting changed at a time from the base ----------------------------------------
  // state = which control is off the base: {kind: "base" | "net" | "density" | "trees", ...}
  const ctl = document.getElementById("map-controls");
  const status = document.getElementById("map-status");
  const want = +new URLSearchParams(location.search).get("lot");   // deep link: ?lot=77#map

  function first(plan) {
    render(plan);
    if (want && lotEls.has(want)) select(want, true);
  }

  if (!IDX || !ctl) {   // no precomputed plans: the base from data/map.js only
    if (ctl) ctl.hidden = true;
    if (window.SITE_MAP) first(window.SITE_MAP);
    return;
  }
  const f1 = (v) => Number(v).toFixed(1);   // settings as they're written: 1.0, not 1
  const B = IDX.base_settings;
  const TDEF = IDX.trees.values.findIndex(([a, b]) => a === IDX.trees.default[0] && b === IDX.trees.default[1]);
  const base = () => ({ net: B.road_network, seed: B.seed, density: IDX.density.default, trees: TDEF });   // trees: index into values
  const state = base();

  const code = (txt) => { const c = document.createElement("code"); c.textContent = txt; return c; };
  const make = (tag, attrs) => Object.assign(document.createElement(tag), attrs);

  function keyOf(s) {
    if (s.density !== IDX.density.default) return IDX.density.keys[IDX.density.values.indexOf(s.density)];
    if (s.trees !== TDEF) return IDX.trees.keys[s.trees];
    return `net-${s.net}-${s.seed}`;
  }

  let seq = 0;
  function pick(next) {
    Object.assign(state, next);
    controls();
    const my = ++seq;
    ctl.classList.add("busy");
    load(keyOf(state)).then((plan) => { if (my === seq) { render(plan); ctl.classList.remove("busy"); } })
      .catch(() => { if (my === seq) { ctl.classList.remove("busy"); status.textContent = "That plan didn't load."; } });
  }

  // One parameter row: label (with the setting's real name) | control | value. A slider shows its
  // value while dragged and loads the plan when released.
  function slider(id, label, setting, n, at, show, onPick, ticks) {
    const lab = make("label", { htmlFor: id }); lab.append(label, code(setting));
    const input = make("input", { type: "range", id, min: 0, max: n - 1, step: 1, value: at });
    const out = make("output", { htmlFor: id, textContent: show(at) });
    input.addEventListener("input", () => (out.textContent = show(+input.value)));
    input.addEventListener("change", () => onPick(+input.value));
    const row = [lab, input, out];
    if (ticks) row.push(make("div", { className: "ticks", innerHTML: ticks.map((x) => `<span>${x}</span>`).join("") }), make("span"));
    return row;
  }

  function controls() {
    const s = state;
    const netLab = make("label", { htmlFor: "parm-net" }); netLab.append("Street type", code("road_network"));
    const sel = make("select", { id: "parm-net" });
    IDX.networks.forEach((n) => sel.append(make("option", { value: n.value, textContent: n.label, selected: n.value === s.net })));
    sel.addEventListener("change", () => pick({ ...base(), net: sel.value, seed: s.seed }));
    const DV = IDX.density.values, T = IDX.trees.values;
    ctl.replaceChildren(
      netLab, sel, make("output", { textContent: s.net }),
      ...slider("parm-seed", "Seed", "seed", IDX.seeds.length, IDX.seeds.indexOf(s.seed), (i) => String(IDX.seeds[i]),
        (i) => pick({ ...base(), net: s.net, seed: IDX.seeds[i] })),
      ...slider("parm-density", "Home density", "home_density", DV.length, DV.indexOf(s.density), (i) => f1(DV[i]),
        (i) => pick({ ...base(), density: DV[i] }), DV.map(f1)),
      ...slider("parm-trees", "Tree density", "street_tree_share / yard_trees_max", T.length, s.trees,
        (i) => `${f1(T[i][0])} / ${T[i][1]}`, (i) => pick({ ...base(), trees: i }), T.map(([a]) => f1(a))),   // ticks: street_tree_share
    );
    status.textContent = "";   // only says something if a plan fails to load
  }

  controls();
  load(IDX.base).then(first).catch(() => { if (window.SITE_MAP) first(window.SITE_MAP); });
})();
