(function () {
  "use strict";
  const S = window.SITE || {};
  const el = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
    }
    kids.forEach((c) => c && n.append(c));
    return n;
  };

  // Renders come from site/shots.json via data/shots.js: Isaac Sim captures only. A shot with no
  // capture yet is left out of the page; open the page with ?draft to see each one as a marked
  // placeholder saying what it will show.
  const SHOTS = window.SITE_SHOTS || {};
  const DRAFT = new URLSearchParams(location.search).has("draft");
  document.documentElement.classList.toggle("draft", DRAFT);
  const has = (id) => !!(SHOTS[id] && (SHOTS[id].src || SHOTS[id].video));
  function shot(id, alt, cls) {
    const s = SHOTS[id] || { src: null, source: "missing", shows: id };
    if (!has(id) && !DRAFT) return null;
    const box = el("div", { class: "shot " + (cls || "") + (has(id) ? "" : " is-placeholder"), "data-shot": id });
    if (s.src) box.append(el("img", { src: s.src, alt: alt || s.shows, loading: "lazy" }));
    else if (!s.video) box.append(el("div", { class: "shot-missing" }, el("span", { text: s.shows })));
    if (!has(id)) box.append(el("span", { class: "shot-tag", text: "Placeholder · Isaac capture to come" }));
    return box;
  }
  // A clip: the shot, with its video playing muted and looped while on screen.
  const playing = new IntersectionObserver((entries) => entries.forEach((e) => {
    const v = e.target;
    if (e.isIntersecting) v.play().catch(() => {}); else v.pause();
  }), { threshold: 0.4 });
  function clip(id, alt, cls) {
    const c = SHOTS[id] || {};
    const media = shot(id, alt, cls);
    if (media && c.video) {
      const v = el("video", { muted: "", loop: "", playsinline: "", preload: "metadata", src: c.video, "aria-label": c.shows });
      if (c.src) v.setAttribute("poster", c.src);
      v.muted = true;
      media.querySelector("img")?.remove();
      media.prepend(v);
      playing.observe(v);
    }
    return media;
  }
  window.NBHDShot = shot;
  window.NBHDClip = clip;
  // A section with nothing to show (every capture still to come) is left out, with its menu entry.
  function hideIfEmpty(sectionId, container) {
    if (container.children.length || DRAFT) return;
    document.getElementById(sectionId)?.setAttribute("hidden", "");
    document.querySelector(`.menu a[href="#${sectionId}"]`)?.parentElement.setAttribute("hidden", "");
  }

  // Hero: the hero shot (site/shots.json), with the highlight clip over it once it can play.
  const heroStill = document.getElementById("hero-still");
  const heroShot = heroStill && shot("hero", heroStill.alt, "hero-still");
  if (heroStill) heroStill.replaceWith(heroShot || "");
  if (heroShot && SHOTS.hero?.credit) heroShot.append(el("span", { class: "shot-tag credit-tag", text: SHOTS.hero.credit }));   // a render other than Isaac says so
  // Started here, not by an autoplay attribute: without JS, or with reduced motion asked for, the still stays and the
  // clip is never downloaded.
  const heroVideo = document.getElementById("hero-video");
  if (heroVideo && heroShot) {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
    const credit = heroShot.querySelector(".credit-tag");
    const show = (on) => {
      heroShot.classList.toggle("has-video", on);
      if (credit) credit.textContent = on ? "Karma in Houdini, then Isaac Sim" : SHOTS.hero.credit;
    };
    const apply = () => {
      if (calm.matches) { playing.unobserve(heroVideo); heroVideo.remove(); show(false); return; }
      heroShot.querySelector("img").after(heroVideo);      // inside the shot, so a click opens the clip full screen
      heroVideo.muted = true;
      playing.observe(heroVideo);      // plays while on screen; if the browser refuses, the still stays
    };
    heroVideo.addEventListener("playing", () => show(true));
    apply();
    calm.addEventListener("change", apply);
  }

  // Presets gallery. Data: data/presets.js (presets/*.json via scripts/site/build_site_data.py).
  const grid = document.getElementById("preset-grid");
  const allPresets = window.SITE_PRESETS || [];
  const presets = allPresets.filter((p) => !p.omit);   // the grid shows a subset; the count says how many exist
  presets.forEach((p) => {
    // First clause as a sentence, without parenthetical asides.
    const lead = p.description.replace(/\s*\([^)]*\)/g, "").split(/(?<=[.:])\s/)[0].replace(/:$/, ".");
    const fig = el("figure", { class: "card" },
      shot(p.shot, `Preset ${p.title}: ${lead}`, "card-img") || "",
      el("figcaption", {}, el("b", { text: p.title }), el("span", { class: "meta", text: lead })));
    grid.append(fig);
  });
  const pc = document.getElementById("preset-count");
  if (pc) pc.textContent = allPresets.length;
  const ps = document.getElementById("preset-shown");
  if (ps) ps.textContent = presets.length < allPresets.length ? ` Here are ${presets.length} of them.` : "";

  // Scene agent: one Isaac Sim clip per demo prompt of the agent changing the running scene, captioned
  // with the prompt, the tool call it made and what to notice (from the clip's own record when filmed).
  // A prompt whose clip isn't in yet shows a "Filming" placeholder.
  const clipGrid = document.getElementById("clips");
  const inSlot = (slot) => Object.keys(SHOTS).filter((id) => SHOTS[id].slot === slot);   // clips or stills
  inSlot("agent").forEach((id) => {
    const c = SHOTS[id];
    const media = clip(id, `${c.prompt || ""} ${c.shows}`, "clip-media")
      || pending(id, "clip-media");
    clipGrid.append(el("figure", { class: "clip" + (c.video ? "" : " is-filming") }, media,
      el("figcaption", {}, c.prompt ? el("q", { text: c.prompt }) : null, c.tool ? el("code", { text: c.tool }) : null)));
  });

  // Security cameras: one camera's four outputs as a 2x2 panel, then plain camera clips.
  const sensor = document.getElementById("sensor-panel");
  const sp = SHOTS.sensor_panel;
  const spMedia = clip("sensor_panel", sp && sp.shows, "sensor-media");
  if (spMedia) {
    if (!sp.labels_burned) {
      const [d0, d1] = sp.depth_m || [];
      const depth = d0 != null ? `Depth, ${d0} to ${d1} m` : "Depth";
      spMedia.append(el("div", { class: "quad-labels", "aria-hidden": "true" },
        ...["Camera picture", "Class of every pixel", "A box per road user", depth].map((t) => el("span", { text: t }))));
    }
    sensor.append(el("figure", { class: "clip" }, spMedia, sp.caption ? el("figcaption", { text: sp.caption }) : null));
  }
  const secams = document.getElementById("secams");
  inSlot("security").forEach((id) => {
    const c = SHOTS[id];
    const media = clip(id, c.shows, "clip-media");
    if (media) secams.append(el("figure", { class: "clip" }, media, el("figcaption", { text: c.caption || "" })));
  });
  // A shot still being captured: a marked box with its own note (shots.json `placeholder`, default "Filming").
  function pending(id, cls) {
    return el("div", { class: `shot ${cls || ""} is-placeholder filming` },
      el("span", { class: "shot-tag", text: (SHOTS[id] && SHOTS[id].placeholder) || "Filming" }));
  }
  window.NBHDPending = pending;

  if (!sensor.children.length) sensor.parentElement.setAttribute("hidden", "");
  hideIfEmpty("security", secams.children.length ? secams : sensor);

  // Highlight the menu entry of the section in view.
  const links = [...document.querySelectorAll(".menu ul a")];
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const io = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (en.isIntersecting) { links.forEach((a) => a.classList.remove("active")); byId.get(en.target.id)?.classList.add("active"); }
    });
  }, { rootMargin: "-40% 0px -55% 0px" });
  byId.forEach((_, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
})();
