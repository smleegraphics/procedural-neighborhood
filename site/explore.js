// Pipeline diagram. Data: data/content.js (each HDA's name, description and picture).
(function () {
  "use strict";
  const C = (window.SITE || {}).pipeline || [];
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const chain = document.getElementById("chain"), detail = document.getElementById("stage-detail");
  const tabs = C.map((h, i) => {
    if (i) chain.append(Object.assign(document.createElement("span"), { className: "arrow", textContent: "→", ariaHidden: "true" }));
    const b = document.createElement("button");
    b.type = "button"; b.role = "tab"; b.textContent = h.title;
    b.addEventListener("click", () => show(i));
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (d) { e.preventDefault(); const j = (i + d + C.length) % C.length; show(j); tabs[j].focus(); }
    });
    chain.append(b);
    return b;
  });

  function show(i) {
    const h = C[i];
    tabs.forEach((t, j) => { t.setAttribute("aria-selected", String(i === j)); t.tabIndex = i === j ? 0 : -1; });
    const TREE = "scene.usda\n ├─ layout.usdc\n ├─ homes.usdc\n ├─ dressing.usdc\n ├─ vegetation.usdc\n ├─ traffic.usdc\n ├─ pedestrians.usdc\n ├─ security.usdc\n ├─ environment.usda\n └─ surroundings.usdc\nmanifest.json";
    detail.innerHTML = `<div class="pic"></div><div>
      <p class="eyebrow">Stage ${i + 1} of ${C.length}</p>
      <h3>${esc(h.title)}</h3>
      <p>${esc(h.decides)}</p>
    </div>`;
    const pic = detail.querySelector(".pic");
    let media;
    if (h.plot && window.SITE_MAP) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", `Plan of seed 7 after ${h.title}`);
      window.NBHDPlan.draw(svg, window.SITE_MAP, h.plot, h.view);
      pic.classList.add("plot");
      pic.append(svg);
    } else if (h.shot && (media = window.NBHDShot(h.shot, `${h.title} result`))) {
      if (h.credit) media.append(Object.assign(document.createElement("span"), { className: "shot-tag", textContent: h.credit }));
      pic.append(media);
    } else if (h.tree) {
      pic.classList.add("none");
      pic.textContent = TREE;
    } else {
      pic.remove();   // nothing to show for this stage: no picture rather than another stage's
    }
  }
  if (C.length) show(0);

})();
