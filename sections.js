// Hurdles, What's next and the Run it copy buttons. Data: data/hurdles.js, data/content.js.
(function () {
  "use strict";
  const S = window.SITE || {};
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const $ = (id) => document.getElementById(id);

  // The main hurdles: one row per story, picture and text alternating sides (site/hurdles.json). Only **bold** is markup.
  const md = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  const TREE = "scene.usda\n ├─ layout.usdc\n ├─ homes.usdc\n ├─ dressing.usdc\n ├─ vegetation.usdc\n ├─ traffic.usdc\n ├─ pedestrians.usdc\n ├─ security.usdc\n ├─ environment.usda\n └─ surroundings.usdc";
  const link = (x) => x.url ? `<a href="${esc(x.url)}">${esc(x.text)}</a>` : esc(x.text);
  $("hurdles").innerHTML = (window.SITE_HURDLES || []).map((h) => {
    const pic = h.img ? `<div class="shot"><img src="${esc(h.img)}" alt="${esc(h.alt || "")}" loading="lazy"></div>`
      : h.tree ? `<pre class="layer-tree" aria-label="USD layers">${esc(TREE)}</pre>` : "";
    const src = h.sources ? `<details class="sources"><summary>Sources</summary><ul>${h.sources.map((x) =>
      `<li>${x.for ? `<span>${esc(x.for)}</span>` : ""}${link(x)}</li>`).join("")}</ul></details>` : "";
    return `<article class="hurdle-row"><figure>${pic}${h.caption ? `<figcaption>${esc(h.caption)}</figcaption>` : ""}</figure>
      <div><h4>${esc(h.title)}</h4><p>${md(h.p)}</p>${src}</div></article>`;
  }).join("");

  // Assets: one card per category (data/content.js). A missing picture shows a placeholder until its render lands;
  // an optional card (People) is left out instead.
  const grid = $("asset-grid");
  if (grid) {
    grid.innerHTML = (S.assets || []).map((a) => {
      const credits = a.credits ? `<details class="sources"><summary>Credits</summary><ul>${a.credits.map((c) =>
        `<li>${link(c)}${c.url.includes("sketchfab") ? ` (<a href="${esc(S.ccby)}">CC BY 4.0</a>)` : ""}</li>`).join("")}</ul></details>` : "";
      return `<article class="asset${a.wide ? " wide" : ""}" data-id="${esc(a.id)}"${a.optional ? " data-optional" : ""}>
        <figure><div class="shot"><img src="img/assets/${esc(a.id)}.jpg" alt="${esc(a.alt)}" loading="lazy"></div></figure>
        <div><h4>${esc(a.title)}</h4><p>${esc(a.p)}</p><p class="asset-src">${esc(a.source)}</p>${credits}</div></article>`;
    }).join("");
    // A half-width card left alone in its row (an odd run before a wide card, or the last card) spans the row,
    // picture beside text, so the grid has no hole. Re-run when a card is dropped.
    const pair = () => {
      let run = [];
      const close = () => { if (run.length % 2) run[run.length - 1].classList.add("solo"); run = []; };
      grid.querySelectorAll(".asset").forEach((c) => { c.classList.remove("solo"); if (c.classList.contains("wide")) close(); else run.push(c); });
      close();
    };
    pair();
    grid.querySelectorAll(".asset img").forEach((img) => img.addEventListener("error", () => {
      const card = img.closest(".asset");
      if (card.hasAttribute("data-optional")) { card.remove(); pair(); return; }
      const ph = Object.assign(document.createElement("div"), { className: "shot is-placeholder" });
      ph.append(Object.assign(document.createElement("span"), { className: "shot-tag", textContent: "Render coming" }));
      img.parentElement.replaceWith(ph);
    }, { once: true }));
  }

  // What's next: a short grouped list, one line per item (data/content.js).
  $("next").innerHTML = (S.next || []).map(([group, items]) => `<div><h3>${esc(group)}</h3><ul>${items.map(([t, p]) =>
    `<li><b>${esc(t)}.</b> ${esc(p)}</li>`).join("")}</ul></div>`).join("");

  // Run it: a Copy button on each command block. Copies the commands without prompts or comments;
  // the Clipboard API where the page is a secure context (http://localhost), a hidden textarea on file://.
  document.querySelectorAll("pre.cmd").forEach((pre) => {
    const b = Object.assign(document.createElement("button"), { type: "button", className: "copy", textContent: "Copy" });
    b.setAttribute("aria-label", "Copy these commands");
    b.addEventListener("click", async () => {
      const text = pre.querySelector("code").textContent.split("\n")
        .map((l) => l.replace(/^\s*\$\s+/, "").replace(/\s+#.*$/, "")).filter((l) => l.trim() && !/^\s*#/.test(l)).join("\n");
      let ok = false;
      try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); ok = true; } } catch (e) { ok = false; }
      if (!ok) {
        const ta = Object.assign(document.createElement("textarea"), { value: text });
        ta.setAttribute("readonly", ""); ta.style.cssText = "position:fixed;top:-1000px;opacity:0";
        document.body.append(ta); ta.select();
        try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
        ta.remove();
      }
      b.textContent = ok ? "Copied" : "Press ⌘C";
      setTimeout(() => { b.textContent = "Copy"; }, 1500);
    });
    const wrap = Object.assign(document.createElement("div"), { className: "cmd-wrap" });   // the button stays put while the block scrolls
    pre.replaceWith(wrap);
    wrap.append(pre, b);
  });
})();
