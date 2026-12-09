// Lightbox: click (or Enter on) any image or clip to see it full screen, with its caption.
// Arrows step through the media of the same section. The map (pan/zoom) is not media here.
(function () {
  const OPENABLE = ".shot:not(.is-placeholder)";

  // A figure's caption as one line: its parts (title, prompt, tool call…) joined, the details dropdown left out.
  function capOf(fig) {
    const fc = fig && !fig.classList.contains("hero-media") ? fig.querySelector("figcaption") : null;
    if (!fc) return "";
    const parts = fc.children.length ? [...fc.children].filter((c) => !c.matches("details")).map((c) => c.innerText.trim()) : [fc.innerText.trim()];
    return parts.filter(Boolean).join(" · ");
  }

  // What one piece of media shows in the lightbox: [{src, video, caption}].
  function itemsOf(node) {
    const v = node.matches("video") ? node : node.querySelector("video");
    const img = node.querySelector("img");
    const caption = capOf(node.closest("figure")) || img?.alt || v?.getAttribute("aria-label") || "";
    return [v ? { video: v.currentSrc || v.src || v.querySelector("source")?.src, poster: v.poster, caption }
              : { src: img?.currentSrc || img?.src, caption }];
  }

  // Every openable piece of media in a section, in page order.
  function groupOf(node) {
    const scope = node.closest("section, header") || document;
    return [...scope.querySelectorAll(`${OPENABLE}, .hero-media.has-video video`)]
      .filter((n) => n.offsetParent !== null && (n.querySelector("img, video") || n.matches("video")));
  }

  const box = document.createElement("div");
  box.className = "lightbox";
  box.hidden = true;
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-label", "Media, full screen");
  box.innerHTML = `<button type="button" class="lb-close" aria-label="Close">×</button>
    <button type="button" class="lb-prev" aria-label="Previous">‹</button>
    <button type="button" class="lb-next" aria-label="Next">›</button>
    <figure class="lb-fig"><div class="lb-media"></div><figcaption class="lb-cap"></figcaption></figure>`;
  document.body.append(box);
  const stage = box.querySelector(".lb-media"), cap = box.querySelector(".lb-cap");
  let list = [], at = 0, opener = null;

  function show(i) {
    at = (i + list.length) % list.length;
    const it = list[at];
    stage.replaceChildren();
    if (it.video) {
      const v = Object.assign(document.createElement("video"),
        { src: it.video, muted: true, loop: true, autoplay: true, controls: true, playsInline: true });
      if (it.poster) v.poster = it.poster;
      stage.append(v);
      v.play().catch(() => {});
    } else {
      stage.append(Object.assign(document.createElement("img"), { src: it.src, alt: it.caption }));
    }
    cap.textContent = it.caption;
    box.classList.toggle("single", list.length < 2);
  }
  function open(node) {
    const group = groupOf(node);
    list = [];
    let start = 0;
    group.forEach((n) => {
      if (n === node) start = list.length;
      list.push(...itemsOf(n));
    });
    if (!list.length) return;
    opener = document.activeElement;
    box.hidden = false;
    document.documentElement.classList.add("lb-open");
    show(start);
    box.querySelector(".lb-close").focus();
  }
  function close() {
    box.hidden = true;
    stage.replaceChildren();
    document.documentElement.classList.remove("lb-open");
    opener?.focus?.();
  }

  // Make media focusable (also media added later).
  function prepare(root) {
    root.querySelectorAll?.(OPENABLE).forEach((n) => {
      if (n.hasAttribute("tabindex") || !n.querySelector("img, video")) return;
      n.tabIndex = 0;
      n.setAttribute("role", "button");
      n.setAttribute("aria-label", "Open full screen: " + (itemsOf(n)[0].caption || "media"));
    });
    const hv = document.querySelector(".hero-media.has-video video");
    if (hv && !hv.hasAttribute("tabindex")) { hv.tabIndex = 0; hv.setAttribute("role", "button"); }
  }
  prepare(document);
  new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => n.nodeType === 1 && prepare(n.parentElement || n))))
    .observe(document.body, { childList: true, subtree: true });

  const target = (e) => e.target.closest?.(`${OPENABLE}, .hero-media.has-video video`);
  document.addEventListener("click", (e) => {
    if (!box.hidden || e.target.closest(".lightbox")) return;
    const n = target(e);
    if (n) { e.preventDefault(); open(n); }
  });
  document.addEventListener("keydown", (e) => {
    if (!box.hidden) {
      if (e.key === "Escape") close();
      else if (e.key === "ArrowRight") show(at + 1);
      else if (e.key === "ArrowLeft") show(at - 1);
      else if (e.key === "Tab") {   // keep focus inside the dialog
        const f = [...box.querySelectorAll("button, video")].filter((x) => x.offsetParent !== null);
        const i = f.indexOf(document.activeElement);
        e.preventDefault();
        f[(i + (e.shiftKey ? -1 : 1) + f.length) % f.length]?.focus();
      }
      return;
    }
    if ((e.key === "Enter" || e.key === " ") && target(e) && e.target === target(e)) { e.preventDefault(); open(e.target); }
  });
  box.addEventListener("click", (e) => {
    if (e.target.closest(".lb-close")) close();
    else if (e.target.closest(".lb-prev")) show(at - 1);
    else if (e.target.closest(".lb-next")) show(at + 1);
    else if (!e.target.closest(".lb-media img, .lb-media video, .lb-cap")) close();   // click outside the media
  });
})();
