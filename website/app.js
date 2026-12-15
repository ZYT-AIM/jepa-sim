(() => {
  "use strict";
  const $ = (selector) => document.querySelector(selector);
  // Reveal content once as it enters the viewport, with a small group stagger.
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  const revealGroups = [
    ".intro-grid", ".principles", ".section-heading", ".method-notes",
    ".feature-comparison", ".demo-intro", ".results-heading", ".resource-grid"
  ];
  const revealItems = new Set();
  revealGroups.forEach((selector) => document.querySelectorAll(selector).forEach((group) => {
    Array.from(group.children).forEach((item, index) => {
      item.style.setProperty("--reveal-delay", Math.min(index, 3) * 90 + "ms");
      revealItems.add(item);
    });
  }));
  document.querySelectorAll(".architecture-figure, .demo-viewer, .demo-note, .benchmark, .scope-note")
    .forEach((item) => revealItems.add(item));
  if ("IntersectionObserver" in window && !motionPreference.matches) {
    const revealObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-revealed");
        revealObserver.unobserve(entry.target);
      });
    }, { threshold: 0, rootMargin: "0px 0px -48px 0px" });
    revealItems.forEach((item) => {
      item.classList.add("scroll-reveal");
      revealObserver.observe(item);
    });
    // Keyboard focus must never land inside visually hidden content.
    document.addEventListener("focusin", (event) => {
      const item = event.target.closest(".scroll-reveal");
      if (item) item.classList.add("is-revealed");
    });
    motionPreference.addEventListener("change", (event) => {
      if (!event.matches) return;
      revealObserver.disconnect();
      revealItems.forEach((item) => item.classList.add("is-revealed"));
    });
  }
  const heroPlayback = $("#hero-playback");
  const heroProcess = $(".hero-process");
  const processButtons = Array.from($(".process-steps").querySelectorAll("button"));
  const processStages = [
    { name: "observe", start: 0, seek: 0, title: "Initialize from real images", description: "Real features warm up the history." },
    { name: "predict", start: 2.5, seek: 3.15, title: "Predict in feature space", description: "Motion and layout condition the prediction." },
    { name: "execute", start: 5.5, seek: 6.15, title: "Execute the action", description: "Execute, then predict the next observation." }
  ];
  const latentGrid = $(".latent-grid");
  for (let i = 0; i < 24; i++) {
    const cell = document.createElement("span");
    cell.style.setProperty("--i", i);
    latentGrid.append(cell);
  }
  function syncHeroStage(time) {
    const stage = time < processStages[1].start ? 0 : time < processStages[2].start ? 1 : 2;
    const current = processStages[stage];
    if (heroProcess.dataset.stage !== current.name) {
      heroProcess.dataset.stage = current.name;
      processButtons.forEach((button, i) => {
        button.classList.toggle("active", i === stage);
        button.setAttribute("aria-pressed", String(i === stage));
      });
      $("#process-title").textContent = current.title;
      $("#process-description").textContent = current.description;
    }
    $("#process-progress").style.width = ((time / 9.5) * 100) + "%";
  }
  let heroRequest;
  let elapsed = 0, last = 0, running = !motionPreference.matches;
  function heroFrame(now) {
    if (running && last) elapsed = (elapsed + Math.min(now-last,100)/1000) % 9.5;
    last = now;
    syncHeroStage(elapsed);
    window.drawRoad($("#scene"), elapsed, 0, 10, 0, heroProcess.dataset.stage);
    if (running) heroRequest = requestAnimationFrame(heroFrame);
  }
  function playback(on) {
    cancelAnimationFrame(heroRequest);
    running = on;
    heroProcess.classList.toggle("paused", !on);
    heroPlayback.textContent = on ? "Pause illustration" : "Play illustration";
    last = 0;
    if (on) heroRequest = requestAnimationFrame(heroFrame);
    else heroFrame(0);
  }
  processButtons.forEach((button,i) => button.onclick = () => {
    elapsed = processStages[i].seek;
    syncHeroStage(elapsed);
    if (!running) heroFrame(0);
  });
  heroPlayback.onclick = () => playback(!running);
  motionPreference.addEventListener("change", e => { if (e.matches) playback(false); });
  window.addEventListener("DOMContentLoaded", () => playback(running));
  const menuButton = $(".menu-toggle");
  const menu = $("#mobile-menu");
  function closeMenu() {
    menu.hidden = true;
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.setAttribute("aria-label", "Open navigation");
  }
  menuButton.addEventListener("click", () => {
    const open = menu.hidden;
    menu.hidden = !open;
    menuButton.setAttribute("aria-expanded", String(open));
    menuButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  });
  menu.querySelectorAll("a").forEach((link) => link.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeMenu(); });
  document.addEventListener("click", (event) => { if (!event.target.closest(".site-header")) closeMenu(); });
  window.matchMedia("(min-width: 801px)").addEventListener("change", (event) => { if (event.matches) closeMenu(); });

  const navLinks = Array.from(document.querySelectorAll(".section-nav a"));
  const sections = Array.from(document.querySelectorAll("main>section[id]:not(#top)"));
  let navFrame = null;
  function syncSectionNav() {
    navFrame = null;
    const active = sections.filter((section) => section.getBoundingClientRect().top <= innerHeight * .36).pop();
    navLinks.forEach((link) => {
      const selected = !!active && link.hash === "#" + active.id;
      link.classList.toggle("active", selected);
      if (selected) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", () => {
    if (navFrame === null) navFrame = requestAnimationFrame(syncSectionNav);
  }, {passive:true});
  window.addEventListener("resize", syncSectionNav);
  syncSectionNav();

  const dialog = $("#figure-dialog");
  document.querySelectorAll(".figure-button").forEach((figureButton) => figureButton.addEventListener("click", (event) => {
    const button = event.currentTarget;
    $("#expanded-figure").src = button.dataset.image;
    $("#expanded-figure").alt = button.dataset.caption;
    $("#figure-caption").textContent = button.dataset.caption;
    $(".dialog-header > span").textContent = button.dataset.title || "Model architecture";
    $("#figure-original").href = button.dataset.image;
    dialog.showModal();
    document.body.style.overflow = "hidden";
  }));
  $("#close-figure").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { document.body.style.overflow = ""; });
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });

})();
