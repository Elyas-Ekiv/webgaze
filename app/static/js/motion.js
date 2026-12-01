/* WebGaze motion layer.
   Everything here is progressive: without GSAP, or with reduced motion, the page
   is fully usable and this file only removes the intro curtain.
   app.js talks to it through `window.WGMotion` and `wg:*` document events. */
(() => {
  "use strict";

  const doc = document;
  const root = doc.documentElement;
  const gsap = window.gsap;
  const ScrollTrigger = window.ScrollTrigger;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fine = matchMedia("(hover: hover) and (pointer: fine)").matches;

  const $ = (selector, scope = doc) => scope.querySelector(selector);
  const $$ = (selector, scope = doc) => [...scope.querySelectorAll(selector)];
  const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
  const emit = (name, detail) => doc.dispatchEvent(new CustomEvent(`wg:${name}`, { detail }));

  const api = (window.WGMotion = {
    enabled: false,
    scrollTo(target) {
      const behavior = reduce ? "auto" : "smooth";
      if (typeof target === "number") window.scrollTo({ top: target, behavior });
      else if (target) target.scrollIntoView({ behavior, block: "start" });
    },
    transition(_container, mutate) {
      mutate();
    },
  });

  // The hero is sticky, so a native jump to #top would not move the page.
  doc.addEventListener("click", (event) => {
    const link = event.target instanceof Element ? event.target.closest('a[href^="#"]') : null;
    if (!link) return;
    const id = link.getAttribute("href").slice(1);
    if (id === "top") {
      event.preventDefault();
      api.scrollTo(0);
    } else if (api.enabled) {
      const target = doc.getElementById(id);
      if (!target) return;
      event.preventDefault();
      api.scrollTo(target);
    }
  });

  const lids = $(".lids");
  const lidsLine = $(".lids-line");
  if (!gsap || !ScrollTrigger || reduce) {
    if (lids) lids.remove();
    if (lidsLine) lidsLine.remove();
    root.classList.add("no-motion");
    emit("intro-done");
    return;
  }

  gsap.registerPlugin(ScrollTrigger);
  gsap.defaults({ ease: "power3.out", duration: 0.8 });
  root.classList.add("motion");
  if (fine) root.classList.add("fine");
  api.enabled = true;

  /* ---------- Smooth scroll ---------- */

  let lenis = null;
  if (fine && typeof window.Lenis === "function") {
    lenis = new window.Lenis({ lerp: 0.11, autoRaf: false });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((time) => lenis.raf(time * 1000));
    gsap.ticker.lagSmoothing(0);
    api.smooth = true;
    api.scrollTo = (target) => {
      if (typeof target === "number") {
        lenis.scrollTo(target, { duration: 1.4 });
        return;
      }
      if (!target) return;
      const offset = -(parseFloat(getComputedStyle(target).scrollMarginTop) || 0);
      lenis.scrollTo(target, { offset, duration: 1.3, easing: (t) => 1 - Math.pow(1 - t, 4) });
    };
  }

  // Refreshing moves the scroll position to measure, which would cut a
  // scripted scroll short, so layout changes wait until the page is at rest.
  let lastScrollAt = 0;
  let refreshTimer = 0;
  window.addEventListener("scroll", () => (lastScrollAt = performance.now()), { passive: true });
  function refreshWhenIdle() {
    window.clearTimeout(refreshTimer);
    refreshTimer = window.setTimeout(() => {
      if (performance.now() - lastScrollAt < 180) refreshWhenIdle();
      else ScrollTrigger.refresh();
    }, 220);
  }

  /* ---------- Primitives ---------- */

  // Entrances are CSS transitions switched on by one observer, so content
  // rendered later (results) can join without new scroll listeners.
  const revealObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("is-inview");
        revealObserver.unobserve(entry.target);
      }
    },
    { threshold: 0.12, rootMargin: "0px 0px -6% 0px" }
  );

  function observeReveals(scope = doc) {
    $$("[data-reveal]", scope).forEach((el) => {
      if (!el.classList.contains("is-inview")) revealObserver.observe(el);
    });
  }

  function replayReveals(scope) {
    const items = $$("[data-reveal]", scope);
    scope.classList.add("reveal-reset");
    items.forEach((el) => {
      revealObserver.unobserve(el);
      el.classList.remove("is-inview");
    });
    void scope.offsetHeight;
    scope.classList.remove("reveal-reset");
    items.forEach((el) => revealObserver.observe(el));
  }

  function bindMagnetic(el) {
    const strength = Number(el.dataset.magnetic) || 0.3;
    el.addEventListener("pointermove", (event) => {
      if (el.disabled) return;
      const r = el.getBoundingClientRect();
      gsap.to(el, {
        x: (event.clientX - (r.left + r.width / 2)) * strength,
        y: (event.clientY - (r.top + r.height / 2)) * strength,
        duration: 0.5,
        overwrite: "auto",
      });
    });
    el.addEventListener("pointerleave", () => {
      gsap.to(el, { x: 0, y: 0, duration: 1, ease: "elastic.out(1, 0.4)", overwrite: "auto" });
    });
  }

  const tilted = new WeakSet();
  function bindTilt(el, max = 8) {
    if (!fine || tilted.has(el)) return;
    tilted.add(el);
    gsap.set(el, { transformPerspective: 900 });
    el.addEventListener("pointermove", (event) => {
      const r = el.getBoundingClientRect();
      const nx = (event.clientX - r.left) / r.width - 0.5;
      const ny = (event.clientY - r.top) / r.height - 0.5;
      gsap.to(el, {
        rotationY: nx * max * 2,
        rotationX: -ny * max * 2,
        y: -6,
        duration: 0.5,
        overwrite: "auto",
      });
    });
    el.addEventListener("pointerleave", () => {
      gsap.to(el, {
        rotationX: 0,
        rotationY: 0,
        y: 0,
        duration: 1.1,
        ease: "elastic.out(1, 0.45)",
        overwrite: "auto",
      });
    });
  }

  function initLiquid() {
    $$(".btn").forEach((btn) => {
      const place = (event) => {
        const r = btn.getBoundingClientRect();
        btn.style.setProperty("--fx", `${event.clientX - r.left}px`);
        btn.style.setProperty("--fy", `${event.clientY - r.top}px`);
      };
      btn.addEventListener("pointerenter", place);
      btn.addEventListener("pointerleave", place);
    });
  }

  function initGlow() {
    let x = 0;
    let y = 0;
    let target = null;
    let queued = false;
    const apply = () => {
      queued = false;
      let el = target instanceof Element ? target.closest(".glow") : null;
      for (let depth = 0; el && depth < 3; depth++) {
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${x - r.left}px`);
        el.style.setProperty("--my", `${y - r.top}px`);
        el = el.parentElement ? el.parentElement.closest(".glow") : null;
      }
    };
    doc.addEventListener(
      "pointermove",
      (event) => {
        x = event.clientX;
        y = event.clientY;
        target = event.target;
        if (!queued) {
          queued = true;
          requestAnimationFrame(apply);
        }
      },
      { passive: true }
    );
  }

  function initRing() {
    const ring = $(".gaze-ring");
    if (!ring) return;
    const label = $(".gaze-ring-label", ring);
    const xTo = gsap.quickTo(ring, "x", { duration: 0.5, ease: "power3" });
    const yTo = gsap.quickTo(ring, "y", { duration: 0.5, ease: "power3" });
    let placed = false;
    window.addEventListener(
      "pointermove",
      (event) => {
        if (event.pointerType !== "mouse") return;
        if (!placed) {
          placed = true;
          gsap.set(ring, { x: event.clientX, y: event.clientY });
        }
        xTo(event.clientX);
        yTo(event.clientY);
        ring.classList.add("is-on");
      },
      { passive: true }
    );
    doc.addEventListener(
      "pointerover",
      (event) => {
        const el = event.target instanceof Element ? event.target : null;
        const labelled = el ? el.closest("[data-cursor]") : null;
        if (labelled) {
          ring.dataset.state = "label";
          label.textContent = labelled.dataset.cursor;
          return;
        }
        const interactive = el ? el.closest("a, button, summary, label, input, [role='button']") : null;
        ring.dataset.state = interactive ? "link" : "";
      },
      { passive: true }
    );
    doc.addEventListener("pointerdown", () => ring.classList.add("is-down"));
    doc.addEventListener("pointerup", () => ring.classList.remove("is-down"));
    root.addEventListener("pointerleave", () => ring.classList.remove("is-on"));
  }

  // Pupils follow the pointer, or the hero's simulated gaze when the pointer rests.
  function initEyes() {
    const eyes = $$(".eye")
      .map((el) => ({ el, pupil: $(".pupil", el) }))
      .filter((eye) => eye.pupil);
    let px = window.innerWidth / 2;
    let py = window.innerHeight * 0.4;
    let lastPointer = -Infinity;
    let dirty = true;
    window.addEventListener(
      "pointermove",
      (event) => {
        px = event.clientX;
        py = event.clientY;
        lastPointer = performance.now();
        dirty = true;
      },
      { passive: true }
    );
    doc.addEventListener("wg:gaze", (event) => {
      if (performance.now() - lastPointer < 1800) return;
      px = event.detail.x;
      py = event.detail.y;
      dirty = true;
    });
    window.addEventListener("scroll", () => (dirty = true), { passive: true });
    gsap.ticker.add(() => {
      if (!dirty) return;
      dirty = false;
      for (const { el, pupil } of eyes) {
        const r = el.getBoundingClientRect();
        if (!r.width || r.bottom < -40 || r.top > window.innerHeight + 40) continue;
        const dx = px - (r.left + r.width / 2);
        const dy = py - (r.top + r.height / 2);
        const dist = Math.hypot(dx, dy) || 1;
        const reach = Math.min(1, dist / 160) * r.width * 0.24;
        pupil.style.translate = `${(dx / dist) * reach}px ${(dy / dist) * reach}px`;
      }
    });
  }

  function initStickers() {
    const hero = $(".hero");
    $$("[data-drag]").forEach((el) => {
      let drag = null;
      el.addEventListener("pointerdown", (event) => {
        const r = el.getBoundingClientRect();
        const bounds = hero.getBoundingClientRect();
        const ox = Number(gsap.getProperty(el, "x")) || 0;
        const oy = Number(gsap.getProperty(el, "y")) || 0;
        drag = {
          sx: event.clientX,
          sy: event.clientY,
          ox,
          oy,
          lastX: event.clientX,
          minX: ox + bounds.left - r.left,
          maxX: ox + bounds.right - r.right,
          minY: oy + bounds.top - r.top,
          maxY: oy + bounds.bottom - r.bottom,
        };
        el.setPointerCapture(event.pointerId);
        gsap.to(el, { scale: 1.12, duration: 0.3, overwrite: "auto" });
        event.preventDefault();
      });
      el.addEventListener("pointermove", (event) => {
        if (!drag) return;
        const swing = clamp((event.clientX - drag.lastX) * 1.6, -24, 24);
        drag.lastX = event.clientX;
        gsap.set(el, {
          x: clamp(drag.ox + event.clientX - drag.sx, drag.minX, drag.maxX),
          y: clamp(drag.oy + event.clientY - drag.sy, drag.minY, drag.maxY),
        });
        gsap.to(el, { rotation: swing, duration: 0.3, overwrite: "auto" });
      });
      const release = () => {
        if (!drag) return;
        drag = null;
        gsap.to(el, { scale: 1, rotation: 0, duration: 1.1, ease: "elastic.out(1, 0.4)", overwrite: "auto" });
      };
      el.addEventListener("pointerup", release);
      el.addEventListener("pointercancel", release);
    });
  }

  // The band drifts on its own and takes speed, direction and skew from the scroll.
  function initMarquee() {
    const track = $(".marquee-track");
    if (!track) return;
    track.style.animation = "none";
    const setX = gsap.quickSetter(track, "x", "px");
    const setSkew = gsap.quickSetter(track, "skewX", "deg");
    let half = track.scrollWidth / 2;
    let x = 0;
    let skew = 0;
    let lastY = window.scrollY;
    let inView = true;
    new ResizeObserver(() => (half = track.scrollWidth / 2)).observe(track);
    new IntersectionObserver(([entry]) => (inView = entry.isIntersecting)).observe(track.parentElement);
    gsap.ticker.add((_time, delta) => {
      const y = window.scrollY;
      const velocity = y - lastY;
      lastY = y;
      if (!inView || !half) return;
      x -= 1.1 * (delta / 16.67) + velocity * 0.45;
      x %= half;
      if (x > 0) x -= half;
      skew += (clamp(velocity * 0.35, -12, 12) - skew) * 0.12;
      setX(x);
      setSkew(skew);
    });
  }

  /* ---------- Intro ---------- */

  const introWords = $$(".hero-title .wi");
  const introSoft = ".brand, .pitch, .hero-cta, .hud, .hud-hint, .scroll-cue";
  gsap.set(introWords, { yPercent: 122, rotation: 6 });
  gsap.set(".nav > *", { y: -96 });
  gsap.set(introSoft, { autoAlpha: 0, y: 26 });
  gsap.set(".sticker", { scale: 0, rotation: () => gsap.utils.random(-50, 50) });
  gsap.set(".eyes-glyph .eye", { scale: 0 });

  function playIntro() {
    const tl = gsap.timeline({
      defaults: { ease: "expo.out" },
      onComplete() {
        root.classList.add("intro-done");
        emit("intro-done");
      },
    });
    let opening = false;
    if (lids && getComputedStyle(lids).visibility !== "hidden") {
      opening = true;
      lids.style.animation = "none";
      if (lidsLine) lidsLine.style.animation = "none";
      // A line of heat, a slit, a blink, then the eye opens on the page.
      tl.to(lidsLine, { scaleX: 1, duration: 0.4, ease: "power3.inOut" })
        .to(lids, { "--ry": "7%", duration: 0.4, ease: "power2.out" })
        .to(lidsLine, { autoAlpha: 0, duration: 0.3, ease: "power1.out" }, "<")
        .to(lids, { "--ry": "0.5%", duration: 0.12, ease: "power2.in" })
        .to(lids, { "--ry": "150%", "--rx": "170%", duration: 1.05, ease: "expo.inOut" });
    }
    tl.add(() => {
      if (lids) lids.remove();
      if (lidsLine) lidsLine.remove();
    });
    tl.to(introWords, { yPercent: 0, rotation: 0, duration: 1.25, stagger: 0.07 }, opening ? "-=0.8" : 0)
      .to(".nav > *", { y: 0, duration: 1, stagger: 0.08 }, "<0.1")
      .to(".eyes-glyph .eye", { scale: 1, duration: 0.9, ease: "elastic.out(1, 0.5)", stagger: 0.08 }, "<0.45")
      .to(introSoft, { autoAlpha: 1, y: 0, duration: 0.9, stagger: 0.06 }, "<0.05")
      .to(".sticker", { scale: 1, rotation: 0, duration: 1.1, ease: "elastic.out(1, 0.55)", stagger: 0.09 }, "<0.15");
  }

  /* ---------- Scroll scenes ---------- */

  const mm = gsap.matchMedia();

  // The hero stays put and recedes while the page slides over it.
  mm.add("(min-width: 900px) and (min-height: 620px)", () => {
    const hero = $(".hero");
    const sync = (self) => {
      hero.style.visibility = self.progress >= 1 ? "hidden" : "visible";
    };
    gsap
      .timeline({
        scrollTrigger: {
          trigger: ".sheet",
          start: "top bottom",
          end: "top top",
          scrub: true,
          onUpdate: sync,
          onRefresh: sync,
        },
      })
      .to(".hero-stage", { scale: 0.9, borderRadius: 34, ease: "none" }, 0)
      .to(".hero-dim", { opacity: 0.62, ease: "none" }, 0)
      .to(".hero-inner", { yPercent: -5, ease: "none" }, 0);
    return () => {
      hero.style.visibility = "";
    };
  });

  gsap.to(".mesh-a", {
    yPercent: 30,
    ease: "none",
    scrollTrigger: { trigger: ".demo", start: "top bottom", end: "bottom top", scrub: true },
  });
  gsap.to(".mesh-b", {
    yPercent: -36,
    ease: "none",
    scrollTrigger: { trigger: ".demo", start: "top bottom", end: "bottom top", scrub: true },
  });

  const how = $("#how");
  const track = $("#pipeline");
  const howBeam = $(".how-beam i");
  const howIndex = $("#how-index");
  const pipeCount = track ? track.children.length : 1;
  let howShown = 1;

  function setHowProgress(progress) {
    gsap.set(howBeam, { scaleX: Math.max(1 / pipeCount, progress) });
    const n = clamp(Math.round(progress * (pipeCount - 1)) + 1, 1, pipeCount);
    if (n === howShown) return;
    howShown = n;
    howIndex.textContent = String(n).padStart(2, "0");
    gsap.fromTo(howIndex, { yPercent: 60, autoAlpha: 0 }, { yPercent: 0, autoAlpha: 1, duration: 0.4 });
  }

  if (how && track) {
    track.addEventListener(
      "scroll",
      () => {
        const span = track.scrollWidth - track.clientWidth;
        if (span > 0) setHowProgress(track.scrollLeft / span);
      },
      { passive: true }
    );

    // Pinned horizontal story on desktop. Elsewhere the row scrolls natively with snap.
    mm.add("(min-width: 900px) and (min-height: 600px) and (hover: hover) and (pointer: fine)", () => {
      how.classList.add("is-pinned");
      const distance = () => Math.max(0, track.scrollWidth - how.clientWidth);
      gsap.to(track, {
        x: () => -distance(),
        ease: "none",
        scrollTrigger: {
          trigger: how,
          start: "top top",
          end: () => `+=${distance()}`,
          pin: true,
          scrub: 0.7,
          anticipatePin: 1,
          invalidateOnRefresh: true,
          onUpdate: (self) => setHowProgress(self.progress),
        },
      });
      return () => {
        how.classList.remove("is-pinned");
        setHowProgress(0);
      };
    });

    ScrollTrigger.create({
      trigger: how,
      start: "top 55%",
      end: "bottom 45%",
      toggleClass: { targets: '[data-nav="how"]', className: "is-active" },
    });
  }

  const wordmark = $("#wordmark");
  if (wordmark) {
    const footer = wordmark.closest("footer");
    const letters = $$("span", wordmark);
    gsap.from(wordmark, {
      yPercent: 38,
      autoAlpha: 0,
      ease: "none",
      scrollTrigger: { trigger: wordmark, start: "top 100%", end: "top 62%", scrub: 0.6 },
    });

    let tracking = false;
    new IntersectionObserver(([entry]) => {
      wordmark.classList.toggle("is-waving", entry.isIntersecting && !tracking);
      wordmark.dataset.inview = entry.isIntersecting ? "1" : "";
    }).observe(wordmark);

    if (fine) {
      let pointerX = 0;
      let queued = false;
      const weigh = () => {
        queued = false;
        const box = wordmark.getBoundingClientRect();
        wordmark.style.setProperty("--mx", `${pointerX - box.left}px`);
        const reach = window.innerWidth * 0.26;
        const rects = letters.map((letter) => letter.getBoundingClientRect());
        letters.forEach((letter, i) => {
          const near = clamp(1 - Math.abs(pointerX - (rects[i].left + rects[i].width / 2)) / reach, 0, 1);
          letter.style.fontWeight = String(Math.round(200 + 600 * near));
          letter.style.fontStretch = `${75 + 25 * near}%`;
        });
      };
      footer.addEventListener(
        "pointermove",
        (event) => {
          pointerX = event.clientX;
          tracking = true;
          wordmark.classList.remove("is-waving");
          if (!queued) {
            queued = true;
            requestAnimationFrame(weigh);
          }
        },
        { passive: true }
      );
      footer.addEventListener("pointerleave", () => {
        tracking = false;
        letters.forEach((letter) => {
          letter.style.fontWeight = "";
          letter.style.fontStretch = "";
        });
        wordmark.style.removeProperty("--mx");
        if (wordmark.dataset.inview) wordmark.classList.add("is-waving");
      });
    }
  }

  gsap.to(".progress span", {
    scaleX: 1,
    ease: "none",
    scrollTrigger: { start: 0, end: "max", scrub: 0.3 },
  });
  ScrollTrigger.create({
    start: 80,
    end: "max",
    toggleClass: { targets: ".nav", className: "is-scrolled" },
  });

  /* ---------- App state ---------- */

  const phaseLabels = { input: "01 Input", run: "02 Analyze", output: "03 Explore" };
  const phaseText = $("#nav-phase span");
  doc.addEventListener("wg:phase", (event) => {
    const text = phaseLabels[event.detail.phase];
    if (!phaseText || !text || phaseText.textContent === text) return;
    phaseText.textContent = text;
    gsap.fromTo(phaseText, { yPercent: 90, autoAlpha: 0 }, { yPercent: 0, autoAlpha: 1, duration: 0.5 });
  });

  // Height changes glide instead of snapping; newly shown children fade in.
  api.transition = (container, mutate) => {
    if (!container) {
      mutate();
      return;
    }
    const before = container.offsetHeight;
    const hiddenBefore = [...container.children].filter((child) => child.offsetParent === null);
    mutate();
    const after = container.offsetHeight;
    const shown = hiddenBefore.filter((child) => child.offsetParent !== null);
    if (shown.length) {
      gsap.fromTo(
        shown,
        { autoAlpha: 0, y: 12 },
        { autoAlpha: 1, y: 0, duration: 0.6, clearProps: "opacity,visibility,transform" }
      );
    }
    if (Math.abs(after - before) > 1) {
      gsap.fromTo(
        container,
        { height: before, overflow: "hidden" },
        { height: after, duration: 0.6, ease: "power3.inOut", clearProps: "height,overflow", overwrite: true }
      );
    }
  };

  // Results develop like a scan: the frame wipes in under a beam and the heat ramps up.
  const results = $("#results");
  const slider = $("#opacity");
  let resultTl = null;
  let opacityTarget = slider ? Number(slider.value) : 0;
  if (slider) {
    slider.addEventListener("pointerdown", () => {
      if (resultTl) resultTl.kill();
      resultTl = null;
    });
  }

  doc.addEventListener("wg:result", () => {
    if (!results || !slider) return;
    const frame = $(".viz-main .frame", results);
    const scan = $(".scanline", frame);
    if (!resultTl || !resultTl.isActive()) opacityTarget = Number(slider.value);
    if (resultTl) resultTl.kill();

    replayReveals(results);
    $$(".hotspots .cell[data-index], .change-card", results).forEach((el) => bindTilt(el, 6));

    const heat = { value: 0 };
    const applyHeat = () => {
      slider.value = String(Math.round(heat.value));
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    };
    applyHeat();

    resultTl = gsap
      .timeline()
      .fromTo(
        $$(".results-head > *", results),
        { autoAlpha: 0, y: 24 },
        { autoAlpha: 1, y: 0, duration: 0.8, stagger: 0.08, clearProps: "opacity,visibility,transform" },
        0
      )
      .fromTo(
        frame,
        { clipPath: "inset(0% 0% 100% 0%)" },
        { clipPath: "inset(0% 0% 0% 0%)", duration: 1.3, ease: "power3.inOut", clearProps: "clipPath" },
        0.1
      )
      .fromTo(scan, { yPercent: 0, autoAlpha: 1 }, { yPercent: 100, duration: 1.3, ease: "power3.inOut" }, 0.1)
      .set(scan, { clearProps: "all" })
      .fromTo(
        $$(".corner", frame),
        { scale: 2.2, autoAlpha: 0 },
        { scale: 1, autoAlpha: 1, duration: 0.6, stagger: 0.05, ease: "back.out(2)" },
        0.95
      )
      .to(heat, { value: opacityTarget, duration: 1.4, ease: "power2.out", onUpdate: applyHeat }, 0.8);
  });

  // Footer numbers count up the first time they are seen.
  doc.addEventListener("wg:info", () => {
    const box = $("#footer-metrics");
    if (!box) return;
    const counters = $$("[data-count]", box);
    if (!counters.length) return;
    const final = counters.map((el) => el.textContent);
    const zero = (el) => (el.textContent = Number(0).toFixed(Number(el.dataset.decimals) || 0));
    counters.forEach(zero);
    const seen = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        seen.disconnect();
        counters.forEach((el, i) => {
          const decimals = Number(el.dataset.decimals) || 0;
          const state = { value: 0 };
          gsap.to(state, {
            value: Number(el.dataset.count),
            duration: 1.6,
            delay: i * 0.12,
            ease: "power2.out",
            onUpdate: () => (el.textContent = state.value.toFixed(decimals)),
            onComplete: () => (el.textContent = final[i]),
          });
        });
      },
      { threshold: 0.4 }
    );
    seen.observe(box);
  });

  /* ---------- Boot ---------- */

  observeReveals();
  initLiquid();
  initMarquee();
  initEyes();
  initStickers();
  if (fine) {
    initGlow();
    initRing();
    $$(".magnetic").forEach(bindMagnetic);
    $$(".pipe-card").forEach((el) => bindTilt(el, 5));
  }

  // Layout above the pinned section changes when results arrive.
  const demo = $("#demo");
  if (demo) {
    let lastHeight = demo.offsetHeight;
    new ResizeObserver(() => {
      const height = demo.offsetHeight;
      if (Math.abs(height - lastHeight) < 2) return;
      lastHeight = height;
      refreshWhenIdle();
    }).observe(demo);
  }

  const fontsReady =
    doc.fonts && doc.fonts.ready
      ? Promise.race([doc.fonts.ready, new Promise((resolve) => window.setTimeout(resolve, 1500))])
      : Promise.resolve();
  fontsReady.then(() => {
    playIntro();
    ScrollTrigger.refresh();
  });
  window.addEventListener("load", () => ScrollTrigger.refresh());
})();
