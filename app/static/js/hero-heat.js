/* Hero gaze field.
   A simulated visitor scans the hero and leaves heat plus a numbered scanpath,
   the way an eye-tracking study draws one. The real pointer takes over while it moves. */
(() => {
  "use strict";

  const hero = document.getElementById("top");
  const heatCanvas = document.getElementById("hero-heat");
  const pathCanvas = document.getElementById("hero-path");
  if (!hero || !heatCanvas || !pathCanvas) return;
  const heatCtx = heatCanvas.getContext("2d");
  const pathCtx = pathCanvas.getContext("2d");
  if (!heatCtx || !pathCtx) return;

  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const coarse = matchMedia("(pointer: coarse)").matches;
  const CELL = coarse ? 14 : 9;
  const USER_IDLE_MS = 2600;
  const MAX_FIXATIONS = 7;
  const FADE_MS = 4200;

  const hud = {
    src: document.getElementById("hud-src"),
    fix: document.getElementById("hud-fix"),
    xy: document.getElementById("hud-xy"),
    dwell: document.getElementById("hud-dwell"),
  };

  // Cold to hot, with alpha rising so cool areas stay faint.
  const STOPS = [
    [0.0, 42, 27, 255, 0],
    [0.14, 42, 27, 255, 64],
    [0.36, 138, 28, 255, 120],
    [0.56, 255, 42, 122, 160],
    [0.76, 255, 90, 31, 196],
    [0.92, 255, 178, 26, 222],
    [1.0, 244, 255, 94, 238],
  ];
  const LUT = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < STOPS.length - 2 && t > STOPS[s + 1][0]) s++;
    const a = STOPS[s];
    const b = STOPS[s + 1];
    const k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
    for (let c = 0; c < 4; c++) LUT[i * 4 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * k;
  }

  let w = 0;
  let h = 0;
  let gw = 0;
  let gh = 0;
  let dpr = 1;
  let field = new Float32Array(0);
  let image = null;

  function resize() {
    w = heatCanvas.clientWidth;
    h = heatCanvas.clientHeight;
    if (!w || !h) return;
    gw = Math.max(8, Math.ceil(w / CELL));
    gh = Math.max(8, Math.ceil(h / CELL));
    heatCanvas.width = gw;
    heatCanvas.height = gh;
    field = new Float32Array(gw * gh);
    image = heatCtx.createImageData(gw, gh);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    pathCanvas.width = Math.round(w * dpr);
    pathCanvas.height = Math.round(h * dpr);
  }

  function stamp(x, y, amount, radius) {
    const cx = x / CELL;
    const cy = y / CELL;
    const r = radius / CELL;
    const reach = r * 2.2;
    const x0 = Math.max(0, Math.floor(cx - reach));
    const x1 = Math.min(gw - 1, Math.ceil(cx + reach));
    const y0 = Math.max(0, Math.floor(cy - reach));
    const y1 = Math.min(gh - 1, Math.ceil(cy + reach));
    const inv = 1 / (2 * r * r);
    for (let yy = y0; yy <= y1; yy++) {
      const dy = yy - cy;
      let i = yy * gw + x0;
      for (let xx = x0; xx <= x1; xx++, i++) {
        const dx = xx - cx;
        const v = field[i] + amount * Math.exp(-(dx * dx + dy * dy) * inv);
        field[i] = v > 1.1 ? 1.1 : v;
      }
    }
  }

  function paintHeat(decay) {
    if (!image) return;
    const data = image.data;
    for (let i = 0, p = 0; i < field.length; i++, p += 4) {
      const v = field[i] * decay;
      field[i] = v;
      const k = (v >= 1 ? 255 : v <= 0 ? 0 : (v * 255) | 0) << 2;
      data[p] = LUT[k];
      data[p + 1] = LUT[k + 1];
      data[p + 2] = LUT[k + 2];
      data[p + 3] = LUT[k + 3];
    }
    heatCtx.putImageData(image, 0, 0);
  }

  const targets = [...hero.querySelectorAll("[data-gaze]")].map((el) => ({
    el,
    weight: Number(el.dataset.gaze) || 1,
  }));
  const totalWeight = targets.reduce((sum, t) => sum + t.weight, 0);

  function pickTarget(avoid) {
    for (let tries = 0; tries < 6; tries++) {
      let roll = Math.random() * totalWeight;
      for (const t of targets) {
        roll -= t.weight;
        if (roll <= 0) {
          if (t !== avoid && t.el.offsetParent !== null) return t;
          break;
        }
      }
    }
    return targets.find((t) => t !== avoid) || targets[0];
  }

  function gauss() {
    return (Math.random() + Math.random() + Math.random() - 1.5) / 1.5;
  }

  // Client coordinates to canvas CSS pixels. The stage can be scaled while scrolling.
  function toLocal(clientX, clientY) {
    const rect = heatCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: ((clientX - rect.left) / rect.width) * w,
      y: ((clientY - rect.top) / rect.height) * h,
      rect,
    };
  }

  const fixations = [];
  const gaze = { x: 0, y: 0 };
  const sim = { phase: "idle", from: { x: 0, y: 0 }, to: { x: 0, y: 0 }, t0: 0, travel: 0, hold: 0, target: null };
  const user = { active: false, x: 0, y: 0, lastMove: 0, stampX: 0, stampY: 0, anchorX: 0, anchorY: 0, anchorT: 0, fix: null };
  let fixCount = 0;
  let currentFix = null;
  let lastHud = 0;

  function addFixation(x, y, now, src) {
    fixCount += 1;
    const f = { x, y, born: now, dur: 0, end: 0, n: fixCount, src };
    fixations.push(f);
    if (fixations.length > MAX_FIXATIONS) fixations.shift();
    if (hud.fix) hud.fix.textContent = String(fixCount).padStart(2, "0");
    if (hud.src) hud.src.textContent = src;
    if (hud.xy && w && h) hud.xy.textContent = `${(x / w).toFixed(2)}, ${(y / h).toFixed(2)}`;
    return f;
  }

  function endFixation(f, now) {
    if (f && !f.end) f.end = now;
  }

  function startSaccade(now) {
    const target = pickTarget(sim.target);
    if (!target) return;
    const r = target.el.getBoundingClientRect();
    const local = toLocal(r.left + r.width * (0.5 + gauss() * 0.2), r.top + r.height * (0.5 + gauss() * 0.16));
    if (!local) return;
    sim.target = target;
    sim.from.x = gaze.x;
    sim.from.y = gaze.y;
    sim.to.x = Math.min(w - 8, Math.max(8, local.x));
    sim.to.y = Math.min(h - 8, Math.max(8, local.y));
    const dist = Math.hypot(sim.to.x - sim.from.x, sim.to.y - sim.from.y);
    sim.travel = 60 + dist * 0.07;
    sim.hold = (240 + Math.random() * 380) * (0.75 + target.weight * 0.11);
    sim.t0 = now;
    sim.phase = "saccade";
  }

  function stepSim(now, scale) {
    if (sim.phase === "idle") {
      startSaccade(now);
      return;
    }
    if (sim.phase === "saccade") {
      const p = Math.min(1, (now - sim.t0) / sim.travel);
      const e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      gaze.x = sim.from.x + (sim.to.x - sim.from.x) * e;
      gaze.y = sim.from.y + (sim.to.y - sim.from.y) * e;
      if (p >= 1) {
        sim.phase = "fix";
        sim.t0 = now;
        currentFix = addFixation(gaze.x, gaze.y, now, "sim");
        const rect = heatCanvas.getBoundingClientRect();
        document.dispatchEvent(
          new CustomEvent("wg:gaze", {
            detail: {
              x: rect.left + (gaze.x / w) * rect.width,
              y: rect.top + (gaze.y / h) * rect.height,
            },
          })
        );
      }
      return;
    }
    const elapsed = now - sim.t0;
    if (currentFix) currentFix.dur = elapsed;
    stamp(gaze.x + gauss() * 5, gaze.y + gauss() * 5, 0.062 * scale, 74);
    if (elapsed >= sim.hold) {
      endFixation(currentFix, now);
      currentFix = null;
      startSaccade(now);
    }
  }

  function stepUser(now, scale) {
    const dx = user.x - user.stampX;
    const dy = user.y - user.stampY;
    const dist = Math.hypot(dx, dy);
    const steps = Math.min(6, Math.max(1, Math.round(dist / 26)));
    for (let s = 1; s <= steps; s++) {
      stamp(user.stampX + (dx * s) / steps, user.stampY + (dy * s) / steps, 0.046 * scale, 58);
    }
    user.stampX = user.x;
    user.stampY = user.y;
    gaze.x = user.x;
    gaze.y = user.y;

    // A pointer that rests is a fixation.
    if (Math.hypot(user.x - user.anchorX, user.y - user.anchorY) > 14) {
      user.anchorX = user.x;
      user.anchorY = user.y;
      user.anchorT = now;
      endFixation(user.fix, now);
      user.fix = null;
    } else if (now - user.anchorT > 170) {
      if (!user.fix) user.fix = addFixation(user.anchorX, user.anchorY, now, "you");
      user.fix.dur = now - user.fix.born;
      currentFix = user.fix;
      stamp(user.anchorX, user.anchorY, 0.02 * scale, 70);
    }
  }

  function drawPath(now) {
    pathCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    pathCtx.clearRect(0, 0, w, h);

    while (fixations.length && fixations[0].end && now - fixations[0].end > FADE_MS) fixations.shift();
    const life = (f) => (f.end ? Math.max(0, 1 - (now - f.end) / FADE_MS) : 1);

    pathCtx.lineWidth = 1;
    for (let i = 1; i < fixations.length; i++) {
      const a = fixations[i - 1];
      const b = fixations[i];
      pathCtx.strokeStyle = `rgba(244, 241, 234, ${0.42 * Math.min(life(a), life(b))})`;
      pathCtx.beginPath();
      pathCtx.moveTo(a.x, a.y);
      pathCtx.lineTo(b.x, b.y);
      pathCtx.stroke();
    }

    pathCtx.font = "500 10px 'JetBrains Mono', ui-monospace, monospace";
    pathCtx.textBaseline = "middle";
    for (const f of fixations) {
      const alpha = life(f);
      const r = 7 + Math.min(30, f.dur * 0.05);
      pathCtx.beginPath();
      pathCtx.arc(f.x, f.y, r, 0, Math.PI * 2);
      pathCtx.fillStyle = `rgba(244, 255, 94, ${0.1 * alpha})`;
      pathCtx.fill();
      pathCtx.strokeStyle = `rgba(244, 241, 234, ${0.8 * alpha})`;
      pathCtx.stroke();
      pathCtx.fillStyle = `rgba(244, 241, 234, ${0.9 * alpha})`;
      pathCtx.fillText(String(f.n).padStart(2, "0"), f.x + r + 6, f.y);
    }

    pathCtx.beginPath();
    pathCtx.arc(gaze.x, gaze.y, 3, 0, Math.PI * 2);
    pathCtx.fillStyle = "rgba(244, 241, 234, 0.95)";
    pathCtx.fill();
  }

  function updateHud(now) {
    if (now - lastHud < 110) return;
    lastHud = now;
    if (hud.dwell) hud.dwell.textContent = `${Math.round(currentFix ? currentFix.dur : 0)} ms`;
    if (hud.xy && user.active && w && h) {
      hud.xy.textContent = `${(gaze.x / w).toFixed(2)}, ${(gaze.y / h).toFixed(2)}`;
    }
  }

  let started = false;
  let visible = true;
  let raf = 0;
  let last = 0;

  function frame(now) {
    raf = 0;
    if (!started || !visible || document.hidden) return;
    const dt = Math.min(64, now - (last || now));
    last = now;
    const scale = dt / 16.67;

    if (user.active && now - user.lastMove > USER_IDLE_MS) {
      user.active = false;
      endFixation(user.fix, now);
      user.fix = null;
      currentFix = null;
      sim.phase = "idle";
    }
    if (user.active) stepUser(now, scale);
    else stepSim(now, scale);

    paintHeat(Math.pow(0.978, scale));
    drawPath(now);
    updateHud(now);
    raf = requestAnimationFrame(frame);
  }

  function wake() {
    if (!raf && started && visible && !document.hidden) {
      last = 0;
      raf = requestAnimationFrame(frame);
    }
  }

  function onPointerMove(event) {
    if (event.pointerType === "touch") return;
    const local = toLocal(event.clientX, event.clientY);
    if (!local) return;
    const now = performance.now();
    if (!user.active) {
      user.active = true;
      user.stampX = local.x;
      user.stampY = local.y;
      user.anchorX = local.x;
      user.anchorY = local.y;
      user.anchorT = now;
      endFixation(currentFix, now);
      currentFix = null;
      if (hud.src) hud.src.textContent = "you";
    }
    user.x = local.x;
    user.y = local.y;
    user.lastMove = now;
  }

  function renderStill() {
    for (const t of targets) {
      const r = t.el.getBoundingClientRect();
      const local = toLocal(r.left + r.width / 2, r.top + r.height / 2);
      if (!local) continue;
      stamp(local.x, local.y, 0.16 * t.weight, 90);
      if (t.weight >= 3) addFixation(local.x, local.y, 0, "sim").dur = 120 * t.weight;
    }
    paintHeat(1);
    drawPath(0);
  }

  function start() {
    if (started) return;
    started = true;
    resize();
    heatCanvas.classList.add("is-live");
    pathCanvas.classList.add("is-live");
    if (reduce) {
      renderStill();
      return;
    }
    gaze.x = w * 0.3;
    gaze.y = h * 0.42;
    hero.addEventListener("pointermove", onPointerMove, { passive: true });
    wake();
  }

  let resizeQueued = false;
  new ResizeObserver(() => {
    if (resizeQueued) return;
    resizeQueued = true;
    requestAnimationFrame(() => {
      resizeQueued = false;
      if (heatCanvas.clientWidth === w && heatCanvas.clientHeight === h) return;
      resize();
      fixations.length = 0;
      currentFix = null;
      user.fix = null;
      sim.phase = "idle";
      if (reduce && started) renderStill();
    });
  }).observe(heatCanvas);

  window.addEventListener(
    "scroll",
    () => {
      const next = window.scrollY < hero.offsetHeight * 0.9;
      if (next === visible) return;
      visible = next;
      wake();
    },
    { passive: true }
  );
  document.addEventListener("visibilitychange", wake);

  document.addEventListener("wg:intro-done", start, { once: true });
  window.setTimeout(start, 4200);
})();
