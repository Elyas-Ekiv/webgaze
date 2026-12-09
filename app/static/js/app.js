/* WebGaze demo logic: input, prediction requests, result rendering.
   Motion lives in motion.js. This file only announces state through `wg:*`
   events and asks `WGMotion` to smooth layout changes when it is available. */
(() => {
  const TYPE_COLORS = {
    header: "#ff6a3d",
    text_or_content: "#5aa2ff",
    layout_region: "#ffc247",
    background: "#a29fae",
  };

  const TYPE_LABELS = {
    header: "Header",
    text_or_content: "Text / content",
    layout_region: "Layout",
    background: "Background",
  };

  const els = {
    seg: document.getElementById("seg"),
    modeTabs: [...document.querySelectorAll(".mode-tab")],
    modePanels: document.getElementById("mode-panels"),
    modeScreenshot: document.getElementById("mode-screenshot"),
    modeUrl: document.getElementById("mode-url"),
    dropzone: document.getElementById("dropzone"),
    file: document.getElementById("file"),
    previewWrap: document.getElementById("preview-wrap"),
    preview: document.getElementById("preview"),
    clearPreview: document.getElementById("clear-preview"),
    sampleBtn: document.getElementById("sample-btn"),
    keyBox: document.getElementById("key-box"),
    apiKey: document.getElementById("api-key"),
    apiModel: document.getElementById("api-model"),
    keyStatus: document.getElementById("key-status"),
    clearKey: document.getElementById("clear-key"),
    url: document.getElementById("url"),
    predictBtn: document.getElementById("predict-btn"),
    status: document.getElementById("status"),
    emptyState: document.getElementById("empty-state"),
    results: document.getElementById("results"),
    modelBadge: document.getElementById("model-badge"),
    sourceBadge: document.getElementById("source-badge"),
    weightsNote: document.getElementById("weights-note"),
    opacity: document.getElementById("opacity"),
    showBoxes: document.getElementById("show-boxes"),
    showHotspots: document.getElementById("show-hotspots"),
    hotspots: document.getElementById("hotspots"),
    explainBasis: document.getElementById("explain-basis"),
    explainPage: document.getElementById("explain-page"),
    explainLook: document.getElementById("explain-look"),
    xaiMethod: document.getElementById("xai-method"),
    xaiList: document.getElementById("xai-list"),
    xaiCounterfactual: document.getElementById("xai-counterfactual"),
    explainSummary: document.getElementById("explain-summary"),
    explainFactors: document.getElementById("explain-factors"),
    explainChanges: document.getElementById("explain-changes"),
    structureCounts: document.getElementById("structure-counts"),
    domBlock: document.getElementById("dom-block"),
    domToggle: document.getElementById("dom-toggle"),
    domPanel: document.getElementById("dom-panel"),
    domHtml: document.getElementById("dom-html"),
    dlOverlay: document.getElementById("dl-overlay"),
    dlHeatmap: document.getElementById("dl-heatmap"),
    footerMetrics: document.getElementById("footer-metrics"),
    canvasOriginal: document.getElementById("canvas-original"),
    canvasHeatmap: document.getElementById("canvas-heatmap"),
    canvasOverlay: document.getElementById("canvas-overlay"),
    heatmapCaption: document.getElementById("heatmap-caption"),
    stepInput: document.getElementById("step-input"),
    stepRun: document.getElementById("step-run"),
    stepOutput: document.getElementById("step-output"),
  };

  const DEMO_SAMPLE_URL = "/static/demo/sample.json";
  const DEMO_MANIFEST_URL = "/static/demo/manifest.json";
  let demoMode = false;
  let backendProbe = Promise.resolve();
  let demoSampleUrls = null;

  const state = {
    mode: "screenshot",
    file: null,
    previewUrl: null,
    payload: null,
    images: { screenshot: null, heatmap: null },
    activeHotspot: -1,
    hoverHotspot: -1,
    busy: false,
    phase: "input",
  };

  function emit(name, detail = {}) {
    document.dispatchEvent(new CustomEvent(`wg:${name}`, { detail }));
  }

  function transition(container, mutate) {
    const motion = window.WGMotion;
    if (motion && motion.transition) motion.transition(container, mutate);
    else mutate();
  }

  function scrollToEl(target) {
    if (!target) return;
    const motion = window.WGMotion;
    if (motion && motion.scrollTo) motion.scrollTo(target);
    else target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function setWorkflow(phase) {
    state.phase = phase;
    [els.stepInput, els.stepRun, els.stepOutput].forEach((el) => {
      el.classList.remove("active", "done");
    });
    if (phase === "input") {
      els.stepInput.classList.add("active");
      els.stepRun.disabled = true;
      els.stepOutput.disabled = true;
    } else if (phase === "run") {
      els.stepInput.classList.add("done");
      els.stepRun.classList.add("active");
      els.stepRun.disabled = false;
      els.stepOutput.disabled = true;
    } else {
      els.stepInput.classList.add("done");
      els.stepRun.classList.add("done");
      els.stepOutput.classList.add("active");
      els.stepRun.disabled = false;
      els.stepOutput.disabled = false;
    }
    document.body.dataset.phase = phase;
    emit("phase", { phase });
  }

  function setMode(mode) {
    const changed = state.mode !== mode;
    state.mode = mode;
    els.seg.dataset.mode = mode;
    els.modeTabs.forEach((tab) => {
      const active = tab.dataset.mode === mode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    const apply = () => {
      els.modeScreenshot.classList.toggle("hidden", mode !== "screenshot");
      els.modeUrl.classList.toggle("hidden", mode !== "url");
    };
    if (changed) transition(els.modePanels, apply);
    else apply();
  }

  function setBusy(busy) {
    state.busy = busy;
    els.predictBtn.disabled = busy;
    els.sampleBtn.disabled = busy;
    document.body.classList.toggle("is-busy", busy);
    emit("busy", { busy });
  }

  function setStatusIdle(message) {
    els.status.innerHTML = `<p class="status-idle">${escapeHtml(message)}</p>`;
  }

  function setStatusError(message) {
    els.status.innerHTML = `<p class="status-error">${escapeHtml(message)}</p>`;
    setWorkflow("input");
  }

  function setStatusSteps(steps, activeIndex) {
    const items = steps
      .map((label, i) => {
        let cls = "";
        if (i < activeIndex) cls = "done";
        else if (i === activeIndex) cls = "active";
        return `<li class="${cls}"><span class="dot"></span><span>${escapeHtml(label)}</span></li>`;
      })
      .join("");
    els.status.innerHTML = `<ol class="status-steps">${items}</ol>`;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function prettyType(type) {
    return TYPE_LABELS[type] || String(type || "region").replaceAll("_", " ");
  }

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode image."));
      img.src = src;
    });
  }

  function drawImage(canvas, img) {
    const ctx = canvas.getContext("2d");
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);
  }

  function drawOverlay() {
    if (!state.images.screenshot || !state.images.heatmap) return;
    const canvas = els.canvasOverlay;
    const shot = state.images.screenshot;
    const heat = state.images.heatmap;
    const ctx = canvas.getContext("2d");
    const width = shot.naturalWidth || shot.width;
    const height = shot.naturalHeight || shot.height;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(shot, 0, 0);
    ctx.globalAlpha = Number(els.opacity.value) / 100;
    ctx.drawImage(heat, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1;

    if (els.showBoxes.checked && state.payload?.regions) {
      for (const region of state.payload.regions) {
        ctx.strokeStyle = TYPE_COLORS[region.element_type] || "#ffffff";
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.6;
        ctx.strokeRect(region.x, region.y, region.width, region.height);
      }
      ctx.globalAlpha = 1;
    }

    const hotspots = state.payload?.hotspots || [];
    if (els.showHotspots.checked && hotspots.length) {
      hotspots.forEach((h, i) => {
        const active = state.activeHotspot === i || state.hoverHotspot === i;
        const color = TYPE_COLORS[h.element_type] || "#ffc247";
        ctx.strokeStyle = color;
        ctx.lineWidth = active ? 4 : 2;
        ctx.strokeRect(h.x + 0.5, h.y + 0.5, h.width, h.height);
        if (active) {
          ctx.globalAlpha = 0.22;
          ctx.fillStyle = color;
          ctx.fillRect(h.x, h.y, h.width, h.height);
          ctx.globalAlpha = 1;
        }
        const badge = 22;
        const bx = Math.min(h.x + 4, canvas.width - badge - 2);
        const by = Math.max(2, h.y - 2);
        ctx.fillStyle = color;
        ctx.fillRect(bx, by, badge, badge);
        ctx.fillStyle = "#050507";
        ctx.font = "700 12px 'JetBrains Mono', ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), bx + badge / 2, by + badge / 2 + 0.5);
      });
    }
  }

  function selectHotspot(index) {
    state.activeHotspot = index;
    [...els.hotspots.querySelectorAll(".cell")].forEach((cell, i) => {
      cell.classList.toggle("active", i === index);
      cell.setAttribute("aria-pressed", i === index ? "true" : "false");
    });
    drawOverlay();
  }

  function hoverHotspot(index) {
    if (state.hoverHotspot === index) return;
    state.hoverHotspot = index;
    drawOverlay();
  }

  function renderHotspots(hotspots) {
    state.hoverHotspot = -1;
    if (!hotspots?.length) {
      els.hotspots.innerHTML =
        `<div class="cell empty"><span class="label">No distinct hot zones found</span></div>`;
      return;
    }
    els.hotspots.innerHTML = hotspots
      .map((h, i) => {
        const pct = Math.round((h.relative ?? h.score) * 100);
        const zone = (h.zone || "region").replaceAll("-", " ");
        return `
        <button type="button" class="cell glow" role="listitem" aria-pressed="false" data-index="${i}" data-type="${escapeHtml(h.element_type)}" data-cursor="mark" data-reveal="pop" style="--i:${i}">
          <span class="rank">${pad2(i + 1)}</span>
          <span class="label">${escapeHtml(prettyType(h.element_type))}</span>
          <span class="zone">${escapeHtml(zone)}</span>
          <div class="bar" aria-hidden="true"><span style="width:${pct}%"></span></div>
        </button>`;
      })
      .join("");

    [...els.hotspots.querySelectorAll(".cell[data-index]")].forEach((cell) => {
      const idx = Number(cell.dataset.index);
      cell.addEventListener("click", () => {
        selectHotspot(state.activeHotspot === idx ? -1 : idx);
      });
      cell.addEventListener("pointerenter", () => hoverHotspot(idx));
      cell.addEventListener("pointerleave", () => hoverHotspot(-1));
      cell.addEventListener("focus", () => hoverHotspot(idx));
      cell.addEventListener("blur", () => hoverHotspot(-1));
    });
  }

  function renderXai(xai) {
    const data = xai || {};
    const attributions = data.attributions || [];
    els.xaiMethod.textContent = data.method
      ? `${data.method}. ${data.method_detail || ""}`.trim()
      : "";
    els.xaiList.innerHTML = attributions.length
      ? attributions
          .map((item) => {
            const share = Math.max(0, Math.min(100, Number(item.share) || 0));
            const drop = Number(item.drop);
            const dropLabel = Number.isFinite(drop) ? drop.toFixed(2) : "—";
            return `
            <article class="xai-row">
              <div class="xai-row-head">
                <strong>${escapeHtml(item.label || "Region")}</strong>
                <span>drop ${escapeHtml(dropLabel)}</span>
              </div>
              <div class="bar" aria-hidden="true"><span style="width:${share}%"></span></div>
              <p>${escapeHtml(item.detail || "")}</p>
            </article>`;
          })
          .join("")
      : "";
    const cf = data.counterfactual;
    if (!cf) {
      els.xaiCounterfactual.hidden = true;
      els.xaiCounterfactual.innerHTML = "";
      return;
    }
    const before = Number(cf.before);
    const after = Number(cf.after);
    els.xaiCounterfactual.hidden = false;
    els.xaiCounterfactual.innerHTML = `
      <span class="priority">Counterfactual</span>
      <h4>${escapeHtml(cf.title || "Edited page")}</h4>
      <p class="xai-delta">${Number.isFinite(before) ? before.toFixed(2) : "—"} → ${Number.isFinite(after) ? after.toFixed(2) : "—"}</p>
      <p>${escapeHtml(cf.detail || "")}</p>`;
  }

  function renderExplanation(explanation) {
    const data = explanation || {};
    const story = data.story || {};
    els.explainBasis.textContent = data.basis || "A short reading of the screenshot and where people look.";
    els.explainPage.textContent = story.page || data.summary || "";
    els.explainLook.textContent = story.look || "";
    renderXai(data.xai);
    const factors = data.factors || [];
    els.explainFactors.innerHTML = factors.map((line) => `<li>${escapeHtml(line)}</li>`).join("");
    const changes = (story.edits && story.edits.length ? story.edits : data.changes) || [];
    els.explainChanges.innerHTML = changes.length
      ? changes
          .map((item, index) => {
            const detail = item.detail || item.why || item.change || "";
            return `
            <article class="change-card glow" data-reveal="pop" style="--i:${index}">
              <span class="priority">${pad2(index + 1)}</span>
              <h4>${escapeHtml(item.title || "Change")}</h4>
              <p>${escapeHtml(detail)}</p>
            </article>`;
          })
          .join("")
      : `<article class="change-card"><h4>No change suggested</h4><p>Nothing on the page stood out enough to edit.</p></article>`;
  }

  function renderStructure(counts) {
    const entries = Object.entries(counts || {});
    if (!entries.length) {
      els.structureCounts.innerHTML = `<span>No regions</span>`;
      return;
    }
    els.structureCounts.innerHTML = entries
      .map(
        ([type, count]) =>
          `<span data-type="${escapeHtml(type)}">${escapeHtml(prettyType(type))} · ${escapeHtml(count)}</span>`
      )
      .join("");
  }

  async function showResult(payload) {
    state.payload = payload;
    state.activeHotspot = -1;
    const [shot, heat] = await Promise.all([
      loadImage(payload.screenshot),
      loadImage(payload.heatmap),
    ]);
    state.images.screenshot = shot;
    state.images.heatmap = heat;

    drawImage(els.canvasOriginal, shot);
    drawImage(els.canvasHeatmap, heat);
    drawOverlay();

    els.modelBadge.textContent = `Model · ${payload.model || "—"}`;
    const weightsNote = els.weightsNote;
    const layoutDemo = payload.display === "layout_demo";
    if (els.heatmapCaption) {
      els.heatmapCaption.textContent = layoutDemo
        ? "Layout demo map · where people typically look: headers, text, buttons — not the trained model"
        : payload.display === "contrast_stretched"
          ? "Heatmap · contrast stretched for display"
          : "Heatmap";
    }
    if (payload.checkpoint_note) {
      weightsNote.hidden = false;
      const mapNote = layoutDemo
        ? "This overlay is a layout demo map (where people typically look: headers, text, buttons), not the trained model. "
        : "Colors are contrast-stretched for display. ";
      weightsNote.textContent =
        `${mapNote}Live weights: ${payload.checkpoint_note}. Footer FiWi scores are the historical results.`;
    } else if (layoutDemo) {
      weightsNote.hidden = false;
      weightsNote.textContent =
        "This overlay is a layout demo map (where people typically look: headers, text, buttons), not the trained model. Footer FiWi scores are the historical results.";
    } else {
      weightsNote.hidden = true;
      weightsNote.textContent = "";
    }
    const sourceMap = {
      upload: "Screenshot",
      sample: "Sample page",
      url: "Live URL + DOM",
    };
    const modeLabel =
      payload.structure_mode === "live_dom" ? "live DOM" : "image→DOM";
    els.sourceBadge.textContent = `${sourceMap[payload.source] || payload.source || "predict"} · ${modeLabel}`;

    renderHotspots(payload.hotspots);
    renderExplanation(payload.explanation);
    renderStructure(payload.region_counts);
    els.domHtml.textContent = payload.html_dom || "(empty)";

    els.emptyState.classList.add("hidden");
    els.results.classList.remove("hidden");
    setWorkflow("output");
    emit("result", { payload });
    scrollToEl(els.results.parentElement);
  }

  async function setPreview(file) {
    clearPreviewUrl();
    state.file = file;
    if (!file) return;
    state.previewUrl = URL.createObjectURL(file);
    els.preview.src = state.previewUrl;
    // Wait for the pixels so the pane grows to the image's real height in one move.
    if (els.preview.decode) await els.preview.decode().catch(() => {});
    if (state.file !== file) return;
    transition(els.modeScreenshot, () => els.previewWrap.classList.remove("hidden"));
    setWorkflow("input");
  }

  function clearPreviewUrl() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    state.file = null;
    els.file.value = "";
    els.preview.removeAttribute("src");
    els.previewWrap.classList.add("hidden");
  }

  const DEMO_LIVE_MESSAGE =
    "Live analysis needs the full WebGaze backend. Try the sample to see a result.";

  async function predictUpload() {
    if (demoMode) {
      setStatusError(DEMO_LIVE_MESSAGE);
      return;
    }
    if (!state.file) {
      setStatusError("Choose a screenshot first.");
      return;
    }
    setBusy(true);
    setWorkflow("run");
    setStatusSteps(["Reading image", "Asking the explanation model", "Ready"], 0);
    const body = new FormData();
    body.append("file", state.file);
    try {
      setStatusSteps(["Reading image", "Asking the explanation model", "Ready"], 1);
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(detailMessage(data) || "Prediction failed.");
      setStatusSteps(["Reading image", "Asking the explanation model", "Ready"], 3);
      await showResult(data);
      setStatusIdle("Done — explore the overlay and hot zones.");
    } catch (err) {
      setStatusError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  }

  async function predictUrl() {
    if (demoMode) {
      setStatusError(DEMO_LIVE_MESSAGE);
      return;
    }
    const url = (els.url.value || "").trim();
    if (!url) {
      setStatusError("Enter a full http or https URL.");
      return;
    }
    setBusy(true);
    setWorkflow("run");
    setStatusSteps(["Capturing page", "Reading DOM", "Predicting attention"], 0);
    const body = new FormData();
    body.append("url", url);
    try {
      const advance = window.setTimeout(() => {
        setStatusSteps(["Capturing page", "Reading DOM", "Predicting attention"], 1);
      }, 1200);
      const res = await fetch("/api/predict", { method: "POST", body });
      window.clearTimeout(advance);
      setStatusSteps(["Capturing page", "Reading DOM", "Predicting attention"], 2);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(detailMessage(data) || "Prediction failed.");
      setStatusSteps(["Capturing page", "Reading DOM", "Predicting attention"], 3);
      await showResult(data);
      setStatusIdle("Done — live DOM structure included.");
    } catch (err) {
      setStatusError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  }

  async function pickDemoSampleUrl() {
    if (!demoSampleUrls) {
      try {
        const res = await fetch(DEMO_MANIFEST_URL);
        const data = await res.json();
        const list = Array.isArray(data?.samples) ? data.samples.filter(Boolean) : [];
        demoSampleUrls = list.length ? list : [DEMO_SAMPLE_URL];
      } catch {
        demoSampleUrls = [DEMO_SAMPLE_URL];
      }
    }
    return demoSampleUrls[Math.floor(Math.random() * demoSampleUrls.length)];
  }

  async function predictSample() {
    setMode("screenshot");
    setBusy(true);
    setWorkflow("run");
    setStatusSteps(["Loading sample", "Asking the explanation model", "Ready"], 0);
    try {
      await backendProbe;
      setStatusSteps(["Loading sample", "Asking the explanation model", "Ready"], 1);
      const url = demoMode ? await pickDemoSampleUrl() : "/api/sample";
      const res = await fetch(url);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(detailMessage(data) || "Sample failed.");
      setStatusSteps(["Loading sample", "Asking the explanation model", "Ready"], 3);
      await showResult(data);
      const label = data.sample_name ? data.sample_name.replace(/^sample-/, "") : "sample";
      setStatusIdle(`Done — ${label} heatmap ready. Try again for another page.`);
    } catch (err) {
      setStatusError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  }

  function detailMessage(data) {
    if (!data || data.detail == null) return "";
    if (typeof data.detail === "string") return data.detail;
    return JSON.stringify(data.detail);
  }

  function downloadCanvas(canvas, filename) {
    const link = document.createElement("a");
    link.download = filename;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  function keyStatusText(info) {
    if (!info || !info.configured) {
      return "Not saved yet. Explanations use the local model until you save a key.";
    }
    if (info.source === "environment") {
      return `Explanations run automatically with the server key (${info.model}). No paste needed.`;
    }
    return `Saved on this server (${info.key_hint}, model ${info.model}). The field stays empty so the key is not shown again.`;
  }

  function showKeyInfo(info) {
    const fromEnv = Boolean(info && info.configured && info.source === "environment");
    const configured = Boolean(info && info.configured);
    els.keyStatus.textContent = keyStatusText(info);
    els.keyBox.classList.toggle("is-set", configured);
    els.keyBox.classList.toggle("is-env", fromEnv);
    const title = els.keyBox.querySelector("h3");
    if (title) {
      const dot = title.querySelector(".key-dot");
      title.textContent = "";
      if (dot) title.appendChild(dot);
      title.append(fromEnv ? "Explanations ready" : "OpenAI key");
    }
    els.keyBox.querySelectorAll("input, button").forEach((el) => {
      el.disabled = fromEnv;
      el.hidden = fromEnv;
    });
    els.keyBox.querySelectorAll("label").forEach((el) => {
      el.hidden = fromEnv;
    });
  }

  async function loadKeyStatus() {
    try {
      const res = await fetch("/api/explain-settings");
      const info = await res.json();
      if (!res.ok) throw new Error("settings failed");
      showKeyInfo(info);
      if (info.model && info.source !== "environment") els.apiModel.value = info.model;
    } catch {
      els.keyStatus.textContent =
        "Key settings need the full WebGaze backend. This page shows the bundled demo.";
      els.keyBox.querySelectorAll("input, button").forEach((el) => {
        el.disabled = true;
      });
    }
  }

  async function saveKey(event) {
    event.preventDefault();
    const key = els.apiKey.value.trim();
    els.keyStatus.textContent = "Saving…";
    try {
      const res = await fetch("/api/explain-settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, model: els.apiModel.value.trim() || "gpt-4o-mini" }),
      });
      const info = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(detailMessage(info) || "Could not save the key.");
      els.apiKey.value = "";
      showKeyInfo(info);
    } catch (err) {
      els.keyStatus.textContent = err.message || String(err);
    }
  }

  async function clearKey() {
    els.keyStatus.textContent = "Removing…";
    try {
      const res = await fetch("/api/explain-settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clear: true }),
      });
      const info = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(detailMessage(info) || "Could not remove the key.");
      els.apiKey.value = "";
      showKeyInfo(info);
    } catch (err) {
      els.keyStatus.textContent = err.message || String(err);
    }
  }

  function metricTile(label, value, decimals) {
    const numeric = decimals != null && value != null && Number.isFinite(Number(value));
    const shown = numeric ? Number(value).toFixed(decimals) : value ?? "—";
    const count = numeric ? ` data-count="${Number(value)}" data-decimals="${decimals}"` : "";
    return `<div class="metric"><span class="metric-k">${escapeHtml(label)}</span><span class="metric-v"${count}>${escapeHtml(shown)}</span></div>`;
  }

  async function loadInfo() {
    try {
      const res = await fetch("/api/info");
      const info = await res.json();
      if (!res.ok) throw new Error("info failed");
      const m = info.metrics || {};
      const model = info.model || m.best_model || "—";
      const ck = info.checkpoint_note
        ? info.checkpoint_note
        : info.checkpoint
          ? "checkpoint ready"
          : "checkpoint missing";
      els.footerMetrics.innerHTML =
        metricTile("Reported best model", model) +
        metricTile("FiWi CC", m.CC, 4) +
        metricTile("AUC-Judd", m["AUC-Judd"], 4) +
        metricTile("FiWi images", info.fiwi_images, 0) +
        `<div class="metric wide"><span class="metric-k">Checkpoint</span><span class="metric-v">${escapeHtml(ck)}</span></div>`;
      if (!info.sample_ready) {
        els.sampleBtn.disabled = true;
        els.sampleBtn.title = "Sample image not found";
      }
      emit("info", { info });
    } catch {
      demoMode = true;
      els.footerMetrics.textContent =
        "Static demo · bundled sample only, no live model";
    }
  }

  els.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => setMode(tab.dataset.mode));
  });

  els.dropzone.addEventListener("click", () => els.file.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.file.click();
    }
  });

  ["dragenter", "dragover"].forEach((type) => {
    els.dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((type) => {
    els.dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) setPreview(file);
  });

  els.file.addEventListener("change", () => {
    const file = els.file.files?.[0];
    if (file) setPreview(file);
  });

  els.clearPreview.addEventListener("click", () => {
    transition(els.modeScreenshot, clearPreviewUrl);
    setStatusIdle("Ready when you are.");
    setWorkflow("input");
  });

  els.predictBtn.addEventListener("click", () => {
    if (state.busy) return;
    if (state.mode === "url") predictUrl();
    else predictUpload();
  });

  els.url.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !state.busy) predictUrl();
  });

  els.sampleBtn.addEventListener("click", () => {
    if (!state.busy) predictSample();
  });

  els.keyBox.addEventListener("submit", saveKey);
  els.clearKey.addEventListener("click", clearKey);

  els.opacity.addEventListener("input", drawOverlay);
  els.showBoxes.addEventListener("change", drawOverlay);
  els.showHotspots.addEventListener("change", drawOverlay);

  els.domToggle.addEventListener("click", () => {
    transition(els.domBlock, () => {
      const open = els.domPanel.classList.toggle("hidden") === false;
      els.domToggle.setAttribute("aria-expanded", open ? "true" : "false");
      els.domToggle.querySelector(".chevron").textContent = open ? "−" : "+";
    });
  });

  els.dlOverlay.addEventListener("click", () => {
    downloadCanvas(els.canvasOverlay, "webgaze-overlay.png");
  });
  els.dlHeatmap.addEventListener("click", () => {
    downloadCanvas(els.canvasHeatmap, "webgaze-heatmap.png");
  });

  document.querySelectorAll(".step[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      scrollToEl(document.getElementById(btn.dataset.jump));
    });
  });

  setMode("screenshot");
  setWorkflow("input");
  setStatusIdle("Ready when you are.");
  backendProbe = loadInfo();
  loadKeyStatus();
})();
