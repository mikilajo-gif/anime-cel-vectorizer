/**
 * CEL·TRACE STUDIO — Interactive Frontend Controller
 *
 * Handles:
 *  - Demo auto-load & custom drag-and-drop / file upload
 *  - 5-stage pipeline inspection + live multi-layer SVG toggle
 *  - Draggable vertical wipe comparison (◀ ▶) with keyboard & touch support
 *  - Smooth zoom & pan artboard
 *  - Auto Color-Spec Palette filtering, hover region isolation, and click-to-override roles
 *  - One-click Layered SVG / Lineart SVG / RETAS PNG / Layered PSD / Palette JSON export
 */

(() => {
  "use strict";

  const STAGE_META = {
    original: { label: "01 原始原画", short: "原画" },
    cel: { label: "02 完全二值化赛璐璐", short: "二值化" },
    lineart: { label: "03 纯矢量黑色主线", short: "黑主线 SVG" },
    trace: { label: "04 阴影指定线提取", short: "影指定线" },
    role_map: { label: "05 分层合成预览", short: "分层合成" },
  };

  const ROLE_CYCLE = ["base", "shadow1", "shadow2", "highlight"];
  const ROLE_JA = {
    base: "基础色",
    shadow1: "1影",
    shadow2: "2影",
    highlight: "高光",
    background: "背景",
  };

  const state = {
    jobId: null,
    version: 0,
    width: 1024,
    height: 1024,
    palette: [],
    roleOverrides: {},

    // View controls
    activeStage: "trace",
    wipeEnabled: true,
    wipeLeft: "original",
    wipeRight: "trace",
    wipePct: 50,

    // Sub-modes for Stage 04 (vector vs retas) and Stage 05 (role_map vs live_svg)
    traceSubmode: "vector",      // "vector" | "retas"
    layerSubmode: "live_svg",    // "live_svg" | "role_map"

    // Live SVG layer visibility
    layerVis: {
      "layer-lineart-black": true,
      "layer-trace-highlight": true,
      "layer-trace-shadow1": true,
      "layer-trace-shadow2": true,
      "layer-highlight": true,
      "layer-shadow2": true,
      "layer-shadow1": true,
      "layer-base": true,
    },

    // Zoom & pan
    zoom: 1,
    panX: 0,
    panY: 0,
    baseArtWidth: 640,
    baseArtHeight: 640,

    // Palette filter & cached inline SVGs
    activeFilter: "all",
    svgCache: {},
  };

  // DOM Elements
  const $ = (id) => document.getElementById(id);
  const el = {
    fileInput: $("file-input"),
    btnDemo: $("btn-demo"),
    btnUpload: $("btn-upload"),
    metricRes: $("metric-res"),
    metricPaths: $("metric-paths"),
    metricTime: $("metric-time"),

    stageList: $("stage-list"),
    submodeBar: $("submode-bar"),
    submodeA: $("submode-a"),
    submodeB: $("submode-b"),

    wipeToggle: $("wipe-toggle"),
    wipePresets: $("wipe-presets"),
    wipeLeftSelect: $("wipe-left-select"),
    wipeRightSelect: $("wipe-right-select"),
    layerToggles: $("layer-toggles"),

    paramColors: $("param-colors"),
    paramSens: $("param-sens"),
    paramSmooth: $("param-smooth"),
    paramTrace: $("param-trace"),
    valColors: $("val-colors"),
    valSens: $("val-sens"),
    valSmooth: $("val-smooth"),
    valTrace: $("val-trace"),
    btnReprocess: $("btn-reprocess"),

    btnZoomOut: $("btn-zoom-out"),
    btnZoomIn: $("btn-zoom-in"),
    btnZoomFit: $("btn-zoom-fit"),
    zoomReadout: $("zoom-readout"),

    btnExpSvg: $("btn-exp-svg"),
    btnExpLineSvg: $("btn-exp-line-svg"),
    btnExpRetas: $("btn-exp-retas"),
    btnExpPsd: $("btn-exp-psd"),
    btnExpJson: $("btn-exp-json"),

    canvasViewport: $("canvas-viewport"),
    dropOverlay: $("drop-overlay"),
    loadingOverlay: $("loading-overlay"),
    loadingText: $("loading-text"),
    artboardWrap: $("artboard-wrap"),
    artboard: $("artboard"),
    slotLeft: $("slot-left"),
    slotRight: $("slot-right"),
    highlightOverlay: $("highlight-overlay"),
    wipeDivider: $("wipe-divider"),
    wipeHandle: $("wipe-handle"),
    badgeLeft: $("badge-left"),
    badgeRight: $("badge-right"),

    roleFilters: $("role-filters"),
    paletteGrid: $("palette-grid"),
    cntAll: $("cnt-all"),
    cntBase: $("cnt-base"),
    cntSh1: $("cnt-shadow1"),
    cntSh2: $("cnt-shadow2"),
    cntHl: $("cnt-highlight"),

    statLine: $("stat-line"),
    statSh1: $("stat-sh1"),
    statSh2: $("stat-sh2"),
    statHl: $("stat-hl"),
  };

  function setLoading(show, msg = "正在执行矢量化与色指定分类...") {
    el.loadingText.textContent = msg;
    el.loadingOverlay.hidden = !show;
  }

  function cacheBuster() {
    return `v=${state.version}`;
  }

  async function fetchSvgText(svgName) {
    const key = `${state.jobId}:${state.version}:${svgName}`;
    if (state.svgCache[key]) return state.svgCache[key];
    const resp = await fetch(`/api/jobs/${state.jobId}/svg/${svgName}?${cacheBuster()}`);
    if (!resp.ok) throw new Error(`SVG fetch failed: ${svgName}`);
    const text = await resp.text();
    state.svgCache[key] = text;
    return text;
  }

  function applyLiveLayerVisibility(container) {
    const svg = container.querySelector("svg");
    if (!svg) return;
    for (const [layerId, visible] of Object.entries(state.layerVis)) {
      const g = svg.querySelector(`#${layerId}`);
      if (g) {
        g.style.display = visible ? "" : "none";
      }
    }
  }

  /**
   * Render a given stage into a slot container (either crisp PNG or inline vector SVG).
   */
  async function renderStageIntoSlot(slotEl, stageName) {
    if (!state.jobId) return;

    if (stageName === "lineart") {
      const svgText = await fetchSvgText("lineart");
      slotEl.innerHTML = svgText;
      return;
    }

    if (stageName === "trace") {
      if (state.traceSubmode === "vector") {
        const svgText = await fetchSvgText("trace");
        slotEl.innerHTML = svgText;
      } else {
        slotEl.innerHTML = `<img src="/api/jobs/${state.jobId}/stage/retas?${cacheBuster()}" alt="RETAS Binarized Trace" />`;
      }
      return;
    }

    if (stageName === "role_map") {
      if (state.layerSubmode === "live_svg") {
        const svgText = await fetchSvgText("layered");
        slotEl.innerHTML = svgText;
        applyLiveLayerVisibility(slotEl);
      } else {
        slotEl.innerHTML = `<img src="/api/jobs/${state.jobId}/stage/role_map?${cacheBuster()}" alt="Layer Role Map" />`;
      }
      return;
    }

    // original or cel -> crisp lossless PNG
    slotEl.innerHTML = `<img src="/api/jobs/${state.jobId}/stage/${stageName}?${cacheBuster()}" alt="${stageName}" />`;
  }

  function updateArtboardSize() {
    const vp = el.canvasViewport.getBoundingClientRect();
    if (!vp.width || !vp.height) return;
    const pad = 36;
    const availW = Math.max(240, vp.width - pad * 2);
    const availH = Math.max(240, vp.height - pad * 2);
    const aspect = state.width / Math.max(1, state.height);

    let drawW = availW;
    let drawH = drawW / aspect;
    if (drawH > availH) {
      drawH = availH;
      drawW = drawH * aspect;
    }
    state.baseArtWidth = Math.round(drawW);
    state.baseArtHeight = Math.round(drawH);
    el.artboard.style.width = `${state.baseArtWidth}px`;
    el.artboard.style.height = `${state.baseArtHeight}px`;
    applyTransform();
  }

  function applyTransform() {
    el.artboardWrap.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    el.zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function updateWipeGeometry() {
    if (state.wipeEnabled) {
      const rightClip = Math.max(0, Math.min(100, 100 - state.wipePct));
      el.slotLeft.style.display = "";
      el.slotLeft.style.clipPath = `inset(0 ${rightClip}% 0 0)`;
      el.wipeDivider.style.display = "";
      el.wipeDivider.style.left = `${state.wipePct}%`;
      el.wipeHandle.setAttribute("aria-valuenow", String(Math.round(state.wipePct)));
      el.badgeLeft.style.display = "";
      el.badgeRight.style.display = "";
      el.badgeLeft.textContent = STAGE_META[state.wipeLeft]?.label || state.wipeLeft;
      el.badgeRight.textContent = STAGE_META[state.wipeRight]?.label || state.wipeRight;
    } else {
      el.slotLeft.style.display = "none";
      el.wipeDivider.style.display = "none";
      el.badgeLeft.style.display = "none";
      el.badgeRight.style.display = "";
      el.badgeRight.textContent = STAGE_META[state.activeStage]?.label || state.activeStage;
    }
  }

  function updateSubmodeBar() {
    const relevantStage = state.wipeEnabled ? state.wipeRight : state.activeStage;
    if (relevantStage === "trace") {
      el.submodeBar.hidden = false;
      el.submodeA.textContent = "SVG 矢量";
      el.submodeB.textContent = "RETAS 二值PNG";
      el.submodeA.classList.toggle("active", state.traceSubmode === "vector");
      el.submodeB.classList.toggle("active", state.traceSubmode === "retas");
    } else if (relevantStage === "role_map") {
      el.submodeBar.hidden = false;
      el.submodeA.textContent = "分层色检图";
      el.submodeB.textContent = "实色SVG切换";
      el.submodeA.classList.toggle("active", state.layerSubmode === "role_map");
      el.submodeB.classList.toggle("active", state.layerSubmode === "live_svg");
    } else {
      el.submodeBar.hidden = true;
    }
  }

  function syncStageSelectionUI() {
    const current = state.wipeEnabled ? state.wipeRight : state.activeStage;
    el.stageList.querySelectorAll(".stage-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.stage === current);
    });
    el.wipeLeftSelect.value = state.wipeLeft;
    el.wipeRightSelect.value = state.wipeRight;
    el.wipePresets.querySelectorAll(".preset-btn").forEach((btn) => {
      const match =
        state.wipeEnabled &&
        btn.dataset.left === state.wipeLeft &&
        btn.dataset.right === state.wipeRight;
      btn.classList.toggle("active", match);
    });
    updateSubmodeBar();
  }

  async function refreshCanvas() {
    if (!state.jobId) return;
    syncStageSelectionUI();
    updateWipeGeometry();

    if (state.wipeEnabled) {
      await Promise.all([
        renderStageIntoSlot(el.slotLeft, state.wipeLeft),
        renderStageIntoSlot(el.slotRight, state.wipeRight),
      ]);
    } else {
      await renderStageIntoSlot(el.slotRight, state.activeStage);
    }
  }

  function renderPalette() {
    const fgEntries = state.palette.filter((e) => e.role !== "background");
    const counts = { all: fgEntries.length, base: 0, shadow1: 0, shadow2: 0, highlight: 0 };
    for (const e of fgEntries) {
      if (counts[e.role] !== undefined) counts[e.role]++;
    }
    el.cntAll.textContent = counts.all;
    el.cntBase.textContent = counts.base;
    el.cntSh1.textContent = counts.shadow1;
    el.cntSh2.textContent = counts.shadow2;
    el.cntHl.textContent = counts.highlight;

    const filtered =
      state.activeFilter === "all"
        ? fgEntries
        : fgEntries.filter((e) => e.role === state.activeFilter);

    el.paletteGrid.innerHTML = "";
    if (!filtered.length) {
      el.paletteGrid.innerHTML = `<div style="grid-column:1/-1;text-align:center;color:var(--text-muted);padding:24px 8px;font-size:12px;">该分类下暂无色块</div>`;
      return;
    }

    for (const entry of filtered) {
      const card = document.createElement("div");
      card.className = "swatch-card";
      card.dataset.colorId = String(entry.id);
      card.innerHTML = `
        <div class="swatch-top">
          <div class="swatch-chip" style="background:${entry.hex}"></div>
          <div class="swatch-meta">
            <span class="swatch-name" title="${entry.label_ja} (材质组 #${entry.family_id})">${entry.label_ja}</span>
            <span class="swatch-hex">${entry.hex}</span>
          </div>
        </div>
        <div class="swatch-bottom">
          <span class="swatch-cov">占比 ${entry.coverage_pct.toFixed(1)}%</span>
          <button class="role-badge role-${entry.role}" data-id="${entry.id}" data-role="${entry.role}" title="点击切换角色 (基础色 → 1影 → 2影 → 高光)">${ROLE_JA[entry.role] || entry.role_ja}</button>
        </div>
      `;

      // Hover card -> show region isolation highlight overlay on canvas
      card.addEventListener("mouseenter", () => {
        if (!state.jobId) return;
        el.highlightOverlay.src = `/api/jobs/${state.jobId}/highlight/${entry.id}?${cacheBuster()}`;
        el.highlightOverlay.hidden = false;
      });
      card.addEventListener("mouseleave", () => {
        el.highlightOverlay.hidden = true;
      });

      // Click role badge -> cycle role and fast-update backend Stage 04 & 05!
      const badgeBtn = card.querySelector(".role-badge");
      badgeBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const curIdx = ROLE_CYCLE.indexOf(entry.role);
        const nextRole = ROLE_CYCLE[(curIdx + 1) % ROLE_CYCLE.length];
        await applyRoleOverride(entry.id, nextRole);
      });

      el.paletteGrid.appendChild(card);
    }
  }

  function applyJobData(data) {
    state.jobId = data.job_id;
    state.version = data.version;
    state.width = data.width;
    state.height = data.height;
    state.palette = data.palette || [];

    // Metrics
    el.metricRes.textContent = `${data.width} × ${data.height}`;
    el.metricPaths.textContent = `${data.vector_stats?.total_paths ?? 0} 条 SVG 路径`;
    el.metricTime.textContent = `${data.elapsed_ms} ms`;

    el.statLine.textContent = data.vector_stats?.lineart_paths ?? 0;
    el.statSh1.textContent = data.vector_stats?.trace_shadow1_paths ?? 0;
    el.statSh2.textContent = data.vector_stats?.trace_shadow2_paths ?? 0;
    el.statHl.textContent = data.vector_stats?.trace_highlight_paths ?? 0;

    // Sync sliders with backend config
    if (data.config) {
      el.paramColors.value = data.config.n_colors;
      el.valColors.textContent = data.config.n_colors;
      el.paramSens.value = data.config.line_sensitivity;
      el.valSens.textContent = Number(data.config.line_sensitivity).toFixed(2);
      el.paramSmooth.value = data.config.smooth_strength;
      el.valSmooth.textContent = data.config.smooth_strength;
      el.paramTrace.value = data.config.trace_thickness;
      el.valTrace.textContent = `${data.config.trace_thickness} px`;
    }

    updateArtboardSize();
    renderPalette();
  }

  async function loadDemo() {
    setLoading(true, "正在对示例原画执行 5 阶段矢量化...");
    try {
      state.roleOverrides = {};
      const resp = await fetch("/api/demo", { method: "POST" });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      applyJobData(data);
      await refreshCanvas();
    } catch (err) {
      console.error(err);
      alert("加载示例原画失败: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    setLoading(true, `正在对 ${file.name} 执行矢量化与阴影指定线提取...`);
    try {
      state.roleOverrides = {};
      const form = new FormData();
      form.append("file", file);
      form.append("n_colors", el.paramColors.value);
      form.append("smooth_strength", el.paramSmooth.value);
      form.append("line_sensitivity", el.paramSens.value);
      form.append("trace_thickness", el.paramTrace.value);
      const resp = await fetch("/api/process", { method: "POST", body: form });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      applyJobData(data);
      await refreshCanvas();
    } catch (err) {
      console.error(err);
      alert("图像处理失败: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function reprocessWithParams() {
    if (!state.jobId) return;
    setLoading(true, "正在按新参数重新计算...");
    try {
      state.roleOverrides = {};
      const resp = await fetch(`/api/jobs/${state.jobId}/reprocess`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_colors: Number(el.paramColors.value),
          smooth_strength: Number(el.paramSmooth.value),
          line_sensitivity: Number(el.paramSens.value),
          trace_thickness: Number(el.paramTrace.value),
          distinguish_shadow2_color: true,
        }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      applyJobData(data);
      await refreshCanvas();
    } catch (err) {
      console.error(err);
      alert("重新计算失败: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function applyRoleOverride(colorId, newRole) {
    if (!state.jobId) return;
    state.roleOverrides[String(colorId)] = newRole;
    el.highlightOverlay.hidden = true;
    setLoading(true, "正在重新构建阴影指定线与分层...");
    try {
      const resp = await fetch(`/api/jobs/${state.jobId}/roles`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role_overrides: state.roleOverrides }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      applyJobData(data);
      await refreshCanvas();
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  }

  function triggerDownload(url) {
    if (!state.jobId) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // =========================================================================
  // Event Wiring
  // =========================================================================

  // Stage buttons
  el.stageList.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".stage-item");
    if (!btn) return;
    const stage = btn.dataset.stage;
    state.activeStage = stage;
    if (state.wipeEnabled) {
      if (stage === "original") {
        // Clicking stage 01 switches cleanly to full original view
        state.wipeEnabled = false;
        el.wipeToggle.checked = false;
      } else {
        state.wipeRight = stage;
        if (state.wipeLeft === stage) state.wipeLeft = "original";
      }
    }
    if (stage === "role_map") {
      // Show role inspection color map by default when picking stage 05
      state.layerSubmode = "role_map";
    }
    await refreshCanvas();
  });

  // Submode buttons (Stage 04: SVG vs RETAS / Stage 05: Role Map vs Live SVG)
  el.submodeA.addEventListener("click", async () => {
    const cur = state.wipeEnabled ? state.wipeRight : state.activeStage;
    if (cur === "trace") state.traceSubmode = "vector";
    if (cur === "role_map") state.layerSubmode = "role_map";
    await refreshCanvas();
  });
  el.submodeB.addEventListener("click", async () => {
    const cur = state.wipeEnabled ? state.wipeRight : state.activeStage;
    if (cur === "trace") state.traceSubmode = "retas";
    if (cur === "role_map") state.layerSubmode = "live_svg";
    await refreshCanvas();
  });

  // Wipe toggle & presets
  el.wipeToggle.addEventListener("change", async () => {
    state.wipeEnabled = el.wipeToggle.checked;
    if (state.wipeEnabled && state.wipeLeft === state.wipeRight) {
      state.wipeLeft = "original";
      state.wipeRight = state.activeStage === "original" ? "trace" : state.activeStage;
    }
    await refreshCanvas();
  });

  el.wipePresets.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".preset-btn");
    if (!btn) return;
    state.wipeEnabled = true;
    el.wipeToggle.checked = true;
    state.wipeLeft = btn.dataset.left;
    state.wipeRight = btn.dataset.right;
    state.activeStage = btn.dataset.right;
    if (state.wipeRight === "role_map") state.layerSubmode = "role_map";
    await refreshCanvas();
  });

  el.wipeLeftSelect.addEventListener("change", async () => {
    state.wipeEnabled = true;
    el.wipeToggle.checked = true;
    state.wipeLeft = el.wipeLeftSelect.value;
    await refreshCanvas();
  });

  el.wipeRightSelect.addEventListener("change", async () => {
    state.wipeEnabled = true;
    el.wipeToggle.checked = true;
    state.wipeRight = el.wipeRightSelect.value;
    state.activeStage = el.wipeRightSelect.value;
    await refreshCanvas();
  });

  // Live SVG layer toggles -> automatically switches Stage 05 into live_svg mode if needed
  el.layerToggles.addEventListener("change", async (ev) => {
    const cb = ev.target.closest('input[type="checkbox"]');
    if (!cb) return;
    state.layerVis[cb.dataset.layer] = cb.checked;

    const showingLayered =
      (state.wipeEnabled && (state.wipeLeft === "role_map" || state.wipeRight === "role_map")) ||
      (!state.wipeEnabled && state.activeStage === "role_map");

    if (!showingLayered || state.layerSubmode !== "live_svg") {
      state.layerSubmode = "live_svg";
      if (state.wipeEnabled) {
        state.wipeRight = "role_map";
      } else {
        state.activeStage = "role_map";
      }
      await refreshCanvas();
    } else {
      applyLiveLayerVisibility(el.slotLeft);
      applyLiveLayerVisibility(el.slotRight);
    }
  });

  // Parameter sliders
  el.paramColors.addEventListener("input", () => (el.valColors.textContent = el.paramColors.value));
  el.paramSens.addEventListener("input", () => (el.valSens.textContent = Number(el.paramSens.value).toFixed(2)));
  el.paramSmooth.addEventListener("input", () => (el.valSmooth.textContent = el.paramSmooth.value));
  el.paramTrace.addEventListener("input", () => (el.valTrace.textContent = `${el.paramTrace.value} px`));
  el.btnReprocess.addEventListener("click", reprocessWithParams);

  // Role filters
  el.roleFilters.addEventListener("click", (ev) => {
    const pill = ev.target.closest(".filter-pill");
    if (!pill) return;
    state.activeFilter = pill.dataset.filter;
    el.roleFilters.querySelectorAll(".filter-pill").forEach((p) => {
      p.classList.toggle("active", p === pill);
    });
    renderPalette();
  });

  // Wipe slider dragging (mouse + touch)
  let draggingWipe = false;
  function updateWipeFromClientX(clientX) {
    const rect = el.artboard.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    state.wipePct = Math.max(0, Math.min(100, pct));
    updateWipeGeometry();
  }

  el.wipeHandle.addEventListener("pointerdown", (ev) => {
    draggingWipe = true;
    el.wipeHandle.setPointerCapture(ev.pointerId);
    ev.stopPropagation();
  });

  window.addEventListener("pointermove", (ev) => {
    if (draggingWipe) {
      updateWipeFromClientX(ev.clientX);
    }
  });

  window.addEventListener("pointerup", () => {
    draggingWipe = false;
  });

  el.wipeHandle.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft") {
      state.wipePct = Math.max(0, state.wipePct - 3);
      updateWipeGeometry();
    } else if (ev.key === "ArrowRight") {
      state.wipePct = Math.min(100, state.wipePct + 3);
      updateWipeGeometry();
    }
  });

  // Zoom & Pan controls
  function setZoom(nextZoom) {
    state.zoom = Math.max(0.4, Math.min(5.0, nextZoom));
    if (state.zoom <= 1) {
      state.panX = 0;
      state.panY = 0;
    }
    applyTransform();
  }

  el.btnZoomIn.addEventListener("click", () => setZoom(state.zoom * 1.25));
  el.btnZoomOut.addEventListener("click", () => setZoom(state.zoom / 1.25));
  el.btnZoomFit.addEventListener("click", () => {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyTransform();
  });

  el.canvasViewport.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.12 : 0.89;
      setZoom(state.zoom * factor);
    },
    { passive: false }
  );

  let panning = false;
  let panStartX = 0;
  let panStartY = 0;
  el.canvasViewport.addEventListener("pointerdown", (ev) => {
    if (draggingWipe || ev.target.closest(".wipe-handle")) return;
    if (state.zoom <= 1) {
      // Allow clicking anywhere on artboard to jump wipe position when at Fit zoom!
      if (state.wipeEnabled && ev.target.closest(".artboard")) {
        draggingWipe = true;
        updateWipeFromClientX(ev.clientX);
      }
      return;
    }
    panning = true;
    panStartX = ev.clientX - state.panX;
    panStartY = ev.clientY - state.panY;
  });

  window.addEventListener("pointermove", (ev) => {
    if (!panning) return;
    state.panX = ev.clientX - panStartX;
    state.panY = ev.clientY - panStartY;
    applyTransform();
  });

  window.addEventListener("pointerup", () => {
    panning = false;
  });

  // Upload & Drag-and-Drop
  el.btnUpload.addEventListener("click", () => el.fileInput.click());
  el.btnDemo.addEventListener("click", loadDemo);
  el.fileInput.addEventListener("change", () => {
    const file = el.fileInput.files?.[0];
    if (file) uploadFile(file);
    el.fileInput.value = "";
  });

  let dragCounter = 0;
  window.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    dragCounter++;
    el.dropOverlay.hidden = false;
  });
  window.addEventListener("dragover", (ev) => ev.preventDefault());
  window.addEventListener("dragleave", () => {
    dragCounter = Math.max(0, dragCounter - 1);
    if (dragCounter === 0) el.dropOverlay.hidden = true;
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dragCounter = 0;
    el.dropOverlay.hidden = true;
    const file = ev.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      uploadFile(file);
    }
  });

  // Exports
  el.btnExpSvg.addEventListener("click", () =>
    triggerDownload(`/api/jobs/${state.jobId}/svg/layered?download=1&${cacheBuster()}`)
  );
  el.btnExpLineSvg.addEventListener("click", () =>
    triggerDownload(`/api/jobs/${state.jobId}/svg/lineart?download=1&${cacheBuster()}`)
  );
  el.btnExpRetas.addEventListener("click", () =>
    triggerDownload(`/api/jobs/${state.jobId}/export/retas?${cacheBuster()}`)
  );
  el.btnExpPsd.addEventListener("click", () =>
    triggerDownload(`/api/jobs/${state.jobId}/export/psd?${cacheBuster()}`)
  );
  el.btnExpJson.addEventListener("click", () =>
    triggerDownload(`/api/jobs/${state.jobId}/export/palette?${cacheBuster()}`)
  );

  window.addEventListener("resize", updateArtboardSize);

  // Boot with Demo Portrait!
  loadDemo();
})();
