// EdgeMine AV clip explorer: static viewer for exported clip bundles under viewer/clips/.
// No backend and no external dependencies; serve the folder with any static file server.
(function () {
  "use strict";

  const ROLE_OTHER = 0;
  const ROLE_RELATED = 1;
  const ROLE_PRIMARY = 2;
  const COLORS = {
    primary: "#ff4d3d",
    related: "#22d3ee",
    other: "rgba(170, 182, 198, 0.55)",
    ego: "#7dd3fc",
  };
  const FAMILY_LABELS = {
    cut_in: "cut-in",
    hard_brake: "hard brake",
    close_vru: "close VRU",
    unprotected_turn: "unprotected turn",
    lane_change: "lane change",
    low_ttc: "low TTC",
    refav_query: "RefAV query",
  };
  const BASE_FRAME_MS = 500; // clips are sampled at 2 Hz

  const state = {
    manifest: null,
    clips: new Map(),
    clip: null,
    clipId: null,
    frame: 0,
    playing: false,
    speed: 1,
    timer: null,
    showOther: false,
    showPrimary: true,
    bevMode: "ego",
    images: [],
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    clipList: $("clipList"),
    clipCount: $("clipCount"),
    topbarMeta: $("topbarMeta"),
    clipTitle: $("clipTitle"),
    clipSub: $("clipSub"),
    cameraImg: $("cameraImg"),
    cameraWrap: $("cameraWrap"),
    cameraCanvas: $("cameraCanvas"),
    camInfo: $("camInfo"),
    peakTag: $("peakTag"),
    fovTag: $("fovTag"),
    bevWrap: $("bevWrap"),
    bevCanvas: $("bevCanvas"),
    bevInfo: $("bevInfo"),
    bevFrameLabel: $("bevFrameLabel"),
    playBtn: $("playBtn"),
    prevBtn: $("prevBtn"),
    nextBtn: $("nextBtn"),
    scrubber: $("scrubber"),
    peakMarker: $("peakMarker"),
    ticks: $("ticks"),
    frameReadout: $("frameReadout"),
    triage: $("triage"),
    showPrimary: $("showPrimary"),
    showOther: $("showOther"),
    modeEgo: $("modeEgo"),
    modeCity: $("modeCity"),
  };

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Failed to load " + url + " (" + res.status + ")");
    return res.json();
  }

  function familyLabel(clip) {
    return FAMILY_LABELS[clip.family] || clip.family;
  }

  function severityOf(clip) {
    const card = clip.triage_card || {};
    return { value: card.severity, tier: card.severity_tier || "" };
  }

  function trackIndexById(clip) {
    const map = new Map();
    clip.tracks.forEach((t, i) => map.set(t.track_id, i));
    return map;
  }

  function roleOfTrack(clip, trackIdx) {
    if (!clip._roles) {
      const byId = trackIndexById(clip);
      const roles = new Map();
      const primary = byId.get(clip.primary_track_id);
      if (primary !== undefined) roles.set(primary, ROLE_PRIMARY);
      (clip.related_track_ids || []).forEach((id) => {
        const i = byId.get(id);
        if (i !== undefined && !roles.has(i)) roles.set(i, ROLE_RELATED);
      });
      clip._roles = roles;
    }
    return clip._roles.get(trackIdx) || ROLE_OTHER;
  }

  function peakIndex(clip) {
    const i = clip.frames.findIndex((f) => f.is_peak);
    return i >= 0 ? i : 0;
  }

  // ---------- sidebar ----------
  function renderClipList() {
    el.clipList.innerHTML = "";
    state.manifest.clips.forEach((entry) => {
      const clip = state.clips.get(entry.clip_id);
      const sev = severityOf(clip);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-item";
      btn.dataset.clipId = entry.clip_id;
      btn.setAttribute("role", "option");
      const source = entry.source === "query" ? "RefAV" : "proactive";
      const badgeClass = entry.source === "query" ? "badge query" : "badge family";
      const promptLine = entry.prompt ? '<div class="muted" style="font-size:11.5px">"' + escapeHtml(entry.prompt) + '"</div>' : "";
      btn.innerHTML =
        '<div class="title">' + escapeHtml(entry.headline) + "</div>" +
        promptLine +
        '<div class="row">' +
        '<span class="' + badgeClass + '">' + source + " · " + escapeHtml(familyLabel(entry)) + "</span>" +
        '<span class="badge sev sev-' + escapeHtml(sev.tier) + '">' + escapeHtml(sev.tier) + " " + fmt(sev.value, 2) + "</span>" +
        (entry.camera_visible ? "" : '<span class="badge fov">out of FOV</span>') +
        "</div>";
      btn.addEventListener("click", () => loadClip(entry.clip_id));
      el.clipList.appendChild(btn);
    });
    el.clipCount.textContent = state.manifest.clips.length + " clips";
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function fmt(v, digits) {
    if (v == null || Number.isNaN(v)) return "n/a";
    return Number(v).toFixed(digits);
  }

  // ---------- clip loading ----------
  async function loadClip(clipId) {
    pause();
    const clip = state.clips.get(clipId);
    state.clip = clip;
    state.clipId = clipId;
    state.images = clip.frames.map((f) => {
      const img = new Image();
      img.src = "./clips/" + clipId + "/" + f.image;
      return img;
    });
    await Promise.all(
      state.images.map(
        (img) =>
          new Promise((resolve) => {
            if (img.complete) resolve();
            else {
              img.addEventListener("load", resolve, { once: true });
              img.addEventListener("error", resolve, { once: true });
            }
          })
      )
    );
    Array.from(el.clipList.children).forEach((b) => {
      const active = b.dataset.clipId === clipId;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    const card = clip.triage_card;
    el.clipTitle.textContent = card.headline;
    const bits = [
      clip.source === "query" ? "RefAV query result" : "Proactive mining · " + familyLabel(clip),
      "log " + clip.log_id.slice(0, 8),
      clip.frames.length + " frames at " + state.manifest.frame_rate_hz + " Hz",
      fmt(card.duration_s, 1) + " s window",
    ];
    el.clipSub.textContent = bits.join("  ·  ");
    el.scrubber.max = String(clip.frames.length - 1);
    renderTicks(clip);
    renderTriage(clip);
    setFrame(peakIndex(clip));
  }

  function renderTicks(clip) {
    el.ticks.innerHTML = "";
    const n = clip.frames.length;
    clip.frames.forEach((f, i) => {
      const t = document.createElement("i");
      t.style.left = tickPosition(i, n);
      el.ticks.appendChild(t);
    });
    const p = peakIndex(clip);
    el.peakMarker.style.left = tickPosition(p, n);
  }

  function tickPosition(i, n) {
    // Range inputs inset the thumb by half its width; approximate with a small padding.
    const frac = n > 1 ? i / (n - 1) : 0;
    return "calc(" + (frac * 100).toFixed(3) + "% + " + ((0.5 - frac) * 14).toFixed(2) + "px)";
  }

  // ---------- frames ----------
  function setFrame(i) {
    const clip = state.clip;
    if (!clip) return;
    const n = clip.frames.length;
    state.frame = Math.max(0, Math.min(n - 1, i));
    const f = clip.frames[state.frame];
    el.cameraImg.src = state.images[state.frame].src;
    el.scrubber.value = String(state.frame);
    const t0 = clip.frames[0].timestamp_ns;
    const offset = (f.timestamp_ns - t0) / 1e9;
    const peak = peakIndex(clip);
    const peakOffset = (clip.frames[peak].timestamp_ns - t0) / 1e9;
    const rel = offset - peakOffset;
    el.frameReadout.textContent =
      "frame " + (state.frame + 1) + "/" + n + "  ·  t+" + offset.toFixed(1) + " s  ·  " +
      (Math.abs(rel) < 1e-6 ? "peak" : (rel > 0 ? "+" : "") + rel.toFixed(1) + " s from peak");
    el.peakTag.hidden = !f.is_peak;
    const primaryVisible = primaryInCamera(clip, f);
    el.fovTag.hidden = primaryVisible || clip.primary_track_id === "EGO_VEHICLE";
    el.camInfo.textContent = f.width + "x" + f.height;
    drawCamera();
    drawBev();
  }

  function primaryInCamera(clip, f) {
    const byId = trackIndexById(clip);
    const p = byId.get(clip.primary_track_id);
    return f.boxes.some((b) => b[0] === p);
  }

  function step(delta) {
    pause();
    setFrame(state.frame + delta);
  }

  function play() {
    if (!state.clip) return;
    if (state.frame >= state.clip.frames.length - 1) setFrame(0);
    state.playing = true;
    el.playBtn.innerHTML = "&#10074;&#10074;";
    el.playBtn.setAttribute("aria-label", "Pause");
    schedule();
  }

  function schedule() {
    clearTimeout(state.timer);
    state.timer = setTimeout(() => {
      if (!state.playing) return;
      if (state.frame >= state.clip.frames.length - 1) {
        pause();
        return;
      }
      setFrame(state.frame + 1);
      schedule();
    }, BASE_FRAME_MS / state.speed);
  }

  function pause() {
    state.playing = false;
    clearTimeout(state.timer);
    el.playBtn.innerHTML = "&#9654;";
    el.playBtn.setAttribute("aria-label", "Play");
  }

  function togglePlay() {
    if (state.playing) pause();
    else play();
  }

  // ---------- camera overlay ----------
  function fitCanvas(canvas, cssW, cssH) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(cssW * dpr));
    canvas.height = Math.max(1, Math.round(cssH * dpr));
    canvas.style.width = cssW + "px";
    canvas.style.height = cssH + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function drawCamera() {
    const clip = state.clip;
    if (!clip) return;
    const f = clip.frames[state.frame];
    const wrapRect = el.cameraWrap.getBoundingClientRect();
    const imgRect = el.cameraImg.getBoundingClientRect();
    const dispW = imgRect.width || (wrapRect.height * f.width) / f.height;
    const dispH = imgRect.height || wrapRect.height;
    const canvas = el.cameraCanvas;
    const ctx = fitCanvas(canvas, dispW, dispH);
    canvas.style.left = imgRect.left - wrapRect.left + "px";
    canvas.style.top = imgRect.top - wrapRect.top + "px";
    const sx = dispW / f.width;
    const sy = dispH / f.height;

    const order = [ROLE_OTHER, ROLE_RELATED, ROLE_PRIMARY];
    const labels = [];
    order.forEach((role) => {
      f.boxes.forEach((b) => {
        if (b[1] !== role) return;
        if (role === ROLE_OTHER && !state.showOther) return;
        if (role !== ROLE_OTHER && !state.showPrimary) return;
        const x = b[2] * sx;
        const y = b[3] * sy;
        const w = (b[4] - b[2]) * sx;
        const h = (b[5] - b[3]) * sy;
        if (role === ROLE_OTHER) {
          ctx.strokeStyle = COLORS.other;
          ctx.lineWidth = 1;
        } else if (role === ROLE_RELATED) {
          ctx.strokeStyle = COLORS.related;
          ctx.lineWidth = 2;
        } else {
          ctx.strokeStyle = COLORS.primary;
          ctx.lineWidth = 2.5;
        }
        ctx.strokeRect(x, y, w, h);
        if (role !== ROLE_OTHER) {
          const label = (role === ROLE_PRIMARY ? "primary: " : "related: ") + categoryLabel(clip, b[0]);
          labels.push({ label, x, y, h, color: role === ROLE_PRIMARY ? COLORS.primary : COLORS.related, role });
        }
      });
    });
    // Place labels after all boxes, primary first, and stack a label below its box when it
    // would overlap a label that is already placed.
    labels.sort((a, b) => b.role - a.role);
    const placed = [];
    labels.forEach((l) => {
      ctx.font = "600 11px Inter, Segoe UI, Arial, sans-serif";
      const w = ctx.measureText(l.label).width + 8;
      const lh = 15;
      const lx = Math.max(0, Math.min(l.x, dispW - w - 1));
      const candidates = [l.y - lh - 1, l.y + l.h + 1, l.y + 1, l.y - 2 * lh - 3];
      let ly = candidates[0];
      for (const cy of candidates) {
        const yy = Math.max(0, Math.min(cy, dispH - lh));
        const hit = placed.some((p) => lx < p.x + p.w && lx + w > p.x && yy < p.y + lh && yy + lh > p.y);
        if (!hit) { ly = yy; break; }
      }
      placed.push({ x: lx, y: ly, w });
      ctx.fillStyle = l.color;
      ctx.fillRect(lx, ly, w, lh);
      ctx.fillStyle = "#0b0f14";
      ctx.fillText(l.label, lx + 4, ly + 11);
    });
  }

  function categoryLabel(clip, idx) {
    const t = clip.tracks[idx];
    if (!t) return "object";
    return t.category.toLowerCase().replace(/_/g, " ");
  }

  // ---------- BEV ----------
  function boxCorners(o) {
    const [, x, y, yaw, length, width] = o;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const hl = length / 2;
    const hw = width / 2;
    return [
      [hl, hw],
      [hl, -hw],
      [-hl, -hw],
      [-hl, hw],
    ].map(([a, b]) => [x + a * c - b * s, y + a * s + b * c]);
  }

  function drawBev() {
    const clip = state.clip;
    if (!clip) return;
    const f = clip.frames[state.frame];
    const rect = el.bevWrap.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    const ctx = fitCanvas(el.bevCanvas, W, H);
    ctx.fillStyle = "#070a0e";
    ctx.fillRect(0, 0, W, H);

    const ego = f.ego_pose;
    const egoCentered = state.bevMode === "ego";
    el.bevFrameLabel.textContent = egoCentered ? "ego-centered" : "city frame";

    // View transform: world (city) -> screen pixels.
    let toScreen;
    let scale;
    if (egoCentered) {
      const rangeAhead = 45;
      const rangeBehind = 25;
      scale = Math.min(H / (rangeAhead + rangeBehind), W / 70);
      const cx = W / 2;
      const cy = (H * rangeAhead) / (rangeAhead + rangeBehind);
      const cyaw = Math.cos(ego.yaw);
      const syaw = Math.sin(ego.yaw);
      toScreen = (x, y) => {
        const dx = x - ego.x;
        const dy = y - ego.y;
        const fwd = dx * cyaw + dy * syaw;
        const left = -dx * syaw + dy * cyaw;
        return [cx - left * scale, cy - fwd * scale];
      };
    } else {
      // Fixed extent over the whole clip so the view does not jump between frames.
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      clip.frames.forEach((fr) => {
        minX = Math.min(minX, fr.ego_pose.x - 35);
        maxX = Math.max(maxX, fr.ego_pose.x + 35);
        minY = Math.min(minY, fr.ego_pose.y - 35);
        maxY = Math.max(maxY, fr.ego_pose.y + 35);
      });
      scale = Math.min(W / (maxX - minX), H / (maxY - minY));
      const ox = (W - (maxX - minX) * scale) / 2;
      const oy = (H - (maxY - minY) * scale) / 2;
      toScreen = (x, y) => [ox + (x - minX) * scale, H - oy - (y - minY) * scale];
    }

    const path = (pts, close) => {
      ctx.beginPath();
      pts.forEach((p, i) => {
        const [sx, sy] = toScreen(p[0], p[1]);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      if (close) ctx.closePath();
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, W, H);
    ctx.clip();

    // Drivable area.
    (clip.bev.drivable_polygons || []).forEach((poly) => {
      path(poly, true);
      ctx.fillStyle = "#172231";
      ctx.fill();
      ctx.strokeStyle = "#2b3c52";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // Lane centerlines.
    ctx.setLineDash([5, 6]);
    ctx.strokeStyle = "#3d516b";
    ctx.lineWidth = 1;
    (clip.bev.lane_centerlines || []).forEach((line) => {
      path(line, false);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Distance rings around the ego vehicle.
    const [ex, ey] = toScreen(ego.x, ego.y);
    [10, 20, 30, 40, 50].forEach((r) => {
      ctx.beginPath();
      ctx.arc(ex, ey, r * scale, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(125, 160, 200, 0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "rgba(150, 175, 205, 0.6)";
      ctx.font = "10px Inter, Segoe UI, Arial, sans-serif";
      ctx.fillText(r + " m", ex + 3, ey - r * scale + 11);
    });

    // Ego trail over the clip.
    ctx.beginPath();
    clip.frames.forEach((fr, i) => {
      const [sx, sy] = toScreen(fr.ego_pose.x, fr.ego_pose.y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.strokeStyle = "rgba(125, 211, 252, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Objects: others first, then related, then primary, ego drawn as an object with its own color.
    const objs = f.objects.map((o) => ({ o, role: roleOfTrack(clip, o[0]), isEgo: clip.tracks[o[0]] && clip.tracks[o[0]].is_ego }));
    const rank = (a) => (a.isEgo ? 3 : a.role);
    objs.sort((a, b) => rank(a) - rank(b));
    objs.forEach(({ o, role, isEgo }) => {
      if (!isEgo && role === ROLE_OTHER && !state.showOther) return;
      if (!isEgo && role !== ROLE_OTHER && !state.showPrimary) return;
      const corners = boxCorners(o).map((p) => toScreen(p[0], p[1]));
      ctx.beginPath();
      corners.forEach(([sx, sy], i) => (i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
      ctx.closePath();
      let color = COLORS.other;
      let fill = "rgba(170, 182, 198, 0.18)";
      let lw = 1;
      if (isEgo) {
        color = COLORS.ego;
        fill = "rgba(125, 211, 252, 0.55)";
        lw = 1.5;
      } else if (role === ROLE_PRIMARY) {
        color = COLORS.primary;
        fill = "rgba(255, 77, 61, 0.55)";
        lw = 2;
      } else if (role === ROLE_RELATED) {
        color = COLORS.related;
        fill = "rgba(34, 211, 238, 0.45)";
        lw = 2;
      }
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();
      // Heading tick from the center to the front edge.
      const [fx, fy] = toScreen(o[1], o[2]);
      const front = [(corners[0][0] + corners[1][0]) / 2, (corners[0][1] + corners[1][1]) / 2];
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(front[0], front[1]);
      ctx.stroke();
      if (!isEgo && role !== ROLE_OTHER) {
        ctx.font = "600 11px Inter, Segoe UI, Arial, sans-serif";
        ctx.fillStyle = color;
        ctx.fillText(categoryLabel(clip, o[0]), fx + 7, fy - 6);
      }
      if (isEgo) {
        ctx.font = "600 11px Inter, Segoe UI, Arial, sans-serif";
        ctx.fillStyle = COLORS.ego;
        ctx.fillText("ego", fx + 7, fy + 12);
      }
    });
    ctx.restore();

    const primary = f.objects.find((o) => roleOfTrack(clip, o[0]) === ROLE_PRIMARY && !(clip.tracks[o[0]] && clip.tracks[o[0]].is_ego));
    if (primary) {
      const d = Math.hypot(primary[1] - ego.x, primary[2] - ego.y);
      el.bevInfo.textContent = "primary " + d.toFixed(1) + " m from ego · " + f.objects.length + " tracks";
    } else {
      el.bevInfo.textContent = f.objects.length + " tracks";
    }
  }

  // ---------- triage card ----------
  function renderTriage(clip) {
    const c = clip.triage_card;
    const p = c.physics || {};
    const phys = [
      ["Min TTC", p.min_ttc_s, "s", 2],
      ["Min clearance", p.min_clearance_m, "m", 2],
      ["Ego speed", p.ego_speed_mps, "m/s", 1],
      ["Peak decel", p.peak_decel_mps2, "m/s²", 2],
      ["Relative speed", p.rel_speed_mps, "m/s", 1],
      ["Camera visible", c.camera_visible ? "yes" : "no", "", null],
    ];
    const cells = phys
      .map(([k, v, unit, d]) => {
        const val = d == null ? escapeHtml(v) : fmt(v, d);
        return '<div class="phys"><div class="k">' + k + '</div><div class="v">' + val + (unit ? " <small>" + unit + "</small>" : "") + "</div></div>";
      })
      .join("");
    const tags = (c.triage_tags || []).map((t) => '<span class="badge">' + escapeHtml(t) + "</span>").join("");
    const prompt = c.prompt ? '<span class="badge query">prompt: "' + escapeHtml(c.prompt) + '"</span>' : "";
    el.triage.innerHTML =
      '<div><h3>' + escapeHtml(c.headline) +
      ' <span class="badge sev sev-' + escapeHtml(c.severity_tier) + '">' + escapeHtml(c.severity_tier) + " · severity " + fmt(c.severity, 2) + "</span>" +
      prompt + "</h3>" +
      '<p class="summary">' + escapeHtml(c.plain_english_summary) + "</p>" +
      '<div class="tags">' + tags + "</div></div>" +
      '<div class="physics">' + cells + "</div>";
  }

  // ---------- events ----------
  function bindEvents() {
    el.playBtn.addEventListener("click", togglePlay);
    el.prevBtn.addEventListener("click", () => step(-1));
    el.nextBtn.addEventListener("click", () => step(1));
    el.scrubber.addEventListener("input", () => {
      pause();
      setFrame(Number(el.scrubber.value));
    });
    document.querySelectorAll(".speed button").forEach((b) => {
      b.addEventListener("click", () => {
        state.speed = Number(b.dataset.speed);
        document.querySelectorAll(".speed button").forEach((x) => x.classList.toggle("active", x === b));
        if (state.playing) schedule();
      });
    });
    el.showOther.addEventListener("change", () => {
      state.showOther = el.showOther.checked;
      drawCamera();
      drawBev();
    });
    el.showPrimary.addEventListener("change", () => {
      state.showPrimary = el.showPrimary.checked;
      drawCamera();
      drawBev();
    });
    [el.modeEgo, el.modeCity].forEach((b) => {
      b.addEventListener("click", () => {
        state.bevMode = b.dataset.mode;
        el.modeEgo.classList.toggle("active", state.bevMode === "ego");
        el.modeCity.classList.toggle("active", state.bevMode === "city");
        drawBev();
      });
    });
    el.cameraImg.addEventListener("load", drawCamera);
    window.addEventListener("resize", () => {
      drawCamera();
      drawBev();
    });
    window.addEventListener("keydown", (e) => {
      if (e.target && e.target.tagName === "INPUT" && e.target.type !== "range") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        step(-1);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        step(1);
      }
    });
  }

  async function init() {
    bindEvents();
    state.manifest = await fetchJson("./clips/manifest.json");
    const loaded = await Promise.all(
      state.manifest.clips.map(async (entry) => [entry.clip_id, await fetchJson("./clips/" + entry.clip_id + "/clip.json")])
    );
    loaded.forEach(([id, clip]) => state.clips.set(id, clip));
    el.topbarMeta.innerHTML =
      state.manifest.split.replace("_", " ") + "<br>" + state.manifest.num_clips + " curated clips · " + state.manifest.camera;
    renderClipList();
    const first = state.manifest.clips[0].clip_id;
    await loadClip(first);
    window.__viewerReady = true;
  }

  window.__viewerState = state;
  init().catch((err) => {
    el.clipTitle.textContent = "Could not load clips";
    el.clipSub.textContent = String(err) + ". Serve this folder over HTTP, for example: python3 -m http.server -d viewer 8000";
    throw err;
  });
})();
