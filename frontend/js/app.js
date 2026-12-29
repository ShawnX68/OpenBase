import { api, connectEventSocket } from "./api.js";

const state = {
  view: "cameras",
  status: null,
  cameras: [],
  events: [],
  faces: [],
  hlsInstances: new Map(),
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx >= 2 ? 1 : 0)} ${units[idx]}`;
}

function formatTime(iso) {
  if (!iso) return "Never";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function toast(msg, kind = "info") {
  const region = $("#toastRegion");
  const el = document.createElement("div");
  el.className = `toast ${kind === "warn" ? "toast-warn" : kind === "danger" ? "toast-danger" : ""}`;
  el.textContent = msg;
  region.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

// ------------------------------------------------------------------
// Navigation & Modals
// ------------------------------------------------------------------
function switchView(viewName) {
  state.view = viewName;
  $$(".nav-btn").forEach((btn) => btn.classList.toggle("is-active", btn.dataset.view === viewName));
  $$(".view").forEach((sec) => sec.classList.toggle("is-active", sec.id === `view-${viewName}`));

  if (viewName === "cameras") loadCameras();
  if (viewName === "events") loadEvents();
  if (viewName === "faces") loadFaces();
  if (viewName === "storage") loadStorage();
  if (viewName === "settings") loadSettings();
}

function wireModals() {
  $$("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.closeModal;
      const dlg = document.getElementById(id);
      if (dlg) {
        if (id === "playerModal") {
          const vid = $("#playerVideo");
          vid.pause();
          vid.removeAttribute("src");
        }
        dlg.close();
      }
    });
  });
}

// ------------------------------------------------------------------
// System Status & Eufy Auth Banner
// ------------------------------------------------------------------
async function loadStatus() {
  try {
    const st = await api.getStatus();
    state.status = st;
    $("#hwProfileBadge").textContent = st.hardware_profile === "pi4b" ? "Raspberry Pi 4B" : "Laptop / Server";
    $("#navEventsToday").textContent = String(st.events_today);
    $("#navFacesCount").textContent = String(st.faces_enrolled);

    const bridgeEl = $("#eufyBridgeState");
    if (st.eufy_driver_connected) {
      bridgeEl.textContent = `Connected (${st.eufy_discovered_count})`;
    } else if (st.eufy_auth_required) {
      bridgeEl.textContent = "Needs verification";
    } else if (st.eufy_bridge_connected) {
      bridgeEl.textContent = "Signing in";
    } else {
      bridgeEl.textContent = "Offline";
    }

    const aiEl = $("#aiEngineState");
    if (!st.ai_enabled) {
      aiEl.textContent = "Paused";
    } else if (st.ai_object_model_ready && st.ai_face_model_ready) {
      aiEl.textContent = "Object + Faces";
    } else if (st.ai_object_model_ready) {
      aiEl.textContent = "Objects ready";
    } else {
      aiEl.textContent = "Models pending";
    }

    const banner = $("#authBanner");
    if (st.eufy_auth_required) {
      banner.classList.remove("is-hidden");
      $("#authBannerTitle").textContent =
        st.eufy_auth_required === "captcha" ? "Eufy CAPTCHA required" : "Eufy 2FA code required";
      renderEufyAuthBox(st);
    } else {
      banner.classList.add("is-hidden");
      $("#eufyAuthBox").classList.add("is-hidden");
    }
  } catch (err) {
    console.warn("Status poll failed:", err);
  }
}

function renderEufyAuthBox(st) {
  const box = $("#eufyAuthBox");
  const img = $("#eufyCaptchaImg");
  if (!st || !st.eufy_auth_required) {
    box.classList.add("is-hidden");
    return;
  }
  box.classList.remove("is-hidden");
  if (st.eufy_auth_required === "captcha") {
    $("#eufyAuthHeading").textContent = "Enter Eufy CAPTCHA characters";
    if (st.eufy_captcha_image) {
      img.src = st.eufy_captcha_image;
      img.classList.remove("is-hidden");
    }
  } else {
    $("#eufyAuthHeading").textContent = "Enter 6-digit Eufy email verification code";
    img.classList.add("is-hidden");
  }
}

// ------------------------------------------------------------------
// Cameras View
// ------------------------------------------------------------------
function destroyAllHls() {
  for (const hls of state.hlsInstances.values()) {
    try {
      hls.destroy();
    } catch (_) {}
  }
  state.hlsInstances.clear();
}

function statusPillHtml(cam) {
  const s = cam.status || "idle";
  if (s === "recording") return `<span class="pill pill-live">REC 24/7</span>`;
  if (s === "streaming" || s === "online") return `<span class="pill pill-live">Live</span>`;
  if (s === "waking") return `<span class="pill pill-warn">Waking...</span>`;
  if (s === "standby") return `<span class="pill pill-info">Standby</span>`;
  if (s === "unconfigured") return `<span class="pill pill-warn">Setup needed</span>`;
  return `<span class="pill pill-danger">${esc(s)}</span>`;
}

async function loadCameras() {
  try {
    state.cameras = await api.listCameras();
    populateCameraSelects();
    renderCameras();
  } catch (err) {
    toast(`Failed loading cameras: ${err.message}`, "danger");
  }
}

function populateCameraSelects() {
  const options = `<option value="">All cameras</option>` +
    state.cameras.map((c) => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");
  $("#filterCamera").innerHTML = options;
  $("#filterRecordingCamera").innerHTML = options;
}

function renderCameras() {
  destroyAllHls();
  const grid = $("#cameraGrid");
  if (!state.cameras.length) {
    grid.innerHTML = `<div class="empty-state">No cameras configured yet. Click "Add camera" to get started.</div>`;
    return;
  }

  grid.innerHTML = state.cameras
    .map((cam) => {
      const isP2P = cam.source_type === "eufy_p2p";
      const canStream = Boolean(cam.hls_url) && ["recording", "online", "streaming"].includes(cam.status);
      const batteryBadge =
        cam.battery !== null && cam.battery !== undefined
          ? `<span class="pill" data-battery-pill="${esc(cam.id)}">${cam.battery}% battery</span>`
          : `<span class="pill" data-battery-pill="${esc(cam.id)}">${isP2P ? "P2P battery" : "RTSP wired"}</span>`;

      const stageContent = canStream
        ? `<video id="vid-${esc(cam.id)}" muted autoplay playsinline controls></video>`
        : `<img src="${esc(cam.snapshot_url)}?t=${Date.now()}" alt="${esc(cam.name)}" onerror="this.style.display='none';this.nextElementSibling.classList.remove('is-hidden')" />
           <div class="camera-placeholder is-hidden">
             <strong>${esc(cam.name)}</strong>
             <span>${
               cam.status === "unconfigured"
                 ? isP2P
                   ? "Click Configure to bind your Doorbell C30 serial number"
                   : "Click Configure to add your Eufy RTSP URL"
                 : isP2P
                 ? cam.status === "waking"
                   ? "Connecting to doorbell P2P stream..."
                   : "Doorbell asleep to preserve battery. Click Live View to wake."
                 : "Waiting for camera stream..."
             }</span>
           </div>`;

      const ptzControls = cam.ptz_capable
        ? `<div class="ptz-bar" aria-label="Pan and tilt controls">
             <button class="btn btn-secondary btn-sm" data-ptz="${esc(cam.id)}" data-dir="left" type="button" title="Pan left">◀</button>
             <button class="btn btn-secondary btn-sm" data-ptz="${esc(cam.id)}" data-dir="up" type="button" title="Tilt up">▲</button>
             <button class="btn btn-secondary btn-sm" data-ptz="${esc(cam.id)}" data-dir="down" type="button" title="Tilt down">▼</button>
             <button class="btn btn-secondary btn-sm" data-ptz="${esc(cam.id)}" data-dir="right" type="button" title="Pan right">▶</button>
           </div>`
        : "";

      const wakeButton = isP2P
        ? ["streaming", "waking"].includes(cam.status)
          ? `<button class="btn btn-secondary btn-sm" data-sleep="${esc(cam.id)}" type="button">${cam.status === "waking" ? "Cancel" : "Sleep"}</button>`
          : `<button class="btn btn-primary btn-sm" data-wake="${esc(cam.id)}" type="button">Live view</button>`
        : "";

      return `
        <article class="camera-card">
          <div class="camera-stage">
            ${stageContent}
            <div class="stage-badges">
              ${statusPillHtml(cam)}
              ${batteryBadge}
            </div>
          </div>
          <div class="camera-body">
            <div class="camera-title-row">
              <div>
                <h3>${esc(cam.name)}</h3>
                <div class="camera-meta">${esc(cam.model)} · ${cam.ai_enabled ? "AI on" : "AI off"}</div>
              </div>
              <button class="btn btn-secondary btn-sm" data-edit-cam="${esc(cam.id)}" type="button">Configure</button>
            </div>
            <div class="camera-controls">
              ${wakeButton}
              <button class="btn btn-secondary btn-sm" data-cam-events="${esc(cam.id)}" type="button">Events</button>
              ${ptzControls}
            </div>
          </div>
        </article>`;
    })
    .join("");

  // Attach HLS players for active streams
  for (const cam of state.cameras) {
    const vid = document.getElementById(`vid-${cam.id}`);
    if (!vid || !cam.hls_url) continue;
    attachHls(vid, cam.id, cam.hls_url);
  }

  // Bind buttons
  $$("[data-edit-cam]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const cam = state.cameras.find((c) => c.id === btn.dataset.editCam);
      if (cam) openCameraModal(cam);
    })
  );
  $$("[data-cam-events]").forEach((btn) =>
    btn.addEventListener("click", () => {
      $("#filterCamera").value = btn.dataset.camEvents;
      switchView("events");
    })
  );
  $$("[data-wake]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const camId = btn.dataset.wake;
      btn.disabled = true;
      btn.textContent = "Waking...";
      try {
        await api.startLive(camId, 60);
        toast("Waking doorbell P2P stream...");
        await loadCameras();
        // Poll until HLS playlist is ready or watchdog reverts to standby (C30 wakes in ~8-13s)
        let attempts = 0;
        const poll = setInterval(async () => {
          attempts += 1;
          await loadCameras();
          const c = state.cameras.find((x) => x.id === camId);
          if (!c || (c.status === "streaming" && c.hls_url) || c.status === "standby" || attempts >= 16) {
            clearInterval(poll);
          }
        }, 1800);
      } catch (err) {
        toast(err.message, "danger");
        btn.disabled = false;
        btn.textContent = "Live view";
      }
    })
  );
  $$("[data-sleep]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.stopLive(btn.dataset.sleep);
      toast("Doorbell stream stopped to save battery");
      loadCameras();
    })
  );
  $$("[data-ptz]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const dir = btn.dataset.dir;
      btn.disabled = true;
      try {
        await api.sendPTZ(btn.dataset.ptz, dir);
        toast(`Sent pan/tilt: ${dir} (live feed updates in ~2-3s)`);
      } catch (err) {
        toast(err.message, "warn");
      } finally {
        setTimeout(() => {
          btn.disabled = false;
        }, 500);
      }
    })
  );
}

function attachHls(videoEl, camId, url) {
  if (window.Hls && window.Hls.isSupported()) {
    const hls = new window.Hls({
      lowLatencyMode: true,
      liveSyncDurationCount: 1,
      liveMaxLatencyDurationCount: 3,
      maxLiveSyncPlaybackRate: 1.5,
      backBufferLength: 6,
    });
    hls.loadSource(url);
    hls.attachMedia(videoEl);
    state.hlsInstances.set(camId, hls);
  } else if (videoEl.canPlayType("application/vnd.apple.mpegurl")) {
    videoEl.src = url;
  }
}

function openCameraModal(cam = null) {
  $("#cameraModalTitle").textContent = cam ? `Configure ${cam.name}` : "Add camera";
  $("#camIsEdit").value = cam ? "true" : "false";
  $("#camId").value = cam ? cam.id : "";
  $("#camId").readOnly = Boolean(cam);
  $("#camName").value = cam ? cam.name : "";
  $("#camModel").value = cam ? cam.model : "Indoor Cam 2K";
  $("#camSourceType").value = cam ? cam.source_type : "rtsp";
  $("#camRtspUrl").value = cam ? cam.rtsp_url : "";
  $("#camEufySerial").value = cam ? cam.eufy_serial : "";
  $("#camClipSeconds").value = cam ? cam.clip_seconds : 30;
  $("#camRecord247").checked = cam ? Boolean(cam.record_24_7) : true;
  $("#camAiEnabled").checked = cam ? Boolean(cam.ai_enabled) : true;
  $("#camFaceRec").checked = cam ? Boolean(cam.face_recognition) : true;
  $("#camPtz").checked = cam ? Boolean(cam.ptz_capable) : false;
  $("#camEnabled").checked = cam ? Boolean(cam.enabled) : true;
  const activeTypes = new Set(cam && Array.isArray(cam.notify_on) ? cam.notify_on : ["person", "pet"]);
  $$('input[name="camNotifyOn"]').forEach((cb) => {
    cb.checked = activeTypes.has(cb.value);
  });
  $("#btnDeleteCamera").classList.toggle("is-hidden", !cam);
  $("#cameraModal").showModal();
}

// ------------------------------------------------------------------
// Events View
// ------------------------------------------------------------------
async function loadEvents() {
  try {
    const params = {
      camera_id: $("#filterCamera").value,
      event_type: $("#filterType").value,
      face_id: $("#filterFace").value,
      limit: 60,
    };
    state.events = await api.listEvents(params);
    renderEvents();
  } catch (err) {
    toast(`Failed loading events: ${err.message}`, "danger");
  }
}

function renderEvents() {
  const list = $("#eventList");
  if (!state.events.length) {
    list.innerHTML = `<div class="empty-state">No events match your current filters yet.</div>`;
    return;
  }
  list.innerHTML = state.events
    .map((ev) => {
      const thumb = ev.snapshot_url
        ? `<img src="${esc(ev.snapshot_url)}" alt="${esc(ev.summary)}" loading="lazy" />`
        : `<div class="muted">No snapshot</div>`;
      const clipBadge = ev.clip_url
        ? `<span class="pill pill-live">Clip ${ev.duration_seconds ? `${Math.round(ev.duration_seconds)}s` : ""}</span>`
        : `<span class="pill">Snapshot</span>`;
      const faceBadge = ev.face_name
        ? `<span class="pill ${ev.face_id ? "pill-live" : "pill-warn"}">${esc(ev.face_name)}</span>`
        : "";
      const labelsHtml = (ev.labels || [])
        .map((l) => `<span class="pill pill-info">${esc(l)}</span>`)
        .join("");

      const tagBtn =
        ev.snapshot_url && !ev.face_id
          ? `<button class="btn btn-secondary btn-sm" data-tag-event="${esc(ev.id)}" type="button">Tag face</button>`
          : "";

      return `
        <article class="event-card">
          <div class="event-thumb" data-play-event="${esc(ev.id)}">
            ${thumb}
            <div class="stage-badges">
              ${clipBadge}
              ${faceBadge}
            </div>
          </div>
          <div class="event-body">
            <div class="event-summary">${esc(ev.summary || ev.event_type)}</div>
            <div class="camera-meta">${esc(ev.camera_name)} · ${formatTime(ev.created_at)}</div>
            <div class="event-tags">${labelsHtml}</div>
            <div class="event-actions">
              <button class="btn btn-primary btn-sm" data-play-event="${esc(ev.id)}" type="button">${ev.clip_url ? "Play clip" : "View"}</button>
              ${tagBtn}
              <button class="btn btn-secondary btn-sm" data-fp-event="${esc(ev.id)}" type="button">Dismiss</button>
              <button class="btn btn-danger btn-sm" data-del-event="${esc(ev.id)}" type="button">Delete</button>
            </div>
          </div>
        </article>`;
    })
    .join("");

  $$("[data-play-event]").forEach((el) =>
    el.addEventListener("click", () => {
      const ev = state.events.find((x) => x.id === el.dataset.playEvent);
      if (ev) openPlayerModal(ev.summary, ev.clip_url, ev.snapshot_url, `${ev.camera_name} · ${formatTime(ev.created_at)}`);
    })
  );
  $$("[data-tag-event]").forEach((btn) =>
    btn.addEventListener("click", () => openEnrollModal({ eventId: btn.dataset.tagEvent }))
  );
  $$("[data-fp-event]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.markFalsePositive(btn.dataset.fpEvent, true);
      toast("Marked as false positive");
      loadEvents();
    })
  );
  $$("[data-del-event]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.deleteEvent(btn.dataset.delEvent);
      toast("Event deleted");
      loadEvents();
    })
  );
}

function openPlayerModal(title, clipUrl, snapshotUrl, metaText) {
  $("#playerModalTitle").textContent = title || "Recording playback";
  $("#playerMeta").textContent = metaText || "";
  const vid = $("#playerVideo");
  const img = $("#playerImage");
  if (clipUrl) {
    vid.classList.remove("is-hidden");
    img.classList.add("is-hidden");
    vid.src = clipUrl;
  } else {
    vid.pause();
    vid.classList.add("is-hidden");
    img.classList.remove("is-hidden");
    img.src = snapshotUrl || "";
  }
  $("#playerModal").showModal();
}

// ------------------------------------------------------------------
// Familiar Faces View
// ------------------------------------------------------------------
async function loadFaces() {
  try {
    state.faces = await api.listFaces();
    $("#filterFace").innerHTML =
      `<option value="">All people</option>` +
      state.faces.map((f) => `<option value="${esc(f.id)}">${esc(f.name)}</option>`).join("");
    renderFaces();
  } catch (err) {
    toast(`Failed loading faces: ${err.message}`, "danger");
  }
}

function renderFaces() {
  const grid = $("#faceGrid");
  if (!state.faces.length) {
    grid.innerHTML = `<div class="empty-state">No familiar faces enrolled yet. Click "Enroll person" to add family or friends.</div>`;
    return;
  }
  grid.innerHTML = state.faces
    .map((f) => {
      const avatar = f.avatar_url
        ? `<img class="face-avatar" src="${esc(f.avatar_url)}" alt="${esc(f.name)}" />`
        : `<div class="face-avatar">${esc(f.name.slice(0, 1).toUpperCase())}</div>`;
      return `
        <article class="face-card">
          ${avatar}
          <div>
            <h3>${esc(f.name)}</h3>
            <div class="camera-meta">${f.sample_count} sample${f.sample_count === 1 ? "" : "s"} · Seen ${formatTime(f.last_seen_at)}</div>
            ${f.notes ? `<div class="muted">${esc(f.notes)}</div>` : ""}
          </div>
          <div class="face-actions">
            <button class="btn btn-secondary btn-sm" data-add-sample="${esc(f.id)}" data-face-name="${esc(f.name)}" type="button">Add photo</button>
            <button class="btn btn-danger btn-sm" data-del-face="${esc(f.id)}" type="button">Delete</button>
          </div>
        </article>`;
    })
    .join("");

  $$("[data-add-sample]").forEach((btn) =>
    btn.addEventListener("click", () =>
      openEnrollModal({ faceId: btn.dataset.addSample, name: btn.dataset.faceName })
    )
  );
  $$("[data-del-face]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api.deleteFace(btn.dataset.delFace);
      toast("Face removed");
      loadFaces();
      loadStatus();
    })
  );
}

function openEnrollModal({ faceId = "", name = "", eventId = "" } = {}) {
  $("#enrollFaceId").value = faceId;
  $("#enrollEventId").value = eventId;
  $("#enrollName").value = name;
  $("#enrollName").readOnly = Boolean(faceId);
  $("#enrollNotes").value = "";
  $("#enrollPhoto").value = "";

  const fromEvent = Boolean(eventId);
  $("#enrollPhotoWrap").classList.toggle("is-hidden", fromEvent);
  $("#enrollNotesWrap").classList.toggle("is-hidden", fromEvent || Boolean(faceId));
  $("#enrollPhoto").required = !fromEvent;
  $("#enrollModalTitle").textContent = fromEvent
    ? "Tag person from event"
    : faceId
    ? `Add photo for ${name}`
    : "Enroll familiar face";
  $("#enrollModal").showModal();
}

// ------------------------------------------------------------------
// Storage View
// ------------------------------------------------------------------
async function loadStorage() {
  try {
    const [stats, recs] = await Promise.all([
      api.getStorageStats(),
      api.listRecordings($("#filterRecordingCamera").value),
    ]);
    const pct = stats.max_storage_bytes
      ? Math.min(100, Math.round((stats.total_used_bytes / stats.max_storage_bytes) * 100))
      : 0;

    $("#storageOverview").innerHTML = `
      <div class="metric-card">
        <span class="metric-label">OpenBase used / quota</span>
        <span class="metric-value">${formatBytes(stats.total_used_bytes)} / ${formatBytes(stats.max_storage_bytes)}</span>
        <div class="meter"><div class="meter-fill" style="width:${pct}%"></div></div>
      </div>
      <div class="metric-card">
        <span class="metric-label">24/7 continuous segments</span>
        <span class="metric-value">${formatBytes(stats.recordings_bytes)}</span>
        <span class="muted">${stats.recording_count} files</span>
      </div>
      <div class="metric-card">
        <span class="metric-label">AI &amp; doorbell clips</span>
        <span class="metric-value">${formatBytes(stats.clips_bytes)}</span>
        <span class="muted">${stats.clip_count} clips</span>
      </div>
      <div class="metric-card">
        <span class="metric-label">Disk free space</span>
        <span class="metric-value">${formatBytes(stats.disk_free_bytes)}</span>
        <span class="muted">of ${formatBytes(stats.disk_total_bytes)}</span>
      </div>`;

    $("#inputMaxGb").value = Math.round(stats.max_storage_bytes / 1024 ** 3);
    $("#inputRetentionDays").value = stats.retention_days;

    const tbody = $("#recordingsTableBody");
    if (!recs.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">No saved MP4 recordings yet.</td></tr>`;
    } else {
      tbody.innerHTML = recs
        .map(
          (r) => `
          <tr>
            <td>${esc(r.camera_name)}</td>
            <td><span class="pill ${r.kind === "clip" ? "pill-info" : ""}">${esc(r.kind)}</span></td>
            <td>${formatTime(r.started_at)}</td>
            <td>${formatBytes(r.size_bytes)}</td>
            <td><button class="btn btn-secondary btn-sm" data-play-rec="${esc(r.url)}" data-rec-title="${esc(r.camera_name)} (${esc(r.kind)})" type="button">Play</button></td>
          </tr>`
        )
        .join("");
      $$("[data-play-rec]").forEach((btn) =>
        btn.addEventListener("click", () => openPlayerModal(btn.dataset.recTitle, btn.dataset.playRec, null, ""))
      );
    }
  } catch (err) {
    toast(`Failed loading storage: ${err.message}`, "danger");
  }
}

// ------------------------------------------------------------------
// Settings & Eufy Discovery View
// ------------------------------------------------------------------
async function loadSettings() {
  await loadStatus();
  try {
    const cfg = await api.getNotifications();
    $("#ntfyUrl").value = cfg.ntfy_url || "https://ntfy.sh";
    $("#ntfyTopic").value = cfg.ntfy_topic || "";
    $("#alertCooldown").value = cfg.cooldown_seconds ?? 30;
  } catch (_) {}
  await refreshEufyDiscovery();
}

async function refreshEufyDiscovery() {
  const container = $("#discoveredDevicesList");
  try {
    const data = await api.discoverEufy();
    if (Array.isArray(data.devices)) {
      for (const d of data.devices) {
        if (d.battery !== null && d.battery !== undefined) {
          const cam = state.cameras.find((c) => c.eufy_serial === d.serialNumber);
          if (cam) {
            cam.battery = d.battery;
            const badge = document.querySelector(`[data-battery-pill="${CSS.escape(cam.id)}"]`);
            if (badge) badge.textContent = `${d.battery}% battery`;
          }
        }
      }
    }
    if (!data.bridge_connected) {
      container.innerHTML = `<div class="muted">eufy-security-ws bridge is offline. Check your Eufy credentials in .env and Docker logs.</div>`;
      return;
    }
    if (!data.devices.length) {
      container.innerHTML = `<div class="muted">No Eufy devices discovered yet. Make sure your secondary Eufy account has your 5 cameras shared to it.</div>`;
      return;
    }
    container.innerHTML = data.devices
      .map((d) => {
        const boundCam = state.cameras.find((c) => c.eufy_serial === d.serialNumber);
        const boundBadge = boundCam
          ? `<span class="pill pill-live">Bound to ${esc(boundCam.name)}</span>`
          : `<span class="pill pill-warn">Unbound</span>`;
        const optionsHtml =
          `<option value="">Select camera...</option>` +
          state.cameras
            .map(
              (c) =>
                `<option value="${esc(c.id)}" ${boundCam && boundCam.id === c.id ? "selected" : ""}>${esc(c.name)}</option>`
            )
            .join("");
        return `
        <div class="discovered-item">
          <div>
            <strong>${esc(d.name || d.serialNumber)}</strong> ${boundBadge}
            <div class="mono">${esc(d.serialNumber)} · ${esc(d.model || "")}${d.battery !== null && d.battery !== undefined ? ` · ${d.battery}% battery` : ""}</div>
          </div>
          <div class="header-actions">
            <select data-bind-select="${esc(d.serialNumber)}" aria-label="Choose OpenBase camera to bind">
              ${optionsHtml}
            </select>
            <button class="btn ${boundCam ? "btn-secondary" : "btn-primary"} btn-sm" data-bind-serial="${esc(d.serialNumber)}" type="button">${boundCam ? "Update" : "Bind"}</button>
          </div>
        </div>`;
      })
      .join("");

    $$("[data-bind-serial]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const serial = btn.dataset.bindSerial;
        const select = document.querySelector(`[data-bind-select="${CSS.escape(serial)}"]`);
        if (!select || !select.value) {
          toast("Select a camera from the dropdown first", "warn");
          return;
        }
        await api.updateCamera(select.value, { eufy_serial: serial });
        toast(`Bound ${serial} to ${select.options[select.selectedIndex].text}`);
        await loadCameras();
        await refreshEufyDiscovery();
      })
    );
  } catch (err) {
    container.innerHTML = `<div class="muted">${esc(err.message)}</div>`;
  }
}

// ------------------------------------------------------------------
// Event Wiring & Bootstrap
// ------------------------------------------------------------------
function init() {
  wireModals();

  $$(".nav-btn").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );

  $("#authBannerBtn").addEventListener("click", () => switchView("settings"));
  $("#btnRefreshCameras").addEventListener("click", loadCameras);
  $("#btnAddCamera").addEventListener("click", () => openCameraModal(null));
  $("#btnRefreshEvents").addEventListener("click", loadEvents);
  $("#filterCamera").addEventListener("change", loadEvents);
  $("#filterType").addEventListener("change", loadEvents);
  $("#filterFace").addEventListener("change", loadEvents);
  $("#btnOpenEnrollModal").addEventListener("click", () => openEnrollModal());
  $("#filterRecordingCamera").addEventListener("change", loadStorage);
  $("#btnDiscoverEufy").addEventListener("click", refreshEufyDiscovery);

  $("#btnRunCleanup").addEventListener("click", async () => {
    const res = await api.runStorageCleanup();
    toast(`Cleanup done: ${res.deleted_files} files removed (${formatBytes(res.freed_bytes)} freed)`);
    loadStorage();
  });

  $("#storageSettingsForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api.updateStorageSettings({
      max_storage_gb: Number($("#inputMaxGb").value),
      retention_days: Number($("#inputRetentionDays").value),
    });
    toast("Storage retention policy saved");
    loadStorage();
  });

  $("#cameraForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const isEdit = $("#camIsEdit").value === "true";
    const id = $("#camId").value.trim();
    const payload = {
      name: $("#camName").value.trim(),
      model: $("#camModel").value.trim(),
      source_type: $("#camSourceType").value,
      rtsp_url: $("#camRtspUrl").value.trim(),
      eufy_serial: $("#camEufySerial").value.trim(),
      clip_seconds: Number($("#camClipSeconds").value),
      record_24_7: $("#camRecord247").checked,
      ai_enabled: $("#camAiEnabled").checked,
      face_recognition: $("#camFaceRec").checked,
      ptz_capable: $("#camPtz").checked,
      enabled: $("#camEnabled").checked,
      notify_on: $$('input[name="camNotifyOn"]:checked').map((cb) => cb.value),
    };
    try {
      if (isEdit) {
        await api.updateCamera(id, payload);
      } else {
        await api.createCamera({ id, ...payload });
      }
      $("#cameraModal").close();
      toast("Camera saved");
      await loadCameras();
    } catch (err) {
      toast(err.message, "danger");
    }
  });

  $("#btnDeleteCamera").addEventListener("click", async () => {
    const id = $("#camId").value;
    if (!id) return;
    await api.deleteCamera(id);
    $("#cameraModal").close();
    toast("Camera deleted");
    await loadCameras();
  });

  $("#enrollForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const eventId = $("#enrollEventId").value;
    const faceId = $("#enrollFaceId").value;
    const fd = new FormData();
    fd.append("name", $("#enrollName").value.trim());
    if (faceId) fd.append("face_id", faceId);

    try {
      if (eventId) {
        await api.enrollFromEvent(eventId, fd);
        toast("Tagged person and updated familiar faces");
      } else {
        fd.append("notes", $("#enrollNotes").value.trim());
        const file = $("#enrollPhoto").files[0];
        if (!file) throw new Error("Choose a photo first");
        fd.append("photo", file);
        await api.enrollFace(fd);
        toast("Familiar face saved");
      }
      $("#enrollModal").close();
      await loadFaces();
      await loadStatus();
      if (state.view === "events") await loadEvents();
    } catch (err) {
      toast(err.message, "danger");
    }
  });

  $("#eufyAuthForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const code = $("#eufyAuthCode").value.trim();
    if (!code || !state.status) return;
    try {
      if (state.status.eufy_auth_required === "captcha") {
        await api.submitEufyCaptcha(code, state.status.eufy_captcha_id);
      } else {
        await api.submitEufyVerifyCode(code);
      }
      $("#eufyAuthCode").value = "";
      toast("Verification submitted to Eufy bridge");
      setTimeout(() => {
        loadStatus();
        refreshEufyDiscovery();
      }, 2500);
    } catch (err) {
      toast(err.message, "danger");
    }
  });

  $("#notifyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      ntfy_url: $("#ntfyUrl").value.trim(),
      ntfy_topic: $("#ntfyTopic").value.trim(),
      cooldown_seconds: Number($("#alertCooldown").value),
    };
    if ($("#ntfyToken").value) payload.ntfy_token = $("#ntfyToken").value;
    if ($("#discordWebhook").value) payload.discord_webhook_url = $("#discordWebhook").value.trim();
    if ($("#telegramToken").value) payload.telegram_bot_token = $("#telegramToken").value;
    if ($("#telegramChat").value) payload.telegram_chat_id = $("#telegramChat").value.trim();

    await api.updateNotifications(payload);
    toast("Notification settings saved");
  });

  $("#btnTestNotify").addEventListener("click", async () => {
    const res = await api.testNotifications();
    if (res.sent_channels.length) {
      toast(`Test alert sent via: ${res.sent_channels.join(", ")}`);
    } else {
      toast("No notification channel configured yet", "warn");
    }
  });

  connectEventSocket((msg) => {
    if (msg.type === "event" && msg.event) {
      toast(msg.event.summary || "New event detected", msg.event.event_type === "ring" ? "warn" : "info");
      loadStatus();
      if (state.view === "events") loadEvents();
    } else if (msg.type === "event_updated" && state.view === "events") {
      loadEvents();
    } else if (msg.type === "stream_error") {
      toast(msg.message || "Camera stream failed to connect", "warn");
      if (state.view === "cameras") loadCameras();
    } else if (msg.type === "device_updated" && msg.camera_id) {
      const cam = state.cameras.find((c) => c.id === msg.camera_id);
      if (cam && msg.battery !== null && msg.battery !== undefined) {
        cam.battery = msg.battery;
        const badge = document.querySelector(`[data-battery-pill="${CSS.escape(msg.camera_id)}"]`);
        if (badge) badge.textContent = `${msg.battery}% battery`;
      }
    }
  });

  loadStatus();
  loadCameras();
  loadFaces();
  setInterval(loadStatus, 15000);
}

document.addEventListener("DOMContentLoaded", init);
