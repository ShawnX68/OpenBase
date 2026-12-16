/**
 * OpenBase REST & WebSocket API client
 */

async function request(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (body && body.detail) detail = body.detail;
    } catch (_) {}
    throw new Error(detail || `HTTP ${res.status}`);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res.text();
}

export const api = {
  getStatus: () => request("/api/system/status"),

  // Cameras
  listCameras: () => request("/api/cameras"),
  createCamera: (payload) =>
    request("/api/cameras", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  updateCamera: (id, payload) =>
    request(`/api/cameras/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteCamera: (id) =>
    request(`/api/cameras/${encodeURIComponent(id)}`, { method: "DELETE" }),
  startLive: (id, duration = 60) =>
    request(`/api/cameras/${encodeURIComponent(id)}/live/start?duration=${duration}`, {
      method: "POST",
    }),
  stopLive: (id) =>
    request(`/api/cameras/${encodeURIComponent(id)}/live/stop`, { method: "POST" }),
  sendPTZ: (id, direction) =>
    request(`/api/cameras/${encodeURIComponent(id)}/ptz`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ direction }),
    }),
  discoverEufy: () => request("/api/cameras/eufy/discovered"),

  // Events
  listEvents: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request(`/api/events${suffix}`);
  },
  markFalsePositive: (id, value = true) =>
    request(`/api/events/${encodeURIComponent(id)}/false-positive?value=${value}`, {
      method: "POST",
    }),
  deleteEvent: (id) =>
    request(`/api/events/${encodeURIComponent(id)}`, { method: "DELETE" }),

  // Familiar Faces
  listFaces: () => request("/api/faces"),
  enrollFace: (formData) =>
    request("/api/faces/enroll", { method: "POST", body: formData }),
  enrollFromEvent: (eventId, formData) =>
    request(`/api/faces/enroll-from-event/${encodeURIComponent(eventId)}`, {
      method: "POST",
      body: formData,
    }),
  renameFace: (id, payload) =>
    request(`/api/faces/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteFace: (id) =>
    request(`/api/faces/${encodeURIComponent(id)}`, { method: "DELETE" }),

  // Storage
  getStorageStats: () => request("/api/storage/stats"),
  updateStorageSettings: (payload) =>
    request("/api/storage/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runStorageCleanup: () => request("/api/storage/cleanup", { method: "POST" }),
  listRecordings: (cameraId = "") => {
    const qs = cameraId ? `?camera_id=${encodeURIComponent(cameraId)}` : "";
    return request(`/api/storage/recordings${qs}`);
  },

  // Eufy Auth & Notifications
  submitEufyVerifyCode: (code) =>
    request("/api/system/eufy/verify-code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    }),
  submitEufyCaptcha: (code, captcha_id) =>
    request("/api/system/eufy/captcha", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, captcha_id }),
    }),
  getNotifications: () => request("/api/system/notifications"),
  updateNotifications: (payload) =>
    request("/api/system/notifications", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  testNotifications: () => request("/api/system/notifications/test", { method: "POST" }),
};

export function connectEventSocket(onMessage) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  let ws;
  let retryMs = 2000;

  function open() {
    ws = new WebSocket(`${proto}://${location.host}/ws/events`);
    ws.onopen = () => {
      retryMs = 2000;
    };
    ws.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      setTimeout(open, retryMs);
      retryMs = Math.min(15000, retryMs * 1.5);
    };
  }
  open();
}
