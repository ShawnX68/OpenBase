# OpenBase — DIY Eufy HomeBase 3

A self-hosted, local-first security hub built to run on a **laptop** (`amd64`) or **Raspberry Pi 4B** (`arm64`) via Docker Compose — bringing centralized storage, 24/7 recording, local AI detection, familiar-face recognition, and instant push alerts to your Eufy cameras without paying \$300 for a HomeBase 3.

Pre-configured out of the box for your 5 devices:
- **2× Eufy Video Doorbell C30** — connected via local Eufy P2P bridge (`eufy-security-ws`); listens for real-time rings & motion, saves a 30s local MP4 clip, runs local AI + face recognition, and sleeps again to preserve battery. Supports on-demand Live View.
- **2× Eufy Indoor Cam Pan & Tilt 2K** — native **RTSP** 24/7 continuous stream-copy recording (near-zero CPU) + local AI + remote Pan/Tilt controls via the Eufy bridge.
- **1× Eufy Indoor Cam 2K** — native **RTSP** 24/7 continuous recording + local AI + familiar faces.

---

## Features

- **Central NVR Storage & Retention:** Single-connection FFmpeg stream-copy recording (no video re-encoding) with configurable GB quota and retention-day cleanup. Continuous 24/7 segments are pruned first before event clips.
- **Local AI (Pi 4B–Friendly):** Motion pre-filter (`<1ms`) gates local ONNX object detection (**Person, Vehicle, Pet, Package** via OpenCV Zoo YOLOX) and **Familiar Face Recognition** (OpenCV Zoo YuNet + SFace 128-d embeddings). Everything stays 100% local.
- **HomeBase-Style Web Dashboard:** Live HLS camera wall, C30 wake/sleep button, Pan/Tilt D-pad, filterable AI events timeline, one-click **"Tag face"** from event snapshots, Familiar Faces manager, storage browser, and interactive Eufy 2FA/CAPTCHA verification UI.
- **Smart Alerts:** Snapshot notifications via **ntfy.sh** (free iOS/Android app), **Telegram**, **Discord**, or custom JSON webhooks. Doorbell rings bypass cooldowns.

---

## Quick Start (5 Minutes)

### 1. Create a Secondary Eufy Account (Recommended)
Eufy only allows one active session per account. To keep your phone logged into the Eufy app while OpenBase listens for your C30 doorbells:
1. Create a free second Eufy account with another email.
2. In your primary Eufy app, go to **Family & Guests → Invite** and share all 5 devices to the secondary account (as **Admin** so Pan & Tilt and P2P streams work).
3. Accept the invite on the secondary account.

### 2. Enable RTSP on Your 3 Wired Indoor Cams
For each **Indoor Cam Pan & Tilt 2K** and **Indoor Cam 2K**:
1. Open the Eufy Security app → Camera Settings → **Storage → NAS (RTSP)**.
2. Enable RTSP, choose **Continuous Recording**, and copy the `rtsp://...` URL shown (assign static DHCP IPs in your router if possible).

### 3. Configure `.env` and `config/cameras.yaml`
```bash
cp .env.example .env
cp config/cameras.example.yaml config/cameras.yaml
```
Edit `.env` and fill in `EUFY_USERNAME`, `EUFY_PASSWORD`, `EUFY_COUNTRY`, and optional alert channels (e.g., `NTFY_TOPIC`).

### 4. Launch with Docker Compose

**On a Laptop / Desktop (Windows, macOS, Linux):**
```bash
docker compose up -d --build
```

**On a Raspberry Pi 4B (64-bit Raspberry Pi OS, 4GB/8GB):**
```bash
docker compose -f docker-compose.yml -f docker-compose.pi.yml up -d --build
```
*(Tip for Pi 4B: set `OPENBASE_STORAGE_PATH=/mnt/usb-ssd/openbase` in `.env` so continuous recordings write to an external USB SSD/HDD instead of wearing out the Pi's microSD card.)*

### 5. Finish Pairing in the Web Dashboard
1. Open **http://localhost:8080** (or `http://<raspberry-pi-ip>:8080`).
2. If Eufy requests an email 2FA code or CAPTCHA on first login, an orange banner appears at the top — open **Settings** and submit it there.
3. Under **Settings → Eufy P2P bridge**, click **Discover devices** and bind each discovered serial to your two **Doorbell C30** cameras and two **Pan & Tilt 2K** cameras.
4. Click **Configure** on each wired Indoor Cam and paste its `rtsp://...` URL.
5. Open **Familiar faces** and upload 1–2 clear photos per family member (or click **Tag face** on any incoming event).

---

## Project Layout

```text
d:\OpenBase\
├── docker-compose.yml           # Laptop/server stack (OpenBase + eufy-security-ws)
├── docker-compose.pi.yml        # Raspberry Pi 4B resource & AI-FPS override
├── .env.example                 # Environment & alert channel configuration
├── config/cameras.example.yaml  # Pre-filled template for your 5 Eufy cameras
├── backend/
│   ├── Dockerfile               # Multi-arch (amd64 + arm64) Python 3.11 + FFmpeg + ONNX
│   ├── scripts/download_models.py
│   ├── app/
│   │   ├── nvr/                 # Single-connection RTSP 24/7 recorder + HLS + clip export
│   │   ├── eufy/                # eufy-security-ws P2P client & H.264 clip recorder
│   │   ├── ai/                  # Motion pre-filter, YOLOX ONNX detector, YuNet+SFace faces
│   │   ├── api/                 # FastAPI REST endpoints
│   │   ├── storage.py           # Central storage quota & age retention manager
│   │   └── notifications.py     # ntfy / Telegram / Discord / Webhook alerts
│   └── tests/                   # Automated pytest suite
└── frontend/                    # Lightweight HomeBase-style SPA dashboard
```

---

## Running Tests Locally
```bash
cd backend
pip install -r requirements.txt
pytest -v
```
