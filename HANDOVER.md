# visionAnalytics — Project Handover

> **Purpose of this document.** This is a full, honest, end-to-end explanation of
> the `visionAnalytics` project so a new teammate can pick it up cold, understand
> *what it is*, *how every part works*, *what is real vs. simulated*, and *how to
> run and extend it* — without needing the original author. Read it top to bottom
> once; after that it works as a reference.

---

## 1. What this project is (in one paragraph)

`visionAnalytics` is a **runnable prototype of an edge-AI traffic-violation
detection system**. You give it a traffic video; it detects vehicles, tracks
each one, decides whether something wrong happened (a traffic violation or an
accident), reads the number plate, saves photo + video evidence, records a
"complaint" in a database, shows it to a **human reviewer**, and — only after the
human approves — generates an **e-challan PDF**. On top of the classic
computer-vision pipeline there is a **VLM (Vision-Language Model) "brain"** that
actually *looks at* flagged clips, filters out false alarms, and explains in
plain English what happened.

It runs on a normal laptop, CPU-only, no GPU required.

### The honest reality check (please read this)

This is a **prototype of the "brain", not a finished product.** The blueprint for
the real product includes hardware (an NVIDIA Jetson edge box, a 5G router, a
weatherproof camera enclosure) and government integrations (VAHAN vehicle-owner
lookup, NIC SMS/WhatsApp challan delivery). **All of those ends are deliberately
simulated here** so the core intelligence can be built and tested today:

| Real product (future)                    | What this prototype uses instead              |
| ---------------------------------------- | --------------------------------------------- |
| CCTV camera live feed                    | A video **file** you drop in / upload         |
| Jetson edge device                       | Your laptop CPU                                |
| Goa Police / RTO central server (ITMS)   | A local **SQLite** database file (`db/`)       |
| VAHAN owner lookup + SMS/WhatsApp challan | A generated **PDF** file (`challans/`)         |
| Trained, production-grade helmet model   | A **synthetic demo** dataset + tiny trained model |

Nothing here issues a real fine. Every generated challan says
*"PROTOTYPE / NOT A REAL FINE"* on it. Keep that framing when you demo it.

---

## 2. The big picture (architecture)

```
   REAL PRODUCT (future, simulated here)
   ┌──────────────────────────────────────────────────────────┐
   │  CCTV ── Jetson edge box ── 5G ── Police server           │
   │        ── VAHAN lookup ── SMS/WhatsApp e-challan          │
   └──────────────────────────────────────────────────────────┘
                         │  we simulate both ends ▼
   THIS PROTOTYPE
   ┌────────────┐  ┌─────────┐  ┌─────────┐  ┌─────────────┐  ┌───────────┐
   │ video file │─▶│  YOLO   │─▶│ tracker │─▶│  violation  │─▶│ evidence  │
   │ (= camera) │  │ detect  │  │  (IDs)  │  │   / accident│  │ img + clip│
   └────────────┘  └─────────┘  └─────────┘  └──────┬──────┘  └─────┬─────┘
                                                    │               │
                                              ┌─────▼─────┐   ┌──────▼──────┐
                                              │  EasyOCR  │   │  SQLite DB  │
                                              │   plate   │   │ = "Police   │
                                              └─────┬─────┘   │   server"   │
                                                    │         └──────┬──────┘
                                                    │                │
                                         ┌──────────▼─────────┐      │
                                         │  VLM "brain"       │      │
                                         │  (Gemini) confirms │      │
                                         │  & narrates,       │      │
                                         │  auto-rejects noise│      │
                                         └──────────┬─────────┘      │
                                                    │                │
                                              ┌─────▼────────────────▼─────┐
                                              │  HUMAN REVIEW (dashboard)  │
                                              │  Approve → e-challan PDF   │
                                              │  Reject  → no fine         │
                                              └────────────────────────────┘
```

**Three principles the whole design rests on:**

1. **Simulate the edges, build the brain.** Everything expensive/external is
   faked with a local stand-in so the intelligence is real and testable now.
2. **Human-in-the-loop is mandatory.** The AI never issues a fine on its own. It
   only *queues* a violation; a person must approve it. This mirrors how
   automated enforcement is legally required to work in the US/EU.
3. **Deep logging at every layer.** Every module logs what it is doing (with a
   `[TAG]` per layer) to the console *and* `logs/app.log`, and the frontend logs
   to the browser console. You can always see *why* the system did something.

---

## 3. End-to-end flow (what happens on one video)

Follow this once and the code will make sense.

1. **Input.** A video lands in `data/videos/` — either you place it there, or an
   officer uploads it through the dashboard.
2. **Detect** (`src/detect.py` + `src/config.py`). For each frame, YOLO finds
   vehicles (car / motorcycle / bus / truck). Weak detections below the
   confidence threshold are dropped.
3. **Track** (`src/tracker.py`). A lightweight centroid tracker gives each
   vehicle a **stable ID** across frames, so we don't fine the same car twice and
   can measure how long we've seen it (a confidence signal).
4. **Decide if it's a violation:**
   - **Line-crossing rule** (a placeholder red-light/stop-line rule) — *off by
     default*, because "a car crossed a line" is meaningless without real
     red-light context and just creates noise on arbitrary videos.
   - **Accident / incident detection** (`src/accidents.py`) — motion analysis
     that flags **sudden stops**, **stalled vehicles**, and **collisions**.
   - A **temporal confirmation** guard ignores flickery 1–2-frame "ghost"
     detections: a vehicle must have been tracked for a few frames to count.
5. **On a flag:** crop the vehicle → **read the plate** (`src/anpr.py`, a staged
   ANPR pipeline) → save an **evidence image** and a short **evidence clip**
   (a few seconds before + after) → insert a **complaint row** into the DB with
   status `PENDING_REVIEW`.
6. **VLM understanding pass** (`src/understand.py`). Each flagged clip is shown to
   Google Gemini, which decides *"is this a genuine issue?"*. Real ones get a
   plain-English **narration**; noise is **auto-rejected**. This keeps the human
   review queue clean.
7. **Human review** (`src/review.py` CLI, or the web dashboard). A person looks at
   the evidence and clicks **Approve** or **Reject**.
   - **Approve** → generate the e-challan PDF (`src/challan.py`), mark
     `COMPLAINT_RAISED`.
   - **Reject** → mark `REJECTED`, no fine.
8. **(Optional) Whole-video re-analysis** (`src/reanalyze.py`). Because the motion
   rules only catch stops/collisions, this scans the *entire* video in time
   windows and asks the VLM what's happening in each — catching things rules
   never see (no-helmet, wrong-side driving, signal jumps, cargo spills…).

---

## 4. The code, module by module

All application code is Python under `src/` plus a React frontend under `web/`.
Total is ~2,400 lines of Python and ~800 lines of frontend — small and readable
on purpose.

### 4.1 Backend / pipeline (`src/`)

| File | Layer tag | What it does |
| --- | --- | --- |
| **`config.py`** | — | **Start here.** Every tunable knob lives here: folders, model choice, confidence threshold, the violation rule + line orientation, VLM settings, clip length, temporal-confirmation frames, and the review status names. Reading this file top-to-bottom teaches you the whole system's vocabulary. |
| **`detect.py`** | `[VISION]` | **The heart.** Runs the full pipeline over a video: YOLO detect → track → violation/accident check → crop → ANPR → save evidence img+clip → write complaint to DB → run the VLM pass. Also transcodes clips to browser-playable H.264 and can draw an annotated output video. Has a `persist=False` "dry-run" mode used by the accuracy evaluator. |
| **`tracker.py`** | — | A tiny **centroid tracker** — assigns stable IDs to vehicles across frames by nearest-centroid matching. The demo stand-in for DeepSORT. |
| **`accidents.py`** | `[ACCIDENT]` | **Incident detection by motion analysis:** sudden stop (sharp braking), stalled vehicle (stopped too long in the road), and collision (two boxes overlap heavily while moving). Heuristic and *intentionally* over-sensitive — that's why every incident still goes to human review. |
| **`anpr.py`** | `[ANPR]` | **Number-plate reader**, staged for accuracy: locate candidate plate regions → preprocess (upscale, grayscale, CLAHE) → OCR with EasyOCR → clean + validate against the Indian plate format, with common OCR letter/digit confusions auto-corrected (O↔0, I↔1, …). |
| **`understand.py`** | `[VLM]` | **The VLM brain** (Google Gemini). `analyze_frames()` judges one flagged clip (is-issue? type? severity? narration?). `scan_video()` sweeps a whole video in windows. `analyze_video()` gives an overall report. Handles retries/backoff and model fallbacks. Needs a free Gemini API key. |
| **`db.py`** | `[DB]` | **SQLite layer** = the stand-in for the police server. Creates/migrates the `violations` and `jobs` tables, inserts complaints, records review decisions, tracks upload jobs, and cleans up orphaned jobs on restart. |
| **`challan.py`** | `[CHALLAN]` | Generates the **e-challan document** — a PDF via `reportlab` (with the evidence photo), or a `.txt` fallback if `reportlab` isn't installed. Clearly marked as a prototype, not a real fine. |
| **`review.py`** | `[REVIEW]` | **Human-in-the-loop CLI.** List pending violations, `approve <id>` (→ issues challan) or `reject <id>` (→ false positive). The same logic backs the dashboard's Approve/Reject buttons. |
| **`reanalyze.py`** | `[REANALYZE]` | **Whole-video VLM scan** — splits a video into time windows, asks the VLM what's wrong in each, dedupes by issue type, and creates narrated complaints with evidence clips. Catches issues the motion rules miss. |
| **`evaluate.py`** | `[EVAL]` | **Accuracy measurement.** Runs the detector (dry-run) against `eval/ground_truth.json` (a human's verified list of real violations) and prints **Precision / Recall / F1**. This is the number you show your lead. |
| **`train_helmet.py`** | `[TRAIN]` | **Fine-tuning demo** — continues training YOLOv8n on a labelled helmet dataset for a few epochs, validates, prints precision/recall/mAP, and saves `models/helmet.pt`. Proves the *mechanics* of fine-tuning. |
| **`make_helmet_dataset.py`** | `[DATASET]` | Builds a **synthetic** helmet-vs-no-helmet dataset in proper YOLO format so you can run training today without hunting for labelled data. Replace it with a real dataset (keep the same layout) to get real accuracy. |
| **`logger.py`** | `[APP]` | **Central logging** — one place that sends every layer's logs to both the console and `logs/app.log`, and quiets noisy third-party libraries. |
| **`__init__.py`** | — | Marks `src/` as a Python package (so `python -m src.detect` works). |

### 4.2 Two web layers (both are code, both included)

There are **two** dashboard implementations. This is intentional and worth
understanding:

- **`src/api.py` + `web/` (FastAPI + React) — the current, primary dashboard.**
  FastAPI serves a JSON API under `/api/*`, serves the built React app, and
  serves evidence files + challan PDFs from one origin. The React single-page app
  (`web/src/App.jsx`) is the polished, clickable UI: a live dashboard with
  stat cards, the review queue with Approve/Reject, a complaints table, and a
  drag-and-drop upload with live job-progress bars. It auto-refreshes every 3s.
- **`src/webapp.py` + `templates/*.html` (Flask + server-rendered HTML) — the
  earlier, simpler dashboard.** Same features (review, complaints, upload) but
  rendered server-side with Jinja templates. Kept because it's a dependency-light
  fallback and is easy to read. **If in doubt, use the FastAPI + React one.**

**Upload flow (identical shape in both, and identical to industry):**
browser → `POST /api/upload` → save video to `data/videos/` (≈ object storage) →
create a `jobs` row → spawn a background `python -m src.detect --job-id N` worker
(≈ a job queue) → the frontend polls `/api/jobs` for live progress → finished
violations appear in the review queue. Swap the local folder for S3/MinIO and the
subprocess for Celery/RabbitMQ and it's production-shaped.

Frontend files:
- `web/src/App.jsx` — the whole UI (dashboard, review, complaints, upload).
- `web/src/api.js` — the API client, with deep `[API]`/`[MEDIA]` console logging.
- `web/src/index.css`, `web/src/App.css` — the styling.
- `web/src/main.jsx` — React entry point.
- `web/public/`, `web/src/assets/` — icons, favicon, hero image.
- `web/package.json`, `vite.config.js`, `.oxlintrc.json` — build/lint config.

---

## 5. Data model (the `violations` table)

Every complaint is one row. Key columns (see `src/db.py` for the full list):

| Column | Meaning |
| --- | --- |
| `id` | The **challan number** (auto-increment primary key). |
| `created_at` | When it was detected. |
| `source_video`, `frame_no` | Which video and frame the event is on. |
| `vehicle_class` | car / motorcycle / bus / truck (or `(vlm)` for VLM-scan finds). |
| `plate_text`, `plate_conf` | The read number plate and ANPR confidence (0–1). |
| `violation_type`, `violation_code` | e.g. `SUDDEN_STOP` / `INCIDENT`, or a VLM issue type. |
| `detail` | Extra context (e.g. "braked from 12.0 to 0.8 px/f"). |
| `narration`, `vlm_type`, `vlm_confidence` | The VLM's plain-English explanation, its issue label, and its confidence. |
| `location` | The (simulated) camera location. |
| `evidence_image`, `evidence_clip`, `challan_pdf` | Filesystem paths to the saved evidence and the generated challan. |
| `track_age` | How many frames the vehicle was tracked — a confidence signal. |
| `status` | `PENDING_REVIEW` → `COMPLAINT_RAISED` (approved) or `REJECTED`. |
| `reviewed_at`, `reviewer`, `review_note` | The human review audit trail. |

A second table, `jobs`, tracks each upload's processing progress (this powers the
progress bars in the dashboard).

---

## 6. Setup & how to run

### 6.1 Prerequisites

- Python 3.10+ and `pip`.
- `ffmpeg` on the PATH (used to transcode evidence clips to browser-playable
  H.264 — without it clips may not play in the browser).
- Node.js 18+ and `npm` (only if you want to rebuild the React frontend).
- A free **Google Gemini API key** for the VLM brain (optional but recommended):
  get one at <https://aistudio.google.com/apikey>.

### 6.2 Install

```bash
# from the project root
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pulls in: `ultralytics` (YOLO), `opencv-python-headless`,
`easyocr` (plate OCR), `torch` (CPU build is fine), `numpy`, `reportlab` (PDF
challans). The VLM also needs the Google GenAI SDK (`pip install google-genai`)
if it isn't already present.

The YOLO model weights (`yolo26n.pt` etc.) **download automatically on first
run** — they are *not* included in this handover zip (they're large binaries you
shouldn't keep in source control).

### 6.3 Add your Gemini key (for the VLM brain)

```bash
echo 'YOUR_KEY_HERE' > .gemini_key      # in the project root
# or:  export GEMINI_API_KEY=YOUR_KEY_HERE
```

> ⚠️ **Security:** the `.gemini_key` file is a **secret** and was intentionally
> **excluded** from this handover zip. Never commit it or share it. Each teammate
> should use their own free key. If the key is missing, the pipeline still runs —
> it just skips the VLM confirm/narrate step.

### 6.4 Run it

```bash
# 1) Run detection on a single video (CLI)
.venv/bin/python -m src.detect data/videos/car-detection.mp4

# 2) Review the queued violations (CLI)
.venv/bin/python -m src.review                       # list pending
.venv/bin/python -m src.review approve 1 --note "clear plate"
.venv/bin/python -m src.review reject  2 --note "tracker glitch"

# 3) Whole-video VLM scan (needs a Gemini key)
.venv/bin/python -m src.reanalyze "data/videos/<file>.mp4"
.venv/bin/python -m src.reanalyze --all              # every video in data/videos/

# 4) Measure accuracy
.venv/bin/python -m src.evaluate

# 5) Fine-tuning demo (helmet detector)
.venv/bin/python -m src.make_helmet_dataset          # build the synthetic dataset
.venv/bin/python -m src.train_helmet                 # train + print metrics
```

### 6.5 Run the dashboard

**FastAPI + React (primary):**
```bash
# build the frontend once (creates web/dist/, which FastAPI serves)
cd web && npm install && npm run build && cd ..
# start the API + dashboard
PORT=5050 .venv/bin/python -m src.api                # http://<host>:5050
# interactive API docs at /docs
```
For frontend development with hot-reload, run `cd web && npm run dev` (Vite
proxies `/api` to the backend).

**Flask (simpler alternative):**
```bash
.venv/bin/python -m src.webapp                        # http://127.0.0.1:5050
```

Watch what's happening live in another terminal:
```bash
tail -f logs/app.log
```

---

## 7. Configuration knobs you'll actually touch

All in `src/config.py`:

- `YOLO_MODEL` — which detector to load (`yolo26n.pt` default; swap to `yolo26s/m`
  for more accuracy, or `yolo11n` for a faster CPU baseline).
- `CONFIDENCE` — ignore detections below this score (default `0.35`).
- `ENABLE_LINE_CROSSING` — the placeholder red-light rule. **Off by default.**
  Turn on only for a real stop-line/red-light camera, and set `LINE_ORIENTATION`
  (`vertical`/`horizontal`) and the line position to match your video.
- `MIN_TRACK_AGE_FRAMES` — the false-positive killer; how many frames a vehicle
  must be tracked before a flag counts. The single biggest accuracy lever.
- `USE_VLM`, `VLM_MODEL`, `VLM_FRAMES` — the VLM brain settings.
- `CLIP_SECONDS_BEFORE/AFTER` — evidence clip length around the event.
- `LOCATION_NAME`, `VIOLATION_CODE` — the (simulated) camera location and MVA code.

---

## 8. What's in the repo vs. what's in this zip

**This handover zip contains only source code + this document** — deliberately
*not* the large/generated/secret files. Here's the full picture of the working
repo so you know what to expect once you start running it:

| Path | In zip? | What it is |
| --- | --- | --- |
| `src/` | ✅ | All Python application code. |
| `web/` (minus `node_modules`, `dist`) | ✅ | React frontend source + build config. |
| `templates/` | ✅ | Flask HTML templates (the alternative dashboard). |
| `eval/ground_truth.json` | ✅ | The accuracy test fixture (verified real violations). |
| `requirements.txt` | ✅ | Python dependencies. |
| `HANDOVER.md` | ✅ | This document. |
| `data/videos/`, `data/evidence/` | ❌ | Input videos + generated evidence images/clips (large, regenerated). |
| `db/violations.db` | ❌ | The SQLite database (regenerated on run). |
| `challans/` | ❌ | Generated challan PDFs (regenerated on approval). |
| `logs/` | ❌ | Runtime logs (regenerated). |
| `runs/` | ❌ | YOLO training run artifacts (regenerated). |
| `models/*.pt`, root `*.pt` | ❌ | Model weights — large binaries; YOLO ones auto-download, `helmet.pt` is rebuilt by the training script. |
| `datasets/helmet/` | ❌ | The synthetic dataset — rebuilt by `make_helmet_dataset.py`. |
| `.venv/`, `web/node_modules/`, `web/dist/` | ❌ | Environments + build output — reinstalled/rebuilt from the manifests. |
| `.gemini_key` | ❌ | **Secret API key — never share.** Each person supplies their own. |
| `*.md` guides, `Document (1).docx`, `con2.txt` | ❌ | Original study/guide/design notes — excluded per the handover request (this HANDOVER.md replaces them). |

Everything excluded is either **regenerated automatically**, **downloaded on
first run**, or a **secret** — so a teammate can rebuild a full working copy from
what's in the zip plus the setup steps in §6.

---

## 9. Honest limitations & caveats (transparency)

- **Ends are simulated.** No real camera, edge device, government lookup, or SMS.
- **The line-crossing rule is a placeholder** — it is not a real violation without
  red-light context, and is off by default.
- **Accident detection is heuristic** and *will* produce false positives (e.g. a
  normal stop at a red light can look like a "sudden stop"). This is by design —
  everything goes to human review, nothing is auto-actioned.
- **ANPR is a strong heuristic baseline, not production-grade.** It has no trained
  plate-detector model; on blurry/angled/low-res plates it will misread or fail.
  Production would use a trained plate detector.
- **The helmet model is trained on synthetic data** — it proves the fine-tuning
  *pipeline*, not real-world accuracy. Swap in a real dataset for real numbers.
- **The VLM depends on a third-party API** (Gemini free tier): rate limits and
  transient errors happen (there's retry/backoff), and it costs latency. Without
  a key, the confirm/narrate step is simply skipped.
- **Not hardened for public exposure.** The servers bind to `0.0.0.0` for LAN demo
  convenience and CORS is wide open. Do not expose this to the internet as-is.
- **The tracker is a simple centroid tracker** — it can swap IDs in dense traffic
  or with fast motion. DeepSORT would be the production upgrade.

---

## 10. Where to take it next

Good, high-leverage next steps if you're extending this:

1. **Add real violation rules** with proper context (e.g. red-light state, lane
   masks, speed from calibrated geometry) and expand `eval/ground_truth.json` so
   `src.evaluate` proves each one with precision/recall.
2. **Replace the synthetic helmet dataset** with a real labelled one (Roboflow /
   Kaggle), keep the same YOLO layout, and retrain for real accuracy.
3. **Upgrade the tracker** to DeepSORT/ByteTrack for stable IDs in dense traffic.
4. **Train a dedicated plate-detector** in front of the OCR to boost ANPR.
5. **Swap the simulated ends** one at a time: local folder → S3/MinIO, subprocess
   → Celery/RabbitMQ, SQLite → the real ITMS/police API, PDF → VAHAN lookup + SMS.
6. **Harden the deployment** (auth, HTTPS, tightened CORS, non-root, rate limits)
   before anything leaves the lab.

---

## 11. Quick-start TL;DR

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
echo 'YOUR_GEMINI_KEY' > .gemini_key         # optional, enables the VLM brain
# put a traffic video in data/videos/, then:
.venv/bin/python -m src.detect data/videos/<your-video>.mp4
.venv/bin/python -m src.review                # approve/reject the finds
# or run the dashboard:
cd web && npm install && npm run build && cd ..
PORT=5050 .venv/bin/python -m src.api         # open http://<host>:5050
```

Watch `logs/app.log` (and the browser console, tags `[API]`/`[UI]`/`[MEDIA]`) to
see every layer explain itself as it works.

---

*Handover prepared from a full read of the source. Everything above reflects the
code as written. When in doubt, `src/config.py` is the source of truth for
behaviour, and every module's top-of-file docstring explains its own job.*
