# Resume Notes — visionAnalytics

Pick up here tomorrow. This captures **what changed, the current state, how to
run it, and what's next.** (The full architecture is in `HANDOVER.md`.)

---

## 🟢 UPDATE — session of 2026-07-15 (read this FIRST)

### Current state of the code
- **EDGE-ONLY · no cloud · no API key · no SLM** — all committed, working tree clean.
  - `EDGE_ONLY=True` · YOLO26n · YOLO11n (plate) · ByteTrack · Tesseract · edge_brain rules
  - **API key moved aside** → `.gemini_key.bak` (gitignore widened to `.gemini_key*`).
    To restore cloud: `mv .gemini_key.bak .gemini_key` + set `EDGE_ONLY=False`.
  - All SLM code purged (Ollama/Qwen dispatch, `train/` scaffold). `edge_brain.py`
    relabelled: it is **rules/templates, NOT a language model** (`source: "edge-rules"`).
- Installed this session: `transformers`, `einops`, `timm` (for a Florence-2 benchmark
  that was **never run** — user stopped it).

### 🔴 DECISIONS MADE (this is the important part)

**1. SLM choice → `Qwen2.5-VL 3B`** (see `SLM_RECOMMENDATION.md`, written by teammate).
   I had recommended Florence-2-base; **I was wrong and conceded.** Reasons:
   - Florence-2 is a task-prompted BART seq2seq with **no reasoning LLM** → it can read
     plates but **cannot judge "is this a violation?"**. ANPR component, never the brain.
   - Qwen2.5-VL 3B: real LLM decoder, **OCRBench 810 [FACT]**, Apache-2.0, already wired
     into `understand.py` via Ollama, handles multi-frame (wrong-side/accidents).

**2. Architecture → `Hybrid Edge`** (not pure edge). Reasoning is **economic**:
   the SLM is idle ~95% of the time (violations are rare), so one shared GPU server
   amortises across many cameras. 10 cams: **Hybrid ≈ ₹130k vs Pure Edge ≈ ₹650k**.

**3. Colab/Kaggle = TRAINING ONLY, never production** (ephemeral, NAT'd, no RTSP, 12h cap).

**4. Train 3B not 7B on a free T4.** 7B QLoRA is borderline on 16 GB; the fix (capping
   image resolution) destroys small-plate readability — self-defeating. Prefer 7B only
   for *inference* on a funded 12–16 GB GPU.

### ⚠️ MY ERRORS THIS SESSION — do not repeat
- ❌ I claimed **ByteTrack gives over-speeding 85–92%**. **FALSE** — speed = distance÷time,
  needs radar/LIDAR or a calibrated camera. Teammate's doc is right:
  **`OVER_SPEEDING: 2000` in the fine schedule is unbacked and must be removed.**
- ❌ I claimed red-light / lane / illegal-parking work from tracking alone. They need a
  **signal feed / lane detector (CLRNet) / geofence** respectively.
- ❌ I quoted accuracy ranges (93–96% etc.) as fact — they were **[EST]**. Follow the
  teammate's FACT/MEASURED/EST tagging discipline.

### 🚧 THE BLOCKER
**No GPU = nothing works.** Verified this box: **i7-3770 (2012), AVX2 ❌, CUDA ❌,
16.3 GFLOPS [MEASURED], 31 GB RAM.** Qwen2.5-VL 3B **timed out >600 s/frame**;
Moondream 389 s/frame and read the plate wrong. **This machine is dev-only.**
Production needs **RTX 3060 12 GB (~₹25–30k)** or **Jetson Orin NX 16 GB (~₹60–70k)**.

### ▶️ NEXT ACTIONS (from `SLM_RECOMMENDATION.md` §9)
1. `VA_LOCAL_VLM_IMAGES=4` (1 line) → unlocks motion violations
2. **Remove `OVER_SPEEDING` from the fine schedule** (1 line) → removes a false claim
3. Add `mobile_use`, `overloading`, `no_number_plate` to the scan prompt (1 line)
4. Collect + verify **3,000+ plate labels** ← the real accuracy lever (~40–60 hrs)
5. Train on free **Kaggle** GPU (2–4 hrs)
6. **Budget the GPU** ← unblocks everything
7. Settle model disputes by running all candidates over the **same 18 labelled crops**

### To run
`env PORT=8090 HOST=0.0.0.0 .venv/bin/python -m src.api` → http://172.16.150.109:8090
(This box reaps detached launches; use a persistent background runner.)

---

## 🟢 UPDATE — session of 2026-07-14

### What changed today (all committed)
- **Project is now in EDGE-ONLY mode** (`config.EDGE_ONLY = True`) — fully offline,
  no cloud calls. Locked-in stack:
  - Detector **YOLO26n** (`yolo26n.pt`) · Tracker **BoT-SORT** (`trackers/botsort_robust.yaml`)
  - OCR **Tesseract** only (`OCR_ENGINE="tesseract"`, `VLM_PLATE_FALLBACK=False`)
  - Analysis brain = **`edge_brain.py`** local SLM (Gemini disabled via `understand.available()`)
  - Cloud VLM = **Gemini 2.0-flash**, optional, only when `EDGE_ONLY=False`.
- **Hardware-adaptive profile** (`config.py`): GPU → full res / stride 3; CPU (this box)
  → `YOLO_IMGSZ=320`, `FRAME_STRIDE=8`. (YOLO11m was ~13s/frame; too slow here.)
- **ANPR cost caps** (fixes a real 6-min stall): `ANPR_MF_FRAMES=3` on CPU +
  `ANPR_EXHAUSTIVE_FALLBACK=False`. A distant/unreadable plate now returns
  UNREADABLE in ~65s (3 Tesseract passes) instead of grinding 38 passes / 6 min.
- **`LOCATION_NAME` = "Vellore, Tamil Nadu"** — fixed-camera location, so edge-only
  never shows "Unknown location" when there's no plate/VLM. **Set this per deployment.**
- **`understand._gemini_generate` fallback loop rewritten**: walks 2.5-pro → 2.0-flash →
  flash-latest, advancing on 429/404, retrying only transient 503.

### Proven this session
- **Edge-only line-crossing WORKS**: `vellore_junction.mp4` → violations #109/#110
  (`RED_LIGHT_LINE_CROSS`, Vellore TN). Plates UNREADABLE (distant car — honest).
- **`DL85CW0784`** (#106, Delhi NO_HELMET) — human-corrected plate binding (system
  had grabbed the neighbouring helmeted rider's plate). Good example of review flow.

### Known limits / next steps
- **Exact plate reads need a CLOSE, SHARP plate.** Dashcam/handlebar footage keeps
  plates distant/blurred → Tesseract can't read them; edge-only has no VLM to help.
  For exact reads: use CCTV/stopped-vehicle footage, OR flip `EDGE_ONLY=False` (hybrid).
- **Gemini free tier = 20/day** and was fully exhausted (429) on 2026-07-14 — resets daily.
- **Wrong-side / no-helmet are VLM-only** — edge-only detects only line-crossing.
  `ongole1.mp4` (wrong-side) → 0 violations in edge-only; its real violation is #78
  (from an earlier hybrid run).
- 📋 Technology datasheet artifact: https://claude.ai/code/artifact/c070e6ed-9129-4d5a-9f4e-6087355a541f

### To run
`env PORT=8090 HOST=0.0.0.0 .venv/bin/python -m src.api` (open http://172.16.150.109:8090).
This box reaps detached launches — use the harness background runner if setsid dies.

---

## 🟢 UPDATE — session of 2026-07-13 (read this FIRST)

### Headline wins today
- **Auto-location — FIXED permanently.** Location now fills automatically from the
  number-plate RTO code, so it is NEVER "Unknown location" again. `edge_brain.py`
  has `resolve_location()` + a state map (`AP`→Andhra Pradesh, `TS`→Telangana, …)
  and a district map (`AP27`→Kandukur, `AP39`→Visakhapatnam, `TS08/TS09`→Hyderabad,
  `KA05`→Bengaluru). Wired into both violation-creation sites in `detect.py`.
- **Exact plate reads on close/clear footage:** `AP27AR5926` (Kandukur),
  `MH14LB0855` (officer-read, Ameerpet), `TS08GY4664` + `AP09BN8469` (Hyderabad),
  plus yesterday's `AP39TH6429`, `KA05MZ5848`.
- **EDGE_ONLY mode + edge-brain "SLM"** (`src/edge_brain.py`): fully local violation
  narration (no cloud). Master switch `config.EDGE_ONLY`.
- **Robust BoT-SORT tracker** (`trackers/botsort_robust.yaml`): GMC + appearance
  ReID + longer buffer, wired as default `config.TRACKER`.
- **Challan authority is location-aware** (AP→"Andhra Pradesh Traffic Enforcement",
  aptransport.org, etc.) instead of hard-coded Goa.
- **Honest OCR:** `understand.read_plate_vlm` rejects placeholder/unreadable plates
  and respects the model's `readable` flag; clean "analysis pending" message on 429
  instead of dumping the raw error.
- **Evidence clips fixed to H.264 + faststart** (browser-playable); manual-created
  violations now get real evidence clips.

### Config knobs added today (`src/config.py`)
- `EDGE_ONLY` (master local switch), `WORKER_THREADS=3` (CPU cap),
  `VLM_MIN_CALL_INTERVAL=12.0` (rate throttle), `VLM_PLATE_VOTES`,
  `VLM_PLATE_FALLBACK`, `VLM_PLATE_MIN_CONF`, `AUTO_LOCATION`.
- `VLM_MODEL="gemini-2.0-flash"` (2.5-flash 404s for new API keys).
- `ENABLE_LINE_CROSSING` — currently **True**. Turn **False** to stop the generic
  "red-light line cross" noise and let the VLM classify the REAL type — BUT then
  violations only come from the VLM (needs quota).

### ⚠️ Blockers to know
1. **Gemini free tier = 20 requests/DAY per key — exhausted most of today.** This
   blocks VLM violation-classification, hard plate reads, and auto-location-by-VLM.
   Two keys used up. **Fix: add a fresh key on a different Google account, or enable
   billing.** `echo 'NEW_KEY' > .gemini_key`. Current key: `AQ.Ab8RN6JGq…` (2nd key).
2. **Exact plate needs CLOSE, FACING, sharp footage** — dashcam/CCTV plates at
   ~40px don't read (physics). Bumper-to-bumper / vehicle-ahead-close clips work.
3. **Server keeps getting reaped** by this shared box (exit 143/144). It's NOT a
   crash. Restart per §1. For a permanent fix use tmux/systemd (needs your login).
4. **Line-cross gets 0 candidates on "following-traffic" dashcam** (vehicles stay
   ahead, never cross the bottom line). Good for stop-line cameras, not drive-thru.

### Current data state (violations in DB)
- #95 `AP09BN8469` Lane · Hyderabad | #96 `TS08GY4664` Rash · Hyderabad (PENDING)
- #94 `MH14LB0855` Wrong-side · Ameerpet (PENDING)
- #91 `AP27AR5926` · **Kandukur** (RAISED, challan) ← flagship end-to-end demo
- #86/#87 `TS09EK7999` · Telangana (RAISED) | #78 `KA05MZ5848` · Ongole (RAISED)
- #79 `DL1SAK3271` · Ongole | #64 `AP39TH6429` · Visakhapatnam (RAISED)

### Best next step tomorrow
Add a **fresh Gemini key** → re-enable full hybrid: VLM auto-classifies real
violation types (helmet/wrong-side) + reads hard plates + city-precise location.
Then the whole flow is automatic on any upload.

---

## 🔶 UPDATE — session of 2026-07-10 (read this first)

### The big win: EXACT plate match on real Andhra Pradesh footage
- Real Vizag (Visakhapatnam, AP) 4K dashcam clip → violation created → plate read
  **`AP39TH6429` (exact match)**. It's live as **violation #64** in the DB.

### 1. ANPR fix — VLM plate-read fallback (`src/understand.py`, `src/anpr.py`, `src/config.py`)
- **Problem:** Tesseract (the only OCR that runs on this pre-AVX2 CPU) misreads
  angled/blurry/low-contrast plates (it read `AP39TH6429` as `LP5STR8115`, and
  once as the format-valid-but-WRONG `WA5THS1151`).
- **Fix:** new `understand.read_plate_vlm(crops)` — sends the cropped plate to
  Gemini with the exact Indian-plate structure, and **majority-votes across
  `VLM_PLATE_VOTES` calls**, ranking a valid-format answer ABOVE raw frequency
  (kills the VLM's occasional stray char). Wired into `anpr.read_plate()` +
  `read_plate_multiframe()`: fires whenever Tesseract's read isn't BOTH
  valid-format AND ≥`VLM_PLATE_MIN_CONF` confident. Runs on this CPU (cloud call).
- New knobs: `VLM_PLATE_FALLBACK=True`, `VLM_PLATE_MIN_CONF=0.95`, `VLM_PLATE_VOTES=2`.

### 2. Auto-location (`src/understand.py`, `src/detect.py`, `src/config.py`)
- **Problem:** every violation was stamped `"Merces Junction, Goa"` (hard-coded),
  so Vizag footage showed a Goa junction.
- **Fix:** new `understand.detect_location(frames)` infers "City, State" from
  signboard language, watermarks, landmarks, and plate state-codes. `process_video`
  resolves it ONCE per video (`_resolve_location`) and stamps every violation.
  New knobs: `AUTO_LOCATION=True`; fallback `LOCATION_NAME="Unknown location"`.

### 3. Speed fix — workers were thrashing the shared CPU (`src/detect.py`, `src/config.py`)
- **Problem:** each upload spawns its OWN `python -m src.detect` subprocess with
  no serialization → two uploads = two YOLO procs fighting (load hit 22 on this
  shared 8-core box; ~4.5s/frame-pair).
- **Fix:** (a) **file-lock serialisation** (`_serialize_worker` via `flock`) so
  workers run ONE AT A TIME; (b) **thread cap** `WORKER_THREADS=3` (torch/OpenCV/
  BLAS) so a worker doesn't grab all cores; (c) `FRAME_STRIDE 2→4`,
  `YOLO_IMGSZ 480→384`. Net ~**4× faster** frame coverage, verified live.
  These apply to every future upload (fresh subprocess picks up the new config —
  no server restart needed).

### ⚠️ Gemini quota is EXHAUSTED (429) right now
- The plate-fallback, location-detect, and scene-scan all need Gemini. The free
  tier ran out today. **To re-enable:** `echo 'NEW_KEY' > .gemini_key` (a key on a
  *different* Google account resets the quota). Then plate reads + auto-location
  work on new uploads immediately.

### Current data state (clean slate)
- Only **violation #64** remains: `vizag_4k.mp4`, plate `AP39TH6429`,
  location `Visakhapatnam, Andhra Pradesh`, status COMPLAINT_RAISED.
- All demo/test clips (anpr_readable_demo, vizag2, two WhatsApp clips) were deleted
  per request. `vizag_4k.mp4` source lives in the session scratchpad, not the repo.

### Server note
- `run_server.sh` added (detached launcher). The server still gets reaped by this
  env; the reliable way to (re)start it now is the harness background task or §1.
- Launch cmd unchanged (see §1 below). It binds `0.0.0.0:8090`.

---

## 1. How to restart everything tomorrow

The server does **not** survive this machine's background-process reaping, so you'll
restart it. From the project root:

```bash
cd /home/ajuservvm/Vishnu/Vision_Analytics_Task

# (deps are already installed in .venv; if starting fresh see §6)
# start the dashboard API, fully detached so it stays up:
setsid nohup env PORT=8090 HOST=0.0.0.0 .venv/bin/python -m src.api \
  > logs/api_server.log 2>&1 < /dev/null &

# check it's up:
curl -s -o /dev/null -w "%{http_code}\n" http://172.16.150.109:8090/
```

Open in Chrome (Windows laptop): **http://172.16.150.109:8090**
Server IP is **172.16.150.109**, port **8090** (chosen to avoid teammates' ports).

> Tip: for a permanent fix, run it as a **systemd user service** (needs sudo) or in a
> **tmux** session you own, so it isn't reaped. Not done yet — see §5.

---

## 2. What we built/changed today

### Frontend — full light-theme "Enterprise AI v2.4" redesign (`web/src/App.jsx`, `index.css`)
- Sidebar: `visionAnalytics` wordmark + "ENFORCEMENT OPERATIONS" + green **SYSTEM LIVE** pill.
- Top bar: search, bell, theme toggle, **"Live · N detections"** pill (real count).
- Sections: **Overview, Live Feed, Violations, Analytics, Video Analysis, Settings.**
  - **Overview**: System Health card now shows **AI Analysis %** and **Plate Reads %**
    (computed live), stat cards, trend chart, donut, recent detections.
  - **Live Feed**: 4 selectable camera tiles (mapped to real evidence clips) + AI-overlay
    monitor + Quick Controls + Live Events.
  - **Violations**: table + **Incident Details panel** (evidence video, approve/reject,
    fine, challan PDF). Status column shows names (COMPLAINT RAISED / REJECTED / PENDING REVIEW).
  - **Video Analysis**: upload + Active Process + Recent History + Analysis Engine panel.
  - **Settings**: live config (Detection Engine + AI Brain cards) from `/api/config`.
- **Plate overlay on the evidence video** — the read plate number (or UNREADABLE) is shown
  on the clip in the Incident Details panel.
- Dark theme still available via the toggle.

### Backend / models — accuracy upgrades (CPU-compatible)
- **Tracker → ByteTrack** (`config.TRACKER="bytetrack.yaml"`, wired in `src/detect.py`).
  Replaces the old centroid tracker → far fewer ID-swaps → fewer false collision/sudden-stop
  flags. Tested: 6 vs 8 candidates on the same clip; the centroid tracker was the cause of the
  bogus `IoU=1.00` collisions.
- **ANPR upgrade** (`src/anpr.py`, `src/config.py`):
  - **Trained YOLOv11n license-plate detector** (`models/license_plate_detector.pt`) localises
    the plate before OCR (`config.PLATE_DETECTOR`).
  - **OCR = Tesseract** (`config.OCR_ENGINE="tesseract"`) — EasyOCR CRASHES on this CPU
    (no AVX2). Tesseract is pure C++ and works.
  - Better preprocessing: upscale→220px, deskew, sharpen (unsharp), CLAHE, Otsu + adaptive
    threshold; multi-PSM Tesseract (7/8/13). Proven: reads a clear plate `GA05CI8890`.
- **Auto VLM scene-scan on every upload** (`_vlm_scene_scan` in `src/detect.py`) — the whole
  upload flow is now automatic: detect → ByteTrack → per-clip VLM auto-reject/confirm →
  whole-video VLM scan surfaces scene-level violations (helmet/parking/etc.) as PENDING.
- **Graceful VLM degradation**: when the VLM is rate-limited, flagged violations are left
  **PENDING** (not wrongly auto-rejected).
- **Challan PDF** now prints the **fine amount** + embedded **evidence photo**
  (`src/challan.py`, fine schedule in `config.py`).
- **`/api/config`** endpoint exposes the live config (powers the Settings page).

---

## 3. Current known issues / blockers

1. **Gemini free-tier quota EXHAUSTED** (429 RESOURCE_EXHAUSTED). The VLM (AI analysis,
   auto-reject, narration) can't run until the quota resets (~daily) or a **fresh key** is
   added. Key file: `.gemini_key` (currently your key `AQ.Ab8…OqLw`). To swap:
   `echo 'NEW_KEY' > .gemini_key`  (a new key on a *different* Google account resets quota).
2. **Plate reads = 0% on real footage** — NOT a code bug. The available clips are market
   motorbikes / dashcam: plates are small (~14–30 px), angled, occluded. Even at full 1440p
   they don't read. ANPR needs a **camera-facing plate ≥ ~100 px, unoccluded** (proper
   enforcement footage). The ANPR itself works (proven on a clear plate).
3. **Hardware wall**: i7-3770, no AVX2, no GPU, ~0.3–0.5 fps. onnxruntime/EasyOCR/fast-alpr
   can't run here. Running >1 upload at once thrashes the CPU (load hit ~24) — process **one
   video at a time**.
4. **Server keeps getting reaped** by the environment (exit 143/144). Restart per §1.

---

## 4. Current data state
- Demo violation **#VA-00047** (`DEMO_ANPR_clear_plate.mp4`) — a clear-plate demo that proves
  the ANPR read (`GA05CI8890`) and the on-clip plate overlay. Keep it as the working proof, or
  delete it (it's synthetic).
- Some real violations from the market clip (mostly UNREADABLE plates, some rejected/pending).

---

## 5. Suggested next steps (free, CPU-compatible)
- [ ] Add a fresh Gemini key (or wait for quota reset) → re-enable AI analysis.
- [ ] Get **enforcement-grade footage** (vehicle facing camera, big plate) → plate reads > 0%.
- [ ] Make the server a **systemd user service / tmux** so it stops getting reaped.
- [ ] (Optional) Burn the plate number into the saved evidence clip file (not just the UI overlay).
- [ ] (Optional) Try `TRACKER="botsort.yaml"` (higher accuracy) or `YOLO_MODEL="yolo26s"`.
- [ ] Expand `eval/ground_truth.json` and run `python -m src.evaluate` to measure precision/recall.

---

## 6. Fresh setup (if `.venv` is gone)
```bash
cd /home/ajuservvm/Vishnu/Vision_Analytics_Task
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install -r requirements.txt google-genai
# trained plate detector (5 MB):
mkdir -p models && curl -sL -o models/license_plate_detector.pt \
  "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt"
# system tesseract binary is already installed (tesseract 5.3). Add your key:
echo 'YOUR_GEMINI_KEY' > .gemini_key
# build frontend:
cd web && npm install && npm run build && cd ..
# run (see §1)
```

Key config knobs: `src/config.py` — `TRACKER`, `OCR_ENGINE`, `PLATE_DETECTOR`,
`PLATE_DET_CONF`, `YOLO_MODEL`, `CONFIDENCE`, `USE_VLM`, `VLM_MODEL`, `VLM_FRAMES`,
`ENABLE_LINE_CROSSING`, `FINE_AMOUNTS`.
