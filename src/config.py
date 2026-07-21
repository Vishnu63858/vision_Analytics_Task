"""
Central configuration for the visionAnalytics prototype.

Everything that you might want to tweak lives here, so the rest of the code
stays clean. Beginners: start by reading this file top-to-bottom.
"""
from pathlib import Path

# ── Project folders ─────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
VIDEO_DIR  = ROOT / "data" / "videos"      # drop input "camera feed" videos here
EVIDENCE   = ROOT / "data" / "evidence"    # cropped images + short clips land here
CHALLAN    = ROOT / "challans"             # generated PDF e-challans
DB_PATH    = ROOT / "db" / "violations.db" # local DB = stand-in for Goa Police server

# ── AI model ────────────────────────────────────────────────────────────────
# Model choice — see MODELS.md for the full free-vs-paid study.
# yolo26n = "nano" of YOLO26 (Jan 2026, latest): NMS-free + small-target-aware,
# built for edge devices (our Jetson target), ~16 fps on this CPU. Downloaded
# automatically on first run. Swap to yolo26s/m for more accuracy (slower), or
# to yolo11n if you need a slightly faster CPU baseline.
YOLO_MODEL = "yolo26n.pt"

# COCO class ids that count as "vehicles" for us.
# (2=car, 3=motorcycle, 5=bus, 7=truck — the classes the stock model knows.)
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Ignore weak detections below this confidence.
CONFIDENCE = 0.35

# ── Edge speed knobs (throughput vs accuracy) ────────────────────────────────
# FRAME_STRIDE: run the (expensive) detector on every Nth frame only. Evidence
#   clips still capture EVERY frame, so they stay smooth — only detection is
#   sampled. 1 = every frame (max accuracy). 2-3 = 2-3x faster (good on a slow
#   CPU / for near-immediate response). Standard edge optimisation.
# YOLO_IMGSZ: YOLO inference resolution. Smaller = faster (fewer pixels). 640 is
#   the default; 480/416 is markedly faster with a small accuracy cost.
FRAME_STRIDE = 4
YOLO_IMGSZ   = 384
# Cap CPU threads per detection worker. This is a SHARED, oversubscribed box
# (load often 20+); letting torch grab all cores makes every worker slower, not
# faster. 3 keeps a worker fast and cooperative. Workers also run one-at-a-time
# (file lock in detect.py) so two uploads never thrash the cores together.
WORKER_THREADS = 3

# ── Hardware-adaptive profile (speed) ────────────────────────────────────────
# YOLO26n is a NANO detector — light enough for CPU and the Jetson alike, so we
# keep the same model on both and only adapt the input size / frame sampling:
# full resolution on a GPU, coarser on a GPU-less CPU box (this dev machine) so
# uploads process quickly instead of grinding.
try:
    import torch as _torch
    _HAS_GPU = bool(_torch.cuda.is_available())
except Exception:
    _HAS_GPU = False
if _HAS_GPU:
    YOLO_IMGSZ = 640          # full accuracy on the GPU
    FRAME_STRIDE = 3
else:
    YOLO_IMGSZ = 320          # smaller input = faster on CPU
    FRAME_STRIDE = 8          # sample fewer frames — evidence clips still capture every frame

# ── ANPR cost caps (so a plate read can't stall the pipeline) ────────────────
# Tesseract is ~10 s/call on this loaded pre-AVX2 CPU, so an UNBOUNDED read stalls
# the whole pipeline for minutes on an unreadable (distant) plate. On CPU: read
# few frames and SKIP the exhaustive multi-variant fallback (it can't recover a
# distant plate anyway — it just burns time; return UNREADABLE fast and honest).
# On the Jetson's GPU, Tesseract/PaddleOCR calls are cheap → keep full accuracy.
if _HAS_GPU:
    ANPR_MF_FRAMES = 8            # frames fused per multi-frame vote
    ANPR_EXHAUSTIVE_FALLBACK = True
else:
    ANPR_MF_FRAMES = 3
    ANPR_EXHAUSTIVE_FALLBACK = False

# ── ANPR plate detector ──────────────────────────────────────────────────────
# A TRAINED YOLO license-plate detector (torch/.pt) used to LOCALISE the plate
# before OCR — far more accurate than the old edge/contour heuristic, and it runs
# on CPU (unlike ONNX-based ALPR, which needs AVX2 this box lacks). Point this at
# a .pt file to enable it; set to "" to fall back to the heuristic localiser.
# (Weights: morsetechlab/yolov11-license-plate-detection, nano variant.)
PLATE_DETECTOR = str(ROOT / "models" / "license_plate_detector.pt")
PLATE_DET_CONF = 0.15   # min confidence for a plate-region detection (lower = catch smaller/fainter plates)

# OCR engine for reading the plate characters:
#   "tesseract" — Google Tesseract (pure C++), the ONLY option that runs on this
#        old CPU (i7-3770 has no AVX2, so the others SIGILL). Free, no GPU. Default.
#   "paddleocr" — PaddleOCR (best free plate OCR). Pairs with the trained plate
#        detector for the strongest free ANPR. REQUIRES AVX2 (or GPU): install
#        `paddlepaddle paddleocr` and set this on the Jetson / any AVX2 machine.
#        It CRASHES (Illegal instruction) on this pre-AVX2 CPU.
#   "easyocr"   — EasyOCR (torch CRNN). Also needs AVX2/GPU or it crashes.
OCR_ENGINE = "paddleocr"

# ── Multi-object tracker ─────────────────────────────────────────────────────
# Gives each vehicle a STABLE id across frames (so we don't fine one twice and
# can measure how long it's been tracked). Options:
#   "trackers/botsort_robust.yaml" — our tuned BoT-SORT for CONTINUOUS IDENTITY
#        on dashcam/moving-camera footage (DEFAULT). Adds to ByteTrack:
#          • camera-motion compensation (gmc: sparseOptFlow) — keeps IDs stable
#            as the camera pans/turns (the #1 cause of ID switches here);
#          • appearance ReID (with_reid, model:auto = reuse detector features) —
#            re-identifies a vehicle by how it LOOKS after occlusion/missed
#            frames, so identity survives the gap instead of getting a new ID;
#          • longer track_buffer (45) — keeps lost tracks alive to be recovered.
#        Highest accuracy; a bit slower (worth it — FRAME_STRIDE/threads offset it).
#   "bytetrack.yaml" — Ultralytics' built-in ByteTrack: robust two-pass
#        association, motion-only (no camera-motion/appearance). Faster fallback.
#   "botsort.yaml"  — stock BoT-SORT (ReID off, buffer 30) — the untuned baseline.
#   "centroid"      — lightweight nearest-centroid fallback (src/tracker.py); no
#        extra deps, but swaps IDs in dense traffic.
TRACKER = "bytetrack.yaml"

# ── Violation rule (the demo rule) ──────────────────────────────────────────
# We simulate a "stop line / red-light line". A vehicle whose centre crosses
# this line (in EITHER direction) is flagged as a violation.
#
# This is the SAME line-crossing technique used for real red-light / no-entry
# enforcement — only the trigger condition changes in production.
#
# Pick the orientation to match how traffic moves in YOUR video:
#   "vertical"   -> a vertical line; catches traffic moving left<->right
#   "horizontal" -> a horizontal line; catches traffic moving up<->down
# Line-crossing is a PLACEHOLDER rule: "a vehicle crossed a line" is not a real
# violation without red-light context, so on arbitrary uploaded videos it just
# creates noise. OFF by default. Turn it on only for a real stop-line/red-light
# camera where crossing genuinely means something.
ENABLE_LINE_CROSSING = True   # edge creates violations locally (VLM quota-limited)
LINE_ORIENTATION   = "horizontal"  # cars move toward the camera → horizontal stop line
VIOLATION_LINE_X   = 0.50   # used when orientation == "vertical"  (fraction of width)
VIOLATION_LINE_Y   = 0.75   # used when orientation == "horizontal" (fraction of height) — where close cars (readable plates) cross

# ── VLM (Vision-Language Model) understanding — the real "brain" ─────────────
# A VLM looks at flagged clips, decides if there's a GENUINE issue (filtering
# noise), identifies it, and NARRATES it in plain language. Uses Google Gemini
# (free tier). Provide the key via env GEMINI_API_KEY or a file `.gemini_key`.
# ── Edge-only mode ───────────────────────────────────────────────────────────
# EDGE_ONLY=True: run the WHOLE pipeline locally — NO cloud calls at all. Vehicle
# detection (YOLO), tracking (BoT-SORT), plate OCR (Tesseract) and the violation
# "AI analysis" all run on the edge box. The analysis/narration comes from the
# local edge brain (src/edge_brain.py, a small local narrator) instead of Gemini.
# This removes the network dependency and the free-tier 429 quota wall entirely.
# Set False to use the cloud Gemini VLM (more descriptive, but rate-limited).
EDGE_ONLY    = True    # EDGE-ONLY: no cloud calls at all. Analysis comes from
                       # edge_brain.py — plain rules/templates, NOT a language model.
USE_VLM      = True

# ── VLM backend: CLOUD Gemini only ───────────────────────────────────────────
# "gemini" → CLOUD Gemini (needs a key + network; free tier 20 req/day). Used
#            ONLY in hybrid mode (EDGE_ONLY=False), where the VLM classifies
#            wrong-side / no-helmet / red-light / triple-riding and reads hard plates.
# This project uses NO small language model (SLM). In EDGE_ONLY there is no VLM
# at all — the analysis comes from src/edge_brain.py, which is plain rules and
# text templates (no weights, no inference), not a language model.
VLM_BACKEND  = "gemini"
# Use a CURRENT free-tier Flash model (gemini-2.0-flash is deprecated, shuts down
# Sep 2026). 2.5-flash is vision-capable and on the free tier. Change here if
# Google renames it (e.g. a newer "gemini-3-flash").
VLM_MODEL    = "gemini-flash-latest"   # Google\'s current Flash model. NOTE: the literal id "gemini-2.5-flash" 404s ("no longer available to new users"); this alias is the working equivalent.
VLM_FRAMES   = 6                       # how many frames to sample per clip for the VLM
# Minimum seconds between Gemini API calls (free tier caps requests-per-minute).
# ~4.5s ≈ 13 calls/min, safely under the typical 15 RPM free limit. Raise if you
# still see 429s; lower (or 0) on a paid key with a higher RPM.
VLM_MIN_CALL_INTERVAL = 12.0

# ── VLM plate-read fallback (the ANPR accuracy fix) ──────────────────────────
# Tesseract is the only OCR engine this pre-AVX2 CPU can run, and it misreads
# plates that are angled / blurry / low-contrast (e.g. yellow commercial plates:
# it read AP39TH6429 as "AP39THEL29"). When the local OCR result is NOT a valid
# Indian-format plate, we hand the cropped plate image(s) to the VLM (Gemini),
# which reads such plates far better and DOES run on this CPU (it's a cloud
# call). This is what gets an exact match on real, imperfect footage.
# Needs a Gemini key (USE_VLM + .gemini_key). Set False to disable the fallback.
VLM_PLATE_FALLBACK = False   # no cloud plate reads in edge-only
# We trust the local OCR (and skip the VLM call) ONLY when its read is BOTH a
# valid Indian-format plate AND at least this confident. Otherwise we cross-check
# with the VLM — because a blurry read can accidentally match the plate format
# yet be WRONG (Tesseract read AP39TH6429 as "WA5THS1151", format-valid but
# wrong). Violations are rare, so a VLM call per violation-plate is cheap.
VLM_PLATE_MIN_CONF = 0.95
# The VLM is stochastic — occasionally it slips in a stray character. We call it
# a few times per plate and majority-vote (preferring the strict-format answer)
# to land an exact read reliably. 3 is a good speed/accuracy balance.
VLM_PLATE_VOTES = 1
VIOLATION_TYPE     = "RED_LIGHT_LINE_CROSS"
VIOLATION_CODE     = "177-MVA"          # placeholder Motor Vehicles Act code
# AUTO_LOCATION: infer each video's real location from on-screen cues (signboards,
# language, plate state-codes) via the VLM, so a Vizag clip reads "Visakhapatnam,
# Andhra Pradesh" — not the placeholder below. LOCATION_NAME is the FALLBACK used
# only when the VLM can't tell (or is unavailable).
AUTO_LOCATION      = True
LOCATION_NAME      = "Vellore, Tamil Nadu"   # fixed-camera location — an edge camera knows where it is; used when no plate/VLM gives a location

# ── Fine schedule (simulated e-challan amounts, INR) ─────────────────────────
# The fine printed on the generated e-challan PDF. Amounts are indicative
# Motor-Vehicles-Act-style penalties; tune per your jurisdiction. Any violation
# type not listed uses FINE_DEFAULT.
FINE_CURRENCY = "INR"                    # printed as "Rs." on the PDF
FINE_AMOUNTS = {
    "RED_LIGHT_LINE_CROSS": 1000,
    "RED_LIGHT_JUMP":       5000,
    "NO_HELMET":            1000,
    "TRIPLE_RIDING":        1000,
    "WRONG_SIDE_DRIVING":   1100,
    "OVERSPEEDING":         2000,
    "SIGNAL_JUMP":          5000,
    "ILLEGAL_PARKING":       500,
    "CARGO_SPILL":          2000,
    "SUDDEN_STOP":           500,
    "STALLED_VEHICLE":       500,
    "POSSIBLE_COLLISION":   1000,
    "RASH_DRIVING":         1500,
}
FINE_DEFAULT = 500


def fine_for(violation_type):
    """Return the fine amount (int, INR) for a violation type."""
    return FINE_AMOUNTS.get((violation_type or "").upper(), FINE_DEFAULT)

# Evidence clip length (seconds before + after the violation frame).
CLIP_SECONDS_BEFORE = 2
CLIP_SECONDS_AFTER  = 1

# Don't re-fine the same tracked vehicle twice.
COOLDOWN_FRAMES = 9999

# ── Temporal confirmation (false-positive killer) ───────────────────────────
# A violation is only trusted if the vehicle has been a STABLE tracked object
# for at least this many frames. A momentary ghost detection (1-2 frames) is
# ignored. This is the single biggest accuracy lever for the prototype.
#   - For line-cross violations: the track must be this old to count.
#   - For future state-based violations (e.g. no-helmet), use this as the number
#     of CONSECUTIVE frames the violation must be seen before confirming.
MIN_TRACK_AGE_FRAMES = 3

# ── Human-in-the-loop review (legal trust) ──────────────────────────────────
# Every confirmed violation enters the DB as PENDING_REVIEW. A human approves or
# rejects it (see src/review.py). Only on approval is the e-challan generated and
# the complaint "raised". This mirrors how US/EU enforcement is legally required
# to work — no fine is issued without human confirmation.
STATUS_PENDING  = "PENDING_REVIEW"
STATUS_APPROVED = "COMPLAINT_RAISED"   # approved by reviewer -> challan issued
STATUS_REJECTED = "REJECTED"           # reviewer judged it a false positive
