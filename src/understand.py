"""
VLM UNDERSTANDING — the real "brain": look at a clip, decide if there's a
genuine issue, identify it, and NARRATE it in plain language.

This is what turns the product from "cut a clip when a box crosses a line" into
"watch the scene and explain what's actually wrong." It uses a Vision-Language
Model (Google Gemini, free tier) which actually *understands* images.

Two uses:
  * analyze_frames(frames, hint)  -> verdict on a specific flagged clip:
        {is_issue, issue_type, severity, narration, confidence}
        Used to FILTER noise (auto-reject non-issues) and NARRATE real ones.
  * analyze_video(path)           -> an overall narrated incident report for a
        whole uploaded video (samples keyframes).

API key: set env GEMINI_API_KEY, or put the key in a file `.gemini_key` in the
project root. Get a free key at https://aistudio.google.com/apikey .

Standalone test (after adding a key):
    .venv/bin/python -m src.understand data/videos/<file>.mp4

Deeply logged under the [VLM] tag.
"""
import json
import os
import time

import cv2

from . import config
from .logger import get

log = get("VLM")

_client = None

# ── Rate limiter ─────────────────────────────────────────────────────────────
# The free tier caps requests-per-MINUTE (e.g. ~10-15 RPM). Firing several calls
# back-to-back (plate voting + location + scene scan) trips a 429. We enforce a
# minimum gap between Gemini calls so the whole app stays under the limit.
_last_call_ts = [0.0]
def _throttle():
    import time
    gap = float(getattr(config, "VLM_MIN_CALL_INTERVAL", 4.5))
    dt = time.time() - _last_call_ts[0]
    if dt < gap:
        time.sleep(gap - dt)
    _last_call_ts[0] = time.time()

_SCHEMA_HINT = (
    "Respond ONLY with compact JSON of the form: "
    '{"is_issue": true/false, "issue_type": "<short label e.g. no_helmet, '
    'wrong_side_driving, red_light_jump, accident_collision, cargo_spill, '
    'illegal_parking, none>", "severity": "low|medium|high", '
    '"narration": "<1-2 plain-English sentences describing exactly what happens '
    'and why it is or is not a violation/accident>", "confidence": 0.0-1.0}. '
    "If nothing noteworthy is happening (normal traffic), set is_issue=false, "
    "issue_type=none."
)


def get_api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key.strip()
    f = config.ROOT / ".gemini_key"
    if f.exists():
        return f.read_text().strip()
    return None


def available():
    """Is the cloud VLM usable? False in EDGE_ONLY (no cloud calls at all) — the
    pipeline then uses edge_brain's rule-based narrator instead. No SLM involved."""
    if not config.USE_VLM:
        return False
    if getattr(config, "EDGE_ONLY", False):
        return False                      # edge-only = no cloud VLM at all
    return bool(get_api_key())


def _get_client():
    global _client
    if _client is None:
        from google import genai
        key = get_api_key()
        if not key:
            raise RuntimeError(
                "No Gemini API key. Set env GEMINI_API_KEY or create a file "
                "`.gemini_key` in the project root (get one free at "
                "https://aistudio.google.com/apikey).")
        _client = genai.Client(api_key=key)
        log.info("Gemini client ready (model=%s)", config.VLM_MODEL)
    return _client


def _encode(frame):
    """numpy BGR frame -> Gemini image Part (JPEG bytes)."""
    from google.genai import types
    ok, buf = cv2.imencode(".jpg", frame)
    return types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")


# ── VLM: CLOUD Gemini only ───────────────────────────────────────────────────
# This project deliberately uses NO small language model. In EDGE-ONLY mode there
# is no VLM at all — the analysis comes from src/edge_brain.py, which is plain
# rules/templates (no weights, no inference), not a language model.

def _gemini_generate(frames, prompt_text):
    """Cloud Gemini path: throttle + model fallback + retry. Returns text/None."""
    client = _get_client()
    parts = [_encode(f) for f in frames]
    parts.append(prompt_text)
    # Preferred model first, then graceful fallbacks. gemini-2.5-pro is the
    # production choice; if its free-tier quota is spent (429) or a model isn't
    # available to this key (404), we walk down to a model that answers.
    fallbacks = [config.VLM_MODEL, "gemini-2.0-flash", "gemini-flash-latest"]
    seen = set()
    fallbacks = [m for m in fallbacks if not (m in seen or seen.add(m))]
    last_err = None
    for model in fallbacks:
        for attempt in range(3):
            try:
                _throttle()
                resp = client.models.generate_content(model=model, contents=parts)
                return (resp.text or "").strip()
            except Exception as e:
                last_err = e
                msg = str(e)
                # Transient server issues: back off and retry the SAME model.
                if any(s in msg for s in ("503", "UNAVAILABLE", "overloaded")):
                    time.sleep(2 ** attempt)
                    continue
                # Quota spent or model not available for this key: this model
                # won't work now — move on to the next fallback model.
                if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED",
                                          "404", "NOT_FOUND")):
                    log.warning("Gemini %s unusable (%s) — trying next model.",
                                model, msg[:70])
                    break
                # Anything else is a real error — don't keep hammering.
                log.warning("Gemini call failed (non-retryable): %s", msg[:160])
                return None
    log.warning("Gemini unavailable after all fallbacks: %s", str(last_err)[:120])
    return None


def _vlm_generate(frames, prompt_text):
    """Unified VLM call — cloud Gemini only (hybrid mode). Never reached in
    EDGE_ONLY, where available() is False and edge_brain does the analysis."""
    return _gemini_generate(frames, prompt_text)


def _ask(frames, prompt):
    """Send frames + prompt to the cloud Gemini VLM, parse
    the JSON verdict."""
    log.info("Asking VLM (%s) about %d frame(s)...",
             getattr(config, "VLM_BACKEND", "gemini"), len(frames))
    text = _vlm_generate(frames, prompt + "\n" + _SCHEMA_HINT)
    if not text:
        return {"is_issue": None, "issue_type": "pending", "severity": "low",
                "narration": "AI analysis pending — cloud VLM unavailable "
                             "(no network or quota reached).",
                "confidence": 0.0}
    # strip markdown fences if present
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except Exception:
        log.warning("Could not parse VLM JSON; raw: %s", text[:160])
        return {"is_issue": False, "issue_type": "unparsed", "severity": "low",
                "narration": text[:240], "confidence": 0.0}
    log.info("VLM verdict: issue=%s type=%s sev=%s — %s",
             data.get("is_issue"), data.get("issue_type"),
             data.get("severity"), str(data.get("narration"))[:100])
    return data


def _is_placeholder_plate(p):
    """True if the string is an obvious dummy/example, not a real read — e.g.
    XX00XX0000, AA00AA0000, all-same-char, or all-zeros. VLMs emit these on
    frames with no legible plate; we must NOT store them as a plate."""
    if not p:
        return True
    if "X" * 3 in p or p.count("X") >= 4:
        return True
    letters = [c for c in p if c.isalpha()]
    digits = [c for c in p if c.isdigit()]
    if letters and len(set(letters)) == 1 and len(letters) >= 3:  # AA..A
        return True
    if digits and set(digits) == {"0"}:                            # ..0000
        return True
    if len(set(p)) <= 2:                                           # 1-2 distinct chars
        return True
    return False


def read_plate_vlm(crops):
    """Read a number plate with the VLM when OCR fails.

    Tesseract (the only OCR engine this pre-AVX2 CPU can run) misreads plates
    that are angled, blurry, or low-contrast (e.g. yellow commercial plates).
    A VLM reads such plates far more reliably. We send one or a few cropped
    plate images and ask ONLY for the characters.

    crops: a single BGR numpy array, or a list of them (the same plate seen in
           several frames — more views help the model).
    Returns an UPPERCASE alphanumeric string (no spaces), or None on failure.
    """
    if crops is None:
        return None
    if not isinstance(crops, (list, tuple)):
        crops = [crops]
    frames = [c for c in crops if c is not None and getattr(c, "size", 0)]
    if not frames:
        return None
    # cap to a few clearest views to keep the call cheap
    frames = sorted(frames, key=lambda c: c.size, reverse=True)[:4]
    prompt = (
        "These image(s) are crops of the SAME Indian vehicle number plate. "
        "Read the plate characters EXACTLY as printed. "
        "Indian plates follow this structure: 2 LETTERS (state, e.g. AP, TS, KA) "
        "+ 2 DIGITS (RTO district) + 1-2 LETTERS (series) + 4 DIGITS (number) — "
        "for example AP39TH6429 or TS09EA1234. Output exactly that many "
        "characters, no more. Do NOT insert extra letters or digits, do NOT add "
        "spaces or dashes, and do NOT invent characters that are not visible. "
        "Respond ONLY with compact JSON: "
        '{"plate": "<UPPERCASE letters+digits>", '
        '"confidence": 0.0-1.0, "readable": true/false}. '
        "If you truly cannot make out a character, set readable=false and give "
        "your single best guess for the full plate."
    )
    def _one_call():
        """One cloud Gemini VLM call -> cleaned plate str."""
        text = _vlm_generate(frames, prompt)
        if not text:
            return None
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("{"):]
        readable = True
        try:
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            plate = str(data.get("plate", ""))
            readable = data.get("readable", True)
        except Exception:
            plate = text          # model may have replied with a bare string
        # Honesty: if the model itself says it can't read the plate, DON'T store
        # its guess — report unreadable. Prevents fabricated numbers on frames
        # where no clear plate is visible.
        if readable is False:
            return None
        p = re.sub(r"[^A-Za-z0-9]", "", plate).upper() or None
        if p and _is_placeholder_plate(p):
            return None           # e.g. XX00XX0000, AA00AA0000, 0000000000
        return p

    # Majority vote across a few calls to remove the VLM's occasional stray char
    # (e.g. it read AP39TH6429 as AP39THS6429 on 1 of 3 runs). We prefer the
    # answer that matches the strict Indian plate format as a tie-break.
    import re
    # Real Indian format: 2 letters + 1-2 digits + 1-2 series letters + 4 digits.
    strict = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{4}$")
    votes = getattr(config, "VLM_PLATE_VOTES", 3)
    reads = [r for r in (_one_call() for _ in range(max(1, votes))) if r]
    if not reads:
        return None
    # Rank format-VALID reads above raw frequency: a canonical-format plate is
    # far more likely correct than one with an extra stray char, even if the
    # stray version happened to come up more often. Frequency is the tie-break.
    def rank(p):
        return (1 if strict.match(p) else 0, reads.count(p), -abs(len(p) - 10))
    best = max(set(reads), key=rank)
    log.info("VLM plate read: '%s' (votes=%s)", best, reads)
    return best


def detect_location(frames):
    """Infer WHERE the footage was shot from on-screen cues — signboards, shop
    names, language of the text, channel watermarks, landmarks, and the state
    code on visible number plates. Returns a "City, State" string (best effort)
    or None if there's not enough to tell. Used so a Vizag clip isn't stamped
    with the placeholder "Merces Junction, Goa"."""
    frames = [f for f in (frames or []) if f is not None and getattr(f, "size", 0)]
    if not frames:
        return None
    frames = frames[:5]
    prompt = (
        "Look at these frames from a traffic/dashcam video and infer WHERE it "
        "was shot. Use every cue: shop/board names, the LANGUAGE of the signage "
        "(e.g. Telugu -> Andhra Pradesh/Telangana, Tamil -> Tamil Nadu), any "
        "channel watermark, landmarks, and the STATE CODE on number plates "
        "(AP = Andhra Pradesh, TS/TG = Telangana, KA = Karnataka, GA = Goa, etc). "
        "Respond ONLY with compact JSON: "
        '{"city": "<city or empty>", "state": "<state or empty>", '
        '"confidence": 0.0-1.0}. Leave a field empty if you truly cannot tell. '
        "Do NOT guess a random place."
    )
    text = _vlm_generate(frames, prompt)
    if not text:
        return None
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except Exception:
        return None
    city = str(data.get("city", "")).strip()
    state = str(data.get("state", "")).strip()
    loc = ", ".join(p for p in (city, state) if p) or None
    log.info("VLM location: %s (conf=%s)", loc, data.get("confidence"))
    return loc


def analyze_frames(frames, hint=""):
    """Judge a specific flagged clip. frames = list of BGR numpy arrays."""
    prompt = (
        "You are a traffic-enforcement and road-safety analyst reviewing CCTV "
        "frames (in time order) of a possible incident. " +
        (f"Automated detectors flagged it as: {hint}. " if hint else "") +
        "Decide if there is a GENUINE traffic violation or accident here, or if "
        "it is just normal traffic that should be ignored. Be strict — do not "
        "invent violations.")
    return _ask(frames, prompt)


def analyze_video(path, max_frames=None):
    """Sample keyframes across a whole video and return an overall narrated
    incident report."""
    max_frames = max_frames or config.VLM_FRAMES
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for i in range(max_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * i / max_frames))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    log.info("analyze_video: sampled %d keyframes from %s", len(frames), path)
    if not frames:
        return {"is_issue": False, "issue_type": "none", "severity": "low",
                "narration": "Could not read video.", "confidence": 0.0}
    prompt = (
        "You are a traffic-enforcement and road-safety analyst. These frames are "
        "sampled in time order from a single traffic video. Describe what happens "
        "and identify the single most important traffic violation or accident, if "
        "any. Be strict and factual.")
    return _ask(frames, prompt)


def scan_video(path, windows=8, frames_per_window=4):
    """Scan the WHOLE video so nothing is missed: split it into time windows and
    ask the VLM what issue (if any) happens in each. Returns a list of
    {window, start_frame, end_frame, mid_frame, verdict}. This catches issues the
    motion-rules never flag (helmet, wrong-side, signal jump, etc.)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    out = []
    seg = max(1, total // windows)
    for w in range(windows):
        start, end = w * seg, min(total, (w + 1) * seg)
        if end <= start:
            break
        frames, mid = [], (start + end) // 2
        for i in range(frames_per_window):
            cap.set(cv2.CAP_PROP_POS_FRAMES, start + int((end - start) * i / frames_per_window))
            ok, f = cap.read()
            if ok:
                frames.append(f)
        if not frames:
            continue
        log.info("scan window %d/%d (frames %d-%d, ~%.1f-%.1fs)",
                 w + 1, windows, start, end, start / fps, end / fps)
        prompt = (
            "You are a strict traffic-enforcement and road-safety analyst. These "
            "frames are a short consecutive segment of CCTV/road video. Identify "
            "the single most important traffic violation or accident in THIS "
            "segment (e.g. no_helmet, triple_riding, wrong_side_driving, "
            "red_light_jump, accident_collision, cargo_spill, illegal_parking, "
            "rash_driving, signal_jump). If it's just normal traffic, say none. "
            "Be factual; do not invent.")
        verdict = _ask(frames, prompt)
        out.append({"window": w, "start_frame": start, "end_frame": end,
                    "mid_frame": mid, "fps": fps, "verdict": verdict})
    cap.release()
    return out


def sample_clip_frames(clip_path, n=None):
    """Helper: read n evenly-spaced frames from an evidence clip."""
    n = n or config.VLM_FRAMES
    cap = cv2.VideoCapture(str(clip_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * i / n))
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def main():
    import sys
    from .logger import setup
    setup()
    if not get_api_key():
        print("\nNo Gemini API key found.")
        print("Create one free at https://aistudio.google.com/apikey, then either:")
        print("  echo 'YOUR_KEY' > .gemini_key      (in the project root)")
        print("  or:  export GEMINI_API_KEY=YOUR_KEY")
        return
    path = sys.argv[1] if len(sys.argv) > 1 else str(config.VIDEO_DIR / "car-detection.mp4")
    print(f"\nAnalysing {path} with {config.VLM_MODEL} ...\n")
    result = analyze_video(path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
