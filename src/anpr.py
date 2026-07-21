"""
ANPR — Automatic Number Plate Recognition (the number-plate reader).

A proper multi-stage plate reader, replacing the old "OCR the whole crop" hack:

  vehicle crop ─▶ 1. localise plate region(s)  (edge/contour heuristics)
              ─▶ 2. preprocess each candidate   (upscale, grayscale, CLAHE)
              ─▶ 3. OCR with EasyOCR            (read characters)
              ─▶ 4. clean + validate            (Indian plate format regex)
              ─▶ best plate string + confidence + validity

Why staged: OCR works far better on a tight, high-contrast crop of JUST the plate
than on a whole car. Localisation + preprocessing is where most accuracy comes
from. Real production would use a trained plate-detector model (see MODELS.md);
this heuristic version is a strong, dependency-free baseline you can test today.

Every stage logs what it found, so you can see exactly why a plate read or
didn't (watch logs/app.log, layer tag [ANPR]).
"""
import re

import cv2
import numpy as np

from .logger import get

log = get("ANPR")

# Indian plate format, e.g. GA03AB1234 / MH12DE1432 (1-2 state, 1-2 RTO,
# 1-3 series letters, 4 digits). Spaces/dashes are stripped before matching.
PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
# A looser "looks like a plate" check (used when strict format fails, e.g. OCR
# misread one char): at least 2 letters and 3 digits, length 6-11.
LOOSE_RE = re.compile(r"^(?=(?:.*[A-Z]){2,})(?=(?:.*[0-9]){3,})[A-Z0-9]{6,11}$")

# Characters OCR commonly confuses between letters and digits.
_LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                    "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
_DIGIT_TO_LETTER = {v: k for k, v in
                    {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}.items()}

_reader = None
_plate_det = None
_plate_det_tried = False


def _get_reader():
    """Lazy-load EasyOCR once (slow on CPU)."""
    global _reader
    if _reader is None:
        import easyocr
        log.info("Loading EasyOCR reader (first use)...")
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def _get_plate_detector():
    """Lazy-load the trained YOLO license-plate detector (torch/.pt) once.
    Returns None if not configured / file missing / load fails (then we fall
    back to the edge-heuristic localiser)."""
    global _plate_det, _plate_det_tried
    if _plate_det_tried:
        return _plate_det
    _plate_det_tried = True
    from . import config
    from pathlib import Path
    path = getattr(config, "PLATE_DETECTOR", "")
    if not path or not Path(path).exists():
        log.info("No trained plate detector configured — using edge-heuristic localiser")
        return None
    try:
        from ultralytics import YOLO
        log.info("Loading trained plate detector: %s", path)
        _plate_det = YOLO(path)
    except Exception as e:
        log.warning("Could not load plate detector (%s) — falling back to heuristic", e)
        _plate_det = None
    return _plate_det


def _detect_plate_boxes(crop):
    """Use the trained detector to find plate region(s) in a vehicle crop.
    Returns a list of (x1,y1,x2,y2), best (highest-confidence) first. [] if the
    detector is unavailable or finds nothing."""
    det = _get_plate_detector()
    if det is None:
        return []
    from . import config
    h, w = crop.shape[:2]
    try:
        r = det(crop, conf=config.PLATE_DET_CONF, verbose=False)[0]
    except Exception as e:
        log.warning("Plate detector inference error: %s", e)
        return []
    if r.boxes is None or len(r.boxes) == 0:
        return []
    items = []
    for b in r.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        conf = float(b.conf[0]) if b.conf is not None else 0.0
        pad = 3
        items.append((conf, (max(0, x1 - pad), max(0, y1 - pad),
                             min(w, x2 + pad), min(h, y2 + pad))))
    items.sort(key=lambda t: -t[0])
    log.debug("plate detector: %d region(s) (best conf=%.2f)", len(items), items[0][0])
    return [b for _, b in items]


def _clean(text):
    """Uppercase and keep only A-Z0-9."""
    return "".join(c for c in text.upper() if c.isalnum())


def format_correct(text):
    """Try to coerce an OCR string into a valid Indian plate by fixing common
    letter<->digit confusions (O->0 where a digit belongs, etc.). Returns a
    format-matching string if one is reachable, else the original text.

    Indian format = [2 letters][1-2 digits][1-3 letters][4 digits]. We brute-force
    the ambiguous characters (bounded) and accept the first PLATE_RE match."""
    if PLATE_RE.match(text):
        return text
    # build per-position alternative sets (original + plausible swaps)
    options = []
    for ch in text:
        alts = {ch}
        if ch in _LETTER_TO_DIGIT:
            alts.add(_LETTER_TO_DIGIT[ch])
        if ch in _DIGIT_TO_LETTER:
            alts.add(_DIGIT_TO_LETTER[ch])
        options.append(alts)
    # cap the search space so we never blow up
    total = 1
    for a in options:
        total *= len(a)
    if total > 512:
        return text
    # cartesian product, return the valid match with the FEWEST changes from the
    # original (so we don't aggressively rewrite a string into a wrong plate).
    from itertools import product
    best, best_edits = None, 99
    for combo in product(*options):
        cand = "".join(combo)
        if PLATE_RE.match(cand):
            edits = sum(1 for a, b in zip(text, cand) if a != b)
            if edits < best_edits:
                best, best_edits = cand, edits
    return best if best is not None else text


def localise_plates(crop):
    """Find candidate plate sub-regions inside a vehicle crop. Prefers a TRAINED
    YOLO plate detector (accurate); falls back to edge-density + rectangular
    contour heuristics. Returns (x1,y1,x2,y2) boxes best-first, plus the whole
    crop as a last-resort candidate."""
    h, w = crop.shape[:2]
    if h < 10 or w < 10:
        return [(0, 0, w, h)]

    # 1) trained detector (best) — use its regions if it found any
    det_boxes = _detect_plate_boxes(crop)
    if det_boxes:
        return det_boxes[:3] + [(0, 0, w, h)]

    # 2) fallback: edge/contour heuristic
    candidates = []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # emphasise horizontal edges (plate text creates dense vertical strokes)
    grad = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 20 or ch < 8:
            continue
        ar = cw / float(ch)
        area_frac = (cw * ch) / float(w * h)
        # number plates are wide rectangles, not tiny, not the whole image
        if 1.8 <= ar <= 7.0 and 0.01 <= area_frac <= 0.4:
            pad = 3
            candidates.append((max(0, x - pad), max(0, y - pad),
                               min(w, x + cw + pad), min(h, y + ch + pad), area_frac))
    # biggest plausible region first
    candidates.sort(key=lambda b: -b[4])
    boxes = [b[:4] for b in candidates[:3]]
    boxes.append((0, 0, w, h))   # whole-crop fallback
    log.debug("localise: %d candidate plate region(s) (+whole-crop fallback)",
              len(boxes) - 1)
    return boxes


def _deskew(gray):
    """Straighten a slightly rotated plate so OCR reads the characters cleanly."""
    try:
        inv = 255 - gray
        coords = np.column_stack(np.where(inv > inv.mean()))
        if len(coords) < 30:
            return gray
        angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) < 1.0 or abs(angle) > 20.0:   # ignore noise / over-rotation
            return gray
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return gray


def _preprocess_variants(region):
    """Return several processed versions of a plate region to give OCR the best
    possible chance: aggressive upscale, deskew, sharpen (unsharp mask), CLAHE,
    and both Otsu + adaptive thresholding."""
    h, w = region.shape[:2]
    # upscale small plates aggressively so characters are large enough to read
    target_h = 220
    if h < target_h and h > 0:
        s = target_h / float(h)
        region = cv2.resize(region, (max(1, int(w * s)), int(h * s)),
                            interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gray = _deskew(gray)
    # plain Otsu on the raw grayscale — cleanest on real plates (sharpening can
    # introduce character errors, e.g. W->V, so keep an un-sharpened variant too)
    _, gotsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # light sharpen + CLAHE variant — helps on soft/blurry plates
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.4, blur, -0.4, 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(sharp)
    _, sotsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    adap = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 11)
    # plain Otsu first — it gave the most accurate reads in testing
    return [gotsu, gray, sotsu, adap, clahe]


_WL = "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# psm 7 = single text line, psm 8 = single word, psm 13 = raw line (no layout).
_TESS_CFGS = [f"--oem 3 --psm {p} {_WL}" for p in (7, 8, 13)]


def _ocr_tesseract(variants):
    """OCR each preprocessed plate variant with Tesseract, trying several
    page-segmentation modes and keeping every read. Returns
    [(clean_text, confidence 0-1)]. Runs on any CPU (no AVX2 needed)."""
    import pytesseract
    out = []
    for v in variants:
        for cfg in _TESS_CFGS:
            try:
                data = pytesseract.image_to_data(
                    v, config=cfg, output_type=pytesseract.Output.DICT)
            except Exception as e:
                log.warning("Tesseract error on a region: %s", e)
                continue
            words = [(t, c) for t, c in zip(data["text"], data["conf"]) if _clean(t)]
            joined = _clean("".join(t for t, _ in words))
            confs = [float(c) for _, c in words if float(c) >= 0]
            if len(joined) >= 4:
                out.append((joined, (sum(confs) / len(confs) / 100.0) if confs else 0.0))
    return out


def _ocr_easyocr(variants):
    """OCR with EasyOCR (torch). Better on hard plates but needs AVX2/GPU."""
    reader = _get_reader()
    out = []
    for v in variants:
        try:
            for _box, text, conf in reader.readtext(v, detail=1):
                clean = _clean(text)
                if len(clean) >= 4:
                    out.append((clean, float(conf)))
        except Exception as e:
            log.warning("EasyOCR error on a region: %s", e)
    return out


_paddle = None


def _get_paddle():
    """Lazy-load PaddleOCR. Needs paddlepaddle+paddleocr AND an AVX2 CPU or GPU
    (it SIGILLs on pre-AVX2 CPUs like the i7-3770). Best free plate OCR when the
    hardware supports it."""
    global _paddle
    if _paddle is None:
        from paddleocr import PaddleOCR
        log.info("Loading PaddleOCR (first use)...")
        try:
            _paddle = PaddleOCR(lang="en", use_textline_orientation=True)  # 3.x API
        except TypeError:
            _paddle = PaddleOCR(lang="en", use_angle_cls=True, show_log=False)  # 2.x API
    return _paddle


def _ocr_paddleocr(variants):
    """OCR with PaddleOCR. Handles both the 3.x (.predict) and 2.x (.ocr) APIs.
    Requires AVX2/GPU hardware — see _get_paddle()."""
    ocr = _get_paddle()
    out = []
    for v in variants:
        try:
            if hasattr(ocr, "predict"):                    # PaddleOCR 3.x
                res = ocr.predict(v)
                for page in (res or []):
                    texts = page.get("rec_texts", []) if isinstance(page, dict) else getattr(page, "rec_texts", [])
                    scores = page.get("rec_scores", []) if isinstance(page, dict) else getattr(page, "rec_scores", [])
                    for t, s in zip(texts, scores):
                        c = _clean(t)
                        if len(c) >= 4:
                            out.append((c, float(s)))
            else:                                          # PaddleOCR 2.x
                res = ocr.ocr(v, cls=True)
                for line in (res[0] or []) if res else []:
                    t, s = line[1]
                    c = _clean(t)
                    if len(c) >= 4:
                        out.append((c, float(s)))
        except Exception as e:
            log.warning("PaddleOCR error on a region: %s", e)
    return out


_ocr_fallback_warned = False


def _ocr(variants):
    """Dispatch to the configured OCR engine. PaddleOCR/EasyOCR are the strong
    engines (use on Jetson/AVX2/GPU); if they can't load — not installed, or SIGILL
    on this pre-AVX2 CPU — fall back to Tesseract so the pipeline never breaks."""
    global _ocr_fallback_warned
    from . import config
    eng = getattr(config, "OCR_ENGINE", "tesseract").lower()
    try:
        if eng == "easyocr":
            return _ocr_easyocr(variants)
        if eng == "paddleocr":
            return _ocr_paddleocr(variants)
    except Exception as e:
        if not _ocr_fallback_warned:
            log.warning("OCR engine '%s' unavailable (%s) — falling back to "
                        "Tesseract. Use %s on a Jetson/AVX2 box.",
                        eng, str(e)[:80], eng)
            _ocr_fallback_warned = True
    return _ocr_tesseract(variants)


def _read_plate_light(crop):
    """Fast single-pass read (1 preprocessed variant, 1 PSM) for multi-frame
    voting — the vote across frames compensates for the lighter per-frame pass,
    so this stays cheap enough to run on several frames per violation."""
    import pytesseract
    boxes = localise_plates(crop)
    x1, y1, x2, y2 = boxes[0] if boxes else (0, 0, crop.shape[1], crop.shape[0])
    region = crop[y1:y2, x1:x2]
    if region.size == 0:
        region = crop
    h, w = region.shape[:2]
    if 0 < h < 220:
        s = 220.0 / h
        region = cv2.resize(region, (max(1, int(w * s)), int(h * s)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    gray = _deskew(gray)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    try:
        t = pytesseract.image_to_string(otsu, config=f"--oem 3 --psm 7 {_WL}")
    except Exception:
        return ""
    return _clean(t)


def _vlm_plate_fallback(plate_crops, current):
    """Second-chance plate read via the VLM when local OCR (Tesseract) did NOT
    produce a valid Indian-format plate. Tesseract can't read angled/blurry/
    low-contrast plates on this CPU; the VLM can. plate_crops = tight plate
    region crop(s) to show the model. Returns a (possibly upgraded) result dict.
    """
    from . import config
    if not getattr(config, "VLM_PLATE_FALLBACK", False):
        return current
    # Trust local OCR (skip the VLM) only if it's BOTH valid-format AND confident.
    min_conf = getattr(config, "VLM_PLATE_MIN_CONF", 0.95)
    if current.get("valid") and current.get("confidence", 0.0) >= min_conf:
        return current
    try:
        from . import understand
        if not understand.available():
            return current
        vlm_txt = understand.read_plate_vlm(plate_crops)
    except Exception as e:  # never let the fallback break a read
        log.warning("VLM plate fallback error: %s", e)
        return current
    if not vlm_txt:
        return current
    vlm_txt = format_correct(vlm_txt)
    valid = bool(PLATE_RE.match(vlm_txt))
    log.info("VLM plate fallback: '%s' valid=%s (OCR had '%s')",
             vlm_txt, valid, current.get("text"))
    if valid or not current.get("text"):
        cands = [vlm_txt] + [c for c in current.get("candidates", []) if c != vlm_txt]
        return {"text": vlm_txt,
                "confidence": max(current.get("confidence", 0.0), 0.9 if valid else 0.6),
                "valid": valid, "candidates": cands[:5], "source": "vlm"}
    return current


def read_plate_multiframe(crops):
    """Read a plate from MULTIPLE frames of the same vehicle and fuse the results
    by per-character majority voting. This is multi-frame super-resolution for
    ANPR: each single frame may misread different characters (O/0, S/5 …), but the
    majority vote across frames recovers the correct plate — far more accurate on
    small/blurry video plates than any single frame. Same return shape as
    read_plate()."""
    from collections import Counter
    from . import config
    reads = [(t, 0.5) for t in (_read_plate_light(c) for c in (crops or []))
             if t and len(t) >= 4]
    if not reads:
        # No frame yielded a plausible read. On a fast host, fall back to a full
        # multi-variant read on the sharpest crop. On a CPU box that exhaustive
        # read costs minutes and still can't recover a distant/unreadable plate —
        # so return UNREADABLE fast instead of stalling the pipeline.
        if not getattr(config, "ANPR_EXHAUSTIVE_FALLBACK", True):
            return {"text": None, "confidence": 0.0, "valid": False, "candidates": []}
        best = max((c for c in (crops or []) if c is not None and c.size),
                   key=lambda c: c.size, default=None)
        return read_plate(best) if best is not None else \
            {"text": None, "confidence": 0.0, "valid": False, "candidates": []}
    texts = [t for t, _ in reads]
    # vote per position among the reads of the most common length
    L = Counter(len(t) for t in texts).most_common(1)[0][0]
    same = [t for t in texts if len(t) == L]
    voted = "".join(Counter(t[i] for t in same).most_common(1)[0][0] for i in range(L))
    voted = format_correct(voted)
    conf = sum(c for t, c in reads if len(t) == L) / max(1, len(same))
    valid = bool(PLATE_RE.match(voted))
    log.info("ANPR multiframe: %d frame(s) -> voted '%s' valid=%s (per-frame: %s)",
             len(reads), voted, valid, texts[:6])
    result = {"text": voted, "confidence": round(conf, 3), "valid": valid,
              "candidates": list(dict.fromkeys(texts))[:5]}
    # If voting didn't land a valid plate, let the VLM read the same crops.
    return _vlm_plate_fallback(list(crops or []), result)


def read_plate(crop):
    """Main entry. Given a vehicle crop (BGR), return a dict:
       {text, confidence, valid, candidates}  (text/None)."""
    if crop is None or crop.size == 0:
        return {"text": None, "confidence": 0.0, "valid": False, "candidates": []}

    # Safety: cap very large crops before OCR. Huge frames can trip an AVX2-only
    # kernel on old CPUs (SIGILL) and are slow; plate detail survives at ~900px.
    ch, cw = crop.shape[:2]
    if max(ch, cw) > 900:
        s = 900.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * s), int(ch * s)), interpolation=cv2.INTER_AREA)

    results = []          # (clean_text, confidence)
    plate_regions = []    # tight plate crops (for the VLM fallback)
    for (x1, y1, x2, y2) in localise_plates(crop):
        region = crop[y1:y2, x1:x2]
        if region.size == 0:
            continue
        plate_regions.append(region)
        results.extend(_ocr(_preprocess_variants(region)))
    # Show the VLM the tight plate crop if we found one, else the whole crop.
    vlm_crops = plate_regions or [crop]

    if not results:
        log.debug("ANPR: no readable text found in any region")
        return _vlm_plate_fallback(
            vlm_crops,
            {"text": None, "confidence": 0.0, "valid": False, "candidates": []})

    # Apply format-correction to every candidate (O->0 etc.), then score:
    # prefer ones matching the Indian plate format, then loose, then OCR conf.
    corrected = [(format_correct(txt), conf) for txt, conf in results]

    def score(item):
        txt, conf = item
        bonus = 0.5 if PLATE_RE.match(txt) else (0.2 if LOOSE_RE.match(txt) else 0.0)
        return conf + bonus

    corrected.sort(key=score, reverse=True)
    best_txt, best_conf = corrected[0]
    valid = bool(PLATE_RE.match(best_txt))
    log.info("ANPR result: '%s' conf=%.2f valid_format=%s (from %d candidate reads)",
             best_txt, best_conf, valid, len(corrected))
    result = {
        "text": best_txt,
        "confidence": round(best_conf, 3),
        "valid": valid,
        "candidates": list(dict.fromkeys(t for t, _ in corrected))[:5],
    }
    # If Tesseract didn't produce a valid-format plate, try the VLM on the crop.
    return _vlm_plate_fallback(vlm_crops, result)
