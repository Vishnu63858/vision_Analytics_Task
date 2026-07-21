"""
THE HEART OF THE PRODUCT.

Pipeline (mirrors the blueprint, runnable on a laptop):

    video frame ─▶ YOLO (find vehicles) ─▶ tracker (give each an ID)
              ─▶ line-cross check (is it a violation?) ─▶ on violation:
                     crop vehicle ─▶ EasyOCR (read plate)
                     ─▶ save evidence image + short clip
                     ─▶ store complaint in local DB ─▶ generate e-challan

Run it with:
    .venv/bin/python -m src.detect data/videos/car-detection.mp4

Every step logs what it is doing, so you can follow along live or in logs/app.log.
"""
import argparse
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from . import config, db, anpr, accidents, understand, edge_brain
from .logger import setup, get
from .tracker import CentroidTracker

log = get("VISION")

# Heavy objects are loaded lazily so `import` stays fast.
_yolo = None

# Location of the CURRENT video, inferred once per run from on-screen cues by the
# VLM (falls back to config.LOCATION_NAME). Set at the start of process_video and
# stamped on every violation, so a Vizag clip reads "Visakhapatnam, Andhra
# Pradesh" instead of the placeholder "Merces Junction, Goa".
_VIDEO_LOCATION = None


def _resolve_location(video_path):
    """Sample a few frames and ask the VLM where this footage was shot."""
    loc = None
    try:
        if getattr(config, "AUTO_LOCATION", True) and understand.available():
            cap = cv2.VideoCapture(str(video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            frames = []
            for frac in (0.15, 0.4, 0.65, 0.9):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
                ok, f = cap.read()
                if ok:
                    frames.append(f)
            cap.release()
            loc = understand.detect_location(frames)
    except Exception as e:
        log.warning("Location inference failed: %s", str(e)[:120])
    return loc or config.LOCATION_NAME


def _to_browser_mp4(path):
    """Re-encode an OpenCV-written clip (mpeg4/mp4v) to H.264 so browsers can
    play it. OpenCV writes mp4v, which Chrome/Firefox cannot decode — without
    this the evidence clip shows up as a blank/zero player in the dashboard."""
    path = str(path)
    tmp = path + ".h264.mp4"
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", path,
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
            capture_output=True)
        if r.returncode == 0 and Path(tmp).exists() and Path(tmp).stat().st_size > 0:
            shutil.move(tmp, path)
            log.debug("Transcoded to H.264 (browser-playable): %s", path)
        else:
            log.warning("H.264 transcode failed for %s: %s",
                        path, r.stderr.decode()[:120])
            Path(tmp).unlink(missing_ok=True)
    except FileNotFoundError:
        log.warning("ffmpeg not found — clip stays mpeg4 (may not play in browser)")


def load_models():
    """Load YOLO once. Logs timing so you see the startup cost. (Plate OCR is
    loaded lazily by the anpr module on first use.)"""
    global _yolo
    from ultralytics import YOLO

    t0 = time.time()
    log.info("Loading YOLO model '%s' (downloads on first run)...", config.YOLO_MODEL)
    _yolo = YOLO(config.YOLO_MODEL)
    log.info("YOLO ready in %.1fs", time.time() - t0)


def read_plate(crop):
    """Read a number plate from a vehicle crop via the staged ANPR module.
    Returns the plate string (or None)."""
    res = anpr.read_plate(crop)
    return res["text"]


def process_video(video_path, show_line=True, save_annotated=True, persist=True,
                  job_id=None):
    """Run the full pipeline on a video.

    persist=True  -> save evidence, write to DB, queue for review (normal use).
    persist=False -> "dry run": only detect & return violation records. Nothing
                     is written to disk or DB. Used by the accuracy evaluator.

    Returns a list of violation records: {frame_no, vehicle_class, track_id, track_age}.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        log.error("Video not found: %s", video_path)
        return []

    if persist:
        db.init_db()
        config.EVIDENCE.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("OpenCV could not open the video: %s", video_path)
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y = int(height * config.VIOLATION_LINE_Y)
    log.info("Video opened: %s  (%dx%d @ %.0ffps, %d frames)",
             video_path.name, width, height, fps, total)
    if job_id is not None:
        db.update_job(job_id, status="PROCESSING", total_frames=total)
    # Infer the real location once, up front, so every violation is stamped with
    # where the footage was actually shot (not the placeholder Goa junction).
    global _VIDEO_LOCATION
    _VIDEO_LOCATION = _resolve_location(video_path) if persist else config.LOCATION_NAME
    log.info("Video location resolved to: %s", _VIDEO_LOCATION)
    log.info("Virtual violation line at y=%d (%.0f%% down the frame)",
             line_y, config.VIOLATION_LINE_Y * 100)

    vertical = config.LINE_ORIENTATION == "vertical"
    line_x = int(width * config.VIOLATION_LINE_X)
    log.info("Line orientation = %s", config.LINE_ORIENTATION)

    use_bytetrack = str(config.TRACKER).lower() != "centroid"
    tracker = None if use_bytetrack else CentroidTracker()
    if use_bytetrack:
        log.info("Tracker = %s (Ultralytics built-in)", config.TRACKER)
        # reset any tracker state carried over from a previous video (evaluate
        # processes several videos in one process); harmless on the first run.
        try:
            pred = getattr(_yolo, "predictor", None)
            for tr in (getattr(pred, "trackers", None) or []):
                tr.reset()
        except Exception:
            pass
    else:
        log.info("Tracker = centroid (lightweight fallback)")
    acc_detector = accidents.AccidentDetector(fps)   # accident / incident detection
    prev_pos  = {}               # vehicle id -> previous (cx, cy)
    track_age = {}               # vehicle id -> frames it has been tracked
    fined     = set()            # vehicle ids already flagged
    incident_ids = set()         # ids currently flagged as an incident (for overlay)
    buffer  = deque(maxlen=int(fps * config.CLIP_SECONDS_BEFORE) + 1)  # recent frames
    pending_clips = []           # clips still collecting "after" frames

    annot_writer = None
    if save_annotated and persist:
        out_path = config.EVIDENCE / f"annotated_{video_path.stem}.mp4"
        annot_writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        log.info("Annotated output video -> %s", out_path)

    frame_no = 0
    records = []
    created = []          # (challan_id, clip_path) for the VLM post-pass
    t_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        buffer.append(frame.copy())

        # ---- FRAME SAMPLING (edge speed) ---------------------------------
        # Run the detector only every FRAME_STRIDE-th frame. Skipped frames
        # still feed the evidence clips + annotated video (so clips stay smooth)
        # and are then skipped — the heavy YOLO/track/rules run 1/STRIDE as often.
        if getattr(config, "FRAME_STRIDE", 1) > 1 and frame_no % config.FRAME_STRIDE != 0:
            if persist:
                for clip in pending_clips:
                    clip["writer"].write(frame)
                    clip["left"] -= 1
                if annot_writer is not None:
                    annot_writer.write(frame)
            continue

        # ---- 1+2. DETECT + TRACK (stable IDs across frames) --------------
        tracked = {}        # id -> (cx, cy, box)
        id_label = {}       # id -> vehicle class label
        if use_bytetrack:
            # YOLO + ByteTrack/BoT-SORT in one call; IDs come straight from the
            # tracker (persist=True keeps them stable across frames).
            res = _yolo.track(frame, conf=config.CONFIDENCE, persist=True,
                              tracker=config.TRACKER, imgsz=config.YOLO_IMGSZ,
                              verbose=False)[0]
            rb = res.boxes
            if rb is not None and rb.id is not None:
                ids = rb.id.int().tolist()
                clss = rb.cls.int().tolist()
                xyxy = rb.xyxy.int().tolist()
                for tid, cls, (x1, y1, x2, y2) in zip(ids, clss, xyxy):
                    if cls not in config.VEHICLE_CLASSES:
                        continue
                    tracked[tid] = ((x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2))
                    id_label[tid] = config.VEHICLE_CLASSES[cls]
            boxes = [v[2] for v in tracked.values()]
        else:
            res = _yolo(frame, conf=config.CONFIDENCE, imgsz=config.YOLO_IMGSZ, verbose=False)[0]
            boxes, labels = [], []
            for b in res.boxes:
                cls = int(b.cls[0])
                if cls in config.VEHICLE_CLASSES:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append((x1, y1, x2, y2))
                    labels.append(config.VEHICLE_CLASSES[cls])
            tracked = tracker.update(boxes)
            for oid, (cx, cy, box) in tracked.items():
                if box in boxes:
                    id_label[oid] = labels[boxes.index(box)]

        if frame_no % 25 == 0 or boxes:
            log.debug("frame %d/%d: %d vehicle(s) detected",
                      frame_no, total, len(boxes))
        if job_id is not None and frame_no % 25 == 0:
            db.update_job(job_id, processed=frame_no, violations=len(records))

        # ---- 3. VIOLATION check: did a vehicle cross the line? -----------
        # (placeholder rule — OFF by default; see config.ENABLE_LINE_CROSSING)
        for oid, (cx, cy, box) in tracked.items():
            track_age[oid] = track_age.get(oid, 0) + 1   # this vehicle seen again
            was = prev_pos.get(oid)
            prev_pos[oid] = (cx, cy)
            if was is None or not config.ENABLE_LINE_CROSSING:
                continue
            wx, wy = was
            if vertical:                            # crossed a vertical line (either way)
                crossed = (wx < line_x <= cx) or (cx <= line_x < wx)
            else:                                   # crossed a horizontal line (either way)
                crossed = (wy < line_y <= cy) or (cy <= line_y < wy)
            if not (crossed and oid not in fined):
                continue

            # TEMPORAL CONFIRMATION: ignore unstable / ghost tracks.
            age = track_age[oid]
            if age < config.MIN_TRACK_AGE_FRAMES:
                log.debug("Ignoring crossing by id=%d: track too young "
                          "(age=%d < %d) — likely a false positive",
                          oid, age, config.MIN_TRACK_AGE_FRAMES)
                continue

            fined.add(oid)
            vclass = id_label.get(oid, "vehicle")
            records.append({"frame_no": frame_no, "vehicle_class": vclass,
                            "track_id": oid, "track_age": age})
            if persist:
                log.warning("VIOLATION CONFIRMED: vehicle id=%d (%s) crossed the "
                            "line at frame %d (track age=%d) -> queuing for review",
                            oid, vclass, frame_no, age)
                created.append(_handle_violation(oid, vclass, box, frame, frame_no,
                                                 video_path, buffer, pending_clips, fps, age))
            else:
                log.debug("VIOLATION (dry-run) id=%d %s @frame %d age=%d",
                          oid, vclass, frame_no, age)

        # ---- 4. ACCIDENT / INCIDENT detection (motion analysis) ----------
        for inc in acc_detector.update(frame_no, tracked):
            oid = inc["track_id"]
            incident_ids.add(oid)
            vclass = id_label.get(oid, "vehicle")
            records.append({"frame_no": frame_no, "vehicle_class": vclass,
                            "track_id": oid, "track_age": track_age.get(oid, 0),
                            "violation_type": inc["kind"]})
            if persist:
                created.append(_handle_violation(
                    oid, vclass, inc["box"], frame, frame_no, video_path,
                    buffer, pending_clips, fps, track_age.get(oid, 0),
                    violation_type=inc["kind"], violation_code="INCIDENT",
                    detail=inc["detail"]))

        # ---- collect "after" frames for any clip still recording ---------
        if not persist:
            continue
        for clip in pending_clips:
            clip["writer"].write(frame)
            clip["left"] -= 1
        done = [c for c in pending_clips if c["left"] <= 0]
        for c in done:
            c["writer"].release()
            _to_browser_mp4(c["path"])          # make it playable in the browser
            log.info("Evidence clip finalised -> %s", c["path"])
            pending_clips.remove(c)

        # ---- draw overlay (so the annotated video is human-readable) -----
        if annot_writer is not None or show_line:
            if vertical:
                cv2.line(frame, (line_x, 0), (line_x, height), (0, 0, 255), 2)
                cv2.putText(frame, "VIOLATION LINE", (line_x + 6, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 2)
                cv2.putText(frame, "VIOLATION LINE", (10, line_y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            for oid, (cx, cy, box) in tracked.items():
                x1, y1, x2, y2 = box
                if oid in incident_ids:
                    color, label = (0, 140, 255), "INCIDENT"        # orange
                elif oid in fined:
                    color, label = (0, 0, 255), id_label.get(oid, "veh")  # red
                else:
                    color, label = (0, 200, 0), id_label.get(oid, "veh")  # green
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} #{oid}",
                            (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if annot_writer is not None:
                annot_writer.write(frame)

    cap.release()
    for c in pending_clips:                  # flush any unfinished clips
        c["writer"].release()
        _to_browser_mp4(c["path"])
    if annot_writer is not None:
        annot_writer.release()
        _to_browser_mp4(out_path)            # annotated video too

    elapsed = time.time() - t_start
    log.info("DONE: processed %d frames in %.1fs (%.1f fps). %d candidate(s).",
             frame_no, elapsed, frame_no / elapsed if elapsed else 0, len(records))

    # ---- 5. VLM UNDERSTANDING PASS (the brain) -----------------------------
    # Each flagged clip is shown to the VLM, which CONFIRMS real issues (and
    # narrates them) or AUTO-REJECTS noise — so the review queue only contains
    # genuine, explained incidents.
    if persist and created and understand.available():
        _vlm_review_pass([c for c in created if c])

    # ---- 6. VLM WHOLE-VIDEO SCENE SCAN (auto on every upload) ---------------
    # The motion rules only see sudden-stops / line-crosses. This shows the WHOLE
    # video to the VLM to catch scene-level violations the rules never flag
    # (no-helmet, illegal parking, wrong-side, triple-riding, …) and queues them
    # as narrated PENDING complaints. Fully dynamic — runs on ANY uploaded video,
    # no per-video tuning, no hardcoding.
    if persist and understand.available():
        _vlm_scene_scan(video_path)

    if job_id is not None:
        db.update_job(job_id, processed=frame_no)
        db.finish_job(job_id, len(records))
    return records


def _vlm_scene_scan(video_path):
    """Show the whole video to the VLM and, if it finds a genuine scene-level
    violation the motion rules missed, save evidence + queue a narrated
    PENDING complaint. One VLM call (with retry/backoff) so it is light on the
    free-tier quota. Runs automatically for every processed video."""
    log.info("VLM scene-scan over whole video (catches helmet/parking/wrong-side/…)...")
    try:
        verdict = understand.analyze_video(str(video_path))
    except Exception as e:
        log.warning("VLM scene-scan failed: %s", e)
        return
    vt = (verdict.get("issue_type") or "").strip().lower()
    if not verdict.get("is_issue") or vt in ("none", "error", "unparsed", ""):
        log.info("VLM scene-scan: no scene-level violation found.")
        return

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    mid = int(total * 0.55)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, frame = cap.read()
    cap.release()

    stem = "".join(c if c.isalnum() else "_" for c in video_path.stem)[:40]
    img_path = config.EVIDENCE / f"vlm_{stem}.jpg"
    plate_res = {"text": None, "confidence": 0.0}
    if ok:
        cv2.imwrite(str(img_path), frame)
        plate_res = anpr.read_plate(frame)
        h, w = frame.shape[:2]
        # short evidence clip around the mid frame
        clip_path = config.EVIDENCE / f"vlmclip_{stem}.mp4"
        start = max(0, mid - int(fps * 2))
        end = min(total, mid + int(fps * 2))
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(end - start):
            ok2, f = cap.read()
            if not ok2:
                break
            writer.write(f)
        writer.release()
        cap.release()
        _to_browser_mp4(clip_path)
    else:
        img_path, clip_path = None, None

    cid = db.raise_complaint(
        source_video=video_path.name, frame_no=mid, vehicle_class="(vlm)",
        plate_text=plate_res["text"], plate_conf=plate_res.get("confidence"),
        violation_type=vt.upper(), violation_code="VLM",
        location=edge_brain.resolve_location(vlm_location=_VIDEO_LOCATION,
                                             plate=plate_res["text"],
                                             default=config.LOCATION_NAME),
        evidence_image=str(img_path) if img_path else None,
        evidence_clip=str(clip_path) if clip_path else None,
        status=config.STATUS_PENDING, narration=verdict.get("narration"),
        vlm_type=vt, vlm_confidence=verdict.get("confidence"),
        detail="VLM whole-video scene scan (auto on upload)")
    log.warning("VLM SCENE VIOLATION #%s [%s]: %s", cid, vt,
                str(verdict.get("narration"))[:90])


def _vlm_review_pass(created):
    """Show each flagged clip to the VLM; narrate real issues, auto-reject noise."""
    log.info("VLM pass over %d flagged clip(s)...", len(created))
    kept = 0
    skipped = 0
    for challan_id, clip_path in created:
        frames = understand.sample_clip_frames(clip_path)
        if not frames:
            continue
        v = db.get_violation(challan_id)
        hint = v["violation_type"] if v else ""
        verdict = understand.analyze_frames(frames, hint=hint)
        db.update_violation(challan_id,
                            narration=verdict.get("narration"),
                            vlm_type=verdict.get("issue_type"),
                            vlm_confidence=verdict.get("confidence"))
        itype = (verdict.get("issue_type") or "").lower()
        if itype in ("error", "unparsed"):
            # The VLM never actually judged this clip (rate-limited / bad JSON).
            # Do NOT auto-reject — leave it PENDING so a human decides. Rejecting
            # here would silently drop real violations whenever the quota is out.
            skipped += 1
            log.warning("  #%s left PENDING — VLM unavailable (quota/parse), needs human review", challan_id)
        elif not verdict.get("is_issue"):
            db.set_review(challan_id, config.STATUS_REJECTED, "AI-VLM",
                          "Auto-rejected: VLM judged this not a real issue.")
            log.info("  #%s AUTO-REJECTED by VLM (noise)", challan_id)
        else:
            kept += 1
            log.warning("  #%s CONFIRMED by VLM: %s", challan_id,
                        str(verdict.get("narration"))[:90])
    log.info("VLM pass done: %d confirmed, %d auto-rejected, %d left pending (VLM unavailable)",
             kept, len(created) - kept - skipped, skipped)


def _handle_violation(oid, vclass, box, frame, frame_no, video_path,
                      buffer, pending_clips, fps, track_age=None,
                      violation_type=None, violation_code=None, detail=None):
    """Crop -> ANPR -> save evidence -> QUEUE complaint for human review.

    Works for BOTH traffic violations and accident incidents (the caller passes
    the violation_type/code). The e-challan is NOT generated here — only when a
    human APPROVES it in src/review.py, mirroring real enforcement law.
    """
    violation_type = violation_type or config.VIOLATION_TYPE
    violation_code = violation_code or config.VIOLATION_CODE
    x1, y1, x2, y2 = box
    crop = frame[max(0, y1):y2, max(0, x1):x2]

    # evidence image
    tag = violation_type.lower()
    img_path = config.EVIDENCE / f"{tag}_{video_path.stem}_f{frame_no}_id{oid}.jpg"
    cv2.imwrite(str(img_path), crop)
    log.info("Evidence image saved -> %s", img_path)

    # read plate — MULTI-FRAME ANPR: read the same vehicle from several recent
    # buffered frames and majority-vote the characters (recovers the correct plate
    # from small/blurry video where any single frame misreads). Box is expanded a
    # bit so the moving vehicle stays in frame; the plate detector re-localises.
    fh, fw = frame.shape[:2]
    mx, my = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
    ex1, ey1 = max(0, x1 - mx), max(0, y1 - my)
    ex2, ey2 = min(fw, x2 + mx), min(fh, y2 + my)
    _mf_n = getattr(config, "ANPR_MF_FRAMES", 8)
    mf_crops = [bf[ey1:ey2, ex1:ex2] for bf in list(buffer)[-_mf_n:]]
    mf_crops = [c for c in mf_crops if c is not None and c.size]
    if len(mf_crops) >= 3:
        plate_res = anpr.read_plate_multiframe(mf_crops)
    else:
        plate_res = anpr.read_plate(crop)
    plate = plate_res["text"]
    log.info("Plate: %s (conf=%.2f valid=%s)",
             plate or "UNREADABLE", plate_res["confidence"], plate_res["valid"])

    # start an evidence clip: write buffered "before" frames now,
    # keep collecting "after" frames in the main loop.
    clip_path = config.EVIDENCE / f"clip_{tag}_{video_path.stem}_f{frame_no}_id{oid}.mp4"
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    for f in buffer:
        writer.write(f)
    pending_clips.append({
        "writer": writer, "path": clip_path,
        "left": int(fps * config.CLIP_SECONDS_AFTER),
    })
    log.debug("Started evidence clip (buffered %d before-frames) -> %s",
              len(buffer), clip_path)

    # Always resolve a location — never leave "Unknown". Prefer the VLM's city,
    # else derive the state from the plate's RTO code, else the configured default.
    loc = edge_brain.resolve_location(vlm_location=_VIDEO_LOCATION, plate=plate,
                                      default=config.LOCATION_NAME)
    # Edge-only mode: generate the plain-English "AI analysis" LOCALLY (no cloud),
    # so every violation has a narration even with the VLM disabled/offline.
    edge_narr = edge_vlm_type = None
    if getattr(config, "EDGE_ONLY", False) or not understand.available():
        verdict = edge_brain.narrate(violation_type, vehicle_class=vclass,
                                     plate=plate, location=loc, track_age=track_age)
        edge_narr = verdict["narration"]
        edge_vlm_type = verdict["issue_type"]

    # store complaint in DB as PENDING_REVIEW (a human must approve it next)
    challan_id = db.raise_complaint(
        source_video=video_path.name,
        frame_no=frame_no,
        vehicle_class=vclass,
        plate_text=plate,
        violation_type=violation_type,
        violation_code=violation_code,
        location=loc,
        evidence_image=str(img_path),
        evidence_clip=str(clip_path),
        track_age=track_age,
        status=config.STATUS_PENDING,
        plate_conf=plate_res["confidence"],
        detail=detail,
        narration=edge_narr,
        vlm_type=edge_vlm_type,
    )
    log.info("--- %s #%d QUEUED FOR REVIEW (status=%s) ---",
             violation_type, challan_id, config.STATUS_PENDING)
    return (challan_id, str(clip_path))


def _serialize_worker():
    """Block until no OTHER detection worker is running, so uploads process ONE
    AT A TIME. On this shared, CPU-bound box, two YOLO workers at once thrash the
    cores (load spikes, each frame 2-3x slower). A simple inter-process file lock
    (flock) serialises them: the 2nd upload waits here, then runs at full speed.
    Returns the open lock file handle (keep it alive for the process lifetime)."""
    import fcntl
    lock_path = config.ROOT / "logs" / "detect_worker.lock"
    fh = open(lock_path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log.info("Another detection worker is running — waiting my turn...")
        fcntl.flock(fh, fcntl.LOCK_EX)   # block until the other worker releases
        log.info("Lock acquired — starting detection now.")
    return fh


def main():
    setup()
    # ── Limit CPU thread oversubscription on this shared box ─────────────────
    # Without a cap, torch/OpenCV each grab ALL cores; with other users + a 2nd
    # worker the machine thrashes (load 20+). A small cap keeps each worker fast
    # and cooperative. Set BEFORE heavy libs spin up their thread pools.
    import os
    n = str(getattr(config, "WORKER_THREADS", 3))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n)
    try:
        import cv2 as _cv2
        _cv2.setNumThreads(int(n))
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="visionAnalytics violation detector")
    ap.add_argument("video", nargs="?", default=str(config.VIDEO_DIR / "car-detection.mp4"),
                    help="path to an input video (camera feed stand-in)")
    ap.add_argument("--job-id", type=int, default=None,
                    help="DB job id to report progress to (used by the web upload)")
    args = ap.parse_args()

    _lock = _serialize_worker()          # wait if another worker is busy
    get("APP").info("=== visionAnalytics run starting ===")
    try:
        import torch
        torch.set_num_threads(int(n))
    except Exception:
        pass
    try:
        load_models()
        recs = process_video(args.video, job_id=args.job_id)
        get("APP").info("=== run finished: %s violation(s) ===", len(recs))
    except Exception as e:
        get("APP").exception("Run FAILED: %s", e)
        if args.job_id is not None:
            db.finish_job(args.job_id, 0, status="FAILED")
        raise


if __name__ == "__main__":
    main()
