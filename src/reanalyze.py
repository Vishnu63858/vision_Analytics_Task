"""
RE-ANALYSE a video with the VLM brain (whole-video scan).

Unlike the motion-rule pipeline (which only flags sudden-stops/collisions and so
MISSES helmet/wrong-side/etc.), this scans the ENTIRE video in time windows and
asks the VLM what's happening in each — so genuine incidents aren't missed. Each
confirmed issue becomes a narrated complaint with an evidence clip.

Usage:
    .venv/bin/python -m src.reanalyze "data/videos/<file>.mp4"
    .venv/bin/python -m src.reanalyze --all      # every video in data/videos/

Needs a Gemini key (.gemini_key). Deeply logged under [REANALYZE].
"""
import argparse
import sys

import cv2

from . import config, db, anpr, understand
from .detect import _to_browser_mp4
from .logger import setup, get

log = get("REANALYZE")


def _cut_clip(video_path, start, end, fps, out_path):
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(end - start):
        ok, f = cap.read()
        if not ok:
            break
        writer.write(f)
    writer.release()
    cap.release()
    _to_browser_mp4(out_path)


def reanalyze(video_path, windows=8):
    video_path = str(video_path)
    name = video_path.split("/")[-1]
    if not understand.available():
        log.error("No Gemini key — cannot run VLM scan. Add .gemini_key first.")
        return 0
    db.init_db()
    config.EVIDENCE.mkdir(parents=True, exist_ok=True)
    log.info("=== RE-ANALYSING %s (whole-video VLM scan, %d windows) ===", name, windows)

    results = understand.scan_video(video_path, windows=windows)
    issues = [r for r in results if r["verdict"].get("is_issue")
              and r["verdict"].get("issue_type") not in ("none", "error", "unparsed")]
    log.info("Scan found %d window(s) with issues (of %d)", len(issues), len(results))

    # dedupe by issue_type: keep the highest-confidence window per distinct issue
    best = {}
    for r in issues:
        t = r["verdict"]["issue_type"]
        if t not in best or r["verdict"].get("confidence", 0) > best[t]["verdict"].get("confidence", 0):
            best[t] = r

    created = 0
    for t, r in best.items():
        v = r["verdict"]
        fps = r["fps"]
        stem = "".join(c if c.isalnum() else "_" for c in name)[:40]
        # evidence image (mid frame)
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["mid_frame"])
        ok, frame = cap.read()
        cap.release()
        img_path = config.EVIDENCE / f"vlm_{stem}_w{r['window']}.jpg"
        plate_res = {"text": None, "confidence": 0.0}
        if ok:
            cv2.imwrite(str(img_path), frame)
            plate_res = anpr.read_plate(frame)
        # evidence clip of the window
        clip_path = config.EVIDENCE / f"vlmclip_{stem}_w{r['window']}.mp4"
        _cut_clip(video_path, r["start_frame"], r["end_frame"], fps, clip_path)

        cid = db.raise_complaint(
            source_video=name, frame_no=r["mid_frame"], vehicle_class="(vlm)",
            plate_text=plate_res["text"], plate_conf=plate_res.get("confidence"),
            violation_type=t.upper(), violation_code="VLM",
            location=config.LOCATION_NAME,
            evidence_image=str(img_path) if ok else None,
            evidence_clip=str(clip_path),
            status=config.STATUS_PENDING,
            narration=v.get("narration"), vlm_type=t,
            vlm_confidence=v.get("confidence"),
            detail=f"VLM scan, ~{r['start_frame']/fps:.0f}-{r['end_frame']/fps:.0f}s, severity {v.get('severity')}",
        )
        created += 1
        log.warning("COMPLAINT #%s [%s]: %s", cid, t, str(v.get("narration"))[:100])
    log.info("=== %s: created %d narrated complaint(s) ===", name, created)
    return created


def main():
    setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--all", action="store_true", help="re-analyse every video in data/videos/")
    ap.add_argument("--windows", type=int, default=8)
    args = ap.parse_args()

    if args.all:
        vids = sorted(config.VIDEO_DIR.glob("*.mp4"))
        log.info("Re-analysing %d videos", len(vids))
        total = 0
        for v in vids:
            total += reanalyze(v, args.windows)
        log.info("ALL DONE: %d complaints across %d videos", total, len(vids))
    elif args.video:
        reanalyze(args.video, args.windows)
    else:
        print("Usage: python -m src.reanalyze <video>  |  --all")


if __name__ == "__main__":
    main()
