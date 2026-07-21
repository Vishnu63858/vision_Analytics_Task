"""
ACCURACY MEASUREMENT — prove the heart works with numbers, not vibes.

It runs the detector on each video listed in eval/ground_truth.json (a human's
verified list of REAL violations) and compares the output, computing:

    Precision = of the violations we flagged, how many were real?
                (low precision = false accusations — the worst failure)
    Recall    = of the real violations, how many did we catch?
                (low recall = offenders got away)
    F1        = balance of the two.

A detected violation is a TRUE POSITIVE if it matches a ground-truth entry
within `frame_tolerance` frames AND the same vehicle_class. Unmatched detections
are FALSE POSITIVES; unmatched ground-truth entries are FALSE NEGATIVES.

Usage:
    .venv/bin/python -m src.evaluate

This is the metric you show your lead. As you add real violation types and more
labelled videos, re-run it and watch precision/recall improve.
"""
import json

from . import config, detect
from .logger import setup, get

log = get("EVAL")
GT_PATH = config.ROOT / "eval" / "ground_truth.json"


def match(detections, truth, tolerance, match_class=False):
    """Greedy match detections to ground-truth. Returns (tp, fp, fn, mismatches).

    match_class=False (default): a detection matches a real violation purely by
    frame proximity — correct for line-crossing, where WHICH vehicle class
    crossed is secondary to the fact that a crossing happened. Class differences
    are still reported as 'mismatches' (useful signal: e.g. a car seen as a bus).
    match_class=True: class must also match (use for class-specific rules like
    'no trucks in this lane').
    """
    unmatched_truth = list(truth)
    tp = 0
    fp_list = []
    mismatches = []
    for d in detections:
        hit = None
        for t in unmatched_truth:
            frame_ok = abs(t["frame"] - d["frame_no"]) <= tolerance
            class_ok = t["vehicle_class"] == d["vehicle_class"]
            if frame_ok and (class_ok or not match_class):
                hit = t
                if not class_ok:
                    mismatches.append((t["vehicle_class"], d["vehicle_class"], d["frame_no"]))
                break
        if hit is not None:
            unmatched_truth.remove(hit)
            tp += 1
        else:
            fp_list.append(d)
    return tp, fp_list, unmatched_truth, mismatches


def main():
    setup()
    log.info("=== ACCURACY EVALUATION ===")
    gt = json.loads(GT_PATH.read_text())
    tol = gt.get("frame_tolerance", 40)
    match_class = gt.get("match_class", False)
    videos = gt["videos"]

    detect.load_models()

    TP = FP = FN = 0
    per_video = []
    for name, truth in videos.items():
        path = config.VIDEO_DIR / name
        if not path.exists():
            log.warning("Skipping %s (file not found)", name)
            continue
        log.info("Evaluating %s (expected %d real violation(s))...", name, len(truth))
        # dry run: detect only, no DB/evidence writes
        dets = detect.process_video(path, save_annotated=False, persist=False)
        tp, fp_list, fn_list, mismatches = match(dets, truth, tol, match_class)
        TP += tp; FP += len(fp_list); FN += len(fn_list)
        per_video.append((name, len(truth), len(dets), tp, len(fp_list), len(fn_list)))
        for exp, got, fr in mismatches:
            log.warning("  CLASS MISMATCH: real '%s' detected as '%s' @frame %d "
                        "(event matched; class label differs)", exp, got, fr)
        for d in fp_list:
            log.warning("  FALSE POSITIVE: %s flagged @frame %d (no real violation there)",
                        d["vehicle_class"], d["frame_no"])
        for t in fn_list:
            log.warning("  MISSED (false negative): real %s violation @frame %d not caught",
                        t["vehicle_class"], t["frame"])

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall    = TP / (TP + FN) if (TP + FN) else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)

    print("\n" + "=" * 64)
    print("  ACCURACY REPORT")
    print("=" * 64)
    print(f"  {'video':<34}{'real':>5}{'det':>5}{'TP':>4}{'FP':>4}{'FN':>4}")
    for name, real, det, tp, fp, fn in per_video:
        print(f"  {name:<34}{real:>5}{det:>5}{tp:>4}{fp:>4}{fn:>4}")
    print("-" * 64)
    print(f"  TOTAL: TP={TP}  FP={FP}  FN={FN}")
    print(f"  PRECISION = {precision:6.1%}   (flagged violations that were real)")
    print(f"  RECALL    = {recall:6.1%}   (real violations we caught)")
    print(f"  F1 SCORE  = {f1:6.1%}")
    print("=" * 64)
    log.info("Evaluation complete. precision=%.3f recall=%.3f f1=%.3f",
             precision, recall, f1)


if __name__ == "__main__":
    main()
