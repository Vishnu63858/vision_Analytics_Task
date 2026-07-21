"""
ACCIDENT / INCIDENT detection.

The system used to ONLY check "did a vehicle cross a line" — so it completely
missed a real accident (a truck shedding heavy cargo onto the road). This module
adds incident detection based on MOTION ANALYSIS of tracked vehicles:

  * SUDDEN STOP  — a vehicle moving fast brakes to a near-halt very quickly
                   (sharp deceleration), the signature of a crash/emergency.
  * STALLED      — a vehicle sits stopped in the carriageway for a long time
                   after having been moving (breakdown / blocked / post-crash).
  * COLLISION    — two tracked vehicles' boxes overlap heavily AND at least one
                   stops right after (they hit each other).

It is heuristic and WILL produce false positives (e.g. normal stops at a red
light) — that's exactly why every incident goes to the human REVIEW queue, never
straight to action. For unpredictable accidents, a VLM check is the stronger
follow-up (see MODELS.md §3); this free, local detector is the first line.

Deeply logged under the [ACCIDENT] tag so you can see every decision.
"""
from collections import defaultdict, deque

from .logger import get

log = get("ACCIDENT")


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter)


class AccidentDetector:
    def __init__(self, fps,
                 moving_speed=11.0,     # px/frame considered "moving fast" (raised
                                        # to avoid flagging normal red-light stops)
                 stop_speed=1.2,        # px/frame considered "stopped"
                 brake_frames=6,        # window to detect a sudden stop
                 stall_seconds=4.0,     # stopped this long in road = stalled
                 collision_iou=0.55):   # high overlap = likely real contact
        self.fps = max(1.0, fps)
        self.moving_speed = moving_speed
        self.stop_speed = stop_speed
        self.brake_frames = brake_frames
        self.stall_frames = int(stall_seconds * self.fps)
        self.collision_iou = collision_iou
        self.hist = defaultdict(lambda: deque(maxlen=max(brake_frames + 2, 8)))
        self.stopped_since = {}      # id -> frame it stopped
        self.flagged = set()         # (kind, id) already reported
        self.flagged_pairs = set()

    def _speed(self, oid):
        h = self.hist[oid]
        if len(h) < 2:
            return 0.0
        (f0, x0, y0), (f1, x1, y1) = h[-2], h[-1]
        df = max(1, f1 - f0)
        return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / df

    def _max_recent_speed(self, oid):
        h = self.hist[oid]
        best = 0.0
        for i in range(1, len(h)):
            (f0, x0, y0), (f1, x1, y1) = h[i - 1], h[i]
            df = max(1, f1 - f0)
            best = max(best, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / df)
        return best

    def update(self, frame_no, tracked):
        """tracked: dict id -> (cx, cy, box). Returns list of incident dicts
        raised THIS frame: {kind, track_id, frame_no, box, detail}."""
        incidents = []
        for oid, (cx, cy, box) in tracked.items():
            self.hist[oid].append((frame_no, cx, cy))
            cur = self._speed(oid)
            recent = self._max_recent_speed(oid)

            # --- SUDDEN STOP (sharp deceleration) ---
            if (("stop", oid) not in self.flagged and recent >= self.moving_speed
                    and cur <= self.stop_speed and len(self.hist[oid]) >= self.brake_frames):
                self.flagged.add(("stop", oid))
                self.stopped_since[oid] = frame_no
                incidents.append(dict(kind="SUDDEN_STOP", track_id=oid, frame_no=frame_no,
                                      box=box, detail=f"braked from {recent:.1f} to {cur:.1f} px/f"))
                log.warning("SUDDEN STOP: vehicle id=%d @frame %d (%.1f->%.1f px/f)",
                            oid, frame_no, recent, cur)
                continue

            # --- STALLED (stopped a long time in the road) ---
            if cur <= self.stop_speed:
                self.stopped_since.setdefault(oid, frame_no)
                held = frame_no - self.stopped_since[oid]
                if held >= self.stall_frames and ("stall", oid) not in self.flagged:
                    self.flagged.add(("stall", oid))
                    incidents.append(dict(kind="STALLED_VEHICLE", track_id=oid, frame_no=frame_no,
                                          box=box, detail=f"stopped {held/self.fps:.1f}s in carriageway"))
                    log.warning("STALLED: vehicle id=%d stopped %.1fs @frame %d",
                                oid, held / self.fps, frame_no)
            else:
                self.stopped_since.pop(oid, None)

        # --- COLLISION (two boxes overlap heavily) ---
        ids = list(tracked.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                pair = (min(a, b), max(a, b))
                if pair in self.flagged_pairs:
                    continue
                iou = _iou(tracked[a][2], tracked[b][2])
                # Lower bound = real overlap; upper bound rejects near-identical
                # boxes (IoU ~1.0), which are the SAME vehicle detected twice, not
                # two vehicles colliding — this was creating false-collision spam.
                if self.collision_iou <= iou < 0.9:
                    # confirm at least one was moving recently (not just parked together)
                    if max(self._max_recent_speed(a), self._max_recent_speed(b)) >= self.moving_speed:
                        self.flagged_pairs.add(pair)
                        box = tracked[a][2]
                        incidents.append(dict(kind="POSSIBLE_COLLISION", track_id=a, frame_no=frame_no,
                                              box=box, detail=f"overlap IoU={iou:.2f} with id={b}"))
                        log.warning("POSSIBLE COLLISION: ids %d & %d overlap IoU=%.2f @frame %d",
                                    a, b, iou, frame_no)
        return incidents
