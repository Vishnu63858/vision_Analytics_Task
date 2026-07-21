"""
A tiny centroid tracker.

Why we need it: YOLO finds vehicles in EACH frame independently. To say
"this car already crossed the line, don't fine it again", we must give every
vehicle a stable ID that follows it across frames. Real systems use DeepSORT
(mentioned in the blueprint); this is a lightweight stand-in good enough for a
demo and easy to read.
"""
from collections import OrderedDict
import numpy as np


class CentroidTracker:
    def __init__(self, max_distance=80, max_missing=15):
        self.next_id = 0
        self.objects = OrderedDict()   # id -> (cx, cy)
        self.missing = OrderedDict()   # id -> frames unseen
        self.max_distance = max_distance
        self.max_missing = max_missing

    def update(self, boxes):
        """boxes: list of (x1,y1,x2,y2). Returns dict id -> (cx,cy,box)."""
        centroids = [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in boxes]

        # No detections: age everything, drop stale.
        if not centroids:
            for oid in list(self.missing):
                self.missing[oid] += 1
                if self.missing[oid] > self.max_missing:
                    self.objects.pop(oid, None)
                    self.missing.pop(oid, None)
            return {}

        # No existing objects: register all.
        if not self.objects:
            for c in centroids:
                self._register(c)
        else:
            obj_ids = list(self.objects)
            obj_cs  = np.array(list(self.objects.values()))
            new_cs  = np.array(centroids)
            # distance matrix existing x new
            d = np.linalg.norm(obj_cs[:, None] - new_cs[None, :], axis=2)
            used_rows, used_cols = set(), set()
            for r in d.min(axis=1).argsort():
                c = d[r].argmin()
                if r in used_rows or c in used_cols or d[r, c] > self.max_distance:
                    continue
                oid = obj_ids[r]
                self.objects[oid] = centroids[c]
                self.missing[oid] = 0
                used_rows.add(r); used_cols.add(c)
            # unmatched new detections -> new objects
            for c in range(len(centroids)):
                if c not in used_cols:
                    self._register(centroids[c])
            # unmatched existing -> age
            for r in range(len(obj_ids)):
                if r not in used_rows:
                    oid = obj_ids[r]
                    self.missing[oid] += 1
                    if self.missing[oid] > self.max_missing:
                        self.objects.pop(oid, None)
                        self.missing.pop(oid, None)

        # map back ids -> (cx,cy,box)
        out = {}
        for oid, c in self.objects.items():
            # find the box whose centroid matches c
            for box, bc in zip(boxes, centroids):
                if bc == c:
                    out[oid] = (c[0], c[1], box)
                    break
        return out

    def _register(self, centroid):
        self.objects[self.next_id] = centroid
        self.missing[self.next_id] = 0
        self.next_id += 1
