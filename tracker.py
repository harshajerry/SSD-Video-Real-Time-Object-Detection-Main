import math


class CentroidTracker:
    """Gives each detected object a stable ID across frames by matching
    box centers to the nearest object from the previous frame."""

    def __init__(self, max_disappeared=15, max_distance=80):
        self.next_id = 0
        self.objects = {}       # id -> (cx, cy)
        self.disappeared = {}   # id -> frames missing
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def _register(self, centroid):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        return oid

    def update(self, detections):
        """detections: list from SSDModel.detect(). Returns a list of IDs
        in the same order."""
        centroids = [((d["box"][0] + d["box"][2]) // 2,
                      (d["box"][1] + d["box"][3]) // 2) for d in detections]
        ids = [None] * len(centroids)
        used = set()

        pairs = sorted(
            (math.dist(oc, c), oid, i)
            for oid, oc in self.objects.items()
            for i, c in enumerate(centroids)
        )
        for dist, oid, i in pairs:
            if dist > self.max_distance:
                break
            if oid in used or ids[i] is not None:
                continue
            ids[i] = oid
            used.add(oid)
            self.objects[oid] = centroids[i]
            self.disappeared[oid] = 0

        for oid in list(self.objects):
            if oid not in used:
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    del self.objects[oid]
                    del self.disappeared[oid]

        for i, c in enumerate(centroids):
            if ids[i] is None:
                ids[i] = self._register(c)
        return ids
