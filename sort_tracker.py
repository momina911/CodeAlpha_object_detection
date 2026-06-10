"""
SORT (Simple Online and Realtime Tracking) — lightweight pure-numpy implementation.
Based on Bewley et al. 2016 (https://arxiv.org/abs/1602.00763).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(bb_test, bb_gt):
    xx1 = max(bb_test[0], bb_gt[0])
    yy1 = max(bb_test[1], bb_gt[1])
    xx2 = min(bb_test[2], bb_gt[2])
    yy2 = min(bb_test[3], bb_gt[3])
    w = max(0., xx2 - xx1)
    h = max(0., yy2 - yy1)
    inter = w * h
    area_test = (bb_test[2]-bb_test[0]) * (bb_test[3]-bb_test[1])
    area_gt   = (bb_gt[2]-bb_gt[0])   * (bb_gt[3]-bb_gt[1])
    return inter / float(area_test + area_gt - inter + 1e-6)

def bbox_to_z(bbox):
    """[x1,y1,x2,y2] -> [cx,cy,s,r]"""
    w = bbox[2] - bbox[0]; h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.;    y = bbox[1] + h/2.
    s = w * h;              r = w / float(h+1e-6)
    return np.array([x, y, s, r], dtype=float)

def z_to_bbox(z):
    """[cx,cy,s,r] -> [x1,y1,x2,y2]"""
    w = np.sqrt(abs(z[2]) * abs(z[3]))
    h = abs(z[2]) / (w + 1e-6)
    return np.array([z[0]-w/2, z[1]-h/2, z[0]+w/2, z[1]+h/2], dtype=float)

class KalmanBoxTracker:
    count = 0
    def __init__(self, bbox):
        # State: [cx, cy, s, r, dcx, dcy, ds]
        self.F = np.eye(7)
        for i in range(4): self.F[i, i+3] = 1.0
        self.H = np.zeros((4, 7)); np.fill_diagonal(self.H, 1.0)
        self.R = np.eye(4) * 10.0
        self.P = np.eye(7) * 10.0; self.P[4:,4:] *= 1000.0
        self.Q = np.eye(7); self.Q[4:,4:] *= 0.01
        self.x = np.zeros((7,))
        self.x[:4] = bbox_to_z(bbox)
        KalmanBoxTracker.count += 1
        self.id   = KalmanBoxTracker.count
        self.hits = 1
        self.age  = 0
        self.time_since_update = 0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return z_to_bbox(self.x)

    def update(self, bbox):
        z = bbox_to_z(bbox)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.hits += 1
        self.time_since_update = 0

    def get_state(self):
        return z_to_bbox(self.x)

class Sort:
    def __init__(self, max_age=15, min_hits=2, iou_threshold=0.25):
        self.max_age      = max_age
        self.min_hits     = min_hits
        self.iou_threshold = iou_threshold
        self.trackers     = []
        self.frame_count  = 0

    def update(self, dets):
        """
        dets: np.array shape (N,4) — [x1,y1,x2,y2] detections
        Returns np.array (M,5) — [x1,y1,x2,y2, id]
        """
        self.frame_count += 1
        preds = np.array([t.predict() for t in self.trackers]) if self.trackers else np.empty((0,4))

        # Build IoU cost matrix
        if len(preds) and len(dets):
            cost = np.array([[1 - iou(d, p) for p in preds] for d in dets])
            ri, ci = linear_sum_assignment(cost)
            matched_d, matched_t = set(), set()
            for r, c in zip(ri, ci):
                if cost[r, c] < 1 - self.iou_threshold:
                    self.trackers[c].update(dets[r])
                    matched_d.add(r); matched_t.add(c)
            unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        else:
            unmatched_d = list(range(len(dets)))

        for i in unmatched_d:
            self.trackers.append(KalmanBoxTracker(dets[i]))

        ret = []
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        for t in self.trackers:
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.frame_count <= self.min_hits):
                b = t.get_state()
                ret.append([*b, t.id])
        return np.array(ret) if ret else np.empty((0,5))
