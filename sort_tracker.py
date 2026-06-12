"""
SORT — Simple Online and Realtime Tracking (Bewley et al. 2016)
Improvements over baseline:
  • Velocity-damped Kalman prediction (avoids runaway extrapolation)
  • Per-track EMA box smoothing (eliminates jitter)
  • Confirmed / tentative track states (no flicker on new detections)
  • IoU + centre-distance combined cost matrix (handles partial overlap)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


# ── geometry helpers ──────────────────────────────────────────────────────────
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = (a[2]-a[0]) * (a[3]-a[1])
    ab = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (aa + ab - inter + 1e-6)

def centre_dist(a, b, W=1, H=1):
    """Normalised centre distance [0,1]."""
    cax, cay = (a[0]+a[2])/(2*W), (a[1]+a[3])/(2*H)
    cbx, cby = (b[0]+b[2])/(2*W), (b[1]+b[3])/(2*H)
    return np.sqrt((cax-cbx)**2 + (cay-cby)**2)

def bbox_to_z(b):
    w, h = b[2]-b[0], b[3]-b[1]
    return np.array([(b[0]+b[2])/2, (b[1]+b[3])/2, w*h, w/(h+1e-6)])

def z_to_bbox(z):
    w = np.sqrt(max(z[2]*z[3], 1))
    h = max(z[2]/(w+1e-6), 1)
    return np.array([z[0]-w/2, z[1]-h/2, z[0]+w/2, z[1]+h/2])


# ── single-object Kalman tracker ──────────────────────────────────────────────
class KalmanBoxTracker:
    _id = 0

    def __init__(self, bbox, frame_wh=(1,1)):
        KalmanBoxTracker._id += 1
        self.id   = KalmanBoxTracker._id
        self.fw, self.fh = frame_wh

        # state: [cx cy s r  dcx dcy ds]
        self.F = np.eye(7); [self.F.__setitem__((i, i+3), 1) for i in range(3)]
        self.H = np.zeros((4,7)); np.fill_diagonal(self.H, 1)
        self.R = np.diag([4., 4., 16., 0.04])           # measurement noise
        self.P = np.diag([16.,16.,400.,1.,100.,100.,25.])# initial uncertainty
        self.Q = np.diag([1., 1., 4., 0.001, 0.5, 0.5, 0.25])  # process noise
        self.x = np.zeros(7)
        self.x[:4] = bbox_to_z(bbox)

        # EMA smoothed output box
        self._smooth = np.array(bbox, dtype=float)
        self._alpha  = 0.65        # smoothing strength (higher = more stable)

        self.hits             = 1
        self.age              = 0
        self.time_since_update= 0
        self.state            = "tentative"   # tentative → confirmed

    # ── kalman predict ────────────────────────────────────────────────────────
    def predict(self):
        # Damp velocity slightly to avoid runaway drift
        self.x[4:] *= 0.92
        self.x  = self.F @ self.x
        self.P  = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return z_to_bbox(self.x)

    # ── kalman update ─────────────────────────────────────────────────────────
    def update(self, bbox):
        z = bbox_to_z(bbox)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P
        # EMA smoothing on the raw bbox (not the state)
        self._smooth = self._alpha*self._smooth + (1-self._alpha)*np.array(bbox,dtype=float)
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= 2:
            self.state = "confirmed"

    def get_state(self):
        """Return EMA-smoothed box."""
        return self._smooth.copy()


# ── multi-object SORT ─────────────────────────────────────────────────────────
class Sort:
    def __init__(self, max_age=25, min_hits=2, iou_threshold=0.20,
                 dist_weight=0.35):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.dist_weight   = dist_weight   # blend IoU cost with distance cost
        self.trackers      = []
        self.frame_count   = 0
        self._frame_wh     = (1, 1)

    def set_frame_size(self, w, h):
        self._frame_wh = (w, h)

    def update(self, dets):
        """
        dets : np.ndarray (N,4)  [x1 y1 x2 y2]
        returns np.ndarray (M,5) [x1 y1 x2 y2 id]  — confirmed tracks only
        """
        self.frame_count += 1
        W, H = self._frame_wh

        preds = np.array([t.predict() for t in self.trackers]) \
                if self.trackers else np.empty((0,4))

        matched_d, matched_t = set(), set()

        if len(preds) and len(dets):
            # Combined cost: (1-IoU) blended with normalised centre distance
            iou_cost  = np.array([[1 - iou(d, p) for p in preds] for d in dets])
            dist_cost = np.array([[centre_dist(d, p, W, H) for p in preds] for d in dets])
            cost      = (1 - self.dist_weight)*iou_cost + self.dist_weight*dist_cost
            ri, ci    = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if iou_cost[r, c] < 1 - self.iou_threshold:
                    self.trackers[c].update(dets[r])
                    matched_d.add(r); matched_t.add(c)

        # New tracks for unmatched detections
        for i in range(len(dets)):
            if i not in matched_d:
                self.trackers.append(
                    KalmanBoxTracker(dets[i], frame_wh=self._frame_wh))

        # Prune dead tracks
        self.trackers = [t for t in self.trackers
                         if t.time_since_update <= self.max_age]

        out = []
        for t in self.trackers:
            confirmed = (t.hits >= self.min_hits or
                         self.frame_count <= self.min_hits)
            if t.time_since_update == 0 and confirmed:
                b = t.get_state()
                out.append([*b, t.id])
        return np.array(out) if out else np.empty((0,5))
