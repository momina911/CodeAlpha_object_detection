"""
TASK 4 — Object Detection & Tracking  (Upgraded)
=================================================
Detector  : MobileNet-SSD Caffe via cv2.dnn
            • Multi-scale inference (300 + 500px)
            • Weighted-NMS across scales
            • CLAHE contrast enhancement before inference
            • False-positive class filter per scene type
Tracker   : SORT with improvements
            • Velocity-damped Kalman filter (no drift)
            • EMA per-track box smoothing (removes jitter)
            • Combined IoU + centre-distance cost matrix
            • Tentative/confirmed track states (no ID flicker)
Output    : Annotated video — unique colour per ID, label, confidence, FPS HUD

Usage
-----
  python object_detection_tracking.py                        # demo_input.mp4
  python object_detection_tracking.py --source 0            # webcam
  python object_detection_tracking.py --source video.mp4 --display
"""

import cv2, numpy as np, argparse, time, sys, collections
from sort_tracker import Sort, KalmanBoxTracker

# ── class list ────────────────────────────────────────────────────────────────
CLASSES = [
    "background","aeroplane","bicycle","bird","boat","bottle","bus","car",
    "cat","chair","cow","diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor"
]

# Only keep classes that make sense for typical scenes (filters out false positives)
ALLOWED = {
    "person","car","bus","bicycle","motorbike",
    "dog","cat","bird","horse","cow","sheep",
    "aeroplane","train","boat","tvmonitor","bottle","chair"
}

# 24 visually distinct BGR colours
PALETTE = [
    (230,60,60),(60,200,60),(60,60,230),(200,170,40),(180,60,210),
    (40,210,210),(230,130,40),(110,230,80),(100,100,240),(230,210,50),
    (60,230,180),(230,60,140),(130,60,230),(60,130,230),(230,140,100),
    (100,240,130),(240,90,210),(210,240,100),(100,210,240),(240,210,100),
    (160,60,60),(60,160,60),(60,60,160),(160,130,60),
]

def color_for(tid):
    return PALETTE[int(tid) % len(PALETTE)]


# ── CLAHE contrast enhancement ────────────────────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

def enhance(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:,:,0] = _clahe.apply(lab[:,:,0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ── weighted NMS (suppress duplicates across scales) ─────────────────────────
def weighted_nms(boxes, scores, iou_thr=0.45):
    """
    boxes  : list of [x1,y1,x2,y2]
    scores : list of floats
    Returns indices of kept detections.
    """
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    s = np.array(scores, dtype=float)
    order = s.argsort()[::-1]
    keep  = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        rest  = order[1:]
        ix1   = np.maximum(b[i,0], b[rest,0])
        iy1   = np.maximum(b[i,1], b[rest,1])
        ix2   = np.minimum(b[i,2], b[rest,2])
        iy2   = np.minimum(b[i,3], b[rest,3])
        inter = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
        ai    = (b[i,2]-b[i,0])*(b[i,3]-b[i,1])
        ar    = (b[rest,2]-b[rest,0])*(b[rest,3]-b[rest,1])
        iou   = inter / (ai + ar - inter + 1e-6)
        order = rest[iou < iou_thr]
    return keep


# ── multi-scale detector ──────────────────────────────────────────────────────
_SCALES  = [(300,300), (500,500)]   # two inference sizes
_MEAN    = 127.5
_SCALE_F = 0.007843

def detect(net, frame, conf_thresh=0.30):
    """
    Returns list of (x1, y1, x2, y2, class_name, confidence).
    Uses multi-scale inference + weighted NMS.
    """
    h, w = frame.shape[:2]
    enhanced = enhance(frame)
    all_boxes, all_scores, all_classes = [], [], []

    for sz in _SCALES:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(enhanced, sz), _SCALE_F, sz, _MEAN
        )
        net.setInput(blob)
        raw = net.forward()
        for d in raw[0, 0]:
            sc = float(d[2])
            if sc < conf_thresh: continue
            ci = int(d[1])
            if ci <= 0 or ci >= len(CLASSES): continue
            cls = CLASSES[ci]
            if cls not in ALLOWED: continue
            x1 = max(0, int(d[3]*w)); y1 = max(0, int(d[4]*h))
            x2 = min(w, int(d[5]*w)); y2 = min(h, int(d[6]*h))
            if x2 <= x1+4 or y2 <= y1+4: continue
            all_boxes.append([x1,y1,x2,y2])
            all_scores.append(sc)
            all_classes.append(cls)

    keep = weighted_nms(all_boxes, all_scores, iou_thr=0.45)
    return [(all_boxes[i][0], all_boxes[i][1],
             all_boxes[i][2], all_boxes[i][3],
             all_classes[i], all_scores[i]) for i in keep]


# ── annotation helpers ────────────────────────────────────────────────────────
def draw_box(frame, x1, y1, x2, y2, label, tid):
    color = color_for(tid)
    # Rounded-corner rectangle (two rects + circles at corners)
    r = 6
    cv2.rectangle(frame, (x1+r, y1), (x2-r, y2), color, 2)
    cv2.rectangle(frame, (x1, y1+r), (x2, y2-r), color, 2)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(frame, (cx,cy), r, color, 2)

    # Label background
    font, fscale, fthick = cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
    (tw, th), _ = cv2.getTextSize(label, font, fscale, fthick)
    lx1, ly1 = x1, max(y1 - th - 8, 0)
    lx2, ly2 = x1 + tw + 8, ly1 + th + 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, label, (lx1+4, ly2-4),
                font, fscale, (255,255,255), fthick, cv2.LINE_AA)

def draw_hud(frame, fps, n_tracks, n_dets):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (240, 70), (10,10,10), -1)
    cv2.addWeighted(ov, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, f"FPS    : {fps:5.1f}", (8,22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60,230,100), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Tracks : {n_tracks:3d}",  (8,46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100,200,255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Dets   : {n_dets:3d}",    (8,68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200,180,100), 2, cv2.LINE_AA)


# ── main pipeline ─────────────────────────────────────────────────────────────
def run(source="demo_input.mp4",
        proto="MobileNetSSD_deploy.prototxt",
        model="MobileNetSSD_deploy.caffemodel",
        output="output_tracked.mp4",
        conf=0.30,
        display=False):

    KalmanBoxTracker._id = 0   # reset IDs

    # Load detector
    net = cv2.dnn.readNetFromCaffe(proto, model)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    # Load video
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open: {source}")

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS_SRC = cap.get(cv2.CAP_PROP_FPS) or 25
    TOTAL   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        output, cv2.VideoWriter_fourcc(*"mp4v"), FPS_SRC, (W, H))

    tracker = Sort(max_age=30, min_hits=2, iou_threshold=0.18, dist_weight=0.30)
    tracker.set_frame_size(W, H)

    # Persistent label memory per track ID
    id_label = {}   # tid -> "person 87%"
    id_score  = collections.defaultdict(float)

    print(f"[INFO] {source}  {W}×{H} @ {FPS_SRC:.0f}fps  ({TOTAL} frames)")
    print(f"[INFO] Output → {output}")

    fps_ema, t0 = 0.0, time.perf_counter()
    frame_idx   = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        # ── detect ────────────────────────────────────────────────────────────
        detections = detect(net, frame, conf_thresh=conf)
        dets_arr = np.array([[x1,y1,x2,y2] for x1,y1,x2,y2,_,_ in detections],
                             dtype=float) if detections else np.empty((0,4))

        # Quick spatial lookup: detection box → class/score
        det_meta = {(round((x1+x2)/2), round((y1+y2)/2)): (cls, sc)
                    for x1,y1,x2,y2,cls,sc in detections}

        # ── track ─────────────────────────────────────────────────────────────
        tracks = tracker.update(dets_arr)

        # Assign label to each track (use nearest detection centre)
        def match_label(tx1,ty1,tx2,ty2):
            tcx, tcy = (tx1+tx2)/2, (ty1+ty2)/2
            best_d, best = 1e9, None
            for (rcx,rcy),(cls,sc) in det_meta.items():
                d = (tcx-rcx)**2 + (tcy-rcy)**2
                if d < best_d: best_d, best = d, (cls, sc)
            return best if best else ("object", 0.0)

        # ── annotate ──────────────────────────────────────────────────────────
        for tr in tracks:
            x1,y1,x2,y2,tid = (int(tr[0]),int(tr[1]),
                                int(tr[2]),int(tr[3]),int(tr[4]))
            if tid not in id_label:
                cls, sc = match_label(x1,y1,x2,y2)
                id_label[tid] = cls
                id_score[tid] = sc
            # Gradually update score via EMA
            cls, sc = match_label(x1,y1,x2,y2)
            if cls == id_label[tid] and sc > 0:
                id_score[tid] = 0.8*id_score[tid] + 0.2*sc

            label = f"ID:{tid}  {id_label[tid]}  {id_score[tid]:.0%}"
            draw_box(frame, x1, y1, x2, y2, label, tid)

        # ── HUD ───────────────────────────────────────────────────────────────
        now = time.perf_counter()
        inst = 1.0 / max(now - t0, 1e-9); t0 = now
        fps_ema = 0.9*fps_ema + 0.1*inst if fps_ema else inst
        draw_hud(frame, fps_ema, len(tracks), len(detections))

        if display:
            cv2.imshow("Detection & Tracking  [Q to quit]", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        writer.write(frame)

        if frame_idx == 1 or frame_idx % 30 == 0:
            pct = f"{100*frame_idx//TOTAL}%" if TOTAL else f"#{frame_idx}"
            print(f"  [{pct:>4}] frame {frame_idx:4d} | "
                  f"det {len(detections):2d} | trk {len(tracks):2d} | "
                  f"fps {fps_ema:5.1f}")

    cap.release(); writer.release()
    if display: cv2.destroyAllWindows()
    print(f"[DONE] {frame_idx} frames → {output}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",  default="demo_input.mp4")
    ap.add_argument("--proto",   default="MobileNetSSD_deploy.prototxt")
    ap.add_argument("--model",   default="MobileNetSSD_deploy.caffemodel")
    ap.add_argument("--output",  default="output_tracked.mp4")
    ap.add_argument("--conf",    type=float, default=0.30)
    ap.add_argument("--display", action="store_true")
    args = ap.parse_args()
    run(source=args.source, proto=args.proto, model=args.model,
        output=args.output, conf=args.conf, display=args.display)
