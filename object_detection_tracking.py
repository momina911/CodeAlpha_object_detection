"""
TASK 4 — Object Detection & Tracking
=====================================
• Real-time video input  : OpenCV VideoCapture (webcam or file)
• Pre-trained detector   : MobileNet-SSD (Caffe) via cv2.dnn
• Per-frame detection    : bounding boxes with confidence filtering
• Object tracking        : SORT — Kalman filter + Hungarian assignment
• Output                 : annotated video with labels & unique tracking IDs

Usage
-----
  python object_detection_tracking.py                   # uses demo_input.mp4
  python object_detection_tracking.py --source 0        # webcam
  python object_detection_tracking.py --source video.mp4
"""

import cv2, numpy as np, argparse, time, sys
from sort_tracker import Sort, KalmanBoxTracker

# ── COCO / VOC class names bundled in MobileNet-SSD ────────────────────────────
CLASSES = [
    "background", "aeroplane", "bicycle", "bird",    "boat",
    "bottle",     "bus",       "car",     "cat",     "chair",
    "cow",        "diningtable","dog",    "horse",   "motorbike",
    "person",     "pottedplant","sheep",  "sofa",    "train",
    "tvmonitor"
]

# 20 visually distinct colours (BGR)
PALETTE = [
    (230, 60,  60),  (60, 180,  60),  (60,  60, 230),  (200,160,  40),
    (180, 60, 200),  (40, 200, 200),  (230,130,  40),   (130,230, 100),
    (100,100, 230),  (230,200,  70),  (70, 230, 180),   (230, 70, 130),
    (130, 70, 230),  (70, 130, 230),  (230,130, 100),   (100,230, 130),
    (230,100, 200),  (200,230, 100),  (100,200, 230),   (230,200, 100),
]

def color_for_id(tid):
    return PALETTE[int(tid) % len(PALETTE)]

def load_detector(proto, model):
    net = cv2.dnn.readNetFromCaffe(proto, model)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net

def detect(net, frame, conf_thresh=0.40):
    """Run MobileNet-SSD and return [(x1,y1,x2,y2, class_name, confidence)]."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
    )
    net.setInput(blob)
    raw = net.forward()           # shape (1,1,N,7)
    results = []
    for det in raw[0, 0]:
        score = float(det[2])
        if score < conf_thresh:
            continue
        cls_id = int(det[1])
        if cls_id >= len(CLASSES):
            continue
        x1 = max(0, int(det[3] * w));  y1 = max(0, int(det[4] * h))
        x2 = min(w, int(det[5] * w));  y2 = min(h, int(det[6] * h))
        if x2 <= x1 or y2 <= y1:
            continue
        results.append((x1, y1, x2, y2, CLASSES[cls_id], score))
    return results

def draw_detection(frame, x1, y1, x2, y2, label, score, tid=None):
    color = color_for_id(tid) if tid is not None else (200, 200, 200)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = f"ID:{tid} {label} {score:.0%}" if tid else f"{label} {score:.0%}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    by = max(y1 - 4, th + 4)
    cv2.rectangle(frame, (x1, by - th - 4), (x1 + tw + 4, by), color, -1)
    cv2.putText(frame, tag, (x1 + 2, by - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

def draw_overlay(frame, fps, n_objects):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, 60), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    cv2.putText(frame, f"FPS : {fps:5.1f}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 100), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Objs: {n_objects:3d}", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 2, cv2.LINE_AA)

# ── id→class mapping: keep the last known label for each track ─────────────────
id_class  = {}
id_score  = {}

def run(source="demo_input.mp4",
        proto="MobileNetSSD_deploy.prototxt",
        model="MobileNetSSD_deploy.caffemodel",
        output="output_tracked.mp4",
        conf=0.40,
        display=False):

    global id_class, id_score
    KalmanBoxTracker.count = 0           # reset IDs between runs

    net    = load_detector(proto, model)
    tracker = Sort(max_age=20, min_hits=2, iou_threshold=0.25)

    cap = cv2.VideoCapture(source if isinstance(source, int) else source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open source: {source}")

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 20

    writer = cv2.VideoWriter(
        output, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H)
    )

    print(f"[INFO] Source : {source}  ({W}×{H} @ {fps_src:.0f}fps, {total} frames)")
    print(f"[INFO] Output : {output}")

    frame_idx = 0
    fps_smooth = 0.0
    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── Detection ──────────────────────────────────────────────────────────
        detections = detect(net, frame, conf)
        dets_arr = np.array([[x1,y1,x2,y2] for x1,y1,x2,y2,_,_ in detections],
                             dtype=float)

        # Preserve class labels keyed by bounding-box position (rough matching)
        raw_class = {}
        raw_score = {}
        for (x1,y1,x2,y2,cls,sc) in detections:
            cx, cy = (x1+x2)/2, (y1+y2)/2
            raw_class[(round(cx,0), round(cy,0))] = cls
            raw_score[(round(cx,0), round(cy,0))] = sc

        # ── Tracking ───────────────────────────────────────────────────────────
        tracks = tracker.update(dets_arr)   # (M,5): x1 y1 x2 y2 id

        # Match tracks → nearest raw detection centre for label
        def nearest_label(tx1,ty1,tx2,ty2):
            tcx, tcy = (tx1+tx2)/2, (ty1+ty2)/2
            best_d, best_cls, best_sc = 1e9, "object", 0.0
            for (rcx,rcy), rcls in raw_class.items():
                d = (tcx-rcx)**2 + (tcy-rcy)**2
                if d < best_d:
                    best_d = d; best_cls = rcls; best_sc = raw_score[(rcx,rcy)]
            return best_cls, best_sc

        # ── Annotate ───────────────────────────────────────────────────────────
        for tr in tracks:
            x1,y1,x2,y2,tid = int(tr[0]),int(tr[1]),int(tr[2]),int(tr[3]),int(tr[4])
            if tid not in id_class:
                cls, sc = nearest_label(x1,y1,x2,y2)
                id_class[tid] = cls; id_score[tid] = sc
            draw_detection(frame, x1,y1,x2,y2, id_class[tid], id_score[tid], tid)

        # FPS
        now   = time.perf_counter()
        inst_fps = 1.0 / max(now - t0, 1e-9)
        fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps if fps_smooth else inst_fps
        t0 = now

        draw_overlay(frame, fps_smooth, len(tracks))

        if display:
            cv2.imshow("Object Detection & Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        writer.write(frame)

        if frame_idx % 20 == 0 or frame_idx == 1:
            pct = f"{100*frame_idx/total:.0f}%" if total > 0 else f"frame {frame_idx}"
            print(f"  [{pct}] frame {frame_idx:4d} | "
                  f"detections {len(detections):2d} | "
                  f"tracks {len(tracks):2d} | "
                  f"fps {fps_smooth:5.1f}")

    cap.release()
    writer.release()
    if display:
        cv2.destroyAllWindows()
    print(f"[DONE] Processed {frame_idx} frames → {output}")
    return frame_idx

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Object Detection & Tracking")
    ap.add_argument("--source",  default="demo_input.mp4",
                    help="Video file path or webcam index (0,1,...)")
    ap.add_argument("--proto",   default="MobileNetSSD_deploy.prototxt")
    ap.add_argument("--model",   default="MobileNetSSD_deploy.caffemodel")
    ap.add_argument("--output",  default="output_tracked.mp4")
    ap.add_argument("--conf",    type=float, default=0.40)
    ap.add_argument("--display", action="store_true",
                    help="Show live window (requires display server)")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    run(source=src, proto=args.proto, model=args.model,
        output=args.output, conf=args.conf, display=args.display)
