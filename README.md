# CodeAlpha_object_detection&Tracking

Real-time object detection and tracking using MobileNet-SSD and SORT (Simple Online and Realtime Tracking) built with Python and OpenCV.

📌 Features

🎥 Real-time video input from webcam or video file
🧠 Pre-trained MobileNet-SSD model for object detection
📦 Bounding boxes drawn around detected objects with class labels and confidence scores
🔁 SORT tracking algorithm (Kalman Filter + Hungarian Assignment) for persistent object IDs
🖥️ Live FPS and object count overlay on output frames
💾 Saves annotated output video to disk

⚙️ Requirements

Python 3.8+
OpenCV
NumPy
SciPy
FilterPy

Install all dependencies with:
bashpip install opencv-python filterpy scipy numpy

🧠 How It Works
1. Object Detection — MobileNet-SSD
Each video frame is resized to 300×300 and passed through the MobileNet-SSD neural network via cv2.dnn. Detections above the confidence threshold are returned with:

Bounding box coordinates
Class label (person, car, bus, etc.)
Confidence score

2. Object Tracking — SORT Algorithm
SORT (Simple Online and Realtime Tracking) runs on top of detections each frame:

A Kalman Filter predicts each track's position in the next frame
Hungarian Algorithm (via scipy.optimize.linear_sum_assignment) matches predictions to new detections using IoU cost
Tracks that go unmatched for max_age frames are removed
Each surviving track maintains a unique persistent integer ID

3. Annotation
Every tracked object is drawn with:

A colored bounding box (unique color per ID)
A label tag: ID:3 person 84%
HUD overlay showing FPS and active object count


🏷️ Detectable Classes (20 + background)
aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor

📊 Performance
MetricValueDetection modelMobileNet-SSD (Caffe)Input resolution300 × 300TrackerSORT (Kalman + Hungarian)Approximate FPS~17–18 fps (CPU)Max track age20 framesMin hits to confirm2 frames
