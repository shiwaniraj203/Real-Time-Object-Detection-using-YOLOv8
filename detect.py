# ============================================
# Real-Time Object Detection using YOLOv8
# ============================================
# NEW FEATURES ADDED:
#   1. Real FPS Counter
#   2. Object Class Names Display
#   3. Object Count per Frame
# ============================================

import cv2
import time                      # ← NEW: needed for FPS calculation
from ultralytics import YOLO

# ── Load pretrained YOLOv8 model ──
model = YOLO("yolov8n.pt")

# ── Open webcam ──
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open webcam.")
    exit()

print("✅ Webcam started. Press 'Q' to quit.")

# ── NEW: Variables for FPS calculation ──
prev_time = time.time()          # stores time of previous frame

# ── Main loop ──
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # ── NEW: Start timer for this frame ──
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)   # FPS = 1 / time between frames
    prev_time = curr_time               # update for next frame

    # ── Run YOLO detection ──
    results = model(frame, conf=0.5, verbose=False)

    # ── Draw default boxes + labels ──
    annotated_frame = results[0].plot()

    # ── NEW: Get detected class names & count ──
    boxes = results[0].boxes                        # all detected boxes
    object_count = len(boxes)                       # total objects in frame

    # Get class index for each detection, then convert to name
    class_ids = boxes.cls.tolist()                  # e.g. [0, 39, 67]
    class_names = [model.names[int(i)] for i in class_ids]   # e.g. ['person', 'bottle', 'laptop']

    # ── NEW: Build a summary like "person, bottle, laptop" ──
    if class_names:
        unique_labels = list(set(class_names))      # remove duplicates
        label_summary = ", ".join(unique_labels)    # join into one string
    else:
        label_summary = "None"

    # ── NEW: Display FPS on top-left ──
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",          # e.g. "FPS: 24.3"
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2           # green color
    )

    # ── NEW: Display object count below FPS ──
    cv2.putText(
        annotated_frame,
        f"Objects: {object_count}",  # e.g. "Objects: 3"
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 200, 255), 2          # yellow color
    )

    # ── NEW: Display detected class names at bottom ──
    cv2.putText(
        annotated_frame,
        f"Detected: {label_summary}",   # e.g. "Detected: person, bottle"
        (10, annotated_frame.shape[0] - 15),   # near bottom of frame
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2              # white color
    )

    # ── Show the final frame ──
    cv2.imshow("YOLOv8 - Real-Time Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Quitting...")
        break

# ── Release resources ──
cap.release()
cv2.destroyAllWindows()