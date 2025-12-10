import cv2
import supervision as sv
from ultralytics import YOLO

# ---------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------
VIDEO_SOURCE = 0  # 0 = webcam
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.3

# ---------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------
print("🔄 Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)

print("🧠 Initializing ByteTrack tracker...")
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("❌ Cannot access webcam. Check your camera connection.")
    exit()

print("✅ Webcam connected. Starting live detection... Press 'Q' to quit.")

# ---------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not captured. Exiting...")
        break

    # Run YOLOv8 detection
    results = model(frame, conf=CONFIDENCE_THRESHOLD)[0]

    # Convert detections for ByteTrack
    detections = sv.Detections.from_ultralytics(results)

    # Update tracker
    tracked = tracker.update_with_detections(detections)

    # ✅ Ensure tracker_id is not None
    if tracked.tracker_id is None:
        tracked.tracker_id = [0] * len(tracked)

    # ✅ Create readable labels
    labels = [
        f"{model.model.names[class_id]} #{int(track_id)} {confidence:.2f}"
        for confidence, class_id, track_id in zip(
            tracked.confidence, tracked.class_id, tracked.tracker_id
        )
    ]

    # ✅ Annotate frame correctly
    frame = box_annotator.annotate(frame, tracked, labels)

    # ✅ Show the frame
    cv2.imshow("🎥 Live Object Detection (YOLOv8 + ByteTrack)", frame)

    # Exit on 'Q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting live detection...")
        break

# ---------------------------------------------------
# CLEANUP
# ---------------------------------------------------
cap.release()
cv2.destroyAllWindows()
print("✅ Done! Webcam released.")





