import supervision as sv
from ultralytics import YOLO

print("Supervision version:", sv.__version__)
print("ByteTrack is ready:", hasattr(sv, 'ByteTrack'))
