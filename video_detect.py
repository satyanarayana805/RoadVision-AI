
import cv2
from ultralytics import YOLO

print("Loading YOLOv10 model...")

model = YOLO("yolov10n.pt")

video = cv2.VideoCapture("road_video.mp4")

if not video.isOpened():
    raise FileNotFoundError("Could not open video!")

fps = video.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 20

width = 640
height = 360

output = cv2.VideoWriter(
    "detected_road_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

print("Detecting objects in video...")

while True:
    success, frame = video.read()

    if not success:
        break

    frame = cv2.resize(frame, (width, height))

    results = model.predict(
        frame,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    output.write(results[0].plot())

video.release()
output.release()

print("Video detection completed!")
print("Output saved as detected_road_video.mp4")
