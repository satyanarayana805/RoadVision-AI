from ultralytics import YOLO

print("Loading YOLOv10 model...")

model = YOLO("yolov10n.pt")

print("Detecting objects in foggy road scene...")

results = model.predict(
  source="enhanced_road.jpg",
    conf=0.25,
    save=True
)

print("Foggy road detection completed!")
print("Check the runs/detect folder for the output.")