
import cv2
import pyttsx3
from ultralytics import YOLO
from fog_detection import detect_fog

print("Loading YOLOv10 model...")

model = YOLO("yolov10n.pt")

# Initialize voice alert system
engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

previous_status = "NORMAL VISIBILITY"

print("Starting laptop camera...")

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Unable to access camera!")
    exit()

print("RoadVision AI - Live Detection Started!")
print("Detecting vehicles, pedestrians and visibility...")
print("Press Q to stop.")

while True:

    # Step 1: Start FPS calculation
    start_time = cv2.getTickCount()

    success, frame = camera.read()

    if not success:
        print("Unable to capture camera frame.")
        break

    # Step 2: Detect fog and visibility
    frame, visibility_status = detect_fog(frame)

    # Step 3: Voice warning
    if visibility_status != previous_status:

        if "FOG DETECTED" in visibility_status:
            print("WARNING: Low visibility detected!")

            engine.say(
                "Warning! Low visibility detected. "
                "Please drive carefully."
            )
            engine.runAndWait()

        else:
            print("Visibility is normal.")
            engine.say("Visibility is normal.")
            engine.runAndWait()

        previous_status = visibility_status

    # Step 4: Detect road-related objects
    results = model.predict(
        source=frame,
        conf=0.35,
        imgsz=320,
        classes=[0, 1, 2, 3, 5, 7],
        verbose=False
    )

    # Step 5: Draw object detection boxes
    detected_frame = results[0].plot()

    # Step 6: Professional dashboard header
    cv2.rectangle(
        detected_frame,
        (0, 0),
        (detected_frame.shape[1], 50),
        (40, 40, 40),
        -1
    )

    cv2.putText(
        detected_frame,
        "ROADVISION AI - SMART DRIVER ASSISTANCE",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Step 7: Count detected objects
    object_count = len(results[0].boxes)

    cv2.putText(
        detected_frame,
        f"Objects Detected: {object_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # Step 8: Display AI and camera status
    cv2.putText(
        detected_frame,
        "AI Model: YOLOv10 | Camera: ACTIVE",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # Step 9: Display visibility status
    visibility_color = (
        (0, 0, 255)
        if "FOG DETECTED" in visibility_status
        else (0, 255, 0)
    )

    cv2.putText(
        detected_frame,
        f"Visibility: {visibility_status}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        visibility_color,
        2
    )

    # Step 10: Calculate FPS
    end_time = cv2.getTickCount()

    time_taken = (
        end_time - start_time
    ) / cv2.getTickFrequency()

    fps = 1 / time_taken if time_taken > 0 else 0

    # Step 11: Display FPS
    cv2.putText(
        detected_frame,
        f"FPS: {fps:.2f}",
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # Step 12: Display live camera
    cv2.imshow(
        "RoadVision AI - Driver Alert Dashboard",
        detected_frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Live detection stopped.")
