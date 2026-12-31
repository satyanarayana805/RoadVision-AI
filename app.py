
from flask import Flask, render_template, request
from ultralytics import YOLO
import cv2
import subprocess
import os
import uuid
import imageio_ffmpeg
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Application configuration
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["RESULT_FOLDER"] = "static/results"
app.config["VIDEO_RESULT_FOLDER"] = "static/video_results"
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

# Create folders
for folder in [
    app.config["UPLOAD_FOLDER"],
    app.config["RESULT_FOLDER"],
    app.config["VIDEO_RESULT_FOLDER"]
]:
    os.makedirs(folder, exist_ok=True)

# Allowed file formats
ALLOWED_IMAGES = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEOS = {"mp4", "avi", "mov", "mkv"}

# Load YOLOv10 model
model = YOLO("yolov10n.pt")

# Get FFmpeg executable for the current operating system
FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()


def allowed_file(filename, allowed_extensions):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in allowed_extensions
    )


@app.route("/")
def home():
    return render_template("index.html")


# IMAGE DETECTION
@app.route("/detect", methods=["POST"])
def detect():

    file = request.files.get("image")

    if not file or file.filename == "":
        return "Please select an image."

    if not allowed_file(file.filename, ALLOWED_IMAGES):
        return "Unsupported image format."

    original_name = secure_filename(file.filename)
    extension = original_name.rsplit(".", 1)[1].lower()

    filename = f"{uuid.uuid4().hex}.{extension}"

    input_path = os.path.join(
        app.config["UPLOAD_FOLDER"], filename
    )

    file.save(input_path)

    results = model.predict(
        source=input_path,
        conf=0.25,
        verbose=False
    )

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        object_name = model.names[class_id]

        detections.append({
            "name": object_name,
            "confidence": round(confidence * 100, 2)
        })

    total_objects = len(detections)

    output_name = "result_" + filename

    output_path = os.path.join(
        app.config["RESULT_FOLDER"], output_name
    )

    cv2.imwrite(output_path, results[0].plot())

    return render_template(
        "index.html",
        result_image=output_name,
        detections=detections,
        total_objects=total_objects
    )


# VIDEO DETECTION
@app.route("/video_detect", methods=["POST"])
def video_detect():

    file = request.files.get("video")

    if not file or file.filename == "":
        return "Please select a video."

    if not allowed_file(file.filename, ALLOWED_VIDEOS):
        return "Unsupported video format."

    original_name = secure_filename(file.filename)
    extension = original_name.rsplit(".", 1)[1].lower()

    filename = f"{uuid.uuid4().hex}.{extension}"

    input_path = os.path.join(
        app.config["UPLOAD_FOLDER"], filename
    )

    file.save(input_path)

    video = cv2.VideoCapture(input_path)

    if not video.isOpened():
        return "Unable to open the uploaded video."

    fps = video.get(cv2.CAP_PROP_FPS)

    if fps <= 0 or fps > 60:
        fps = 20

    width = 640
    height = 360

    temporary_name = "temp_" + filename.rsplit(".", 1)[0] + ".mp4"
    output_name = "detected_" + filename.rsplit(".", 1)[0] + ".mp4"

    temporary_path = os.path.join(
        app.config["VIDEO_RESULT_FOLDER"], temporary_name
    )

    output_path = os.path.join(
        app.config["VIDEO_RESULT_FOLDER"], output_name
    )

    output = cv2.VideoWriter(
        temporary_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not output.isOpened():
        video.release()
        return "Unable to create the output video."

    print("Starting video detection...")

    try:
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

    finally:
        video.release()
        output.release()

    print("Video detection completed!")

    # Convert video to browser-compatible H.264
    try:
        subprocess.run(
            [
                FFMPEG_PATH,
                "-y",
                "-i", temporary_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                output_path
            ],
            check=True,
            capture_output=True,
            text=True
        )

        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    except subprocess.CalledProcessError as error:
        print("FFmpeg error:", error.stderr)
        return "Video conversion failed."

    return render_template(
        "index.html",
        result_video=output_name
    )


@app.errorhandler(413)
def file_too_large(error):
    return "File is too large. Maximum upload size is 100 MB.", 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
