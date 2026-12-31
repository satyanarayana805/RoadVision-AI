
import cv2
import numpy as np

def detect_fog(frame):

    # Convert image into grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate image contrast
    contrast = gray.std()
    print("Image Contrast:", contrast)

    # Basic fog estimation threshold
    if contrast < 50:
        status = "FOG DETECTED - LOW VISIBILITY"
        color = (0, 0, 255)

    else:
        status = "NORMAL VISIBILITY"
        color = (0, 255, 0)

    # Display visibility status
    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    return frame, status


# Test using a road image
image = cv2.imread("foggy 2.webp")

if image is None:
    raise FileNotFoundError("Could not find foggy 3.jpg")

result, status = detect_fog(image)

print("Visibility Status:", status)

cv2.imshow("RoadVision AI - Fog Detection", result)

cv2.waitKey(0)
cv2.destroyAllWindows()
