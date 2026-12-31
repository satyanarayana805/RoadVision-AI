
import cv2
import numpy as np

# Step 1: Load foggy road image
image = cv2.imread("foggy4.jpg")

if image is None:
    raise FileNotFoundError("Foggy image not found!")

# Step 2: Convert image to float
image = image.astype(np.float32) / 255.0

# Step 3: Calculate Dark Channel
def dark_channel(image, size=15):
    minimum = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (size, size)
    )
    return cv2.erode(minimum, kernel)

# Step 4: Estimate atmospheric light
def atmospheric_light(image, dark):
    flat_dark = dark.ravel()
    flat_image = image.reshape(-1, 3)

    count = max(int(len(flat_dark) * 0.001), 1)
    indices = np.argpartition(flat_dark, -count)[-count:]

    atmospheric = np.max(flat_image[indices], axis=0)
    return atmospheric

# Step 5: Estimate transmission
def transmission_map(image, atmospheric, omega=0.95):
    normalized = image / atmospheric
    dark = dark_channel(normalized)
    return 1 - omega * dark

# Step 6: Recover clear image
dark = dark_channel(image)
atmospheric = atmospheric_light(image, dark)
transmission = transmission_map(image, atmospheric)

transmission = np.maximum(transmission, 0.1)

enhanced = np.empty_like(image)

for channel in range(3):
    enhanced[:, :, channel] = (
        image[:, :, channel] - atmospheric[channel]
    ) / transmission + atmospheric[channel]

enhanced = np.clip(enhanced * 255, 0, 255).astype(np.uint8)

# Step 7: Save enhanced image
cv2.imwrite("enhanced road2.jpg", enhanced)

print("Fog removal completed!")
print("Enhanced image saved as enhanced_road.jpg")
