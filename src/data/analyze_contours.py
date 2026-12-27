from pathlib import Path

import cv2
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Experimental settings
THRESHOLD = 10
MARGIN = 10


# Locate retinal image
files = list(DATA_DIR.rglob("1_l1.jpg"))

if len(files) != 1:
    raise ValueError("Expected exactly one matching image.")


# Load image
image = cv2.imread(str(files[0]))

if image is None:
    raise ValueError("Unable to load image.")


# Convert colour spaces
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Extract original dimensions
height, width = gray.shape


# Generate binary mask
_, mask = cv2.threshold(
    gray,
    THRESHOLD,
    255,
    cv2.THRESH_BINARY
)


# Detect external contours
contours, hierarchy = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# Verify contours exist
if not contours:
    raise ValueError("No contours detected.")


# Select largest contour
largest_contour = max(
    contours,
    key=cv2.contourArea
)


# Calculate contour area
contour_area = cv2.contourArea(largest_contour)


# Calculate bounding rectangle
x, y, w, h = cv2.boundingRect(largest_contour)


# Add safety margin
x_start = max(0, x - MARGIN)

y_start = max(0, y - MARGIN)

x_end = min(width, x + w + MARGIN)

y_end = min(height, y + h + MARGIN)


# Crop original RGB image
cropped = rgb[
    y_start:y_end,
    x_start:x_end
]


# Create copies for visualization
contour_image = rgb.copy()

rectangle_image = rgb.copy()


# Draw largest contour in green
cv2.drawContours(
    contour_image,
    [largest_contour],
    -1,
    (0, 255, 0),
    6
)


# Draw bounding rectangle in green
cv2.rectangle(
    rectangle_image,
    (x_start, y_start),
    (x_end - 1, y_end - 1),
    (0, 255, 0),
    6
)


# Calculate cropping statistics
original_pixels = height * width

cropped_pixels = cropped.shape[0] * cropped.shape[1]

removed_pixels = original_pixels - cropped_pixels

reduction_percentage = (
    removed_pixels / original_pixels
) * 100


# Display results
print("=" * 60)
print("RETINQ CONTOUR ANALYSIS")
print("=" * 60)

print("\nOriginal shape:", rgb.shape)

print("Threshold:", THRESHOLD)

print("Safety margin:", MARGIN)

print("Total contours detected:", len(contours))

print("Largest contour area:", contour_area)


print("\nBOUNDING RECTANGLE")

print("X coordinate:", x)

print("Y coordinate:", y)

print("Width:", w)

print("Height:", h)


print("\nCROPPING RESULTS")

print("Cropped shape:", cropped.shape)

print("Original pixels:", original_pixels)

print("Cropped pixels:", cropped_pixels)

print("Removed pixels:", removed_pixels)

print(
    f"Image area reduction: "
    f"{reduction_percentage:.2f}%"
)


# Create visualization
fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 11),
    facecolor="#0F172A",
    layout="constrained"
)


axes[0, 0].imshow(rgb)

axes[0, 1].imshow(
    gray,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 2].imshow(
    mask,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[1, 0].imshow(contour_image)

axes[1, 1].imshow(rectangle_image)

axes[1, 2].imshow(cropped)


titles = [
    "Original RGB Image",
    "Grayscale Image",
    "Binary Mask",
    "Largest Contour",
    "Bounding Rectangle",
    "Cropped Retinal Image"
]


for ax, title in zip(axes.flat, titles):

    ax.set_title(
        title,
        fontsize=14,
        color="white",
        fontweight="bold"
    )

    ax.axis("off")


fig.suptitle(
    "RetinQ — Contour Detection and Border Cropping",
    fontsize=20,
    fontweight="bold",
    color="white"
)


# Save visualization
output_file = OUTPUT_DIR / "contour_analysis.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nVisualization saved:", output_file)

print("\nContour analysis completed successfully.")

plt.show()