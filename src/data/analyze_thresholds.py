from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Locate retinal image
files = list(DATA_DIR.rglob("1_l1.jpg"))

if len(files) != 1:
    raise ValueError("Expected exactly one image.")


# Load the image
image = cv2.imread(str(files[0]))

if image is None:
    raise ValueError("Unable to load image.")


# Convert colour spaces
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Define experimental thresholds
thresholds = [5, 10, 15, 20, 30, 50]


# Create visualization
fig, axes = plt.subplots(
    2,
    4,
    figsize=(18, 10),
    facecolor="#0F172A",
    layout="constrained"
)


# Display original image
axes[0, 0].imshow(rgb)

axes[0, 0].set_title(
    "Original RGB",
    color="white",
    fontsize=14
)


# Display grayscale image
axes[0, 1].imshow(
    gray,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 1].set_title(
    "Grayscale",
    color="white",
    fontsize=14
)


print("=" * 60)
print("RETINQ THRESHOLD ANALYSIS")
print("=" * 60)


# Store total pixel count
total_pixels = gray.size


# Apply different thresholds
for index, threshold in enumerate(thresholds):

    _, mask = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )


    # Count foreground and background pixels
    foreground_pixels = np.count_nonzero(mask)

    background_pixels = total_pixels - foreground_pixels


    # Calculate percentages
    foreground_percentage = (
        foreground_pixels / total_pixels
    ) * 100

    background_percentage = (
        background_pixels / total_pixels
    ) * 100


    # Display statistics
    print(f"\nThreshold: {threshold}")

    print("Foreground pixels:", foreground_pixels)

    print("Background pixels:", background_pixels)

    print(
        f"Foreground: {foreground_percentage:.2f}%"
    )

    print(
        f"Background: {background_percentage:.2f}%"
    )


    # Display binary mask
    ax = axes.flat[index + 2]

    ax.imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    ax.set_title(
        f"Threshold = {threshold}\n"
        f"Foreground: {foreground_percentage:.2f}%",
        color="white",
        fontsize=13
    )


# Remove axes
for ax in axes.flat:
    ax.axis("off")


# Main heading
fig.suptitle(
    "RetinQ — Binary Threshold Comparison",
    fontsize=22,
    fontweight="bold",
    color="white"
)


# Save visualization
output_file = OUTPUT_DIR / "threshold_comparison.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nVisualization saved:", output_file)

print("\nThreshold analysis completed.")


plt.show()