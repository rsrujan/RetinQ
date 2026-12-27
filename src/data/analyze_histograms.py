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


# Locate image
files = list(DATA_DIR.rglob("1_l1.jpg"))

if len(files) != 1:
    raise ValueError("Expected exactly one image.")


# Load image
image = cv2.imread(str(files[0]))

if image is None:
    raise ValueError("Image could not be loaded.")


# Convert colour spaces
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Separate RGB channels
red, green, blue = cv2.split(rgb)


# Calculate histograms
gray_hist = cv2.calcHist(
    [gray], [0], None, [256], [0, 256]
)

red_hist = cv2.calcHist(
    [red], [0], None, [256], [0, 256]
)

green_hist = cv2.calcHist(
    [green], [0], None, [256], [0, 256]
)

blue_hist = cv2.calcHist(
    [blue], [0], None, [256], [0, 256]
)


# Calculate image statistics
total_pixels = gray.size

black_pixels = np.count_nonzero(gray == 0)

dark_pixels = np.count_nonzero(gray <= 10)

bright_pixels = np.count_nonzero(gray >= 245)


print("=" * 60)
print("RETINQ HISTOGRAM ANALYSIS")
print("=" * 60)


print("\nTotal pixels:", total_pixels)

print("Minimum intensity:", gray.min())

print("Maximum intensity:", gray.max())

print("Mean intensity:", round(gray.mean(), 2))

print("Standard deviation:", round(gray.std(), 2))

print("Median intensity:", np.median(gray))


print("\nBlack pixels:", black_pixels)

print("Dark pixels:", dark_pixels)

print("Bright pixels:", bright_pixels)


print(
    "\nBlack pixel percentage:",
    round(black_pixels / total_pixels * 100, 2),
    "%"
)


print(
    "Dark pixel percentage:",
    round(dark_pixels / total_pixels * 100, 2),
    "%"
)


print(
    "Bright pixel percentage:",
    round(bright_pixels / total_pixels * 100, 2),
    "%"
)


# Convert histograms into one-dimensional arrays
gray_hist = gray_hist.ravel()
red_hist = red_hist.ravel()
green_hist = green_hist.ravel()
blue_hist = blue_hist.ravel()


# Verify histogram dimensions
print("\nHistogram shape:", gray_hist.shape)


# Find most frequent intensity
most_common = np.argmax(gray_hist)

print("\nMost frequent intensity:", most_common)

print(
    "Frequency:",
    int(gray_hist[most_common])
)


# Verify histogram calculation
print("\nHistogram pixel count:", int(gray_hist.sum()))

print(
    "Histogram verification:",
    int(gray_hist.sum()) == total_pixels
)


# Create visualization
fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 11),
    layout="constrained"
)


# Original image
axes[0, 0].imshow(rgb)

axes[0, 0].set_title(
    "Original RGB Image",
    fontsize=14
)

axes[0, 0].axis("off")


# Grayscale image
axes[0, 1].imshow(
    gray,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 1].set_title(
    "Grayscale Image",
    fontsize=14
)

axes[0, 1].axis("off")


# Grayscale histogram
axes[1, 0].plot(
    gray_hist,
    color="#334155",
    linewidth=1.5
)

axes[1, 0].set_title("Grayscale Histogram")

axes[1, 0].set_xlabel("Pixel Intensity")

axes[1, 0].set_ylabel("Pixel Frequency (log scale)")

axes[1, 0].set_xlim(0, 255)

axes[1, 0].set_yscale("log")

axes[1, 0].grid(alpha=0.3)


# RGB histogram
axes[1, 1].plot(
    red_hist,
    color="red",
    label="Red"
)

axes[1, 1].plot(
    green_hist,
    color="green",
    label="Green"
)

axes[1, 1].plot(
    blue_hist,
    color="blue",
    label="Blue"
)

axes[1, 1].set_title("RGB Channel Histograms")

axes[1, 1].set_xlabel("Pixel Intensity")

axes[1, 1].set_ylabel("Pixel Frequency (log scale)")

axes[1, 1].set_xlim(0, 255)

axes[1, 1].set_yscale("log")

axes[1, 1].legend()

axes[1, 1].grid(alpha=0.3)


# Main heading
fig.suptitle(
    "RetinQ — Image Histogram Analysis",
    fontsize=20,
    fontweight="bold"
)


# Save visualization
output_file = OUTPUT_DIR / "histogram_analysis.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight"
)


print("\nVisualization saved:", output_file)

plt.show()