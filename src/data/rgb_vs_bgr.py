from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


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


image_path = files[0]


# Load using Pillow
with Image.open(image_path) as image:

    pil_rgb = np.array(image.convert("RGB"))


# Load using OpenCV
opencv_bgr = cv2.imread(str(image_path))

if opencv_bgr is None:
    raise ValueError("OpenCV could not read the image.")


# Convert BGR to RGB
opencv_rgb = cv2.cvtColor(
    opencv_bgr,
    cv2.COLOR_BGR2RGB
)


# Convert BGR to grayscale
opencv_gray = cv2.cvtColor(
    opencv_bgr,
    cv2.COLOR_BGR2GRAY
)


# Extract centre coordinates
height, width = opencv_gray.shape

y = height // 2
x = width // 2


# Display information
print("=" * 60)
print("RETINQ RGB VS BGR ANALYSIS")
print("=" * 60)

print("\nOpenCV version:", cv2.__version__)

print("\nPillow RGB shape:", pil_rgb.shape)

print("OpenCV BGR shape:", opencv_bgr.shape)

print("OpenCV RGB shape:", opencv_rgb.shape)

print("Grayscale shape:", opencv_gray.shape)


print("\nCENTRE PIXEL VALUES")

print("Pillow RGB:", pil_rgb[y, x])

print("OpenCV BGR:", opencv_bgr[y, x])

print("Converted RGB:", opencv_rgb[y, x])

print("Grayscale:", opencv_gray[y, x])


# Verify channel conversion
print("\nCHANNEL VERIFICATION")

print(
    "Red channel matches:",
    np.array_equal(
        opencv_bgr[:, :, 2],
        opencv_rgb[:, :, 0]
    )
)

print(
    "Green channel matches:",
    np.array_equal(
        opencv_bgr[:, :, 1],
        opencv_rgb[:, :, 1]
    )
)

print(
    "Blue channel matches:",
    np.array_equal(
        opencv_bgr[:, :, 0],
        opencv_rgb[:, :, 2]
    )
)


# Compare Pillow and OpenCV decoding
difference = np.abs(
    pil_rgb.astype(np.float32)
    - opencv_rgb.astype(np.float32)
)

print("\nPillow vs OpenCV mean difference:")
print(round(difference.mean(), 4))


# Visualization
fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 11),
    facecolor="#0F172A",
    layout="constrained"
)


axes[0, 0].imshow(pil_rgb)

axes[0, 1].imshow(opencv_bgr)

axes[1, 0].imshow(opencv_rgb)

axes[1, 1].imshow(
    opencv_gray,
    cmap="gray",
    vmin=0,
    vmax=255
)


titles = [
    "Pillow — Original RGB",
    "OpenCV — Incorrect BGR Display",
    "OpenCV — Corrected RGB",
    "OpenCV — Grayscale"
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
    "RetinQ — RGB vs BGR Comparison",
    fontsize=20,
    color="white",
    fontweight="bold"
)


# Save visualization
output_file = OUTPUT_DIR / "rgb_vs_bgr.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nSaved:", output_file)

plt.show()