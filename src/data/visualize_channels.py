from pathlib import Path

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


# Locate retinal image
image_files = list(DATA_DIR.rglob("1_l1.jpg"))

if len(image_files) != 1:
    raise ValueError("Expected exactly one matching image.")


# Load image
with Image.open(image_files[0]) as image:

    image = image.convert("RGB")

    image_array = np.array(image)


# Extract individual channels
red = image_array[:, :, 0]

green = image_array[:, :, 1]

blue = image_array[:, :, 2]


# Create zero matrix
zeros = np.zeros_like(red)


# Create coloured channel representations
red_image = np.stack(
    [red, zeros, zeros],
    axis=2
)

green_image = np.stack(
    [zeros, green, zeros],
    axis=2
)

blue_image = np.stack(
    [zeros, zeros, blue],
    axis=2
)


# Create grayscale image
grayscale = (
    0.299 * red +
    0.587 * green +
    0.114 * blue
).astype(np.uint8)


# Create visualization
fig, axes = plt.subplots(
    2,
    4,
    figsize=(18, 10),
    facecolor="#0F172A",
    layout="constrained"
)


# First row
axes[0, 0].imshow(image_array)

axes[0, 1].imshow(red_image)

axes[0, 2].imshow(green_image)

axes[0, 3].imshow(blue_image)


# Second row
axes[1, 0].imshow(
    grayscale, cmap="gray", vmin=0, vmax=255
)

axes[1, 1].imshow(
    red, cmap="gray", vmin=0, vmax=255
)

axes[1, 2].imshow(
    green, cmap="gray", vmin=0, vmax=255
)

axes[1, 3].imshow(
    blue, cmap="gray", vmin=0, vmax=255
)


# Titles
titles = [
    "Original RGB",
    "Red Channel",
    "Green Channel",
    "Blue Channel",
    "Grayscale",
    "Red Intensity",
    "Green Intensity",
    "Blue Intensity"
]


# Apply titles and styling
for ax, title in zip(axes.flat, titles):

    ax.set_title(
        title,
        fontsize=14,
        color="white",
        fontweight="bold"
    )

    ax.axis("off")


fig.suptitle(
    "RetinQ — RGB Channel Analysis",
    fontsize=22,
    color="white",
    fontweight="bold"
)


# Save visualization
output_file = OUTPUT_DIR / "rgb_channels.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


# Display statistics
print("=" * 55)
print("RETINQ RGB CHANNEL STATISTICS")
print("=" * 55)

channels = {
    "Red": red,
    "Green": green,
    "Blue": blue,
    "Grayscale": grayscale
}


for name, channel in channels.items():

    print(f"\n{name} Channel")

    print("Shape:", channel.shape)

    print("Minimum:", channel.min())

    print("Maximum:", channel.max())

    print("Mean:", round(channel.mean(), 2))

    print("Standard deviation:", round(channel.std(), 2))


print("\nVisualization saved:", output_file)

plt.show()