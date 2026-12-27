from pathlib import Path

import numpy as np
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"


# Find an original retinal image
image_files = list(DATA_DIR.rglob("1_l1.jpg"))

if len(image_files) != 1:
    raise ValueError("Expected exactly one matching image.")


image_path = image_files[0]


# Open the image
with Image.open(image_path) as image:

    image = image.convert("RGB")

    image_array = np.array(image)


# Basic image properties
print("=" * 60)
print("RETINQ IMAGE FUNDAMENTALS")
print("=" * 60)

print("\nImage name:", image_path.name)

print("Python object type:", type(image_array))

print("Image shape:", image_array.shape)

print("Number of dimensions:", image_array.ndim)

print("Data type:", image_array.dtype)

print("Total numerical values:", image_array.size)

print("Minimum pixel value:", image_array.min())

print("Maximum pixel value:", image_array.max())

print("Mean pixel value:", image_array.mean())

print("Standard deviation:", image_array.std())


# Extract dimensions
height, width, channels = image_array.shape

print("\nHeight:", height)
print("Width:", width)
print("Channels:", channels)

print("Total pixels:", height * width)


# Calculate memory consumption
memory_mb = image_array.nbytes / (1024 ** 2)

print(f"Memory usage: {memory_mb:.2f} MiB")


# Access individual pixels
print("\nTop-left pixel:")
print(image_array[0, 0])

print("\nCentre pixel:")
print(image_array[height // 2, width // 2])

print("\nBottom-right pixel:")
print(image_array[-1, -1])


# Display a small section of the image
print("\nFirst 5x5 pixel region:")

print(image_array[:5, :5])


# Extract colour channels
red_channel = image_array[:, :, 0]

green_channel = image_array[:, :, 1]

blue_channel = image_array[:, :, 2]


print("\nRed channel shape:", red_channel.shape)

print("Green channel shape:", green_channel.shape)

print("Blue channel shape:", blue_channel.shape)


# Channel statistics
print("\nAverage red intensity:", red_channel.mean())

print("Average green intensity:", green_channel.mean())

print("Average blue intensity:", blue_channel.mean())


print("\nImage analysis completed successfully.")