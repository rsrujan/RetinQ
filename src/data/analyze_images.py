from pathlib import Path

import pandas as pd
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

CSV_FILE = BASE_DIR / "data" / "splits" / "train_filtered.csv"


# Load filtered annotations
df = pd.read_csv(CSV_FILE)


# Find the regular training directory
folders = [
    path for path in DATA_DIR.rglob("regular-fundus-training")
    if path.is_dir()
]

if not folders:
    raise FileNotFoundError("Training directory not found.")


# Index available images
image_paths = {}

for folder in folders:
    for path in folder.rglob("*.jpg"):
        image_paths.setdefault(path.stem, set()).add(path)


# Store analysis results
records = []
missing_images = []
corrupted_images = []
ambiguous_images = []


# Inspect each image
for image_id in df["image_id"]:

    paths = image_paths.get(image_id, set())

    if not paths:
        missing_images.append(image_id)
        continue

    if len(paths) > 1:
        ambiguous_images.append(image_id)
        continue

    image_path = next(iter(paths))

    try:
        with Image.open(image_path) as image:

            width, height = image.size
            mode = image.mode

            image.load()

            records.append({
                "image_id": image_id,
                "width": width,
                "height": height,
                "mode": mode,
                "aspect_ratio": width / height
            })

    except (OSError, ValueError) as error:
        corrupted_images.append((image_id, str(error)))


# Convert results into a DataFrame
results = pd.DataFrame(records)


# Display summary
print("=" * 60)
print("RETINQ IMAGE ANALYSIS REPORT")
print("=" * 60)

print("\nExpected images:", len(df))
print("Readable images:", len(results))
print("Missing images:", len(missing_images))
print("Corrupted images:", len(corrupted_images))
print("Ambiguous images:", len(ambiguous_images))

if missing_images:
    print("Missing examples:", missing_images[:10])

if corrupted_images:
    print("Corrupted examples:", corrupted_images[:10])

if ambiguous_images:
    print("Ambiguous examples:", ambiguous_images[:10])

if results.empty:
    raise ValueError("No readable images found.")


print("\nImage dimension statistics:")
print(results[["width", "height"]].describe())

print("\nMost common resolutions:")
print(results.groupby(["width", "height"]).size()
      .sort_values(ascending=False).head(10))

print("\nImage colour modes:")
print(results["mode"].value_counts())

print("\nAspect ratio statistics:")
print(results["aspect_ratio"].describe())


# Save image metadata
output_file = BASE_DIR / "data" / "splits" / "image_metadata.csv"

results.to_csv(output_file, index=False)

print("\nMetadata saved:", output_file)
print("\nImage analysis completed.")