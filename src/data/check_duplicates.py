from pathlib import Path
from collections import defaultdict
import hashlib

import pandas as pd
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

CSV_FILE = BASE_DIR / "data" / "splits" / "train_filtered.csv"

OUTPUT_DIR = BASE_DIR / "data" / "splits"


# Load filtered training annotations
df = pd.read_csv(CSV_FILE)

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs detected.")


# Locate training directories
folders = [
    path for path in DATA_DIR.rglob("regular-fundus-training")
    if path.is_dir()
]

if not folders:
    raise FileNotFoundError("Training directory not found.")


# Create image index
image_paths = {}

for folder in folders:
    for path in folder.rglob("*.jpg"):
        image_paths.setdefault(path.stem, set()).add(path)


# Calculate a fingerprint from image pixels
def calculate_image_hash(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        hasher = hashlib.sha256()

        hasher.update(str(image.size).encode("utf-8"))
        hasher.update(image.tobytes())

        return hasher.hexdigest()


# Store images grouped by fingerprint
hash_groups = defaultdict(list)


print("=" * 60)
print("RETINQ DUPLICATE IMAGE ANALYSIS")
print("=" * 60)

print("\nTotal images:", len(df))


# Process images one at a time
for index, image_id in enumerate(df["image_id"], start=1):

    paths = image_paths.get(image_id, set())

    if len(paths) != 1:
        raise ValueError(
            f"Missing or ambiguous image: {image_id}"
        )

    image_path = next(iter(paths))

    image_hash = calculate_image_hash(image_path)

    hash_groups[image_hash].append(image_id)

    if index % 100 == 0 or index == len(df):
        print(f"Processed {index}/{len(df)} images")


# Identify duplicate groups
duplicate_groups = {
    key: values
    for key, values in hash_groups.items()
    if len(values) > 1
}


# Calculate statistics
duplicate_images = sum(
    len(group) for group in duplicate_groups.values()
)

extra_copies = sum(
    len(group) - 1 for group in duplicate_groups.values()
)


print("\n" + "=" * 60)
print("DUPLICATE DETECTION RESULTS")
print("=" * 60)

print("\nTotal images:", len(df))
print("Unique pixel fingerprints:", len(hash_groups))
print("Duplicate groups:", len(duplicate_groups))
print("Images in duplicate groups:", duplicate_images)
print("Extra copies:", extra_copies)


# Prepare duplicate report
duplicate_records = []

for group_id, images in enumerate(
    duplicate_groups.values(), start=1
):

    print(f"\nDuplicate group {group_id}: {images}")

    for image_id in images:

        duplicate_records.append({
            "group_id": group_id,
            "image_id": image_id
        })


# Create report with patient IDs and labels
report = pd.DataFrame(
    duplicate_records,
    columns=["group_id", "image_id"]
)

report = report.merge(
    df[["image_id", "patient_id", "dr_grade"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)


# Save report
output_file = OUTPUT_DIR / "duplicate_report.csv"

report.to_csv(output_file, index=False)

print("\nReport saved:", output_file)
print("\nDuplicate analysis completed successfully.")