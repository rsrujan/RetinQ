from pathlib import Path
from collections import defaultdict
import hashlib

import pandas as pd
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

SPLIT_DIR = BASE_DIR / "data" / "splits"


# Locate a unique annotation file
def find_csv(filename):

    files = list(DATA_DIR.rglob(filename))

    if len(files) != 1:
        raise ValueError(
            f"Expected one {filename}, found {len(files)}"
        )

    return files[0]


# Load official training and validation annotations
train_file = find_csv("regular-fundus-training.csv")

val_file = find_csv("regular-fundus-validation.csv")

train_df = pd.read_csv(train_file)

val_df = pd.read_csv(val_file)


# Load filtered training annotations
filtered_df = pd.read_csv(
    SPLIT_DIR / "train_filtered.csv"
)


# Validate required columns
def validate_annotations(df, name):

    required = ["patient_id", "image_id"]

    if df.empty:
        raise ValueError(f"{name} is empty.")

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"{name}: Missing column {column}"
            )

        if df[column].isna().any():
            raise ValueError(
                f"{name}: Missing values in {column}"
            )

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"{name}: Duplicate image IDs found."
        )


validate_annotations(train_df, "Training")
validate_annotations(val_df, "Validation")
validate_annotations(filtered_df, "Filtered training")


# Create sets of patient IDs
train_patients = set(train_df["patient_id"])

val_patients = set(val_df["patient_id"])

filtered_patients = set(filtered_df["patient_id"])


# Check patient overlap
patient_overlap = train_patients & val_patients

filtered_overlap = filtered_patients & val_patients


# Create sets of image IDs
train_images = set(train_df["image_id"])

val_images = set(val_df["image_id"])


# Check image ID overlap
image_overlap = train_images & val_images


print("=" * 60)
print("RETINQ DATA LEAKAGE ANALYSIS")
print("=" * 60)

print("\nOriginal training images:", len(train_df))
print("Filtered training images:", len(filtered_df))
print("Validation images:", len(val_df))

print("\nOriginal training patients:", len(train_patients))
print("Filtered training patients:", len(filtered_patients))
print("Validation patients:", len(val_patients))

print("\nPatient ID overlap:", len(patient_overlap))
print("Filtered patient overlap:", len(filtered_overlap))
print("Image ID overlap:", len(image_overlap))


if patient_overlap:
    print("Overlapping patients:", sorted(patient_overlap))

if image_overlap:
    print("Overlapping image IDs:", sorted(image_overlap))


# Calculate pixel fingerprints
def calculate_image_hash(image_path):

    with Image.open(image_path) as image:

        rgb_image = image.convert("RGB")

        hasher = hashlib.sha256()

        hasher.update(
            str(rgb_image.size).encode("utf-8")
        )

        hasher.update(rgb_image.tobytes())

        return hasher.hexdigest()


# Generate fingerprints for one dataset
def generate_fingerprints(df, directory, split_name):

    image_paths = defaultdict(set)

    for path in directory.rglob("*.jpg"):
        image_paths[path.stem].add(path)

    fingerprints = defaultdict(list)

    for index, image_id in enumerate(
        df["image_id"], start=1
    ):

        paths = image_paths.get(image_id, set())

        if len(paths) != 1:
            raise ValueError(
                f"Missing or ambiguous image: {image_id}"
            )

        image_path = next(iter(paths))

        fingerprint = calculate_image_hash(image_path)

        fingerprints[fingerprint].append(image_id)

        if index % 100 == 0 or index == len(df):

            print(
                f"{split_name}: "
                f"{index}/{len(df)} processed"
            )

    return fingerprints


print("\nChecking training image pixels...")

train_hashes = generate_fingerprints(
    train_df,
    train_file.parent,
    "Training"
)


print("\nChecking validation image pixels...")

val_hashes = generate_fingerprints(
    val_df,
    val_file.parent,
    "Validation"
)


# Find common pixel fingerprints
shared_hashes = set(train_hashes) & set(val_hashes)


print("\n" + "=" * 60)
print("FINAL LEAKAGE REPORT")
print("=" * 60)

print("\nPatient ID overlap:", len(patient_overlap))
print("Filtered patient overlap:", len(filtered_overlap))
print("Image ID overlap:", len(image_overlap))
print("Shared pixel fingerprints:", len(shared_hashes))


# Report identical images across splits
for fingerprint in shared_hashes:

    print("\nTraining images:", train_hashes[fingerprint])

    print("Validation images:", val_hashes[fingerprint])


# Final validation
if (
    patient_overlap
    or filtered_overlap
    or image_overlap
    or shared_hashes
):
    raise ValueError(
        "Potential cross-split data leakage detected."
    )


print("\nNo patient ID overlap detected.")
print("No image ID overlap detected.")
print("No exact cross-split pixel duplicates detected.")

print("\nLeakage checks completed successfully.")