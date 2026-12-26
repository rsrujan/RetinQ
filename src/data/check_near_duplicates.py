from pathlib import Path
from collections import defaultdict

import pandas as pd
import imagehash
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

SPLIT_DIR = BASE_DIR / "data" / "splits"


# Initial experimental threshold
HAMMING_THRESHOLD = 5


# Load annotations
train_df = pd.read_csv(
    SPLIT_DIR / "train_filtered.csv"
)

val_df = pd.read_csv(
    SPLIT_DIR / "validation.csv"
)


# Generate perceptual hashes
def generate_phashes(df, folder_name):

    folders = [
        path for path in DATA_DIR.rglob(folder_name)
        if path.is_dir()
    ]

    if not folders:
        raise FileNotFoundError(folder_name)

    image_paths = defaultdict(set)

    for folder in folders:

        for path in folder.rglob("*.jpg"):

            image_paths[path.stem].add(path)

    hashes = {}

    for index, row in enumerate(
        df.itertuples(index=False), start=1
    ):

        paths = image_paths.get(row.image_id, set())

        if len(paths) != 1:
            raise ValueError(
                f"Missing or ambiguous image: {row.image_id}"
            )

        image_path = next(iter(paths))

        with Image.open(image_path) as image:

            fingerprint = imagehash.phash(
                image,
                hash_size=8
            )

        hashes[row.image_id] = {
            "hash": int(str(fingerprint), 16),
            "patient_id": row.patient_id,
            "grade": row.dr_grade
        }

        if index % 100 == 0 or index == len(df):

            print(f"Processed {index}/{len(df)} images")

    return hashes


print("=" * 60)
print("RETINQ NEAR-DUPLICATE ANALYSIS")
print("=" * 60)


# Generate training fingerprints
print("\nProcessing training images...")

train_hashes = generate_phashes(
    train_df,
    "regular-fundus-training"
)


# Generate validation fingerprints
print("\nProcessing validation images...")

val_hashes = generate_phashes(
    val_df,
    "regular-fundus-validation"
)


# Compare training and validation images
candidates = []

minimum_distance = 64

total_comparisons = 0


print("\nComparing image fingerprints...")


for train_id, train_info in train_hashes.items():

    for val_id, val_info in val_hashes.items():

        distance = (
            train_info["hash"] ^ val_info["hash"]
        ).bit_count()

        total_comparisons += 1

        minimum_distance = min(
            minimum_distance,
            distance
        )

        if distance <= HAMMING_THRESHOLD:

            candidates.append({
                "train_image": train_id,
                "validation_image": val_id,
                "train_patient": train_info["patient_id"],
                "validation_patient": val_info["patient_id"],
                "train_grade": train_info["grade"],
                "validation_grade": val_info["grade"],
                "hamming_distance": distance
            })


# Generate report
report = pd.DataFrame(
    candidates,
    columns=[
        "train_image",
        "validation_image",
        "train_patient",
        "validation_patient",
        "train_grade",
        "validation_grade",
        "hamming_distance"
    ]
)


report = report.sort_values("hamming_distance")


# Save results
output_file = SPLIT_DIR / "near_duplicate_report.csv"

report.to_csv(output_file, index=False)


print("\n" + "=" * 60)
print("NEAR-DUPLICATE REPORT")
print("=" * 60)

print("\nTraining images:", len(train_hashes))

print("Validation images:", len(val_hashes))

print("Total comparisons:", total_comparisons)

print("Hamming threshold:", HAMMING_THRESHOLD)

print("Minimum Hamming distance:", minimum_distance)

print("Potential near-duplicate pairs:", len(report))


if not report.empty:

    print("\nClosest candidate pairs:")

    print(report.head(20).to_string(index=False))

else:

    print("\nNo candidates found at this threshold.")


print("\nReport saved:", output_file)

print("\nNear-duplicate analysis completed.")