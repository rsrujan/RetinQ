from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from skimage.metrics import structural_similarity


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

SPLIT_DIR = BASE_DIR / "data" / "splits"


# Load near-duplicate candidates
report = pd.read_csv(
    SPLIT_DIR / "near_duplicate_report.csv"
)

if report.empty:
    raise ValueError("No candidate pairs found.")


# Build image lookup directory
def build_image_index(folder_name):

    folders = [
        path for path in DATA_DIR.rglob(folder_name)
        if path.is_dir()
    ]

    image_paths = {}

    for folder in folders:

        for path in folder.rglob("*.jpg"):

            image_paths.setdefault(
                path.stem, set()
            ).add(path)

    return image_paths


# Load and prepare grayscale images
def load_image(image_id, image_index):

    paths = image_index.get(image_id, set())

    if len(paths) != 1:
        raise ValueError(
            f"Missing or ambiguous image: {image_id}"
        )

    image_path = next(iter(paths))

    with Image.open(image_path) as image:

        image = image.convert("L")

        image = ImageOps.pad(
            image,
            (512, 512),
            method=Image.Resampling.LANCZOS,
            color=0
        )

        return np.asarray(image, dtype=np.float32)


# Create image indexes
train_index = build_image_index(
    "regular-fundus-training"
)

val_index = build_image_index(
    "regular-fundus-validation"
)


# Create central circular comparison region
y, x = np.ogrid[:512, :512]

mask = (
    (x - 255.5) ** 2 +
    (y - 255.5) ** 2
) <= 190 ** 2


results = []


print("=" * 60)
print("RETINQ STRUCTURAL SIMILARITY ANALYSIS")
print("=" * 60)

print("\nCandidate pairs:", len(report))


# Compare candidate pairs
for index, row in enumerate(
    report.itertuples(index=False), start=1
):

    train_image = load_image(
        row.train_image,
        train_index
    )

    val_image = load_image(
        row.validation_image,
        val_index
    )


    # Calculate structural similarity
    full_score, similarity_map = structural_similarity(
        train_image,
        val_image,
        data_range=255,
        full=True
    )


    # Reduce influence of shared black backgrounds
    central_score = similarity_map[mask].mean()


    # Calculate central mean absolute error
    mae = np.abs(
        train_image[mask] - val_image[mask]
    ).mean()


    results.append({
        "train_image": row.train_image,
        "validation_image": row.validation_image,
        "train_grade": row.train_grade,
        "validation_grade": row.validation_grade,
        "hamming_distance": row.hamming_distance,
        "full_ssim": full_score,
        "central_ssim": central_score,
        "central_mae": mae
    })


    if index % 20 == 0 or index == len(report):

        print(
            f"Processed {index}/{len(report)} pairs"
        )


# Create results DataFrame
results_df = pd.DataFrame(results)


# Sort by central structural similarity
results_df = results_df.sort_values(
    "central_ssim",
    ascending=False
)


# Save results
output_file = SPLIT_DIR / "ssim_report.csv"

results_df.to_csv(output_file, index=False)


print("\n" + "=" * 60)
print("SSIM ANALYSIS RESULTS")
print("=" * 60)


print("\nTotal pairs analysed:", len(results_df))


print("\nSimilarity statistics:")

print(
    results_df[
        ["full_ssim", "central_ssim", "central_mae"]
    ].describe().round(4)
)


print("\nTop 10 most structurally similar pairs:")

print(
    results_df.head(10)
    .round(4)
    .to_string(index=False)
)


print("\nCandidate counts at exploratory thresholds:")

for threshold in [0.90, 0.95, 0.98]:

    count = (
        results_df["central_ssim"] >= threshold
    ).sum()

    print(f"SSIM >= {threshold}: {count}")


print("\nReport saved:", output_file)

print("\nSSIM analysis completed successfully.")