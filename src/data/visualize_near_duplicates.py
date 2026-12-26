from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

REPORT_FILE = (
    BASE_DIR / "data" / "splits" / "ssim_report.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load candidate pairs
report = pd.read_csv(REPORT_FILE)

if report.empty:
    raise ValueError("No candidate pairs found.")


# Select five closest pairs
samples = (
    report[report["central_ssim"] >= 0.90]
    .sort_values("central_ssim", ascending=False)
)

if samples.empty:
    raise ValueError("No high-SSIM candidates found.")


# Create image lookup dictionary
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


# Load and resize images for visual comparison
def load_image(image_id, image_index):

    paths = image_index.get(image_id, set())

    if len(paths) != 1:
        raise ValueError(
            f"Missing or ambiguous image: {image_id}"
        )

    image_path = next(iter(paths))

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        image = ImageOps.pad(
            image,
            (512, 512),
            method=Image.Resampling.LANCZOS,
            color="black"
        )

        return np.asarray(image, dtype=np.float32)


# Build training and validation indexes
train_index = build_image_index(
    "regular-fundus-training"
)

val_index = build_image_index(
    "regular-fundus-validation"
)


# Create visualization
fig, axes = plt.subplots(
    nrows=len(samples),
    ncols=3,
    figsize=(13, 4 * len(samples)),
    facecolor="#0F172A",
    layout="constrained",
    squeeze=False
)


# Compare each candidate pair
for index, row in enumerate(
    samples.itertuples(index=False)
):

    train_image = load_image(
        row.train_image,
        train_index
    )

    val_image = load_image(
        row.validation_image,
        val_index
    )


    # Calculate absolute pixel differences
    difference = np.abs(
        train_image - val_image
    )

    difference_map = difference.mean(axis=2)

    mean_difference = difference.mean()


    # Display training image
    axes[index, 0].imshow(
        train_image.astype(np.uint8)
    )

    axes[index, 0].set_title(
        f"Training: {row.train_image}\n"
        f"Grade: {row.train_grade}",
        color="white"
    )


    # Display validation image
    axes[index, 1].imshow(
        val_image.astype(np.uint8)
    )

    axes[index, 1].set_title(
        f"Validation: {row.validation_image}\n"
        f"Grade: {row.validation_grade}",
        color="white"
    )


    # Display difference heatmap
    axes[index, 2].imshow(
        difference_map,
        cmap="inferno",
        vmin=0,
        vmax=255
    )

    axes[index, 2].set_title(
    f"SSIM: {row.central_ssim:.4f}\n"
    f"Central MAE: {row.central_mae:.2f}",
    color="white"
)

    for ax in axes[index]:
        ax.axis("off")


    print(
        f"{row.train_image} vs {row.validation_image}"
        f" | Hamming: {row.hamming_distance}"
        f" | Mean difference: {mean_difference:.2f}"
    )


# Main heading
fig.suptitle(
    "RetinQ — Near-Duplicate Investigation",
    fontsize=19,
    fontweight="bold",
    color="white"
)


# Save visualization
output_file = OUTPUT_DIR / "ssim_comparison.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nVisualization saved:", output_file)

plt.show()