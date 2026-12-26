from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

CSV_FILE = BASE_DIR / "data" / "splits" / "train_filtered.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "previews"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load training annotations
df = pd.read_csv(CSV_FILE)


# Disease severity classes
class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}


# Reproducibility settings
RANDOM_SEED = 42
SAMPLES_PER_CLASS = 3


# Locate training directory
folders = [
    path for path in DATA_DIR.rglob("regular-fundus-training")
    if path.is_dir()
]

if not folders:
    raise FileNotFoundError("Training directory not found.")


# Create image lookup dictionary
image_paths = {}

for folder in folders:

    for path in folder.rglob("*.jpg"):

        image_paths.setdefault(
            path.stem, set()
        ).add(path)


# Create visualization grid
fig, axes = plt.subplots(
    nrows=SAMPLES_PER_CLASS,
    ncols=5,
    figsize=(18, 11),
    facecolor="#0F172A",
    layout="constrained"
)


# Process each disease class
for grade, class_name in class_names.items():

    # Select images belonging to this class
    class_data = df[df["dr_grade"] == grade]

    # Select one random image per patient
    patient_samples = (
        class_data
        .sample(frac=1, random_state=RANDOM_SEED)
        .drop_duplicates(subset="patient_id")
    )

    if len(patient_samples) < SAMPLES_PER_CLASS:
        raise ValueError(
            f"Insufficient patients for grade {grade}"
        )

    # Select three patients
    samples = patient_samples.sample(
        n=SAMPLES_PER_CLASS,
        random_state=RANDOM_SEED
    )

    print(f"\nGrade {grade}: {class_name}")

    # Display selected images
    for column, row in enumerate(
        samples.itertuples(index=False)
    ):

        image_id = row.image_id

        paths = image_paths.get(image_id, set())

        if len(paths) != 1:
            raise ValueError(
                f"Missing or ambiguous image: {image_id}"
            )

        image_path = next(iter(paths))

        with Image.open(image_path) as image:

            original_width, original_height = image.size

            # Create a smaller display copy
            preview = image.convert("RGB")

            preview.thumbnail(
                (600, 600),
                Image.Resampling.LANCZOS
            )

            ax = axes[column, grade]

            ax.imshow(preview)

            ax.set_title(
                f"Grade {grade} — {class_name}\n"
                f"{original_width} × {original_height}",
                fontsize=11,
                color="white",
                pad=8
            )

            ax.axis("off")

            print(
                f"Image: {image_id} | "
                f"Resolution: "
                f"{original_width}x{original_height}"
            )


# Main visualization title
fig.suptitle(
    "RetinQ — Retinal Fundus Image Analysis",
    fontsize=20,
    fontweight="bold",
    color="white"
)

# Save visualization locally
output_file = OUTPUT_DIR / "retinal_samples.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nVisualization completed successfully.")
print("Saved to:", output_file)


plt.show()