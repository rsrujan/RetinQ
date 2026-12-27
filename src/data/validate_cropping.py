from pathlib import Path
from collections import defaultdict

import cv2
import pandas as pd
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

SPLIT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Experimental settings
THRESHOLD = 10
MARGIN = 10


# Load training annotations
df = pd.read_csv(
    SPLIT_DIR / "train_filtered.csv"
)


# Locate training images
folders = [
    path for path in DATA_DIR.rglob("regular-fundus-training")
    if path.is_dir()
]

if not folders:
    raise FileNotFoundError("Training directory not found.")


image_paths = defaultdict(set)

for folder in folders:

    for path in folder.rglob("*.jpg"):

        image_paths[path.stem].add(path)


# Detect bounding rectangle
def get_crop_bounds(gray, threshold, margin):

    height, width = gray.shape

    _, mask = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest) <= 0:
        return None

    x, y, w, h = cv2.boundingRect(largest)

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)

    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)

    return x1, y1, x2, y2


# Calculate area reduction
def calculate_reduction(bounds, original_area):

    x1, y1, x2, y2 = bounds

    cropped_area = (x2 - x1) * (y2 - y1)

    reduction = (
        1 - cropped_area / original_area
    ) * 100

    return reduction


# Store results
records = []
failures = []


print("=" * 60)
print("RETINQ CROPPING VALIDATION")
print("=" * 60)

print("\nTotal training images:", len(df))


# Process all training images
for index, row in enumerate(
    df.itertuples(index=False), start=1
):

    paths = image_paths.get(row.image_id, set())

    if len(paths) != 1:
        failures.append((row.image_id, "Image path issue"))
        continue

    image_path = next(iter(paths))

    image = cv2.imread(str(image_path))

    if image is None:
        failures.append((row.image_id, "Unreadable image"))
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape

    original_area = height * width


    # Compare two thresholds
    bounds_5 = get_crop_bounds(
        gray, 5, MARGIN
    )

    bounds_10 = get_crop_bounds(
        gray, THRESHOLD, MARGIN
    )


    if bounds_5 is None or bounds_10 is None:

        failures.append(
            (row.image_id, "Contour detection failed")
        )

        continue


    reduction_5 = calculate_reduction(
        bounds_5, original_area
    )

    reduction_10 = calculate_reduction(
        bounds_10, original_area
    )


    x1, y1, x2, y2 = bounds_10

    records.append({
        "image_id": row.image_id,
        "patient_id": row.patient_id,
        "dr_grade": row.dr_grade,
        "original_width": width,
        "original_height": height,
        "cropped_width": x2 - x1,
        "cropped_height": y2 - y1,
        "reduction_5": reduction_5,
        "reduction_10": reduction_10,
        "threshold_difference": abs(
            reduction_10 - reduction_5
        ),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2
    })


    if index % 100 == 0 or index == len(df):

        print(
            f"Processed {index}/{len(df)} images"
        )


# Convert results to DataFrame
results = pd.DataFrame(records)

if results.empty:
    raise ValueError("No successful cropping results.")


# Print summary
print("\n" + "=" * 60)
print("CROPPING VALIDATION RESULTS")
print("=" * 60)

print("\nTotal images:", len(df))

print("Successful detections:", len(results))

print("Failed detections:", len(failures))

print(
    "Detection success rate:",
    round(len(results) / len(df) * 100, 2),
    "%"
)


print("\nThreshold comparison:")

print(
    results[
        [
            "reduction_5",
            "reduction_10",
            "threshold_difference"
        ]
    ].describe().round(2)
)


# Analyse results by disease grade
print("\nCropping statistics by disease grade:")

print(
    results.groupby("dr_grade")["reduction_10"]
    .agg(["count", "mean", "min", "max"])
    .round(2)
)


# Flag unusually aggressive crops
suspicious = results[
    (results["reduction_10"] > 30) |
    (results["threshold_difference"] > 5)
]


print("\nImages requiring review:", len(suspicious))


print("\nTop 10 highest area reductions:")

print(
    results.nlargest(10, "reduction_10")[
        [
            "image_id",
            "dr_grade",
            "reduction_10",
            "threshold_difference"
        ]
    ].round(2).to_string(index=False)
)


if failures:
    print("\nFailed examples:", failures[:10])


# Save reports
results.to_csv(
    SPLIT_DIR / "cropping_report.csv",
    index=False
)

suspicious.to_csv(
    SPLIT_DIR / "cropping_review.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["image_id", "reason"]
).to_csv(
    SPLIT_DIR / "cropping_failures.csv",
    index=False
)


# Visualize the most aggressive crops
samples = results.nlargest(5, "reduction_10")


fig, axes = plt.subplots(
    len(samples),
    3,
    figsize=(13, 4 * len(samples)),
    facecolor="#0F172A",
    layout="constrained",
    squeeze=False
)


for index, row in enumerate(
    samples.itertuples(index=False)
):

    image_path = next(
        iter(image_paths[row.image_id])
    )

    image = cv2.imread(str(image_path))

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    marked = rgb.copy()


    cv2.rectangle(
        marked,
        (row.x1, row.y1),
        (row.x2 - 1, row.y2 - 1),
        (0, 255, 0),
        7
    )


    cropped = rgb[
        row.y1:row.y2,
        row.x1:row.x2
    ]


    # Resize previews to conserve memory
    for column, view in enumerate(
        [rgb, marked, cropped]
    ):

        h, w = view.shape[:2]

        scale = min(1, 600 / max(h, w))

        preview = cv2.resize(
            view,
            (
                max(1, round(w * scale)),
                max(1, round(h * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

        axes[index, column].imshow(preview)

        axes[index, column].axis("off")


    axes[index, 0].set_title(
        f"Original: {row.image_id}",
        color="white"
    )

    axes[index, 1].set_title(
        "Bounding Rectangle",
        color="white"
    )

    axes[index, 2].set_title(
        f"Reduction: {row.reduction_10:.2f}%",
        color="white"
    )


fig.suptitle(
    "RetinQ — Highest Cropping Reductions",
    fontsize=20,
    color="white",
    fontweight="bold"
)


output_file = OUTPUT_DIR / "cropping_validation.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

print("\nVisualization saved:", output_file)

print("\nCropping validation completed.")

plt.show()