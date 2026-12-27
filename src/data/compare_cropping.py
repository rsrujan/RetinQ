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


# Load suspicious cropping records
df = pd.read_csv(
    SPLIT_DIR / "cropping_review.csv"
)

if df.empty:
    raise ValueError("No images require review.")


# Locate original training images
image_paths = defaultdict(set)

for folder in DATA_DIR.rglob("regular-fundus-training"):

    if folder.is_dir():

        for path in folder.rglob("*.jpg"):

            image_paths[path.stem].add(path)


# Detect and visualize crop boundaries
def draw_crop_bounds(rgb, threshold, margin=10):

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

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
        raise ValueError("No contour detected.")

    largest = max(
        contours,
        key=cv2.contourArea
    )

    x, y, w, h = cv2.boundingRect(largest)

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)

    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)

    marked = rgb.copy()

    cv2.rectangle(
        marked,
        (x1, y1),
        (x2 - 1, y2 - 1),
        (0, 255, 0),
        7
    )

    return marked


# Create visualization
fig, axes = plt.subplots(
    len(df),
    3,
    figsize=(15, 4 * len(df)),
    facecolor="#0F172A",
    layout="constrained",
    squeeze=False
)


for index, row in enumerate(
    df.itertuples(index=False)
):

    paths = image_paths.get(row.image_id, set())

    if len(paths) != 1:
        raise ValueError(
            f"Missing or ambiguous image: {row.image_id}"
        )

    image_path = next(iter(paths))

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image.")

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # Compare thresholds
    threshold_5 = draw_crop_bounds(rgb, 5)

    threshold_10 = draw_crop_bounds(rgb, 10)


    # Display images
    images = [rgb, threshold_5, threshold_10]

    titles = [
        f"Original: {row.image_id}",
        f"Threshold 5 | {row.reduction_5:.2f}%",
        f"Threshold 10 | {row.reduction_10:.2f}%"
    ]


    for column, (view, title) in enumerate(
        zip(images, titles)
    ):

        ax = axes[index, column]

        ax.imshow(view)

        ax.set_title(
            title,
            color="white",
            fontsize=13
        )

        ax.axis("off")


    print(
        f"Image: {row.image_id} | "
        f"Threshold 5: {row.reduction_5:.2f}% | "
        f"Threshold 10: {row.reduction_10:.2f}%"
    )


fig.suptitle(
    "RetinQ — Cropping Threshold Investigation",
    fontsize=20,
    color="white",
    fontweight="bold"
)


output_file = OUTPUT_DIR / "cropping_comparison.png"

fig.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)


print("\nVisualization saved:", output_file)

plt.show()