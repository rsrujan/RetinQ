"""Audit retinal image cropping across the training dataset."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import pandas as pd

from src.data.retina_crop import decide_crop, area


def main(root: Path):

    print("=" * 60)
    print("RETINQ RETINAL CROPPING AUDIT")
    print("=" * 60)

    splits = root / "data" / "splits"

    # Load training annotations
    df = pd.read_csv(
        splits / "train_filtered.csv"
    )

    # Load previous cropping report
    old = pd.read_csv(
        splits / "cropping_report.csv"
    ).set_index("image_id")

    # Check for duplicate image IDs
    if not old.index.is_unique:
        raise ValueError(
            "Duplicate image IDs found in cropping report."
        )

    # Load previously flagged images
    flagged = set(
        pd.read_csv(
            splits / "cropping_review.csv"
        )["image_id"]
    )

    # Validate training image IDs
    if (
        df.empty
        or df["image_id"].duplicated().any()
        or set(df["image_id"]) != set(old.index)
    ):
        raise ValueError(
            "Training IDs and previous crop audit disagree."
        )

    # Validate previously flagged image IDs
    if not flagged.issubset(set(df["image_id"])):
        raise ValueError(
            "Previous review contains unknown IDs."
        )

    # Locate training images
    paths = defaultdict(set)

    dataset_root = root / "data" / "raw" / "DeepDRiD"

    for folder in dataset_root.rglob(
        "regular-fundus-training"
    ):
        for path in folder.rglob("*.jpg"):
            paths[path.stem].add(path)

    rows = []

    print(f"\nTotal training images: {len(df)}")
    print("\nProcessing images...\n")

    # Process each training image
    for i, row in enumerate(
        df.itertuples(index=False), 1
    ):
        key = row.image_id

        if len(paths[key]) != 1:
            raise ValueError(
                f"Expected one training image for {key}"
            )

        image_path = next(iter(paths[key]))

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unreadable file for {key}"
            )

        h, w = image.shape[:2]

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Apply cropping decision
        result = decide_crop(rgb)

        values = asdict(result)

        # Compare against previous cropping experiments
        for col in ("reduction_5", "reduction_10"):

            value = values[col]

            if (
                value is None
                or abs(value - old.at[key, col]) > 0.0001
            ):
                raise ValueError(
                    f"Previous {col} differs for {key}. "
                    "Check input and margin."
                )

        # Determine whether full image was retained
        full = result.bounds == (0, 0, w, h)

        # Calculate percentage of area removed
        removed_pct = 100 * (
            1 - area(result.bounds) / (w * h)
        )

        # Store audit results
        rows.append(
            {
                "image_id": key,
                "grade": row.dr_grade,
                "prior_flag": key in flagged,
                "kept_full": full,
                "removed_pct": removed_pct,
                **values,
            }
        )

        # Display progress
        if i % 100 == 0 or i == len(df):
            print(f"Processed {i}/{len(df)}")

    # Create audit report
    report = pd.DataFrame(rows)

    dest = splits / "crop_policy_audit.csv"

    report.to_csv(dest, index=False)

    # Check previously flagged images
    kept = report.loc[
        report["prior_flag"],
        "kept_full"
    ].sum()

    additional_review = report.loc[
        ~report["prior_flag"],
        "reason"
    ].str.startswith("review_").sum()

    # Display final summary
    print("\n" + "=" * 60)
    print("FINAL CROPPING AUDIT REPORT")
    print("=" * 60)

    print("\nImages checked:", len(report))

    print("\nCropping decisions:")
    print(report["reason"].value_counts().to_string())

    print(
        f"\nPreviously flagged kept in full: "
        f"{kept}/{len(flagged)}"
    )

    print(
        "Additional review cases:",
        additional_review
    )

    print("\nGrade-wise cropping statistics:")

    print(
        report.groupby("grade")["removed_pct"]
        .agg(["count", "mean", "max"])
        .round(2)
    )

    print("\nReport saved:", dest)

    # Final safety check
    if kept != len(flagged):
        raise RuntimeError(
            "A previous review image was cropped. "
            "Inspect the report."
        )

    print("\nCropping audit completed successfully.")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2])