from pathlib import Path

import pandas as pd


# Locate the dataset
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"


# Locate training annotations
files = list(
    DATA_DIR.rglob("regular-fundus-training.csv")
)

if len(files) != 1:
    raise ValueError("Expected exactly one training CSV file.")


# Load the dataset
df = pd.read_csv(files[0])


# Basic dataset statistics
print("=" * 50)
print("RETINQ TRAINING DATA ANALYSIS")
print("=" * 50)

print("\nTotal records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Unique images:", df["image_id"].nunique())


# Count images belonging to each patient
images_per_patient = df.groupby("patient_id").size()

print("\nImages per patient distribution:")
print(images_per_patient.value_counts().sort_index())


# Check eye-level annotations
left = df["left_eye_DR_Level"]
right = df["right_eye_DR_Level"]

both_missing = left.isna() & right.isna()
both_present = left.notna() & right.notna()

print("\nBoth eye grades missing:", both_missing.sum())
print("Both eye grades present:", both_present.sum())


# Validate annotations
if both_missing.any() or both_present.any():
    raise ValueError("Unexpected eye-level annotations.")


# Verify eye labels match image IDs
# Verify eye labels match image IDs
left_image = df["image_id"].str.fullmatch(
    r"\d+_l[1-4]", na=False
)

right_image = df["image_id"].str.fullmatch(
    r"\d+_r[1-4]", na=False
)

valid_eye = (
    (left_image & left.notna()) |
    (right_image & right.notna())
)

# Identify inconsistent annotations
invalid_rows = df.loc[~valid_eye].copy()

affected_patients = invalid_rows["patient_id"].unique()

print("\n" + "=" * 60)
print("ANNOTATION VALIDATION REPORT")
print("=" * 60)

print("\nTotal records:", len(df))
print("Consistent records:", valid_eye.sum())
print("Inconsistent records:", len(invalid_rows))

print(
    "Mismatch percentage:",
    round(len(invalid_rows) / len(df) * 100, 2),
    "%"
)

print("\nAffected patients:", affected_patients.tolist())

# Inspect all images of affected patients
affected_records = df[
    df["patient_id"].isin(affected_patients)
].copy()

affected_records["annotation_consistent"] = valid_eye.loc[
    affected_records.index
]

print("\nAffected patient records:")

print(
    affected_records[
        [
            "patient_id",
            "image_id",
            "left_eye_DR_Level",
            "right_eye_DR_Level",
            "patient_DR_Level",
            "annotation_consistent"
        ]
    ].sort_values(
        ["patient_id", "image_id"]
    ).to_string(index=False)
)

# Check unexpected naming patterns
unknown_format = ~(left_image | right_image)

print("\nUnknown image formats:", unknown_format.sum())

print(
    "Left images with missing left grade:",
    (left_image & left.isna()).sum()
)

print(
    "Right images with missing right grade:",
    (right_image & right.isna()).sum()
)

# Stop if completely unknown image formats are found
if unknown_format.any():
    raise ValueError("Unknown image ID formats detected.")


# Create a directory for generated annotations
OUTPUT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Preserve affected patient records for investigation
affected_records.to_csv(
    OUTPUT_DIR / "excluded_training_records.csv",
    index=False
)


# Store original dataset size
original_count = len(df)


# Exclude patients with inconsistent annotations
df = df.loc[
    ~df["patient_id"].isin(affected_patients)
].copy()


# Reset the DataFrame index
df = df.reset_index(drop=True)


# Refresh eye-level columns after filtering
left = df["left_eye_DR_Level"]
right = df["right_eye_DR_Level"]


# Verify all remaining patients have four images
if not df.groupby("patient_id").size().eq(4).all():
    raise ValueError("Incomplete patient groups detected.")


# Verify unique image IDs
if df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs detected.")


print("\n" + "=" * 60)
print("FILTERED TRAINING DATASET")
print("=" * 60)

print("\nOriginal records:", original_count)
print("Excluded records:", original_count - len(df))
print("Remaining records:", len(df))
print("Remaining patients:", df["patient_id"].nunique())

print(
    "Data retained:",
    round(len(df) / original_count * 100, 2),
    "%"
)

# Create target column
df["dr_grade"] = left.fillna(right)


# Validate disease grades
if not df["dr_grade"].isin([0, 1, 2, 3, 4]).all():
    raise ValueError("Invalid disease grade detected.")

df["dr_grade"] = df["dr_grade"].astype(int)


# Calculate class distribution
class_counts = df["dr_grade"].value_counts().sort_index()

class_percentages = (
    df["dr_grade"]
    .value_counts(normalize=True)
    .sort_index() * 100
)


print("\nDisease grade distribution:")
print(class_counts)

print("\nDisease grade percentages:")
print(class_percentages.round(2))


# Inspect image quality annotations
print("\nOverall quality distribution:")
print(df["Overall quality"].value_counts().sort_index())


# Display generated labels
print("\nSample image labels:")

print(
    df[["patient_id", "image_id", "dr_grade"]]
    .head(12)
    .to_string(index=False)
)

# Save filtered training annotations
output_file = OUTPUT_DIR / "train_filtered.csv"

df.to_csv(output_file, index=False)


# Calculate imbalance ratio
if len(class_counts) != 5:
    raise ValueError("One or more disease classes are missing.")

imbalance_ratio = class_counts.max() / class_counts.min()


print("\n" + "=" * 60)
print("FINAL TRAINING SUMMARY")
print("=" * 60)

print("\nSaved annotations:", output_file)

print("Total training images:", len(df))

print("Number of classes:", df["dr_grade"].nunique())

print("Most frequent class:", class_counts.idxmax())

print("Least frequent class:", class_counts.idxmin())

print("Imbalance ratio:", round(imbalance_ratio, 2))

print("\nTraining label analysis completed successfully.")