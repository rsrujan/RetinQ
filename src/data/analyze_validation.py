from pathlib import Path
import pandas as pd


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"


# Find validation annotations
files = list(
    DATA_DIR.rglob("regular-fundus-validation.csv")
)

if len(files) != 1:
    raise ValueError("Expected exactly one validation CSV.")


# Load dataset
df = pd.read_csv(files[0])


print("=" * 60)
print("RETINQ VALIDATION DATASET AUDIT")
print("=" * 60)


# Basic information
print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head().to_string(index=False))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("Unique patients:", df["patient_id"].nunique())

print("Unique images:", df["image_id"].nunique())

print("Duplicate image IDs:", df["image_id"].duplicated().sum())


# Patient distribution
images_per_patient = df.groupby("patient_id").size()

print("\nImages per patient:")
print(images_per_patient.value_counts().sort_index())


# Validate eye annotations
left = df["left_eye_DR_Level"]
right = df["right_eye_DR_Level"]

both_missing = left.isna() & right.isna()

both_present = left.notna() & right.notna()


# Identify eye from image ID
left_image = df["image_id"].str.fullmatch(
    r"\d+_l[1-4]", na=False
)

right_image = df["image_id"].str.fullmatch(
    r"\d+_r[1-4]", na=False
)


# Verify annotation consistency
valid_eye = (
    (left_image & left.notna() & right.isna()) |
    (right_image & right.notna() & left.isna())
)

invalid_rows = df.loc[~valid_eye].copy()

affected_patients = invalid_rows["patient_id"].unique()


print("\n" + "=" * 60)
print("ANNOTATION CONSISTENCY REPORT")
print("=" * 60)

print("\nBoth grades missing:", both_missing.sum())

print("Both grades present:", both_present.sum())

print("Consistent records:", valid_eye.sum())

print("Inconsistent records:", len(invalid_rows))

print("Affected patients:", affected_patients.tolist())

print(
    "Unknown image formats:",
    (~(left_image | right_image)).sum()
)


# Display inconsistent annotations
if not invalid_rows.empty:

    print("\nInconsistent records:")

    print(
        invalid_rows[
            [
                "patient_id",
                "image_id",
                "left_eye_DR_Level",
                "right_eye_DR_Level",
                "patient_DR_Level"
            ]
        ].to_string(index=False)
    )


# Check disease grade validity
grades = left.fillna(right)

invalid_grades = ~grades.isin([0, 1, 2, 3, 4])

print("\nInvalid disease grades:", invalid_grades.sum())


# Image quality distribution
print("\nOverall quality distribution:")

print(
    df["Overall quality"].value_counts().sort_index()
)


print("\nValidation dataset audit completed.")

# Validate annotations before exporting
if (
    not invalid_rows.empty
    or invalid_grades.any()
    or df["image_id"].duplicated().any()
    or df["patient_id"].isna().any()
    or not images_per_patient.eq(4).all()
):
    raise ValueError("Validation annotations require review.")


# Create eye-level target labels
df["dr_grade"] = grades.astype(int)


# Calculate class distribution
class_counts = (
    df["dr_grade"]
    .value_counts()
    .reindex(range(5), fill_value=0)
)

class_percentages = (class_counts / len(df)) * 100


print("\n" + "=" * 60)
print("VALIDATION CLASS DISTRIBUTION")
print("=" * 60)

print("\nClass counts:")
print(class_counts)

print("\nClass percentages:")
print(class_percentages.round(2))


# Create output directory
OUTPUT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Save validation annotations
output_file = OUTPUT_DIR / "validation.csv"

df.to_csv(output_file, index=False)


# Load training annotations
train_df = pd.read_csv(
    OUTPUT_DIR / "train_filtered.csv"
)


# Calculate training distribution
train_counts = (
    train_df["dr_grade"]
    .value_counts()
    .reindex(range(5), fill_value=0)
)


# Compare both datasets
comparison = pd.DataFrame({
    "Train_Count": train_counts,
    "Validation_Count": class_counts,
    "Train_Percent": (
        train_counts / len(train_df) * 100
    ),
    "Validation_Percent": class_percentages
})


comparison["Difference_pp"] = (
    comparison["Train_Percent"]
    - comparison["Validation_Percent"]
).abs()


print("\n" + "=" * 60)
print("TRAINING VS VALIDATION DISTRIBUTION")
print("=" * 60)

print(comparison.round(2).to_string())


print("\nValidation annotations saved:", output_file)

print("Total training images:", len(train_df))
print("Total validation images:", len(df))

print("Total images:", len(train_df) + len(df))