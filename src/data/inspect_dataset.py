from pathlib import Path

import pandas as pd


# Find the project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Define the dataset directory
DATA_DIR = BASE_DIR / "data" / "raw" / "DeepDRiD"

# Find the training annotation files
training_files = sorted(
    DATA_DIR.rglob("regular-fundus-*training.csv")
)

# Verify that annotation files exist
if not training_files:
    raise FileNotFoundError("Training CSV files not found.")

# Inspect each training CSV
for file in training_files:

    print("\n" + "=" * 60)
    print("FILE:", file.name)
    print("=" * 60)

    df = pd.read_csv(file)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())