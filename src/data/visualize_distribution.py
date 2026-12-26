from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Locate project directories
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "splits" / "train_filtered.csv"

FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Verify the dataset exists
if not DATA_FILE.is_file():
    raise FileNotFoundError("Filtered training CSV not found.")


# Load the dataset
df = pd.read_csv(DATA_FILE)


# Define disease classes
class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}


# Validate labels
if df.empty or not df["dr_grade"].isin(class_names).all():
    raise ValueError("Missing or invalid disease grades.")


# Calculate class distribution
counts = (
    df["dr_grade"]
    .value_counts()
    .reindex(range(5), fill_value=0)
)

percentages = (counts / len(df)) * 100


# Define visualization style
sns.set_theme(style="whitegrid")

colors = [
    "#16A34A",
    "#2563EB",
    "#EAB308",
    "#F97316",
    "#DC2626"
]


# Create figure
fig, ax = plt.subplots(figsize=(12, 7))


# Create bar chart
bars = ax.bar(
    class_names.values(),
    counts.values,
    color=colors,
    width=0.65
)


# Add values above each bar
for bar, count, percentage in zip(
    bars, counts, percentages
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 10,
        f"{count}\n({percentage:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )


# Set chart title and labels
ax.set_title(
    "RetinQ — Training Class Distribution",
    fontsize=18,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Diabetic Retinopathy Severity",
    fontsize=13,
    labelpad=12
)

ax.set_ylabel(
    "Number of Images",
    fontsize=13
)


# Improve chart appearance
ax.set_ylim(0, counts.max() * 1.25)

ax.grid(axis="x", visible=False)

sns.despine()


# Add dataset information
fig.text(
    0.5,
    0.02,
    f"DeepDRiD | Training images: {len(df)} | "
    f"Patients: {df['patient_id'].nunique()}",
    ha="center",
    fontsize=11,
    color="#475569"
)


# Adjust layout
plt.tight_layout(rect=[0, 0.05, 1, 1])


# Save the visualization
output_file = FIGURE_DIR / "class_distribution.png"

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)


print("Visualization saved successfully.")
print("Location:", output_file)


# Display the visualization
plt.show()