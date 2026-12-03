import csv
from pathlib import Path

import matplotlib.pyplot as plt


FEATURES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]
COLUMNS = ["id", "diagnosis"] + [
    f"{feature}_{suffix}"
    for suffix in ("mean", "se", "worst")
    for feature in FEATURES
]
COLUMN = "radius_mean"
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
OUTPUT_PATH = BASE_DIR / "radius_mean_histogram.png"


def main():
    column_index = COLUMNS.index(COLUMN)
    values = []

    with DATA_PATH.open(newline="") as data_file:
        for row_number, row in enumerate(csv.reader(data_file), start=1):
            if len(row) != len(COLUMNS):
                raise ValueError(
                    f"Row {row_number} has {len(row)} columns; expected {len(COLUMNS)}"
                )
            values.append(float(row[column_index]))

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    axis.hist(values, bins=20, color="#4C78A8", edgecolor="white")
    axis.set(
        title="Distribution of radius_mean",
        xlabel="Mean cell radius",
        ylabel="Number of records",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(OUTPUT_PATH, dpi=160)
    plt.close(figure)
    print(f"Saved histogram to {OUTPUT_PATH}")
    print(f"Plotted {len(values)} rows.")


if __name__ == "__main__":
    main()
