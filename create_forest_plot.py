import csv
import math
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
SUFFIXES = ("mean", "se", "worst")
COLUMNS = ["id", "diagnosis"] + [
    f"{feature}_{suffix}"
    for suffix in SUFFIXES
    for feature in FEATURES
]
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
OUTPUT_PATH = BASE_DIR / "measurement_forest_plot.png"


def mean_and_variance(values):
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, variance


def hedges_g_and_interval(malignant, benign):
    malignant_mean, malignant_variance = mean_and_variance(malignant)
    benign_mean, benign_variance = mean_and_variance(benign)
    degrees_of_freedom = len(malignant) + len(benign) - 2
    pooled_sd = math.sqrt(
        (
            (len(malignant) - 1) * malignant_variance
            + (len(benign) - 1) * benign_variance
        )
        / degrees_of_freedom
    )
    if pooled_sd == 0:
        raise ValueError("Cannot calculate a standardized difference for zero variance")

    cohen_d = (malignant_mean - benign_mean) / pooled_sd
    correction = 1 - 3 / (4 * degrees_of_freedom - 1)
    hedges_g = correction * cohen_d
    standard_error = math.sqrt(
        (len(malignant) + len(benign)) / (len(malignant) * len(benign))
        + hedges_g**2 / (2 * degrees_of_freedom)
    )
    return hedges_g, hedges_g - 1.96 * standard_error, hedges_g + 1.96 * standard_error


def load_records():
    records = []
    with DATA_PATH.open(newline="") as data_file:
        for row_number, row in enumerate(csv.reader(data_file), start=1):
            if len(row) != len(COLUMNS):
                raise ValueError(
                    f"Row {row_number} has {len(row)} columns; expected {len(COLUMNS)}"
                )
            if row[1] not in {"B", "M"}:
                raise ValueError(
                    f"Unexpected diagnosis {row[1]!r} in row {row_number}"
                )
            records.append(row)
    return records


def main():
    records = load_records()
    effects = []
    for column_index, column in enumerate(COLUMNS[2:], start=2):
        malignant = [
            float(row[column_index]) for row in records if row[1] == "M"
        ]
        benign = [float(row[column_index]) for row in records if row[1] == "B"]
        effect, lower, upper = hedges_g_and_interval(malignant, benign)
        effects.append((column, effect, lower, upper))

    effects.sort(key=lambda result: result[1])
    labels = [column.replace("_", " ") for column, *_ in effects]
    estimates = [effect for _, effect, _, _ in effects]
    lower_errors = [effect - lower for _, effect, lower, _ in effects]
    upper_errors = [upper - effect for _, effect, _, upper in effects]
    positions = range(len(effects))

    figure, axis = plt.subplots(figsize=(10, 12), layout="constrained")
    axis.errorbar(
        estimates,
        positions,
        xerr=[lower_errors, upper_errors],
        fmt="o",
        markersize=5,
        color="#4C78A8",
        ecolor="#777777",
        capsize=2,
    )
    axis.axvline(0, color="#D62728", linestyle="--", linewidth=1)
    axis.set_yticks(positions, labels)
    axis.set(
        title="Measurement differences by diagnosis",
        xlabel="Hedges' g (malignant minus benign, pooled SD units)",
        ylabel="Measurement",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.savefig(OUTPUT_PATH, dpi=160)
    plt.close(figure)
    print(f"Saved forest plot to {OUTPUT_PATH}")
    print(f"Compared {len(effects)} measurements across {len(records)} records.")


if __name__ == "__main__":
    main()
