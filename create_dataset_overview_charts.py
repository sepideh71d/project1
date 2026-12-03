import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
COLORS = {"B": "#4C78A8", "M": "#F58518"}
LABELS = {"B": "Benign", "M": "Malignant"}


def load_records():
    records = []
    with DATA_PATH.open(newline="") as data_file:
        for row_number, row in enumerate(csv.reader(data_file), start=1):
            if len(row) != 32:
                raise ValueError(
                    f"Row {row_number} has {len(row)} columns; expected 32"
                )
            diagnosis = row[1]
            if diagnosis not in LABELS:
                raise ValueError(
                    f"Unexpected diagnosis {diagnosis!r} in row {row_number}"
                )
            records.append(
                {
                    "diagnosis": diagnosis,
                    "radius_mean": float(row[2]),
                    "area_mean": float(row[5]),
                }
            )
    return records


def save_diagnosis_counts(records):
    counts = Counter(record["diagnosis"] for record in records)
    categories = ("B", "M")

    figure, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    bars = axis.bar(
        [LABELS[category] for category in categories],
        [counts[category] for category in categories],
        color=[COLORS[category] for category in categories],
    )
    axis.bar_label(bars, padding=3)
    axis.set(
        title="Diagnosis counts",
        xlabel="Diagnosis",
        ylabel="Number of records",
    )
    axis.set_ylim(0, max(counts.values()) * 1.12)
    figure.savefig(BASE_DIR / "diagnosis_counts.png", dpi=160)
    plt.close(figure)


def save_radius_distributions(records):
    bins = 20
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for diagnosis in ("B", "M"):
        values = [
            record["radius_mean"]
            for record in records
            if record["diagnosis"] == diagnosis
        ]
        axis.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=COLORS[diagnosis],
            label=f"{LABELS[diagnosis]} (n={len(values)})",
        )
    axis.set(
        title="Mean cell radius by diagnosis",
        xlabel="Mean cell radius",
        ylabel="Density (normalized)",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(BASE_DIR / "radius_mean_by_diagnosis.png", dpi=160)
    plt.close(figure)


def save_radius_area_scatter(records):
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for diagnosis in ("B", "M"):
        group = [
            record for record in records if record["diagnosis"] == diagnosis
        ]
        axis.scatter(
            [record["radius_mean"] for record in group],
            [record["area_mean"] for record in group],
            s=24,
            alpha=0.65,
            color=COLORS[diagnosis],
            label=LABELS[diagnosis],
            edgecolors="none",
        )
    axis.set(
        title="Mean cell radius and mean cell area",
        xlabel="Mean cell radius",
        ylabel="Mean cell area",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(BASE_DIR / "radius_vs_area_by_diagnosis.png", dpi=160)
    plt.close(figure)


def main():
    records = load_records()
    save_diagnosis_counts(records)
    save_radius_distributions(records)
    save_radius_area_scatter(records)
    print(f"Created three charts from {len(records)} records in {BASE_DIR}")


if __name__ == "__main__":
    main()
