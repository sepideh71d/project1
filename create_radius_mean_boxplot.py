import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
OUTPUT_PATH = BASE_DIR / "radius_mean_by_diagnosis_boxplot.png"


def main():
    values_by_diagnosis = {"B": [], "M": []}
    with DATA_PATH.open(newline="") as data_file:
        for row_number, row in enumerate(csv.reader(data_file), start=1):
            if len(row) != 32:
                raise ValueError(
                    f"Row {row_number} has {len(row)} columns; expected 32"
                )
            if row[1] not in values_by_diagnosis:
                raise ValueError(
                    f"Unexpected diagnosis {row[1]!r} in row {row_number}"
                )
            values_by_diagnosis[row[1]].append(float(row[2]))

    categories = ("B", "M")
    labels = [
        f"{name} (n={len(values_by_diagnosis[code])})"
        for code, name in (("B", "Benign"), ("M", "Malignant"))
    ]
    figure, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    colors = ("#4C78A8", "#F58518")
    jitter = random.Random(0)
    for position, (code, color) in enumerate(zip(categories, colors), start=1):
        values = values_by_diagnosis[code]
        axis.scatter(
            [
                position + jitter.uniform(-0.08, 0.08)
                for _ in values
            ],
            values,
            s=10,
            alpha=0.12,
            color=color,
            edgecolors="none",
            zorder=1,
        )
    boxes = axis.boxplot(
        [values_by_diagnosis[code] for code in categories],
        tick_labels=labels,
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.5},
        zorder=2,
    )
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    axis.set(
        title="Mean cell radius by diagnosis",
        xlabel="Diagnosis",
        ylabel="Mean cell radius",
    )
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(OUTPUT_PATH, dpi=160, facecolor="white", transparent=False)
    plt.close(figure)
    print(f"Saved box plot to {OUTPUT_PATH}")
    print(
        "Plotted "
        f"{len(values_by_diagnosis['B'])} benign and "
        f"{len(values_by_diagnosis['M'])} malignant records."
    )


if __name__ == "__main__":
    main()
