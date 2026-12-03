import csv
import math
from pathlib import Path
from statistics import mean, median, variance

import matplotlib.pyplot as plt
import streamlit as st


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
DATA_PATH = Path(__file__).resolve().parent / "data.csv"
DIAGNOSIS_LABELS = {"B": "Benign", "M": "Malignant"}
COLORS = {"B": "#4C78A8", "M": "#F58518"}
MEASUREMENT_SUFFIX_LABELS = {"mean": "Mean", "se": "SE", "worst": "Worst"}

st.set_page_config(page_title="Cell Measurement Explorer")

st.html(
    """
    <style>
    @keyframes dashboard-welcome-background {
        0% {
            background-position: 0% 50%, 100% 25%, 30% 100%, 0% 50%;
        }
        50% {
            background-position: 100% 50%, 15% 75%, 90% 0%, 100% 50%;
        }
        100% {
            background-position: 0% 50%, 100% 25%, 30% 100%, 0% 50%;
        }
    }
    [data-testid="stAppViewContainer"] {
        background-color: #fff0f6;
        background-image:
            radial-gradient(ellipse at center, rgba(255, 255, 255, 0.8), transparent 68%),
            radial-gradient(ellipse at center, rgba(255, 255, 255, 0.65), transparent 70%),
            radial-gradient(ellipse at center, rgba(244, 114, 182, 0.16), transparent 72%),
            linear-gradient(
                120deg,
                #fce7f3,
                #fff1f7,
                #fdf2f8,
                #fce4ec
        );
        background-size: 140% 140%, 160% 160%, 170% 170%, 300% 300%;
        animation: dashboard-welcome-background 28s ease-in-out infinite;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    @media (prefers-reduced-motion: reduce) {
        [data-testid="stAppViewContainer"] {
            animation: none;
            background-size: 100% 100%;
        }
    }
    </style>
    """
)


@st.cache_data
def load_data():
    records = []
    with DATA_PATH.open(newline="") as data_file:
        for row_number, row in enumerate(csv.reader(data_file), start=1):
            if len(row) != len(COLUMNS):
                raise ValueError(
                    f"Row {row_number} has {len(row)} columns; expected {len(COLUMNS)}"
                )
            diagnosis = row[COLUMNS.index("diagnosis")]
            if diagnosis not in DIAGNOSIS_LABELS:
                raise ValueError(
                    f"Unexpected diagnosis {diagnosis!r} in row {row_number}"
                )
            record = {"diagnosis": diagnosis}
            record.update(
                {
                    column: float(row[column_index])
                    for column_index, column in enumerate(COLUMNS[2:], start=2)
                }
            )
            records.append(record)
    return records


def hedges_g_and_interval(malignant, benign):
    degrees_of_freedom = len(malignant) + len(benign) - 2
    pooled_sd = math.sqrt(
        (
            (len(malignant) - 1) * variance(malignant)
            + (len(benign) - 1) * variance(benign)
        )
        / degrees_of_freedom
    )
    if pooled_sd == 0:
        raise ValueError("Cannot calculate a standardized difference for zero variance")

    correction = 1 - 3 / (4 * degrees_of_freedom - 1)
    effect = correction * (mean(malignant) - mean(benign)) / pooled_sd
    standard_error = math.sqrt(
        (len(malignant) + len(benign)) / (len(malignant) * len(benign))
        + effect**2 / (2 * degrees_of_freedom)
    )
    return effect, effect - 1.96 * standard_error, effect + 1.96 * standard_error


def measurement_label(column):
    feature, suffix = column.rsplit("_", 1)
    return f"{MEASUREMENT_SUFFIX_LABELS[suffix]} {feature.replace('_', ' ')}"


st.title("Cell Measurement Explorer")
st.write(
    "This dataset contains cell measurements from 569 samples. "
    "**Benign (B)** means non-cancerous, and **malignant (M)** means cancerous. "
    "The charts show how two measurements vary across those samples."
)

if not st.session_state.get("opening_sparkles_v2_shown", False):
    st.session_state["opening_sparkles_v2_shown"] = True
    st.html(
        """
        <style>
        @keyframes dashboard-sparkle {
            0%, 100% { opacity: 0; transform: scale(0.25) rotate(0deg); }
            10% { opacity: 0.95; transform: scale(1.25) rotate(45deg); }
            25%, 75% { opacity: 0.75; transform: scale(1) rotate(90deg); }
            90% { opacity: 0.9; transform: scale(1.15) rotate(135deg); }
        }
        .dashboard-sparkle-layer {
            position: fixed;
            inset: 0;
            overflow: hidden;
            pointer-events: none;
            z-index: 1000;
        }
        .dashboard-sparkle {
            position: absolute;
            left: var(--sparkle-left);
            top: var(--sparkle-top);
            color: #e6b84a;
            font-size: 2.25rem;
            animation: dashboard-sparkle 10s ease-in-out var(--sparkle-delay) both;
        }
        @media (prefers-reduced-motion: reduce) {
            .dashboard-sparkle { animation: none; opacity: 0; }
        }
        </style>
        <div class="dashboard-sparkle-layer" aria-hidden="true">
            <span class="dashboard-sparkle" style="--sparkle-left: 12%; --sparkle-top: 20%; --sparkle-delay: 0s;">✦</span>
            <span class="dashboard-sparkle" style="--sparkle-left: 29%; --sparkle-top: 68%; --sparkle-delay: 0.2s;">✦</span>
            <span class="dashboard-sparkle" style="--sparkle-left: 47%; --sparkle-top: 14%; --sparkle-delay: 0.35s;">✦</span>
            <span class="dashboard-sparkle" style="--sparkle-left: 68%; --sparkle-top: 76%; --sparkle-delay: 0.1s;">✦</span>
            <span class="dashboard-sparkle" style="--sparkle-left: 84%; --sparkle-top: 32%; --sparkle-delay: 0.45s;">✦</span>
            <span class="dashboard-sparkle" style="--sparkle-left: 92%; --sparkle-top: 62%; --sparkle-delay: 0.25s;">✦</span>
        </div>
        """
    )

records = load_data()
st.subheader("Choose which samples to view")
diagnosis_filter = st.selectbox(
    "Diagnosis group",
    options=("Both diagnoses", "Benign (B)", "Malignant (M)"),
    help="Choose one group to focus on, or compare both groups together.",
)
selected_code = {
    "Benign (B)": "B",
    "Malignant (M)": "M",
}.get(diagnosis_filter)
minimum_radius = min(record["radius_mean"] for record in records)
maximum_radius = max(record["radius_mean"] for record in records)
radius_slider_min = math.floor(minimum_radius * 10) / 10
radius_slider_max = math.ceil(maximum_radius * 10) / 10
radius_range = st.slider(
    "Mean radius range",
    min_value=radius_slider_min,
    max_value=radius_slider_max,
    value=(radius_slider_min, radius_slider_max),
    step=0.1,
    format="%.1f",
    help="Keep only samples whose mean radius falls within this range.",
)
filtered_records = [
    record
    for record in records
    if (selected_code is None or record["diagnosis"] == selected_code)
    and radius_range[0] <= record["radius_mean"] <= radius_range[1]
]

if not filtered_records:
    st.warning("No samples match these filters. Widen the radius range to continue.")
    st.stop()

st.subheader("Quick summary")
metric_columns = st.columns(3)
metric_columns[0].metric(
    "Samples shown",
    len(filtered_records),
    help="Number of samples remaining after both filters.",
)
metric_columns[1].metric(
    "Typical mean radius (median)",
    f"{median(record['radius_mean'] for record in filtered_records):.2f}",
    help="The median is the middle sample value: half are lower and half are higher.",
)
metric_columns[2].metric(
    "Average mean area",
    f"{mean(record['area_mean'] for record in filtered_records):.1f}",
    help="The average of the mean-area measurements for the selected samples.",
)

st.subheader("1. How mean-radius values are distributed")
st.caption(
    "Each line shows the proportion of samples in each radius range. "
    "The shared ranges make the two diagnosis groups easier to compare."
)
figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
bin_edges = [
    radius_slider_min
    + (radius_slider_max - radius_slider_min) * index / 20
    for index in range(21)
]
for code in ("B", "M"):
    values = [
        record["radius_mean"]
        for record in filtered_records
        if record["diagnosis"] == code
    ]
    if values:
        axis.hist(
            values,
            bins=bin_edges,
            weights=[1 / len(values)] * len(values),
            histtype="step",
            linewidth=2,
            color=COLORS[code],
            label=f"{DIAGNOSIS_LABELS[code]} (n={len(values)})",
        )
axis.set(
    xlabel="Mean radius for each sample",
    ylabel="Share of samples in each radius range",
)
axis.legend(title="Diagnosis group")
axis.grid(axis="y", alpha=0.25)
st.pyplot(figure)
plt.close(figure)

st.subheader("2. Explore the relationship between two measurements")
variable_columns = st.columns(2)
x_variable = variable_columns[0].selectbox(
    "Horizontal axis",
    options=COLUMNS[2:],
    index=COLUMNS.index("radius_mean") - 2,
    format_func=measurement_label,
)
y_variable = variable_columns[1].selectbox(
    "Vertical axis",
    options=COLUMNS[2:],
    index=COLUMNS.index("area_mean") - 2,
    format_func=measurement_label,
)
st.caption(
    "Each dot is one sample. Dots farther right or higher have larger values; "
    "the color shows the diagnosis group. The diagnosis and mean-radius filters "
    "above still apply."
)
if x_variable == y_variable:
    st.info("Choose two different measurements to see how they relate.")
else:
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for code in ("B", "M"):
        group = [
            record for record in filtered_records if record["diagnosis"] == code
        ]
        if group:
            axis.scatter(
                [record[x_variable] for record in group],
                [record[y_variable] for record in group],
                s=24,
                alpha=0.65,
                color=COLORS[code],
                label=DIAGNOSIS_LABELS[code],
                edgecolors="none",
            )
    axis.set(
        xlabel=measurement_label(x_variable),
        ylabel=measurement_label(y_variable),
    )
    axis.legend(title="Diagnosis group")
    axis.grid(alpha=0.25)
    st.pyplot(figure)
    plt.close(figure)

st.subheader("3. Which measurements differ between diagnosis groups?")
st.caption(
    "Each point shows the standardized difference (Hedges' g): positive means "
    "higher in malignant samples, negative means higher in benign samples. "
    "The bars are approximate 95% confidence intervals. This overall comparison "
    "uses all samples, regardless of the filters above, so both groups are included."
)
effects = []
for column in COLUMNS[2:]:
    malignant = [
        record[column] for record in records if record["diagnosis"] == "M"
    ]
    benign = [record[column] for record in records if record["diagnosis"] == "B"]
    effect, lower, upper = hedges_g_and_interval(malignant, benign)
    effects.append((column, effect, lower, upper))

effects.sort(key=lambda result: result[1])
positions = range(len(effects))
estimates = [effect for _, effect, _, _ in effects]
lower_errors = [effect - lower for _, effect, lower, _ in effects]
upper_errors = [upper - effect for _, effect, _, upper in effects]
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
axis.set_yticks(
    positions,
    [column.replace("_", " ") for column, *_ in effects],
)
axis.set(
    xlabel="Hedges' g (malignant minus benign, pooled SD units)",
    ylabel="Measurement",
)
axis.grid(axis="x", alpha=0.25)
st.pyplot(figure)
plt.close(figure)

st.info(
    "Use these charts to explore patterns, not to diagnose an individual. "
    "A pattern in this dataset does not by itself prove a cause."
)
