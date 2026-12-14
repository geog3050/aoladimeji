
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


# ============================================================
# 1. FILE PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_DIR / "outputs" / "tables"
    / "cross_threshold_scenarios.csv"
)

OUTPUT_DIR = PROJECT_DIR / "outputs" / "report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"File not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Optimization_Radius_km",
    "Evaluation_Radius_km",
    "Requested_Additional_Stations",
    "Coverage_Pct"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

    df[column] = pd.to_numeric(df[column], errors="raise")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values in scenario results.")

if not df["Coverage_Pct"].between(0, 100).all():
    raise ValueError("Invalid population coverage values.")

# Confirm complete coverage at 10 km
ten_km = df[df["Evaluation_Radius_km"] == 10]

if (
    len(ten_km) != 8
    or not ten_km["Coverage_Pct"].round(6).eq(100).all()
):
    raise ValueError("Unexpected 10 km coverage results.")


# ============================================================
# 3. FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "svg.fonttype": "none"
})

fig, ax = plt.subplots(figsize=(7.5, 4.0))

# Colours represent optimization thresholds
colors = {
    3: "#D97706",
    5: "#007F83"
}

# Markers represent optimization thresholds
markers = {
    3: "s",
    5: "o"
}

# Line styles represent evaluation thresholds
line_styles = {
    3: "--",
    5: "-"
}

# Store final coverage values
final_coverage = {}


# ============================================================
# 4. PLOT CROSS-THRESHOLD RESULTS
# ============================================================

for optimization_radius in [3, 5]:

    for evaluation_radius in [3, 5]:

        subset = df[
            (df["Optimization_Radius_km"] == optimization_radius)
            & (df["Evaluation_Radius_km"] == evaluation_radius)
        ].sort_values("Requested_Additional_Stations")

        if subset["Requested_Additional_Stations"].tolist() != [
            0, 1, 2, 3
        ]:
            raise ValueError(
                f"Incomplete scenario results for "
                f"{optimization_radius} km optimization and "
                f"{evaluation_radius} km evaluation."
            )

        ax.plot(
            subset["Requested_Additional_Stations"],
            subset["Coverage_Pct"],
            color=colors[optimization_radius],
            linestyle=line_styles[evaluation_radius],
            marker=markers[optimization_radius],
            linewidth=2,
            markersize=6
        )

        final_coverage[
            (optimization_radius, evaluation_radius)
        ] = subset["Coverage_Pct"].iloc[-1]


# ============================================================
# 5. FORMAT AXES
# ============================================================

ax.set_xlabel(
    "Additional charging stations",
    labelpad=7
)

ax.set_ylabel(
    "Residential population coverage (%)",
    labelpad=7
)

ax.set_xticks([0, 1, 2, 3])
ax.set_xlim(-0.08, 3.48)

ax.set_ylim(75, 105)
ax.set_yticks([75, 80, 85, 90, 95, 100])

ax.yaxis.set_major_formatter(
    PercentFormatter(100, decimals=0)
)

ax.grid(
    axis="y",
    color="#D9D9D9",
    linewidth=0.7,
    alpha=0.6
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_color("#555555")
ax.spines["bottom"].set_color("#555555")


# ============================================================
# 6. FINAL COVERAGE LABELS
# ============================================================

label_offsets = {
    (3, 3): (8, 5),
    (5, 3): (8, -10),
    (3, 5): (8, -12),
    (5, 5): (8, 6)
}

for key, coverage in final_coverage.items():

    optimization_radius, evaluation_radius = key

    if abs(coverage - 100) < 0.000001:
        label = "100%"
    else:
        label = f"{coverage:.2f}%"

    ax.annotate(
        label,
        xy=(3, coverage),
        xytext=label_offsets[key],
        textcoords="offset points",
        color=colors[optimization_radius],
        fontsize=10,
        ha="left",
        va="center"
    )


# ============================================================
# 7. CREATE EXPLICIT LEGEND
# ============================================================

legend_items = [

    Line2D(
        [0], [0],
        color=colors[3],
        linestyle="--",
        marker="s",
        linewidth=2,
        markersize=6,
        label="3 km optimization, 3 km evaluation"
    ),

    Line2D(
        [0], [0],
        color=colors[5],
        linestyle="--",
        marker="o",
        linewidth=2,
        markersize=6,
        label="5 km optimization, 3 km evaluation"
    ),

    Line2D(
        [0], [0],
        color=colors[3],
        linestyle="-",
        marker="s",
        linewidth=2,
        markersize=6,
        label="3 km optimization, 5 km evaluation"
    ),

    Line2D(
        [0], [0],
        color=colors[5],
        linestyle="-",
        marker="o",
        linewidth=2,
        markersize=6,
        label="5 km optimization, 5 km evaluation"
    )
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    ncol=2,
    fontsize=10,
    frameon=False,
    columnspacing=1.5,
    handlelength=2.8,
    handletextpad=0.7,
    labelspacing=0.8,
    bbox_to_anchor=(0.5, 0.02),
    bbox_transform=fig.transFigure
)


# ============================================================
# 8. ADJUST FIGURE LAYOUT
# ============================================================

# Reserve sufficient space below the x-axis for the legend
fig.subplots_adjust(
    left=0.13,
    right=0.96,
    top=0.96,
    bottom=0.35
)


# ============================================================
# 9. EXPORT PUBLICATION-QUALITY FIGURES
# ============================================================

for extension in ["svg", "pdf", "png"]:

    output_file = OUTPUT_DIR / f"figure_7.{extension}"

    fig.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white"
    )

    print(f"Saved: {output_file}")

plt.close(fig)

print("\nCross-threshold figure completed successfully.")
