
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import MultipleLocator, FormatStrFormatter


# ==================================================
# 1. File paths and settings
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "outputs" / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_FILE = PROCESSED_DIR / "scenario_accessibility.gpkg"

POPULATION_FIELD = "Estimated_Population_2024"

RADII = [3, 5]
SCENARIOS = [0, 1, 2, 3]


# ==================================================
# 2. Load and validate scenario data
# ==================================================

if not SCENARIO_FILE.is_file():
    raise FileNotFoundError(
        f"File not found: {SCENARIO_FILE}"
    )

demand = gpd.read_file(SCENARIO_FILE)

if demand.empty:
    raise ValueError("Scenario dataset is empty.")

required_fields = [
    "GEOID20",
    POPULATION_FIELD
]

for radius in RADII:

    for scenario in SCENARIOS:

        required_fields.extend([
            f"Covered_{radius}km_S{scenario}",
            f"Distance_{radius}km_S{scenario}_m"
        ])

missing = [
    field for field in required_fields
    if field not in demand.columns
]

if missing:
    raise ValueError(
        f"Missing required fields: {missing}"
    )

if demand["GEOID20"].duplicated().any():
    raise ValueError("Duplicate residential demand points.")


# ==================================================
# 3. Validate residential population
# ==================================================

population = pd.to_numeric(
    demand[POPULATION_FIELD],
    errors="raise"
).to_numpy(dtype=float)

if not np.isfinite(population).all():
    raise ValueError("Invalid population values.")

if (population < 0).any():
    raise ValueError("Negative population values.")

total_population = population.sum()

if total_population <= 0:
    raise ValueError("Total population must be positive.")


# ==================================================
# 4. Convert coverage fields to Boolean values
# ==================================================

def coverage_mask(series):

    values = series.astype(str).str.strip().str.lower()

    converted = values.map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    })

    if converted.isna().any():
        raise ValueError(
            f"Invalid coverage values in {series.name}"
        )

    return converted.to_numpy(dtype=bool)


# ==================================================
# 5. Calculate accessibility results
# ==================================================

results = []

for radius in RADII:

    previous_coverage = None
    previous_distances = None
    baseline_weighted_distance = None
    baseline_coverage = None

    for scenario in SCENARIOS:

        coverage_field = (
            f"Covered_{radius}km_S{scenario}"
        )

        distance_field = (
            f"Distance_{radius}km_S{scenario}_m"
        )

        covered = coverage_mask(
            demand[coverage_field]
        )

        distances = pd.to_numeric(
            demand[distance_field],
            errors="raise"
        ).to_numpy(dtype=float)

        if not np.isfinite(distances).all():
            raise ValueError(
                f"Invalid distances in {distance_field}"
            )

        if (distances < 0).any():
            raise ValueError(
                f"Negative distances in {distance_field}"
            )

        # Check coverage against the distance threshold.
        expected_coverage = (
            distances <= radius * 1000
        )

        if not np.array_equal(
            covered,
            expected_coverage
        ):
            raise ValueError(
                f"Coverage and distance mismatch: "
                f"{coverage_field}"
            )

        # Coverage must not decrease after expansion.
        if previous_coverage is not None:

            if (previous_coverage & ~covered).any():
                raise ValueError(
                    f"Coverage decreased at "
                    f"{radius} km, scenario {scenario}."
                )

        # Nearest-station distances must not increase.
        if previous_distances is not None:

            if (
                distances > previous_distances + 1e-6
            ).any():
                raise ValueError(
                    f"Distance increased at "
                    f"{radius} km, scenario {scenario}."
                )

        covered_population = population[covered].sum()

        coverage_pct = (
            covered_population
            / total_population
            * 100
        )

        weighted_distance_km = (
            np.average(
                distances,
                weights=population
            ) / 1000
        )

        if scenario == 0:

            baseline_weighted_distance = (
                weighted_distance_km
            )

            baseline_coverage = coverage_pct

            if baseline_weighted_distance <= 0:
                raise ValueError(
                    "Baseline weighted distance must "
                    "be positive."
                )

        distance_reduction_pct = (
            (
                baseline_weighted_distance
                - weighted_distance_km
            )
            / baseline_weighted_distance
            * 100
        )

        results.append({
            "Radius_km": radius,
            "Additional_Stations": scenario,
            "Covered_Population": covered_population,
            "Coverage_Pct": coverage_pct,
            "Coverage_Improvement_Pct_Points": (
                coverage_pct - baseline_coverage
            ),
            "Weighted_Mean_Distance_km": (
                weighted_distance_km
            ),
            "Distance_Reduction_Pct": (
                distance_reduction_pct
            )
        })

        previous_coverage = covered.copy()
        previous_distances = distances.copy()


summary = pd.DataFrame(results)


# ==================================================
# 6. Verify baseline distance consistency
# ==================================================

baseline_distances = summary.loc[
    summary["Additional_Stations"] == 0,
    "Weighted_Mean_Distance_km"
].to_numpy()

if not np.allclose(
    baseline_distances,
    baseline_distances[0],
    atol=1e-8,
    rtol=0
):
    raise ValueError(
        "Baseline weighted distances differ "
        "between optimization thresholds."
    )


# ==================================================
# 7. Publication settings
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

COLORS = {
    3: "#D97706",
    5: "#007F83"
}

MARKERS = {
    3: "s",
    5: "o"
}

LINESTYLES = {
    3: "--",
    5: "-"
}

TEXT_COLOR = "#183D47"


# ==================================================
# 8. Compact two-panel figure
# ==================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(7.5, 3.2),
    facecolor="white"
)


# ==================================================
# 9. Plot population coverage
# ==================================================

for radius in RADII:

    data = summary[
        summary["Radius_km"] == radius
    ].sort_values("Additional_Stations")

    x = data["Additional_Stations"]
    y = data["Coverage_Pct"]

    ax1.plot(
        x,
        y,
        color=COLORS[radius],
        marker=MARKERS[radius],
        linestyle=LINESTYLES[radius],
        linewidth=2,
        markersize=5.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=f"{radius} km threshold",
        zorder=3
    )

    # Label each coverage value.
    for station_count, value in zip(x, y):

        ax1.annotate(
            f"{value:.1f}",
            xy=(station_count, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=COLORS[radius],
            fontweight="medium"
        )


ax1.set_title(
    "(a) Population coverage",
    loc="left",
    color=TEXT_COLOR,
    pad=12
)

ax1.set_xlabel("Additional stations")
ax1.set_ylabel("Population coverage (%)")

ax1.set_xticks(SCENARIOS)
ax1.set_xlim(-0.25, 3.25)

coverage_min = summary["Coverage_Pct"].min()

coverage_lower = max(
    0,
    np.floor((coverage_min - 2) / 5) * 5
)

ax1.set_ylim(coverage_lower, 105)

ax1.yaxis.set_major_locator(
    MultipleLocator(5)
)

ax1.set_yticks(
    np.arange(coverage_lower, 101, 5)
)


# ==================================================
# 10. Plot population-weighted mean distance
# ==================================================

for radius in RADII:

    data = summary[
        summary["Radius_km"] == radius
    ].sort_values("Additional_Stations")

    x = data["Additional_Stations"]
    y = data["Weighted_Mean_Distance_km"]

    ax2.plot(
        x,
        y,
        color=COLORS[radius],
        marker=MARKERS[radius],
        linestyle=LINESTYLES[radius],
        linewidth=2,
        markersize=5.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=f"{radius} km threshold",
        zorder=3
    )

    for station_count, value in zip(x, y):

        # The baseline is identical for both thresholds.
        # Label it only once to avoid overlapping text.
        if station_count == 0:

            if radius == 3:
                continue

            offset = (0, 8)
            alignment = "bottom"
            label_color = TEXT_COLOR

        elif radius == 3:

            offset = (0, -10)
            alignment = "top"
            label_color = COLORS[radius]

        else:

            offset = (0, 8)
            alignment = "bottom"
            label_color = COLORS[radius]

        ax2.annotate(
            f"{value:.2f}",
            xy=(station_count, value),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va=alignment,
            fontsize=8.5,
            color=label_color,
            fontweight="medium"
        )


ax2.set_title(
    "(b) Weighted mean distance",
    loc="left",
    color=TEXT_COLOR,
    pad=12
)

ax2.set_xlabel("Additional stations")
ax2.set_ylabel("Weighted mean distance (km)")

ax2.set_xticks(SCENARIOS)
ax2.set_xlim(-0.25, 3.25)

distance_min = summary[
    "Weighted_Mean_Distance_km"
].min()

distance_max = summary[
    "Weighted_Mean_Distance_km"
].max()

distance_lower = max(
    0,
    np.floor((distance_min - 0.08) * 5) / 5
)

distance_upper = (
    np.ceil((distance_max + 0.08) * 5) / 5
)

ax2.set_ylim(
    distance_lower,
    distance_upper
)

ax2.yaxis.set_major_locator(
    MultipleLocator(0.2)
)

ax2.yaxis.set_major_formatter(
    FormatStrFormatter("%.1f")
)


# ==================================================
# 11. Consistent chart formatting
# ==================================================

for ax in [ax1, ax2]:

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        color="#D5DCE0",
        linewidth=0.6,
        alpha=0.8
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        direction="out",
        length=3,
        width=0.7,
        colors="#333333"
    )


# ==================================================
# 12. Shared legend
# ==================================================

handles, labels = ax1.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=2,
    frameon=False,
    fontsize=10,
    handlelength=2.5,
    columnspacing=2
)


# ==================================================
# 13. Compact layout
# ==================================================

fig.subplots_adjust(
    left=0.095,
    right=0.975,
    top=0.87,
    bottom=0.27,
    wspace=0.42
)


# ==================================================
# 14. Export publication-quality figure
# ==================================================

for extension in ["svg", "pdf", "png"]:

    output_file = REPORT_DIR / f"figure_6.{extension}"

    fig.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white"
    )

    if (
        not output_file.is_file()
        or output_file.stat().st_size == 0
    ):
        raise RuntimeError(
            f"Output was not created: {output_file}"
        )

    print(f"Saved: {output_file}")

plt.close(fig)


# ==================================================
# 15. Print validation summary
# ==================================================

print("\nFIGURE 6 VALIDATION")
print("-" * 60)

print(f"Residential demand points: {len(demand):,}")
print(f"Total population: {total_population:,.2f}")

print("\nAccessibility improvement results:")

print(
    summary.round(4).to_string(index=False)
)

print("\nAll validation checks passed.")
print("Figure 6 created successfully.")
