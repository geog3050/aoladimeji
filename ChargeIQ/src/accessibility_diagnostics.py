
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from src.accessibility import coverage_by_threshold


# ChargeIQ visualization colors
TEAL = "#007F73"
DARK = "#173D43"
GRAY = "#65747A"
ORANGE = "#D97736"

CITY_COLORS = {
    "Iowa City": "#007F73",
    "Coralville": "#3973AC",
    "North Liberty": "#79A641",
    "Tiffin": "#D97736",
    "University Heights": "#8965A8"
}


def weighted_percentile(distances, population, percentiles):
    """Calculate population-weighted distance percentiles."""

    distances = np.asarray(distances, dtype=float)
    population = np.asarray(population, dtype=float)

    if len(distances) != len(population):
        raise ValueError("Distance and population lengths differ.")

    if not np.isfinite(population).all():
        raise ValueError("Invalid population weights.")

    if (population <= 0).any():
        raise ValueError("Population weights must be positive.")

    # Treat unreachable locations as infinite distance
    distances = np.where(
        np.isfinite(distances),
        distances,
        np.inf
    )

    # Sort distances and corresponding population weights
    order = np.argsort(distances)

    sorted_distances = distances[order]
    sorted_population = population[order]

    cumulative_population = np.cumsum(sorted_population)

    cumulative_percentage = (
        cumulative_population
        / cumulative_population[-1]
        * 100
    )

    results = {}

    for percentile in percentiles:

        if not 0 < percentile <= 100:
            raise ValueError("Invalid percentile.")

        index = np.searchsorted(
            cumulative_percentage,
            percentile
        )

        index = min(index, len(sorted_distances) - 1)

        results[f"P{percentile}_Distance_km"] = (
            sorted_distances[index] / 1000
        )

    return results


def create_threshold_table(points, thresholds):
    """Calculate population coverage across distance thresholds."""

    groups = [
        ("Greater Iowa City Area", points)
    ]

    groups.extend(
        list(points.groupby("City_Name"))
    )

    rows = []

    for area, subset in groups:

        population = subset["Estimated_Population_2024"]

        distances = subset["Nearest_Distance_m"]

        coverage = coverage_by_threshold(
            distances,
            population,
            thresholds
        )

        previous_coverage = 0

        for threshold in sorted(thresholds):

            percentage = coverage[
                f"Coverage_{threshold}m_Pct"
            ]

            rows.append({
                "Area": area,
                "Threshold_km": threshold / 1000,
                "Total_Population": population.sum(),
                "Covered_Population": coverage[
                    f"Covered_Pop_{threshold}m"
                ],
                "Uncovered_Population": coverage[
                    f"Uncovered_Pop_{threshold}m"
                ],
                "Coverage_Pct": percentage,
                "Additional_Coverage_Pct_Points": (
                    percentage - previous_coverage
                )
            })

            previous_coverage = percentage

    return pd.DataFrame(rows)


def create_percentile_table(points):
    """Summarize weighted distance percentiles by municipality."""

    groups = [
        ("Greater Iowa City Area", points)
    ]

    groups.extend(
        list(points.groupby("City_Name"))
    )

    rows = []

    for area, subset in groups:

        percentiles = weighted_percentile(
            distances=subset["Nearest_Distance_m"],
            population=subset["Estimated_Population_2024"],
            percentiles=[25, 50, 75, 90, 95, 99]
        )

        row = {
            "Area": area,
            "Total_Population": (
                subset["Estimated_Population_2024"].sum()
            )
        }

        row.update(percentiles)

        rows.append(row)

    return pd.DataFrame(rows)


def save_figure(fig, output_file, dpi=300):
    """Save figures as PNG and PDF."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        output_file.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


def plot_coverage_curves(
    threshold_table,
    reference_thresholds,
    output_file,
    dpi=300
):
    """Plot cumulative population coverage by municipality."""

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.95,
        top=0.79,
        bottom=0.16
    )

    # Plot individual municipalities
    for city, color in CITY_COLORS.items():

        subset = threshold_table[
            threshold_table["Area"] == city
        ].sort_values("Threshold_km")

        ax.plot(
            subset["Threshold_km"],
            subset["Coverage_Pct"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=3,
            label=city
        )

    # Plot overall study area
    overall = threshold_table[
        threshold_table["Area"]
        == "Greater Iowa City Area"
    ].sort_values("Threshold_km")

    ax.plot(
        overall["Threshold_km"],
        overall["Coverage_Pct"],
        color=DARK,
        linewidth=3,
        linestyle="--",
        label="Overall study area"
    )

    # Mark original accessibility thresholds
    for threshold in reference_thresholds:

        distance_km = threshold / 1000

        ax.axvline(
            distance_km,
            color=GRAY,
            linestyle=":",
            linewidth=1.2,
            alpha=0.8
        )

        ax.text(
            distance_km,
            103,
            f"{distance_km:g} km",
            ha="center",
            fontsize=9,
            color=GRAY
        )

    ax.set_xlabel(
        "Driving-network distance (km)",
        fontsize=11
    )

    ax.set_ylabel(
        "Cumulative population coverage (%)",
        fontsize=11
    )

    ax.set_xlim(
        0,
        overall["Threshold_km"].max() + 0.3
    )

    ax.set_ylim(0, 108)

    ax.set_xticks(
        np.arange(
            0,
            overall["Threshold_km"].max() + 1,
            1
        )
    )

    ax.set_yticks(
        np.arange(0, 101, 20)
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=9
    )

    # Figure headings
    fig.text(
        0.10, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.10, 0.91,
        "Population Coverage by Driving Distance",
        fontsize=21,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.10, 0.865,
        "Public Level 2 Charging | Greater Iowa City Area",
        fontsize=11,
        color=GRAY
    )

    fig.text(
        0.10, 0.065,
        "Sources: U.S. Census Bureau, AFDC, OpenStreetMap",
        fontsize=8,
        color=GRAY
    )

    fig.text(
        0.95, 0.065,
        "Akinwale Oladimeji",
        fontsize=8,
        color=GRAY,
        ha="right"
    )

    save_figure(fig, output_file, dpi)


def plot_distance_distribution(
    points,
    reference_thresholds,
    output_file,
    dpi=300
):
    """Plot population-weighted network distance distribution."""

    reachable = points[
        np.isfinite(points["Nearest_Distance_m"])
    ].copy()

    if reachable.empty:
        raise ValueError("No reachable demand points.")

    distances = (
        reachable["Nearest_Distance_m"] / 1000
    )

    population = reachable["Estimated_Population_2024"]

    total_population = (
        points["Estimated_Population_2024"].sum()
    )

    # Express histogram weights as population percentages
    weights = population / total_population * 100

    weighted_mean = np.average(
        distances,
        weights=population
    )

    maximum_distance = max(
        distances.max(),
        max(reference_thresholds) / 1000
    )

    bins = np.arange(
        0,
        np.ceil(maximum_distance * 2) / 2 + 0.5,
        0.5
    )

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.95,
        top=0.79,
        bottom=0.16
    )

    ax.hist(
        distances,
        bins=bins,
        weights=weights,
        color=TEAL,
        edgecolor="white",
        linewidth=0.8,
        alpha=0.9
    )

    # Population-weighted mean distance
    ax.axvline(
        weighted_mean,
        color=DARK,
        linestyle="--",
        linewidth=2,
        label=f"Weighted mean: {weighted_mean:.2f} km"
    )

    # Original accessibility thresholds
    for threshold in reference_thresholds:

        ax.axvline(
            threshold / 1000,
            color=ORANGE,
            linestyle=":",
            linewidth=1.8,
            label=f"{threshold / 1000:g} km threshold"
        )

    ax.set_xlabel(
        "Distance to nearest charging station (km)",
        fontsize=11
    )

    ax.set_ylabel(
        "Share of study population (%)",
        fontsize=11
    )

    ax.set_xlim(0, maximum_distance + 0.3)

    ax.set_xticks(
        np.arange(
            0,
            np.ceil(maximum_distance) + 1,
            1
        )
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True
    )

    fig.text(
        0.10, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.10, 0.91,
        "Distribution of Charging Accessibility",
        fontsize=21,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.10, 0.865,
        "Population-weighted nearest-station driving distances",
        fontsize=11,
        color=GRAY
    )

    fig.text(
        0.10, 0.065,
        "Sources: U.S. Census Bureau, AFDC, OpenStreetMap",
        fontsize=8,
        color=GRAY
    )

    fig.text(
        0.95, 0.065,
        "Akinwale Oladimeji",
        fontsize=8,
        color=GRAY,
        ha="right"
    )

    save_figure(fig, output_file, dpi)


def analyze_accessibility_diagnostics(
    accessibility_file,
    threshold_output,
    percentile_output,
    coverage_figure,
    distribution_figure,
    reference_thresholds,
    step_m=500,
    maximum_m=10000,
    dpi=300
):
    """Evaluate sensitivity to alternative distance thresholds."""

    points = gpd.read_file(accessibility_file)

    required_fields = [
        "City_Name",
        "Nearest_Distance_m",
        "Estimated_Population_2024"
    ]

    for field in required_fields:

        if field not in points.columns:
            raise ValueError(f"Missing field: {field}")

    if points.empty:
        raise ValueError("Accessibility dataset is empty.")

    if points["City_Name"].isna().any():
        raise ValueError("Missing municipal assignments.")

    population = points["Estimated_Population_2024"]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population weights.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    distances = points["Nearest_Distance_m"]

    if (distances < 0).any():
        raise ValueError("Negative network distances.")

    if step_m <= 0 or maximum_m < step_m:
        raise ValueError("Invalid threshold settings.")

    # Generate distance thresholds
    thresholds = sorted(
        set(range(step_m, maximum_m + 1, step_m))
        | set(reference_thresholds)
    )

    # Calculate coverage and weighted percentiles
    threshold_table = create_threshold_table(
        points,
        thresholds
    )

    percentile_table = create_percentile_table(
        points
    )

    # Validate coverage results
    if not threshold_table["Coverage_Pct"].between(
        -0.000001,
        100.000001
    ).all():

        raise ValueError("Invalid population coverage.")

    for area, subset in threshold_table.groupby("Area"):

        ordered = subset.sort_values("Threshold_km")

        if (
            np.diff(ordered["Coverage_Pct"])
            < -0.000001
        ).any():

            raise ValueError(
                f"Coverage decreases for {area}."
            )

    # Create output directories
    for output in [
        threshold_output,
        percentile_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export tables
    threshold_table.to_csv(
        threshold_output,
        index=False
    )

    percentile_table.to_csv(
        percentile_output,
        index=False
    )

    # Print diagnostic results
    print("\nACCESSIBILITY THRESHOLD SENSITIVITY")
    print("-" * 45)

    print(f"Threshold interval: {step_m} m")
    print(f"Maximum regular threshold: {maximum_m} m")
    print(f"Number of thresholds: {len(thresholds)}")

    overall = threshold_table[
        threshold_table["Area"]
        == "Greater Iowa City Area"
    ]

    print(
        overall[[
            "Threshold_km",
            "Covered_Population",
            "Uncovered_Population",
            "Coverage_Pct",
            "Additional_Coverage_Pct_Points"
        ]].round(2).to_string(index=False)
    )

    print("\nPOPULATION-WEIGHTED DISTANCE PERCENTILES")
    print("-" * 45)

    print(
        percentile_table
        .round(3)
        .to_string(index=False)
    )

    # Generate figures
    plot_coverage_curves(
        threshold_table=threshold_table,
        reference_thresholds=reference_thresholds,
        output_file=coverage_figure,
        dpi=dpi
    )

    plot_distance_distribution(
        points=points,
        reference_thresholds=reference_thresholds,
        output_file=distribution_figure,
        dpi=dpi
    )

    print("\nAccessibility diagnostics completed.")

    return threshold_table, percentile_table
