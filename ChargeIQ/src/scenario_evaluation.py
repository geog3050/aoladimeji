
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import PercentFormatter

from src.optimization import (
    load_optimization_inputs,
    summarize_scenario
)


TEAL = "#007F73"
DARK = "#173D43"
GRAY = "#65747A"
ORANGE = "#D97736"


def evaluate_cross_thresholds(
    candidates,
    blocks,
    distances,
    selection_table,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios,
    study_area_name
):
    """Evaluate fixed optimization solutions at multiple thresholds."""

    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    baseline_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    baseline_distances = np.where(
        np.isfinite(baseline_distances),
        baseline_distances,
        np.inf
    )

    city_names = blocks[
        "City_Name"
    ].to_numpy()

    if pd.isna(city_names).any():
        raise ValueError("Missing municipal identifiers.")

    candidate_lookup = {
        str(candidate_id): i
        for i, candidate_id in enumerate(
            candidates["Candidate_ID"]
        )
    }

    overall_records = []
    municipal_records = []

    # Evaluate each independently optimized solution
    for optimization_radius in sorted(
        set(optimization_thresholds)
    ):

        selected = selection_table[
            selection_table["Radius_km"]
            == optimization_radius / 1000
        ].sort_values("Selection_Order")

        selected_ids = selected[
            "Candidate_ID"
        ].astype(str).tolist()

        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Duplicate selected candidates.")

        expected_order = list(
            range(1, len(selected_ids) + 1)
        )

        if selected["Selection_Order"].tolist() != expected_order:
            raise ValueError("Invalid candidate selection order.")

        if not all(
            candidate_id in candidate_lookup
            for candidate_id in selected_ids
        ):
            raise ValueError("Selected candidate missing from matrix.")

        selected_indices = [
            candidate_lookup[candidate_id]
            for candidate_id in selected_ids
        ]

        previous_distances = baseline_distances.copy()

        # Evaluate nested expansion scenarios
        for k in sorted(set(station_scenarios)):

            scenario_indices = selected_indices[:k]

            scenario_ids = selected_ids[:k]

            scenario_distances = baseline_distances.copy()

            if scenario_indices:

                new_distances = np.min(
                    distances[scenario_indices, :],
                    axis=0
                )

                scenario_distances = np.minimum(
                    baseline_distances,
                    new_distances
                )

            # Accessibility cannot worsen after expansion
            if (
                scenario_distances
                > previous_distances + 0.000001
            ).any():

                raise ValueError(
                    "Scenario network distances increased."
                )

            previous_distances = scenario_distances.copy()

            previous_coverage = -1

            # Evaluate the same locations at every radius
            for evaluation_radius in sorted(
                set(evaluation_thresholds)
            ):

                overall = summarize_scenario(
                    population=population,
                    baseline_distances=baseline_distances,
                    scenario_distances=scenario_distances,
                    radius=evaluation_radius,
                    area_name=study_area_name,
                    requested_stations=k,
                    selected_stations=len(scenario_indices)
                )

                overall["Optimization_Radius_km"] = (
                    optimization_radius / 1000
                )

                overall["Evaluation_Radius_km"] = (
                    evaluation_radius / 1000
                )

                overall["Selected_Candidate_IDs"] = (
                    ";".join(scenario_ids)
                )

                # Coverage must increase or remain constant
                # as the evaluation radius increases
                if (
                    overall["Coverage_Pct"]
                    < previous_coverage - 0.000001
                ):

                    raise ValueError(
                        "Coverage decreased at a larger radius."
                    )

                previous_coverage = overall["Coverage_Pct"]

                overall_records.append(overall)

                # Municipal evaluation
                municipal_covered_population = 0.0

                for city in sorted(set(city_names)):

                    mask = city_names == city

                    municipal = summarize_scenario(
                        population=population[mask],
                        baseline_distances=(
                            baseline_distances[mask]
                        ),
                        scenario_distances=(
                            scenario_distances[mask]
                        ),
                        radius=evaluation_radius,
                        area_name=city,
                        requested_stations=k,
                        selected_stations=len(scenario_indices)
                    )

                    municipal["Optimization_Radius_km"] = (
                        optimization_radius / 1000
                    )

                    municipal["Evaluation_Radius_km"] = (
                        evaluation_radius / 1000
                    )

                    municipal_records.append(municipal)

                    municipal_covered_population += (
                        municipal["Covered_Population"]
                    )

                # Validate municipal population aggregation
                if not np.isclose(
                    municipal_covered_population,
                    overall["Covered_Population"],
                    rtol=0,
                    atol=0.000001
                ):

                    raise ValueError(
                        "Municipal population aggregation failed."
                    )

    overall_table = pd.DataFrame(overall_records)

    municipal_table = pd.DataFrame(municipal_records)

    return overall_table, municipal_table


def validate_cross_threshold_results(
    overall_table,
    original_scenarios,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios
):
    """Validate cross-threshold evaluation against prior results."""

    expected_records = (
        len(set(optimization_thresholds))
        * len(set(evaluation_thresholds))
        * len(set(station_scenarios))
    )

    if len(overall_table) != expected_records:
        raise ValueError("Incorrect number of scenario records.")

    # Compare matching optimization and evaluation radii
    matching = overall_table[
        overall_table["Optimization_Radius_km"]
        == overall_table["Evaluation_Radius_km"]
    ]

    comparison = matching.merge(
        original_scenarios,
        on=[
            "Area",
            "Radius_km",
            "Requested_Additional_Stations"
        ],
        suffixes=("_new", "_original"),
        validate="one_to_one"
    )

    if len(comparison) != len(original_scenarios):
        raise ValueError("Missing original scenario comparisons.")

    for field in [
        "Covered_Population",
        "Uncovered_Population",
        "Coverage_Pct",
        "Weighted_Mean_Distance_km"
    ]:

        if not np.allclose(
            comparison[f"{field}_new"],
            comparison[f"{field}_original"],
            rtol=0,
            atol=0.000001,
            equal_nan=True
        ):

            raise ValueError(
                f"Original scenario mismatch: {field}"
            )

    # Validate population conservation
    if not np.allclose(
        overall_table["Covered_Population"]
        + overall_table["Uncovered_Population"],
        overall_table["Total_Population"],
        rtol=0,
        atol=0.000001
    ):

        raise ValueError("Population conservation failed.")

    # Validate coverage improvement across scenarios
    for _, group in overall_table.groupby([
        "Optimization_Radius_km",
        "Evaluation_Radius_km"
    ]):

        group = group.sort_values(
            "Requested_Additional_Stations"
        )

        if (
            np.diff(group["Coverage_Pct"])
            < -0.000001
        ).any():

            raise ValueError(
                "Population coverage decreased after expansion."
            )

    print("\nCROSS-THRESHOLD VALIDATION")
    print("-" * 45)

    print("Expected scenario records: PASSED")
    print("Original optimization results: PASSED")
    print("Population conservation: PASSED")
    print("Nondecreasing scenario coverage: PASSED")
    print("Municipal aggregation: PASSED")


def save_scenario_figure(fig, output_file, dpi=300):
    """Save figures in PNG and PDF formats."""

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


def plot_cross_threshold_comparison(
    overall_table,
    output_file,
    primary_radius_m=5000,
    dpi=300
):
    """Compare fixed station solutions at each evaluation radius."""

    radii = sorted(
        overall_table["Evaluation_Radius_km"].unique()
    )

    fig, axes = plt.subplots(
        1,
        len(radii),
        figsize=(5 * len(radii), 7),
        squeeze=False,
        sharey=True,
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.97,
        top=0.76,
        bottom=0.20,
        wspace=0.15
    )

    fig.text(
        0.06, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.06, 0.91,
        "Cross-Threshold Accessibility Evaluation",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.06, 0.865,
        "Performance of fixed charging station solutions "
        "at alternative driving-distance thresholds",
        fontsize=11,
        color=GRAY
    )

    minimum_coverage = overall_table[
        "Coverage_Pct"
    ].min()

    for ax, radius in zip(axes.flat, radii):

        subset = overall_table[
            overall_table["Evaluation_Radius_km"] == radius
        ]

        for optimization_radius, group in subset.groupby(
            "Optimization_Radius_km"
        ):

            group = group.sort_values(
                "Requested_Additional_Stations"
            )

            primary = (
                optimization_radius
                == primary_radius_m / 1000
            )

            ax.plot(
                group["Requested_Additional_Stations"],
                group["Coverage_Pct"],
                color=TEAL if primary else ORANGE,
                linestyle="-" if primary else "--",
                marker="o" if primary else "s",
                markersize=6,
                linewidth=2,
                label=(
                    f"{optimization_radius:g} km solution"
                )
            )

        ax.set_title(
            f"Evaluation at {radius:g} km",
            fontsize=13,
            fontweight="bold",
            color=DARK
        )

        ax.set_xlabel("Additional stations")

        ax.set_xticks(
            sorted(
                subset[
                    "Requested_Additional_Stations"
                ].unique()
            )
        )

        ax.set_ylim(
            max(0, minimum_coverage - 5),
            103
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(100)
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel(
        "Residential population coverage"
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=len(handles),
        frameon=False
    )

    fig.text(
        0.06, 0.045,
        "Station locations remain fixed when the "
        "evaluation threshold changes.",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.97, 0.025,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_scenario_figure(
        fig,
        output_file,
        dpi
    )


def plot_weighted_distance_improvement(
    overall_table,
    output_file,
    primary_radius_m=5000,
    dpi=300
):
    """Compare weighted nearest-station distances by solution."""

    # Distances are independent of evaluation radius.
    # Retain one record per solution and expansion scenario.
    summary = overall_table.sort_values(
        "Evaluation_Radius_km"
    ).drop_duplicates(
        subset=[
            "Optimization_Radius_km",
            "Requested_Additional_Stations"
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.13,
        right=0.94,
        top=0.77,
        bottom=0.18
    )

    fig.text(
        0.06, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.06, 0.91,
        "Population-Weighted Distance Improvement",
        fontsize=21,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.06, 0.865,
        "Nearest-station driving distance under "
        "phased infrastructure expansion",
        fontsize=11,
        color=GRAY
    )

    for radius, group in summary.groupby(
        "Optimization_Radius_km"
    ):

        group = group.sort_values(
            "Requested_Additional_Stations"
        )

        primary = radius == primary_radius_m / 1000

        color = TEAL if primary else ORANGE

        ax.plot(
            group["Requested_Additional_Stations"],
            group["Weighted_Mean_Distance_km"],
            color=color,
            marker="o" if primary else "s",
            linestyle="-" if primary else "--",
            linewidth=2.5,
            markersize=7,
            label=f"{radius:g} km optimized solution"
        )

        for _, row in group.iterrows():

            k = row["Requested_Additional_Stations"]

            # Avoid duplicate baseline labels
            if k == 0 and not primary:
                continue

            ax.annotate(
                f"{row['Weighted_Mean_Distance_km']:.3f}",
                (
                    k,
                    row["Weighted_Mean_Distance_km"]
                ),
                xytext=(0, 12 if primary else -17),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=color
            )

    ax.set_xlabel("Additional charging stations")

    ax.set_ylabel(
        "Population-weighted driving distance (km)"
    )

    ax.set_xticks(
        sorted(
            summary[
                "Requested_Additional_Stations"
            ].unique()
        )
    )

    ax.set_ylim(
        summary["Weighted_Mean_Distance_km"].min() * 0.85,
        summary["Weighted_Mean_Distance_km"].max() * 1.08
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        loc="upper right"
    )

    fig.text(
        0.06, 0.065,
        "Weighted distances account for the estimated "
        "population at each residential demand point.",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.94, 0.025,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_scenario_figure(
        fig,
        output_file,
        dpi
    )


def run_scenario_evaluation(
    candidate_file,
    accessibility_file,
    matrix_file,
    selection_file,
    original_scenario_file,
    overall_output,
    municipal_output,
    comparison_figure,
    distance_figure,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios,
    primary_radius_m=5000,
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Run and export the final cross-threshold scenario evaluation."""

    print("\nFINAL INFRASTRUCTURE SCENARIO EVALUATION")
    print("-" * 45)

    if not set(optimization_thresholds).issubset(
        set(evaluation_thresholds)
    ):

        raise ValueError(
            "Evaluation thresholds must include "
            "all optimization thresholds."
        )

    if any(
        not np.isfinite(radius) or radius <= 0
        for radius in evaluation_thresholds
    ):

        raise ValueError("Invalid evaluation threshold.")

    if 0 not in station_scenarios:
        raise ValueError("Baseline scenario is required.")

    if any(
        not isinstance(k, (int, np.integer)) or k < 0
        for k in station_scenarios
    ):

        raise ValueError("Invalid station scenario.")

    candidates, blocks, distances = (
        load_optimization_inputs(
            candidate_file,
            accessibility_file,
            matrix_file
        )
    )

    selection_table = pd.read_csv(
        selection_file
    )

    original_scenarios = pd.read_csv(
        original_scenario_file
    )

    overall_table, municipal_table = (
        evaluate_cross_thresholds(
            candidates=candidates,
            blocks=blocks,
            distances=distances,
            selection_table=selection_table,
            optimization_thresholds=optimization_thresholds,
            evaluation_thresholds=evaluation_thresholds,
            station_scenarios=station_scenarios,
            study_area_name=study_area_name
        )
    )

    validate_cross_threshold_results(
        overall_table,
        original_scenarios,
        optimization_thresholds,
        evaluation_thresholds,
        station_scenarios
    )

    for output in [
        overall_output,
        municipal_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    overall_table.to_csv(
        overall_output,
        index=False
    )

    municipal_table.to_csv(
        municipal_output,
        index=False
    )

    print("\nCROSS-THRESHOLD SCENARIO RESULTS")
    print("-" * 45)

    print(
        overall_table[[
            "Optimization_Radius_km",
            "Evaluation_Radius_km",
            "Requested_Additional_Stations",
            "Coverage_Pct",
            "Additional_Population",
            "Uncovered_Population",
            "Weighted_Mean_Distance_km"
        ]].round(4).to_string(index=False)
    )

    # Compare final solutions
    final_scenario = max(station_scenarios)

    final_results = overall_table[
        overall_table["Requested_Additional_Stations"]
        == final_scenario
    ]

    coverage_comparison = final_results.pivot(
        index="Optimization_Radius_km",
        columns="Evaluation_Radius_km",
        values="Coverage_Pct"
    )

    print("\nFINAL SOLUTION COVERAGE COMPARISON (%)")
    print("-" * 45)

    print(
        coverage_comparison.round(4).to_string()
    )

    print(
        f"\nRegional scenario records: "
        f"{len(overall_table):,}"
    )

    print(
        f"Municipal scenario records: "
        f"{len(municipal_table):,}"
    )

    plot_cross_threshold_comparison(
        overall_table,
        comparison_figure,
        primary_radius_m,
        dpi
    )

    plot_weighted_distance_improvement(
        overall_table,
        distance_figure,
        primary_radius_m,
        dpi
    )

    print("\nFinal scenario evaluation completed.")

    return overall_table, municipal_table
