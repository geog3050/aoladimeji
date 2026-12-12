
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial import cKDTree


TEAL = "#007F73"
DARK = "#173D43"
GRAY = "#65747A"
ORANGE = "#D97736"


def compare_network_euclidean(blocks, stations, G):
    """Compare network and Euclidean nearest-station distances."""

    required_blocks = [
        "GEOID20",
        "Node_ID",
        "City_Name",
        "Estimated_Population_2024",
        "Nearest_Distance_m"
    ]

    for field in required_blocks:
        if field not in blocks.columns:
            raise ValueError(f"Missing demand field: {field}")

    if "Node_ID" not in stations.columns:
        raise ValueError("Missing station Node_ID field.")

    if blocks.empty or stations.empty:
        raise ValueError("Demand or station data is empty.")

    if blocks.crs != stations.crs:
        raise ValueError("Demand and station CRS mismatch.")

    if blocks.crs is None or not blocks.crs.is_projected:
        raise ValueError("A projected CRS is required.")

    if blocks.crs.axis_info[0].unit_name.lower() not in [
        "metre", "meter"
    ]:
        raise ValueError("Projected coordinates must use metres.")

    if not G.is_directed():
        raise ValueError("A directed driving network is required.")

    demand_nodes = blocks["Node_ID"].astype(int).to_numpy()

    station_nodes = (
        stations["Node_ID"]
        .astype(int)
        .unique()
    )

    # Validate network node identifiers
    for node in np.concatenate([
        demand_nodes,
        station_nodes
    ]):
        if node not in G:
            raise ValueError(f"Network node not found: {node}")

    # Extract snapped network coordinates
    demand_xy = np.array([
        [G.nodes[node]["x"], G.nodes[node]["y"]]
        for node in demand_nodes
    ])

    station_xy = np.array([
        [G.nodes[node]["x"], G.nodes[node]["y"]]
        for node in station_nodes
    ])

    # Find nearest station using Euclidean distance
    station_tree = cKDTree(station_xy)

    euclidean_distances, nearest_indices = (
        station_tree.query(demand_xy, k=1)
    )

    network_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(population).all()
        or (population <= 0).any()
    ):
        raise ValueError("Invalid residential population.")

    if (
        (network_distances < 0).any()
        or not np.isfinite(euclidean_distances).all()
    ):
        raise ValueError("Invalid distance values.")

    reachable = np.isfinite(network_distances)

    differences = np.full(len(blocks), np.nan)

    differences[reachable] = (
        network_distances[reachable]
        - euclidean_distances[reachable]
    )

    # Avoid division by zero
    valid_ratio = (
        reachable
        & (euclidean_distances > 0.000001)
    )

    detour_ratio = np.full(len(blocks), np.nan)

    detour_ratio[valid_ratio] = (
        network_distances[valid_ratio]
        / euclidean_distances[valid_ratio]
    )

    results = blocks.copy()

    results["Network_Distance_m"] = network_distances

    results["Euclidean_Distance_m"] = euclidean_distances

    results["Euclidean_Nearest_Node"] = (
        station_nodes[nearest_indices]
    )

    results["Distance_Difference_m"] = differences

    results["Detour_Ratio"] = detour_ratio

    results["Network_Reachable"] = reachable

    return results


def summarize_distance_comparison(results, area_name):
    """Calculate regional or municipal distance statistics."""

    population = results[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    network = results[
        "Network_Distance_m"
    ].to_numpy(dtype=float)

    euclidean = results[
        "Euclidean_Distance_m"
    ].to_numpy(dtype=float)

    ratios = results[
        "Detour_Ratio"
    ].to_numpy(dtype=float)

    reachable = np.isfinite(network)

    valid_ratio = np.isfinite(ratios)

    if not reachable.any():
        raise ValueError(
            f"No reachable demand points in {area_name}."
        )

    network = network[reachable]

    euclidean = euclidean[reachable]

    weights = population[reachable]

    difference = network - euclidean

    weighted_network = np.average(
        network,
        weights=weights
    )

    weighted_euclidean = np.average(
        euclidean,
        weights=weights
    )

    weighted_ratio = (
        np.average(
            ratios[valid_ratio],
            weights=population[valid_ratio]
        )
        if valid_ratio.any()
        else np.nan
    )

    if (
        len(network) > 1
        and np.std(network) > 0
        and np.std(euclidean) > 0
    ):
        correlation = np.corrcoef(
            network,
            euclidean
        )[0, 1]
    else:
        correlation = np.nan

    return {
        "Area": area_name,

        "Demand_Points": len(results),

        "Reachable_Demand_Points": int(
            reachable.sum()
        ),

        "Total_Population": population.sum(),

        "Reachable_Population": weights.sum(),

        "Weighted_Network_Distance_km": (
            weighted_network / 1000
        ),

        "Weighted_Euclidean_Distance_km": (
            weighted_euclidean / 1000
        ),

        "Weighted_Distance_Difference_km": (
            (weighted_network - weighted_euclidean)
            / 1000
        ),

        "Mean_Absolute_Difference_m": (
            np.mean(np.abs(difference))
        ),

        "Weighted_Mean_Absolute_Difference_m": (
            np.average(
                np.abs(difference),
                weights=weights
            )
        ),

        "Median_Detour_Ratio": (
            np.median(ratios[valid_ratio])
            if valid_ratio.any()
            else np.nan
        ),

        "Weighted_Mean_Detour_Ratio": weighted_ratio,

        "Pearson_Correlation": correlation,

        "Zero_Euclidean_Distance_Points": int(
            (euclidean <= 0.000001).sum()
        ),

        "Network_Shorter_Than_Euclidean_Points": int(
            (difference < -0.001).sum()
        ),

        "Minimum_Difference_m": difference.min(),

        "Maximum_Difference_m": difference.max()
    }


def compare_coverage(results, thresholds, area_name):
    """Compare population coverage under both distance methods."""

    population = results[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    network = results[
        "Network_Distance_m"
    ].to_numpy(dtype=float)

    euclidean = results[
        "Euclidean_Distance_m"
    ].to_numpy(dtype=float)

    total_population = population.sum()

    records = []

    for threshold in sorted(set(thresholds)):

        network_covered = (
            np.isfinite(network)
            & (network <= threshold)
        )

        euclidean_covered = (
            euclidean <= threshold
        )

        network_population = (
            population[network_covered].sum()
        )

        euclidean_population = (
            population[euclidean_covered].sum()
        )

        # Population classified as covered only
        # by the Euclidean distance method
        false_coverage = (
            euclidean_covered
            & ~network_covered
        )

        false_coverage_population = (
            population[false_coverage].sum()
        )

        network_pct = (
            network_population
            / total_population * 100
        )

        euclidean_pct = (
            euclidean_population
            / total_population * 100
        )

        records.append({
            "Area": area_name,

            "Threshold_km": threshold / 1000,

            "Total_Population": total_population,

            "Network_Covered_Population": (
                network_population
            ),

            "Euclidean_Covered_Population": (
                euclidean_population
            ),

            "Network_Coverage_Pct": network_pct,

            "Euclidean_Coverage_Pct": euclidean_pct,

            "Coverage_Difference_Pct_Points": (
                euclidean_pct - network_pct
            ),

            "Euclidean_Only_Covered_Population": (
                false_coverage_population
            )
        })

    return records


def verify_shortest_paths(
    results,
    stations,
    G,
    sample_size=30,
    random_seed=42,
    weight="length"
):
    """Verify stored distances using forward Dijkstra routing."""

    if sample_size <= 0:
        raise ValueError("Sample size must be positive.")

    station_nodes = set(
        stations["Node_ID"].astype(int)
    )

    sample = results.sample(
        n=min(sample_size, len(results)),
        random_state=random_seed
    )

    records = []

    for _, row in sample.iterrows():

        origin = int(row["Node_ID"])

        # Independently calculate forward shortest paths
        path_lengths = (
            nx.single_source_dijkstra_path_length(
                G,
                source=origin,
                weight=weight
            )
        )

        reachable_stations = [
            path_lengths[node]
            for node in station_nodes
            if node in path_lengths
        ]

        independent_distance = (
            min(reachable_stations)
            if reachable_stations
            else np.inf
        )

        stored_distance = float(
            row["Network_Distance_m"]
        )

        if not np.isfinite(stored_distance):
            stored_distance = np.inf

        if (
            np.isinf(stored_distance)
            and np.isinf(independent_distance)
        ):
            absolute_error = 0.0

        elif (
            np.isfinite(stored_distance)
            and np.isfinite(independent_distance)
        ):
            absolute_error = abs(
                stored_distance
                - independent_distance
            )

        else:
            absolute_error = np.inf

        records.append({
            "GEOID20": row["GEOID20"],

            "City_Name": row["City_Name"],

            "Node_ID": origin,

            "Stored_Distance_m": stored_distance,

            "Independent_Distance_m": (
                independent_distance
            ),

            "Absolute_Error_m": absolute_error,

            "Validation_Passed": (
                absolute_error <= 0.000001
            )
        })

    validation = pd.DataFrame(records)

    if not validation["Validation_Passed"].all():
        raise ValueError(
            "Independent shortest-path validation failed."
        )

    return validation


def plot_distance_validation(
    results,
    coverage_table,
    output_file,
    study_area_name,
    dpi=300
):
    """Visualize distance and population coverage differences."""

    valid = results[
        np.isfinite(results["Network_Distance_m"])
    ]

    x = valid["Euclidean_Distance_m"] / 1000

    y = valid["Network_Distance_m"] / 1000

    limit = max(x.max(), y.max()) * 1.05

    overall = coverage_table[
        coverage_table["Area"] == study_area_name
    ].sort_values("Threshold_km")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6.5),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.96,
        top=0.76,
        bottom=0.18,
        wspace=0.30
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
        "Network Distance Validation",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.06, 0.865,
        "Comparison of driving-network and "
        "straight-line charging accessibility",
        fontsize=11,
        color=GRAY
    )

    # Panel A: distance comparison
    ax = axes[0]

    ax.scatter(
        x, y,
        s=14,
        alpha=0.40,
        color=TEAL,
        edgecolors="none"
    )

    ax.plot(
        [0, limit],
        [0, limit],
        linestyle="--",
        color=GRAY,
        linewidth=1.5,
        label="Equal distance"
    )

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)

    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Euclidean distance (km)")
    ax.set_ylabel("Network distance (km)")

    ax.set_title(
        "(a) Nearest-station distance",
        fontweight="bold",
        color=DARK
    )

    ax.legend(frameon=False)

    # Panel B: population coverage comparison
    ax = axes[1]

    positions = np.arange(len(overall))

    width = 0.35

    network_bars = ax.bar(
        positions - width / 2,
        overall["Network_Coverage_Pct"],
        width,
        color=TEAL,
        label="Network"
    )

    euclidean_bars = ax.bar(
        positions + width / 2,
        overall["Euclidean_Coverage_Pct"],
        width,
        color=ORANGE,
        label="Euclidean"
    )

    ax.bar_label(
        network_bars,
        fmt="%.1f%%",
        fontsize=9,
        padding=3
    )

    ax.bar_label(
        euclidean_bars,
        fmt="%.1f%%",
        fontsize=9,
        padding=3
    )

    ax.set_xticks(
        positions,
        [
            f"{radius:g} km"
            for radius in overall["Threshold_km"]
        ]
    )

    ax.set_ylim(0, 112)

    ax.set_ylabel("Population coverage (%)")

    ax.set_xlabel("Accessibility threshold")

    ax.set_title(
        "(b) Population coverage",
        fontweight="bold",
        color=DARK
    )

    ax.legend(
        frameon=False,
        loc="lower right"
    )

    for ax in axes:

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.grid(
            axis="y",
            alpha=0.15
        )

        ax.set_axisbelow(True)

    fig.text(
        0.06, 0.055,
        "Both distance measures use snapped "
        "road-network coordinates.",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.96, 0.025,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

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

    print(f"Validation figure saved: {output_file}")


def run_network_validation(
    G,
    accessibility_file,
    station_file,
    distance_output,
    summary_output,
    coverage_output,
    routing_output,
    figure_output,
    thresholds,
    sample_size=30,
    random_seed=42,
    weight="length",
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Run and export network distance validation."""

    print("\nNETWORK DISTANCE VALIDATION")
    print("-" * 45)

    if not thresholds or any(
        not np.isfinite(radius) or radius <= 0
        for radius in thresholds
    ):
        raise ValueError("Invalid accessibility thresholds.")

    blocks = gpd.read_file(accessibility_file)

    stations = gpd.read_file(station_file)

    results = compare_network_euclidean(
        blocks,
        stations,
        G
    )

    summary_records = [
        summarize_distance_comparison(
            results,
            study_area_name
        )
    ]

    coverage_records = compare_coverage(
        results,
        thresholds,
        study_area_name
    )

    # Repeat the comparison for each municipality
    for city, group in results.groupby("City_Name"):

        summary_records.append(
            summarize_distance_comparison(
                group,
                city
            )
        )

        coverage_records.extend(
            compare_coverage(
                group,
                thresholds,
                city
            )
        )

    summary_table = pd.DataFrame(summary_records)

    coverage_table = pd.DataFrame(coverage_records)

    routing_validation = verify_shortest_paths(
        results,
        stations,
        G,
        sample_size=sample_size,
        random_seed=random_seed,
        weight=weight
    )

    # Create output directories
    for output in [
        distance_output,
        summary_output,
        coverage_output,
        routing_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export point-level validation results
    results.to_file(
        distance_output,
        layer="network_distance_validation",
        driver="GPKG"
    )

    summary_table.to_csv(
        summary_output,
        index=False
    )

    coverage_table.to_csv(
        coverage_output,
        index=False
    )

    routing_validation.to_csv(
        routing_output,
        index=False
    )

    print("\nDISTANCE COMPARISON SUMMARY")
    print("-" * 45)

    print(
        summary_table[[
            "Area",
            "Demand_Points",
            "Weighted_Network_Distance_km",
            "Weighted_Euclidean_Distance_km",
            "Weighted_Distance_Difference_km",
            "Median_Detour_Ratio",
            "Weighted_Mean_Detour_Ratio",
            "Pearson_Correlation"
        ]].round(4).to_string(index=False)
    )

    print("\nDISTANCE DIAGNOSTICS")
    print("-" * 45)

    print(
        summary_table[[
            "Area",
            "Zero_Euclidean_Distance_Points",
            "Network_Shorter_Than_Euclidean_Points",
            "Minimum_Difference_m",
            "Maximum_Difference_m"
        ]].round(4).to_string(index=False)
    )

    print("\nPOPULATION COVERAGE COMPARISON")
    print("-" * 45)

    print(
        coverage_table[
            coverage_table["Area"] == study_area_name
        ][[
            "Threshold_km",
            "Network_Coverage_Pct",
            "Euclidean_Coverage_Pct",
            "Coverage_Difference_Pct_Points",
            "Euclidean_Only_Covered_Population"
        ]].round(4).to_string(index=False)
    )

    print("\nINDEPENDENT ROUTING VERIFICATION")
    print("-" * 45)

    print(
        f"Demand points verified: "
        f"{len(routing_validation)}"
    )

    print(
        f"Maximum absolute error: "
        f"{routing_validation['Absolute_Error_m'].max():.8f} m"
    )

    print(
        f"Successful checks: "
        f"{routing_validation['Validation_Passed'].sum()}"
        f"/{len(routing_validation)}"
    )

    print("Forward Dijkstra verification: PASSED")

    plot_distance_validation(
        results,
        coverage_table,
        figure_output,
        study_area_name,
        dpi
    )

    print("\nNetwork distance validation completed.")

    return (
        results,
        summary_table,
        coverage_table,
        routing_validation
    )
