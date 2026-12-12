
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path
from pyproj import CRS


def nearest_station_distance(blocks, stations, G):
    """Calculate directed network distance to the nearest station."""

    # Validate required fields
    for field in ["Node_ID", "Estimated_Population_2024"]:

        if field not in blocks.columns:
            raise ValueError(f"Missing demand field: {field}")

    if "Node_ID" not in stations.columns:
        raise ValueError("Missing station Node_ID field.")

    if blocks.empty or stations.empty:
        raise ValueError("Demand or station dataset is empty.")

    if not G.is_directed():
        raise ValueError("Expected a directed driving network.")

    # Validate coordinate reference systems
    network_crs = CRS.from_user_input(G.graph["crs"])

    if blocks.crs != network_crs:
        raise ValueError("Demand CRS does not match network CRS.")

    if stations.crs != network_crs:
        raise ValueError("Station CRS does not match network CRS.")

    # Validate population weights
    population = blocks["Estimated_Population_2024"]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population weights must be positive.")

    # Validate network node IDs
    if not blocks["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid demand network nodes.")

    if not stations["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid station network nodes.")

    # Identify unique charging station nodes
    station_nodes = set(
        stations["Node_ID"].astype(int)
    )

    # Reverse the graph to calculate demand-to-station distances
    reversed_graph = G.reverse(copy=False)

    # Calculate shortest network distances
    distances = nx.multi_source_dijkstra_path_length(
        reversed_graph,
        sources=station_nodes,
        weight="length"
    )

    results = blocks.copy()

    # Assign nearest-station distance to each demand point
    results["Nearest_Distance_m"] = (
        results["Node_ID"].map(distances)
    )

    # Identify reachable demand points
    results["Reachable"] = np.isfinite(
        results["Nearest_Distance_m"]
    )

    # Convert meters to kilometers
    results["Nearest_Distance_km"] = (
        results["Nearest_Distance_m"] / 1000
    )

    return results


def coverage_by_threshold(dist, pop, thresholds):
    """Calculate population coverage at each distance threshold."""

    distances = np.asarray(dist, dtype=float)
    population = np.asarray(pop, dtype=float)

    if len(distances) != len(population):
        raise ValueError("Distance and population lengths differ.")

    if not np.isfinite(population).all():
        raise ValueError("Invalid population weights.")

    if (population < 0).any():
        raise ValueError("Negative population weights.")

    total_population = population.sum()

    if total_population <= 0:
        raise ValueError("Total population must be positive.")

    coverage = {}

    for threshold in thresholds:

        if threshold <= 0:
            raise ValueError("Thresholds must be positive.")

        covered = (
            np.isfinite(distances)
            & (distances <= threshold)
        )

        covered_population = population[covered].sum()

        uncovered_population = (
            total_population - covered_population
        )

        coverage[f"Covered_Pop_{threshold}m"] = (
            covered_population
        )

        coverage[f"Uncovered_Pop_{threshold}m"] = (
            uncovered_population
        )

        coverage[f"Coverage_{threshold}m_Pct"] = (
            covered_population / total_population * 100
        )

    return coverage


def summarize_accessibility(points, area_name, thresholds):
    """Summarize population-weighted network accessibility."""

    population = points["Estimated_Population_2024"]

    total_population = population.sum()

    reachable = points[points["Reachable"]].copy()

    unreachable = points[~points["Reachable"]].copy()

    reachable_population = (
        reachable["Estimated_Population_2024"].sum()
    )

    unreachable_population = (
        unreachable["Estimated_Population_2024"].sum()
    )

    summary = {
        "Area": area_name,
        "Demand_Points": len(points),
        "Total_Population": total_population,
        "Reachable_Points": len(reachable),
        "Unreachable_Points": len(unreachable),
        "Reachable_Population": reachable_population,
        "Unreachable_Population": unreachable_population,
        "Reachable_Population_Pct": (
            reachable_population / total_population * 100
        )
    }

    # Calculate distance statistics for reachable locations
    if not reachable.empty:

        distances = reachable["Nearest_Distance_m"]

        weights = reachable["Estimated_Population_2024"]

        summary["Mean_Distance_m"] = distances.mean()

        summary["Median_Distance_m"] = distances.median()

        summary["Std_Distance_m"] = distances.std()

        summary["Minimum_Distance_m"] = distances.min()

        summary["Maximum_Distance_m"] = distances.max()

        summary["P95_Distance_m"] = distances.quantile(0.95)

        summary["Weighted_Mean_Distance_m"] = np.average(
            distances,
            weights=weights
        )

    else:

        for field in [
            "Mean_Distance_m",
            "Median_Distance_m",
            "Std_Distance_m",
            "Minimum_Distance_m",
            "Maximum_Distance_m",
            "P95_Distance_m",
            "Weighted_Mean_Distance_m"
        ]:

            summary[field] = np.nan

    # Calculate population coverage
    coverage = coverage_by_threshold(
        points["Nearest_Distance_m"],
        population,
        thresholds
    )

    summary.update(coverage)

    return summary


def analyze_existing_accessibility(
    G,
    study_demand_file,
    regional_station_file,
    accessibility_output,
    summary_output,
    coverage_output,
    thresholds
):
    """Evaluate existing Level 2 charging accessibility."""

    # Read snapped residential demand and charging stations
    blocks = gpd.read_file(study_demand_file)

    stations = gpd.read_file(regional_station_file)

    # Validate municipal assignments
    if "City_Name" not in blocks.columns:
        raise ValueError("Missing City_Name field.")

    if blocks["City_Name"].isna().any():
        raise ValueError("Missing municipal assignments.")

    if "GEOID20" not in blocks.columns:
        raise ValueError("Missing GEOID20 field.")

    if blocks["GEOID20"].duplicated().any():
        raise ValueError("Duplicate residential demand IDs.")

    print("\nEXISTING EV CHARGING ACCESSIBILITY")
    print("-" * 45)

    print(f"Demand points: {len(blocks):,}")

    print(f"Regional charging stations: {len(stations):,}")

    print(
        f"Unique station nodes: "
        f"{stations['Node_ID'].nunique():,}"
    )

    print("Routing algorithm: Multi-source Dijkstra")

    print("Travel direction: Demand to charging station")

    print("Routing weight: Road length (meters)")

    # Calculate nearest-station distances
    results = nearest_station_distance(
        blocks,
        stations,
        G
    )

    # Add coverage indicators to each demand point
    for threshold in thresholds:

        results[f"Within_{threshold}m"] = (
            results["Reachable"]
            & (
                results["Nearest_Distance_m"]
                <= threshold
            )
        )

    # Validate population conservation
    original_population = (
        blocks["Estimated_Population_2024"].sum()
    )

    result_population = (
        results["Estimated_Population_2024"].sum()
    )

    if not np.isclose(
        original_population,
        result_population,
        rtol=0,
        atol=0.000001
    ):
        raise ValueError("Population conservation failed.")

    # Validate network distances
    if (
        results.loc[
            results["Reachable"],
            "Nearest_Distance_m"
        ] < 0
    ).any():

        raise ValueError("Negative network distances.")

    # Summarize the entire study area
    summaries = [
        summarize_accessibility(
            results,
            "Greater Iowa City Area",
            thresholds
        )
    ]

    # Summarize individual municipalities
    for city, subset in results.groupby("City_Name"):

        summaries.append(
            summarize_accessibility(
                subset,
                city,
                thresholds
            )
        )

    summary_table = pd.DataFrame(summaries)

    # Create population coverage table
    coverage_rows = []

    for summary in summaries:

        for threshold in thresholds:

            coverage_rows.append({
                "Area": summary["Area"],
                "Threshold_km": threshold / 1000,
                "Total_Population": (
                    summary["Total_Population"]
                ),
                "Covered_Population": (
                    summary[f"Covered_Pop_{threshold}m"]
                ),
                "Uncovered_Population": (
                    summary[f"Uncovered_Pop_{threshold}m"]
                ),
                "Coverage_Pct": (
                    summary[f"Coverage_{threshold}m_Pct"]
                )
            })

    coverage_table = pd.DataFrame(coverage_rows)

    # Validate increasing coverage across thresholds
    for area, subset in coverage_table.groupby("Area"):

        ordered = subset.sort_values("Threshold_km")

        differences = np.diff(
            ordered["Coverage_Pct"]
        )

        if (differences < -0.000001).any():

            raise ValueError(
                f"Coverage validation failed for {area}."
            )

    # Create output directories
    for output in [
        accessibility_output,
        summary_output,
        coverage_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export spatial accessibility results
    results.to_file(
        accessibility_output,
        driver="GPKG",
        index=False
    )

    # Export summary tables
    summary_table.to_csv(
        summary_output,
        index=False
    )

    coverage_table.to_csv(
        coverage_output,
        index=False
    )

    # Display overall accessibility results
    overall = summaries[0]

    print("\nOVERALL ACCESSIBILITY")
    print("-" * 45)

    print(
        f"Total population: "
        f"{overall['Total_Population']:,.2f}"
    )

    print(
        f"Reachable demand points: "
        f"{overall['Reachable_Points']:,}"
    )

    print(
        f"Unreachable demand points: "
        f"{overall['Unreachable_Points']:,}"
    )

    print(
        f"Unreachable population: "
        f"{overall['Unreachable_Population']:,.2f}"
    )

    print(
        f"Mean network distance: "
        f"{overall['Mean_Distance_m'] / 1000:.3f} km"
    )

    print(
        f"Population-weighted mean distance: "
        f"{overall['Weighted_Mean_Distance_m'] / 1000:.3f} km"
    )

    print(
        f"Median network distance: "
        f"{overall['Median_Distance_m'] / 1000:.3f} km"
    )

    print(
        f"95th percentile distance: "
        f"{overall['P95_Distance_m'] / 1000:.3f} km"
    )

    print(
        f"Maximum network distance: "
        f"{overall['Maximum_Distance_m'] / 1000:.3f} km"
    )

    # Display population coverage results
    print("\nPOPULATION COVERAGE")
    print("-" * 45)

    for threshold in thresholds:

        covered = overall[f"Covered_Pop_{threshold}m"]

        percent = overall[f"Coverage_{threshold}m_Pct"]

        print(
            f"Within {threshold / 1000:g} km: "
            f"{covered:,.2f} residents "
            f"({percent:.2f}%)"
        )

    # Display municipal accessibility results
    display_fields = [
        "Area",
        "Total_Population",
        "Weighted_Mean_Distance_m"
    ]

    for threshold in thresholds:

        display_fields.append(
            f"Coverage_{threshold}m_Pct"
        )

    print("\nACCESSIBILITY BY MUNICIPALITY")
    print("-" * 45)

    print(
        summary_table[display_fields]
        .round(2)
        .to_string(index=False)
    )

    print("\nNETWORK DISTANCE STATISTICS (METERS)")
    print("-" * 45)

    print(
        results["Nearest_Distance_m"]
        .describe()
        .round(2)
    )

    print("\nExisting accessibility analysis completed.")

    return results, summary_table, coverage_table
