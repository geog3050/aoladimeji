import geopandas as gpd
import pandas as pd
import numpy as np

from pathlib import Path
from time import perf_counter


def load_optimization_inputs(
    candidate_file,
    accessibility_file,
    matrix_file
):
    """Load and align spatial data with the saved distance matrix."""

    candidates = gpd.read_file(candidate_file)

    blocks = gpd.read_file(accessibility_file)

    if candidates.empty or blocks.empty:
        raise ValueError("Optimization inputs are empty.")

    # Validate required fields
    candidate_fields = [
        "Candidate_ID",
        "Node_ID",
        "City_Name"
    ]

    demand_fields = [
        "GEOID20",
        "Node_ID",
        "City_Name",
        "Estimated_Population_2024",
        "Nearest_Distance_m"
    ]

    for field in candidate_fields:

        if field not in candidates.columns:
            raise ValueError(f"Missing candidate field: {field}")

    for field in demand_fields:

        if field not in blocks.columns:
            raise ValueError(f"Missing demand field: {field}")

    # Validate coordinate reference systems
    if candidates.crs is None or blocks.crs is None:
        raise ValueError("Missing spatial CRS.")

    if candidates.crs != blocks.crs:
        raise ValueError("Candidate and demand CRS mismatch.")

    # Validate identifiers
    for dataset, field in [
        (candidates, "Candidate_ID"),
        (candidates, "Node_ID"),
        (blocks, "GEOID20")
    ]:

        if dataset[field].isna().any():
            raise ValueError(f"Missing identifiers: {field}")

        if dataset[field].duplicated().any():
            raise ValueError(f"Duplicate identifiers: {field}")

    # Load saved distance matrix
    with np.load(
        matrix_file,
        allow_pickle=False
    ) as saved:

        distances = saved["distances_m"]

        candidate_ids = saved["candidate_ids"]

        demand_ids = saved["demand_ids"]

        candidate_nodes = saved["candidate_node_ids"]

        demand_nodes = saved["demand_node_ids"]

        saved_population = saved["population"]

        saved_existing_distances = (
            saved["existing_distances_m"]
        )

    candidates["Candidate_ID"] = (
        candidates["Candidate_ID"].astype(str)
    )

    blocks["GEOID20"] = (
        blocks["GEOID20"].astype(str)
    )

    # Verify that matrix identifiers match spatial datasets
    if set(candidate_ids) != set(candidates["Candidate_ID"]):
        raise ValueError("Candidate identifiers do not match.")

    if set(demand_ids) != set(blocks["GEOID20"]):
        raise ValueError("Demand identifiers do not match.")

    # Reorder datasets to match matrix rows and columns
    candidates = (
        candidates
        .set_index("Candidate_ID")
        .loc[candidate_ids]
        .reset_index()
    )

    blocks = (
        blocks
        .set_index("GEOID20")
        .loc[demand_ids]
        .reset_index()
    )

    # Validate matrix dimensions
    expected_shape = (
        len(candidates),
        len(blocks)
    )

    if distances.shape != expected_shape:
        raise ValueError("Incorrect distance matrix dimensions.")

    if np.isnan(distances).any():
        raise ValueError("Distance matrix contains NaN.")

    if (distances < 0).any():
        raise ValueError("Negative network distances.")

    # Validate network node alignment
    if not np.array_equal(
        candidate_nodes,
        candidates["Node_ID"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Candidate network node mismatch.")

    if not np.array_equal(
        demand_nodes,
        blocks["Node_ID"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Demand network node mismatch.")

    # Validate population estimates
    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    if not np.allclose(
        population,
        saved_population,
        rtol=0,
        atol=0.000001
    ):
        raise ValueError("Population estimates do not match.")

    # Validate existing accessibility distances
    existing_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    if (existing_distances < 0).any():
        raise ValueError("Negative existing distances.")

    if not np.allclose(
        existing_distances,
        saved_existing_distances,
        rtol=0,
        atol=0.000001,
        equal_nan=True
    ):
        raise ValueError("Existing accessibility mismatch.")

    print("Matrix and spatial data alignment: PASSED")

    return candidates, blocks, distances


def greedy_mclp(
    candidates,
    blocks,
    distances,
    k,
    radius,
    tie_break="candidate_id"
):
    """Maximize marginal coverage, with configurable tie-breaking."""

    if tie_break not in ("candidate_id", "distance"):
        raise ValueError("Invalid tie-breaking method.")

    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("Number of stations must be a nonnegative integer.")

    if k > len(candidates):
        raise ValueError("Requested stations exceed available candidates.")

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Coverage radius must be positive.")

    if distances.shape != (len(candidates), len(blocks)):
        raise ValueError("Distance matrix dimensions do not match.")

    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    existing_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    # Treat unreachable demand as infinite distance
    existing_distances = np.where(
        np.isfinite(existing_distances),
        existing_distances,
        np.inf
    )

    # Distance comparisons require a common reachable population.
    if tie_break == "distance" and not np.isfinite(existing_distances).all():
        raise ValueError(
            "Distance-based tie-breaking requires reachable baseline demand."
        )

    # Identify existing coverage
    covered = existing_distances <= radius

    baseline_covered = covered.copy()

    # Precompute candidate coverage
    candidate_coverage = (
        np.isfinite(distances)
        & (distances <= radius)
    )

    # Track selected candidates
    selected_indices = []

    selection_records = []

    available = np.ones(
        len(candidates),
        dtype=bool
    )

    # Track nearest-station distance
    nearest_distances = existing_distances.copy()

    total_population = population.sum()

    baseline_population = population[
        baseline_covered
    ].sum()

    print(
        f"\nGREEDY OPTIMIZATION: "
        f"{radius / 1000:g} KM RADIUS"
    )

    print("-" * 45)

    print(
        f"Baseline covered population: "
        f"{baseline_population:,.2f}"
    )

    print(
        f"Baseline uncovered population: "
        f"{population[~covered].sum():,.2f}"
    )

    # Sequentially select additional stations
    for iteration in range(1, k + 1):

        uncovered = ~covered

        # Stop when all demand is covered
        if not uncovered.any():

            print("All residential demand is covered.")
            break

        # Calculate remaining uncovered population
        remaining_population = np.where(
            uncovered,
            population,
            0.0
        )

        # Calculate marginal coverage of every candidate
        gains = candidate_coverage @ remaining_population

        # Exclude previously selected candidates
        gains[~available] = -np.inf

        maximum_gain = gains.max()

        # Stop if no candidate can improve coverage
        if not np.isfinite(maximum_gain) or maximum_gain <= 0:

            print("No additional population coverage is possible.")
            break

        # Identify candidates tied for the highest gain
        tied_indices = np.flatnonzero(
            available
            & np.isclose(
                gains,
                maximum_gain,
                rtol=0,
                atol=0.00000001
            )
        )

        # Preserve the number of candidates tied on coverage.
        eligible_indices = tied_indices

        # Among coverage ties, minimize weighted driving distance.
        if tie_break == "distance" and len(tied_indices) > 1:
            weighted_distances = np.array([
                np.average(
                    np.minimum(nearest_distances, distances[i]),
                    weights=population
                )
                for i in tied_indices
            ])

            eligible_indices = tied_indices[
                np.isclose(
                    weighted_distances,
                    weighted_distances.min(),
                    rtol=0,
                    atol=0.000001
                )
            ]

        # Resolve remaining ties using the smallest candidate ID.
        best_index = min(
            eligible_indices,
            key=lambda i: str(
                candidates.iloc[i]["Candidate_ID"]
            )
        )

        best_candidate = candidates.iloc[best_index]

        # Identify newly covered residential demand
        newly_covered = (
            candidate_coverage[best_index]
            & uncovered
        )

        marginal_population = population[
            newly_covered
        ].sum()

        marginal_points = int(
            newly_covered.sum()
        )

        # Update coverage and nearest-station distances
        covered = (
            covered
            | candidate_coverage[best_index]
        )

        nearest_distances = np.minimum(
            nearest_distances,
            distances[best_index]
        )

        # Record selected candidate
        selected_indices.append(best_index)

        available[best_index] = False

        covered_population = population[
            covered
        ].sum()

        uncovered_population = population[
            ~covered
        ].sum()

        cumulative_additional_population = population[
            covered & ~baseline_covered
        ].sum()

        coverage_pct = (
            covered_population
            / total_population
            * 100
        )

        selection_records.append({
            "Selection_Order": iteration,
            "Radius_km": radius / 1000,
            "Candidate_ID": best_candidate["Candidate_ID"],
            "Node_ID": best_candidate["Node_ID"],
            "City_Name": best_candidate["City_Name"],
            "Marginal_Demand_Points": marginal_points,
            "Marginal_Population": marginal_population,
            "Marginal_Coverage_Pct_Points": (
                marginal_population
                / total_population
                * 100
            ),
            "Cumulative_Additional_Population": (
                cumulative_additional_population
            ),
            "Total_Covered_Population": covered_population,
            "Remaining_Uncovered_Population": (
                uncovered_population
            ),
            "Coverage_Pct": coverage_pct,
            "Tied_Candidates": len(tied_indices)
        })

        print(f"\nIteration {iteration}")

        print(
            f"Selected candidate: "
            f"{best_candidate['Candidate_ID']}"
        )

        print(
            f"Municipality: "
            f"{best_candidate['City_Name']}"
        )

        print(
            f"Newly covered demand points: "
            f"{marginal_points:,}"
        )

        print(
            f"Newly covered population: "
            f"{marginal_population:,.2f}"
        )

        print(
            f"Remaining uncovered population: "
            f"{uncovered_population:,.2f}"
        )

        print(
            f"Total population coverage: "
            f"{coverage_pct:.4f}%"
        )

        print(
            f"Candidates tied for best gain: "
            f"{len(tied_indices)}"
        )

        # Validate population accounting
        if not np.isclose(
            covered_population + uncovered_population,
            total_population,
            rtol=0,
            atol=0.000001
        ):
            raise ValueError("Population conservation failed.")

        # Validate coverage against updated distances
        if not np.array_equal(
            covered,
            nearest_distances <= radius
        ):
            raise ValueError("Coverage and distance mismatch.")

    # Validate selected candidates
    if len(selected_indices) != len(set(selected_indices)):
        raise ValueError("Duplicate selected candidates.")

    # Validate cumulative marginal population
    total_marginal = sum(
        record["Marginal_Population"]
        for record in selection_records
    )

    final_additional_population = population[
        covered & ~baseline_covered
    ].sum()

    if not np.isclose(
        total_marginal,
        final_additional_population,
        rtol=0,
        atol=0.000001
    ):
        raise ValueError("Marginal coverage accounting failed.")

    # Marginal benefits should not increase
    marginal_gains = np.array([
        record["Marginal_Population"]
        for record in selection_records
    ])

    if (np.diff(marginal_gains) > 0.000001).any():
        raise ValueError("Marginal gains are not decreasing.")

    print("\nGREEDY OPTIMIZATION VALIDATION")
    print("-" * 45)

    print("Unique selected candidates: PASSED")
    print("Population conservation: PASSED")
    print("Marginal coverage accounting: PASSED")
    print("Coverage and distance consistency: PASSED")
    print("Nonincreasing marginal benefits: PASSED")

    print(
        f"Additional stations selected: "
        f"{len(selected_indices)} of {k}"
    )

    return selected_indices, selection_records


def summarize_scenario(
    population,
    baseline_distances,
    scenario_distances,
    radius,
    area_name,
    requested_stations,
    selected_stations
):
    """Calculate coverage and distance metrics for a scenario."""

    population = np.asarray(
        population,
        dtype=float
    )

    baseline_distances = np.asarray(
        baseline_distances,
        dtype=float
    )

    scenario_distances = np.asarray(
        scenario_distances,
        dtype=float
    )

    total_population = population.sum()

    if total_population <= 0:
        raise ValueError("Scenario population must be positive.")

    # Existing and scenario coverage
    baseline_covered = (
        np.isfinite(baseline_distances)
        & (baseline_distances <= radius)
    )

    scenario_covered = (
        np.isfinite(scenario_distances)
        & (scenario_distances <= radius)
    )

    newly_covered = (
        scenario_covered
        & ~baseline_covered
    )

    covered_population = population[
        scenario_covered
    ].sum()

    uncovered_population = population[
        ~scenario_covered
    ].sum()

    additional_population = population[
        newly_covered
    ].sum()

    baseline_coverage_pct = (
        population[baseline_covered].sum()
        / total_population
        * 100
    )

    coverage_pct = (
        covered_population
        / total_population
        * 100
    )

    # Reachability
    baseline_reachable = np.isfinite(
        baseline_distances
    )

    scenario_reachable = np.isfinite(
        scenario_distances
    )

    # Calculate population-weighted mean distances
    baseline_weighted_mean = np.nan

    scenario_weighted_mean = np.nan

    if baseline_reachable.any():

        baseline_weighted_mean = np.average(
            baseline_distances[baseline_reachable],
            weights=population[baseline_reachable]
        )

    if scenario_reachable.any():

        scenario_weighted_mean = np.average(
            scenario_distances[scenario_reachable],
            weights=population[scenario_reachable]
        )

    # Compare distance means only for identical reachable sets
    distance_reduction = np.nan

    distance_reduction_pct = np.nan

    if (
        np.array_equal(
            baseline_reachable,
            scenario_reachable
        )
        and np.isfinite(baseline_weighted_mean)
        and np.isfinite(scenario_weighted_mean)
    ):

        distance_reduction = (
            baseline_weighted_mean
            - scenario_weighted_mean
        )

        if baseline_weighted_mean > 0:

            distance_reduction_pct = (
                distance_reduction
                / baseline_weighted_mean
                * 100
            )

    return {
        "Area": area_name,
        "Radius_km": radius / 1000,
        "Requested_Additional_Stations": requested_stations,
        "Selected_Additional_Stations": selected_stations,
        "Demand_Points": len(population),
        "Total_Population": total_population,
        "Covered_Demand_Points": int(
            scenario_covered.sum()
        ),
        "Uncovered_Demand_Points": int(
            (~scenario_covered).sum()
        ),
        "Covered_Population": covered_population,
        "Uncovered_Population": uncovered_population,
        "Additional_Population": additional_population,
        "Baseline_Coverage_Pct": baseline_coverage_pct,
        "Coverage_Pct": coverage_pct,
        "Coverage_Improvement_Pct_Points": (
            coverage_pct - baseline_coverage_pct
        ),
        "Reachable_Population": population[
            scenario_reachable
        ].sum(),
        "Unreachable_Population": population[
            ~scenario_reachable
        ].sum(),
        "Baseline_Weighted_Distance_km": (
            baseline_weighted_mean / 1000
        ),
        "Weighted_Mean_Distance_km": (
            scenario_weighted_mean / 1000
        ),
        "Weighted_Distance_Reduction_km": (
            distance_reduction / 1000
        ),
        "Weighted_Distance_Reduction_Pct": (
            distance_reduction_pct
        )
    }


def run_location_optimization(
    candidate_file,
    accessibility_file,
    matrix_file,
    selected_output,
    selection_table_output,
    scenario_output,
    municipal_output,
    demand_output,
    thresholds,
    station_scenarios,
    primary_radius_m=5000,
    study_area_name="Greater Iowa City Area",
    tie_break="candidate_id"
):
    """Run greedy optimization and export expansion scenarios."""

    print("\nCHARGING STATION LOCATION OPTIMIZATION")
    print("-" * 45)

    start_time = perf_counter()

    candidates, blocks, distances = (
        load_optimization_inputs(
            candidate_file,
            accessibility_file,
            matrix_file
        )
    )

    thresholds = sorted(set(thresholds))

    station_scenarios = sorted(
        set(station_scenarios)
    )

    if not thresholds:
        raise ValueError("No optimization thresholds supplied.")

    if primary_radius_m not in thresholds:
        raise ValueError("Primary radius missing from thresholds.")

    if not station_scenarios or station_scenarios[0] != 0:
        raise ValueError("Scenarios must include baseline zero.")

    if any(
        not isinstance(k, (int, np.integer)) or k < 0
        for k in station_scenarios
    ):
        raise ValueError("Invalid station scenario.")

    if max(station_scenarios) > len(candidates):
        raise ValueError("Too many additional stations requested.")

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

    maximum_stations = max(
        station_scenarios
    )

    print(f"Candidate locations: {len(candidates):,}")

    print(f"Residential demand points: {len(blocks):,}")

    print(
        f"Total residential population: "
        f"{population.sum():,.2f}"
    )

    print(
        f"Maximum additional stations: "
        f"{maximum_stations}"
    )

    print("Optimization objective: Additional population coverage")
    print("Routing input: Precomputed network distance matrix")
    print(f"Tie-breaking rule: {tie_break}")

    selection_records = []

    scenario_records = []

    municipal_records = []

    selected_layers = []

    demand_results = blocks.copy()

    # Optimize separately for each coverage radius
    for radius in thresholds:

        selected_indices, records = greedy_mclp(
            candidates=candidates,
            blocks=blocks,
            distances=distances,
            k=maximum_stations,
            radius=radius,
            tie_break=tie_break
        )

        selection_records.extend(records)

        # Prepare selected candidate spatial output
        if selected_indices:

            selected = candidates.iloc[
                selected_indices
            ].copy()

            selected["Selection_Order"] = [
                record["Selection_Order"]
                for record in records
            ]

            selected["Radius_km"] = radius / 1000

            selected["Marginal_Population"] = [
                record["Marginal_Population"]
                for record in records
            ]

            selected["Marginal_Demand_Points"] = [
                record["Marginal_Demand_Points"]
                for record in records
            ]

            selected["Coverage_Pct"] = [
                record["Coverage_Pct"]
                for record in records
            ]

            selected_layers.append(selected)

        # Evaluate nested infrastructure expansion scenarios
        previous_distances = baseline_distances.copy()

        previous_coverage = None

        for k in station_scenarios:

            scenario_indices = selected_indices[:k]

            actual_stations = len(
                scenario_indices
            )

            scenario_distances = (
                baseline_distances.copy()
            )

            # Calculate nearest distance to existing or new stations
            if scenario_indices:

                new_station_distances = np.min(
                    distances[scenario_indices, :],
                    axis=0
                )

                scenario_distances = np.minimum(
                    baseline_distances,
                    new_station_distances
                )

            # Validate that accessibility never worsens
            if (
                scenario_distances
                > previous_distances + 0.000001
            ).any():
                raise ValueError("Scenario distances increased.")

            # Overall scenario results
            overall = summarize_scenario(
                population=population,
                baseline_distances=baseline_distances,
                scenario_distances=scenario_distances,
                radius=radius,
                area_name=study_area_name,
                requested_stations=k,
                selected_stations=actual_stations
            )

            overall["Selected_Candidate_IDs"] = ";".join(
                candidates.iloc[scenario_indices][
                    "Candidate_ID"
                ].astype(str)
            )

            scenario_records.append(overall)

            # Validate monotonic coverage
            if previous_coverage is not None:

                if (
                    overall["Coverage_Pct"]
                    < previous_coverage - 0.000001
                ):
                    raise ValueError("Scenario coverage decreased.")

            previous_coverage = overall["Coverage_Pct"]

            previous_distances = scenario_distances.copy()

            # Municipal scenario results
            city_covered_population = 0.0

            for city in sorted(set(city_names)):

                city_mask = city_names == city

                municipal_result = summarize_scenario(
                    population=population[city_mask],
                    baseline_distances=(
                        baseline_distances[city_mask]
                    ),
                    scenario_distances=(
                        scenario_distances[city_mask]
                    ),
                    radius=radius,
                    area_name=city,
                    requested_stations=k,
                    selected_stations=actual_stations
                )

                municipal_records.append(
                    municipal_result
                )

                city_covered_population += (
                    municipal_result["Covered_Population"]
                )

            # Validate municipal aggregation
            if not np.isclose(
                city_covered_population,
                overall["Covered_Population"],
                rtol=0,
                atol=0.000001
            ):
                raise ValueError("Municipal coverage mismatch.")

            # Store demand-level scenario results
            radius_label = f"{radius / 1000:g}km"

            distance_field = (
                f"Distance_{radius_label}_S{k}_m"
            )

            coverage_field = (
                f"Covered_{radius_label}_S{k}"
            )

            new_coverage_field = (
                f"Newly_Covered_{radius_label}_S{k}"
            )

            scenario_covered = (
                scenario_distances <= radius
            )

            baseline_covered = (
                baseline_distances <= radius
            )

            demand_results[distance_field] = np.where(
                np.isfinite(scenario_distances),
                scenario_distances,
                np.nan
            )

            demand_results[coverage_field] = (
                scenario_covered
            )

            demand_results[new_coverage_field] = (
                scenario_covered
                & ~baseline_covered
            )

    # Prepare output tables
    selection_columns = [
        "Selection_Order",
        "Radius_km",
        "Candidate_ID",
        "Node_ID",
        "City_Name",
        "Marginal_Demand_Points",
        "Marginal_Population",
        "Marginal_Coverage_Pct_Points",
        "Cumulative_Additional_Population",
        "Total_Covered_Population",
        "Remaining_Uncovered_Population",
        "Coverage_Pct",
        "Tied_Candidates"
    ]

    selection_table = pd.DataFrame(
        selection_records,
        columns=selection_columns
    )

    scenario_table = pd.DataFrame(
        scenario_records
    )

    municipal_table = pd.DataFrame(
        municipal_records
    )

    # Combine selected locations across radii
    if selected_layers:

        selected_locations = gpd.GeoDataFrame(
            pd.concat(
                selected_layers,
                ignore_index=True
            ),
            geometry="geometry",
            crs=candidates.crs
        )

    else:

        selected_locations = candidates.iloc[:0].copy()

        for field in [
            "Selection_Order",
            "Radius_km",
            "Marginal_Population",
            "Marginal_Demand_Points",
            "Coverage_Pct"
        ]:

            selected_locations[field] = pd.Series(
                dtype=float
            )

    # Validate selected location identifiers within each radius
    if selected_locations.duplicated(
        subset=["Radius_km", "Candidate_ID"]
    ).any():
        raise ValueError("Duplicate selected locations within radius.")

    # Create output directories
    for output in [
        selected_output,
        selection_table_output,
        scenario_output,
        municipal_output,
        demand_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export spatial outputs
    selected_locations.to_file(
        selected_output,
        layer="selected_candidates",
        driver="GPKG",
        index=False
    )

    demand_results.to_file(
        demand_output,
        layer="scenario_accessibility",
        driver="GPKG",
        index=False
    )

    # Export tabular outputs
    selection_table.to_csv(
        selection_table_output,
        index=False
    )

    scenario_table.to_csv(
        scenario_output,
        index=False
    )

    municipal_table.to_csv(
        municipal_output,
        index=False
    )

    print("\nSELECTED CHARGING STATION LOCATIONS")
    print("-" * 45)

    print(
        selection_table[[
            "Radius_km",
            "Selection_Order",
            "Candidate_ID",
            "City_Name",
            "Marginal_Population",
            "Remaining_Uncovered_Population",
            "Coverage_Pct"
        ]].round(4).to_string(index=False)
    )

    print("\nINFRASTRUCTURE EXPANSION SCENARIOS")
    print("-" * 45)

    print(
        scenario_table[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Selected_Additional_Stations",
            "Covered_Population",
            "Uncovered_Population",
            "Additional_Population",
            "Coverage_Pct",
            "Weighted_Mean_Distance_km",
            "Weighted_Distance_Reduction_Pct"
        ]].round(4).to_string(index=False)
    )

    print("\nPRIMARY RADIUS MUNICIPAL RESULTS")
    print("-" * 45)

    primary_municipal = municipal_table[
        municipal_table["Radius_km"]
        == primary_radius_m / 1000
    ]

    print(
        primary_municipal[[
            "Area",
            "Requested_Additional_Stations",
            "Additional_Population",
            "Uncovered_Population",
            "Coverage_Pct",
            "Weighted_Mean_Distance_km"
        ]].round(4).to_string(index=False)
    )

    print("\nSCENARIO VALIDATION")
    print("-" * 45)

    print("Nondecreasing population coverage: PASSED")
    print("Nonincreasing nearest-station distances: PASSED")
    print("Municipal population aggregation: PASSED")
    print("Unique selected candidates: PASSED")

    elapsed_time = perf_counter() - start_time

    print(
        f"\nTotal optimization time: "
        f"{elapsed_time:.2f} seconds"
    )

    print("\nCharging station location optimization completed.")

    return (
        selected_locations,
        selection_table,
        scenario_table,
        municipal_table,
        demand_results
    )