
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path
from time import perf_counter


def compute_candidate_distances(
    candidates,
    blocks,
    G,
    weight="length"
):
    """Calculate residence-to-candidate network distances."""

    if not G.is_directed():
        raise ValueError("Expected a directed driving network.")

    if candidates.empty or blocks.empty:
        raise ValueError("Candidates or demand points are empty.")

    # Validate network edge weights
    for _, _, attributes in G.edges(data=True):

        length = attributes.get(weight)

        if length is None:
            raise ValueError(f"Missing edge weight: {weight}")

        if not np.isfinite(length) or length < 0:
            raise ValueError("Invalid network edge length.")

    candidate_nodes = candidates[
        "Node_ID"
    ].to_numpy(dtype=np.int64)

    demand_nodes = blocks[
        "Node_ID"
    ].to_numpy(dtype=np.int64)

    # Validate network node identifiers
    if not candidates["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid candidate network nodes.")

    if not blocks["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid residential network nodes.")

    # Initialize distance matrix
    distances = np.full(
        (len(candidates), len(blocks)),
        np.inf,
        dtype=np.float64
    )

    # Reverse the network to calculate residence-to-station
    # distances using one search per candidate
    reversed_graph = G.reverse(copy=False)

    start_time = perf_counter()

    print("\nCOMPUTING CANDIDATE NETWORK DISTANCES")
    print("-" * 45)

    for i, candidate_node in enumerate(candidate_nodes):

        shortest_paths = nx.single_source_dijkstra_path_length(
            reversed_graph,
            source=int(candidate_node),
            weight=weight
        )

        distances[i, :] = [
            shortest_paths.get(int(node), np.inf)
            for node in demand_nodes
        ]

        # Report computational progress
        if (
            (i + 1) % 50 == 0
            or i + 1 == len(candidates)
        ):

            print(
                f"Processed {i + 1:,} "
                f"of {len(candidates):,} candidates"
            )

    elapsed_time = perf_counter() - start_time

    print(
        f"Distance computation time: "
        f"{elapsed_time:,.2f} seconds"
    )

    return distances


def summarize_candidate_coverage(
    candidates,
    blocks,
    distances,
    thresholds
):
    """Summarize candidate coverage and additional population."""

    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    existing_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    total_population = population.sum()

    candidate_records = []
    upper_bound_records = []

    for radius in sorted(set(thresholds)):

        if radius <= 0:
            raise ValueError("Coverage radius must be positive.")

        # Existing population coverage
        existing_covered = (
            np.isfinite(existing_distances)
            & (existing_distances <= radius)
        )

        existing_uncovered = ~existing_covered

        baseline_population = population[
            existing_covered
        ].sum()

        underserved_population = population[
            existing_uncovered
        ].sum()

        # Candidate coverage matrix
        candidate_coverage = (
            np.isfinite(distances)
            & (distances <= radius)
        )

        # Only count demand not covered by existing stations
        additional_coverage = (
            candidate_coverage
            & existing_uncovered[np.newaxis, :]
        )

        # Population accessible from each candidate
        covered_population = (
            candidate_coverage @ population
        )

        # Newly covered population for each candidate
        additional_population = (
            additional_coverage @ population
        )

        covered_points = candidate_coverage.sum(axis=1)

        additional_points = additional_coverage.sum(axis=1)

        for i in range(len(candidates)):

            candidate_records.append({
                "Candidate_ID": candidates.iloc[i]["Candidate_ID"],
                "Node_ID": candidates.iloc[i]["Node_ID"],
                "City_Name": candidates.iloc[i]["City_Name"],
                "Radius_km": radius / 1000,
                "Covered_Demand_Points": covered_points[i],
                "Covered_Population": covered_population[i],
                "Additional_Demand_Points": additional_points[i],
                "Additional_Population": additional_population[i],
                "Additional_Coverage_Pct_Points": (
                    additional_population[i]
                    / total_population
                    * 100
                )
            })

        # Calculate theoretical coverage using all candidates
        any_candidate_covered = candidate_coverage.any(axis=0)

        maximum_covered = (
            existing_covered
            | any_candidate_covered
        )

        maximum_population = population[
            maximum_covered
        ].sum()

        additional_possible = population[
            existing_uncovered
            & any_candidate_covered
        ].sum()

        remaining_uncovered = population[
            ~maximum_covered
        ].sum()

        # Validate population accounting
        if not np.isclose(
            baseline_population + additional_possible,
            maximum_population,
            rtol=0,
            atol=0.000001
        ):
            raise ValueError("Coverage accounting failed.")

        if not np.isclose(
            maximum_population + remaining_uncovered,
            total_population,
            rtol=0,
            atol=0.000001
        ):
            raise ValueError("Population conservation failed.")

        if (
            additional_population
            > underserved_population + 0.000001
        ).any():
            raise ValueError("Additional population exceeds demand.")

        upper_bound_records.append({
            "Radius_km": radius / 1000,
            "Total_Population": total_population,
            "Baseline_Covered_Population": baseline_population,
            "Baseline_Uncovered_Population": underserved_population,
            "Baseline_Coverage_Pct": (
                baseline_population
                / total_population
                * 100
            ),
            "Candidates_With_Additional_Coverage": int(
                (additional_points > 0).sum()
            ),
            "Candidates_Without_Additional_Coverage": int(
                (additional_points == 0).sum()
            ),
            "Maximum_Additional_Population": additional_possible,
            "Maximum_Covered_Population": maximum_population,
            "Maximum_Coverage_Pct": (
                maximum_population
                / total_population
                * 100
            ),
            "Remaining_Uncovered_Population": remaining_uncovered,
            "Remaining_Uncovered_Points": int(
                (~maximum_covered).sum()
            )
        })

    candidate_summary = pd.DataFrame(
        candidate_records
    )

    upper_bound_summary = pd.DataFrame(
        upper_bound_records
    )

    candidate_summary = candidate_summary.sort_values(
        ["Radius_km", "Additional_Population", "Candidate_ID"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    return candidate_summary, upper_bound_summary


def prepare_candidate_distances(
    G,
    candidate_file,
    accessibility_file,
    matrix_output,
    candidate_summary_output,
    upper_bound_output,
    diagnostics_output,
    thresholds,
    primary_radius_m=5000,
    weight="length",
    validation_sample_size=30,
    random_seed=42
):
    """Prepare, validate and export candidate network distances."""

    print("\nCANDIDATE NETWORK DISTANCE PREPARATION")
    print("-" * 45)

    candidates = gpd.read_file(candidate_file)

    blocks = gpd.read_file(accessibility_file)

    if candidates.empty or blocks.empty:
        raise ValueError("Input datasets are empty.")

    # Validate required attributes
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
        raise ValueError("Missing input CRS.")

    if candidates.crs != blocks.crs:
        raise ValueError("Candidate and demand CRS mismatch.")

    if candidates.crs != G.graph["crs"]:
        raise ValueError("Network CRS mismatch.")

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

    if blocks["Node_ID"].isna().any():
        raise ValueError("Missing residential network nodes.")

    # Validate population and baseline distances
    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population estimates must be positive.")

    baseline_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    if (baseline_distances < 0).any():
        raise ValueError("Negative existing network distances.")

    # Standardize matrix row and column order
    candidates = candidates.sort_values(
        "Candidate_ID"
    ).reset_index(drop=True)

    blocks = blocks.sort_values(
        "GEOID20"
    ).reset_index(drop=True)

    thresholds = sorted(set(thresholds))

    if primary_radius_m not in thresholds:
        raise ValueError("Primary radius missing from thresholds.")

    print(f"Candidate locations: {len(candidates):,}")

    print(f"Residential demand points: {len(blocks):,}")

    print(f"Total residential population: {population.sum():,.2f}")

    print(
        f"Matrix dimensions: "
        f"{len(candidates):,} x {len(blocks):,}"
    )

    print(
        f"Candidate-demand relationships: "
        f"{len(candidates) * len(blocks):,}"
    )

    print("Routing algorithm: Dijkstra shortest path")
    print("Travel direction: Residence to candidate")
    print("Distance cutoff: None")

    # Calculate full network distances
    distances = compute_candidate_distances(
        candidates,
        blocks,
        G,
        weight=weight
    )

    # Validate matrix dimensions and values
    expected_shape = (
        len(candidates),
        len(blocks)
    )

    if distances.shape != expected_shape:
        raise ValueError("Incorrect distance matrix dimensions.")

    if np.isnan(distances).any():
        raise ValueError("Distance matrix contains NaN values.")

    if (distances < 0).any():
        raise ValueError("Distance matrix contains negative values.")

    finite_mask = np.isfinite(distances)

    finite_distances = distances[finite_mask]

    if finite_distances.size == 0:
        raise ValueError("No reachable candidate-demand pairs.")

    reachable_pairs = int(finite_mask.sum())

    unreachable_pairs = int((~finite_mask).sum())

    # Validate distances for shared network nodes
    candidate_nodes = candidates[
        "Node_ID"
    ].to_numpy(dtype=np.int64)

    demand_nodes = blocks[
        "Node_ID"
    ].to_numpy(dtype=np.int64)

    shared_nodes = (
        candidate_nodes[:, np.newaxis]
        == demand_nodes[np.newaxis, :]
    )

    if not np.allclose(
        distances[shared_nodes],
        0,
        rtol=0,
        atol=0.000001
    ):
        raise ValueError("Shared-node distance validation failed.")

    # Validate travel direction using direct forward routing
    rng = np.random.default_rng(random_seed)

    sample_size = min(
        validation_sample_size,
        distances.size
    )

    if sample_size <= 0:
        raise ValueError("Validation sample size must be positive.")

    sample_indices = rng.choice(
        distances.size,
        size=sample_size,
        replace=False
    )

    maximum_validation_error = 0.0

    for flat_index in sample_indices:

        row, column = np.unravel_index(
            flat_index,
            distances.shape
        )

        origin = int(demand_nodes[column])

        destination = int(candidate_nodes[row])

        try:

            direct_distance = nx.shortest_path_length(
                G,
                source=origin,
                target=destination,
                weight=weight,
                method="dijkstra"
            )

        except nx.NetworkXNoPath:

            direct_distance = np.inf

        matrix_distance = distances[row, column]

        if not np.isclose(
            direct_distance,
            matrix_distance,
            rtol=0,
            atol=0.000001
        ):
            raise ValueError("Direct routing validation failed.")

        if np.isfinite(direct_distance):

            error = abs(
                direct_distance - matrix_distance
            )

            maximum_validation_error = max(
                maximum_validation_error,
                error
            )

    print("\nDISTANCE MATRIX VALIDATION")
    print("-" * 45)

    print("Matrix dimensions: PASSED")
    print("Nonnegative distances: PASSED")
    print("Shared-node distances: PASSED")

    print(
        f"Direct forward routing validation "
        f"({sample_size} pairs): PASSED"
    )

    print(
        f"Maximum validation error: "
        f"{maximum_validation_error:.8f} m"
    )

    # Calculate coverage summaries
    candidate_summary, upper_bound_summary = (
        summarize_candidate_coverage(
            candidates,
            blocks,
            distances,
            thresholds
        )
    )

    # Matrix diagnostics
    diagnostics = pd.DataFrame([{
        "Candidates": len(candidates),
        "Demand_Points": len(blocks),
        "Total_Relationships": distances.size,
        "Reachable_Relationships": reachable_pairs,
        "Unreachable_Relationships": unreachable_pairs,
        "Reachable_Percentage": (
            reachable_pairs
            / distances.size
            * 100
        ),
        "Zero_Distance_Relationships": int(
            (distances == 0).sum()
        ),
        "Minimum_Distance_m": finite_distances.min(),
        "Mean_Distance_m": finite_distances.mean(),
        "Median_Distance_m": np.median(finite_distances),
        "P95_Distance_m": np.percentile(finite_distances, 95),
        "Maximum_Distance_m": finite_distances.max(),
        "Matrix_Memory_MiB": (
            distances.nbytes / 1024**2
        ),
        "Validation_Pairs": sample_size,
        "Maximum_Validation_Error_m": maximum_validation_error
    }])

    # Create output directories
    for output in [
        matrix_output,
        candidate_summary_output,
        upper_bound_output,
        diagnostics_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Save distances and identifiers together
    np.savez_compressed(
        matrix_output,
        distances_m=distances,
        candidate_ids=candidates[
            "Candidate_ID"
        ].to_numpy(dtype=str),
        candidate_node_ids=candidate_nodes,
        demand_ids=blocks[
            "GEOID20"
        ].to_numpy(dtype=str),
        demand_node_ids=demand_nodes,
        population=blocks[
            "Estimated_Population_2024"
        ].to_numpy(dtype=float),
        existing_distances_m=blocks[
            "Nearest_Distance_m"
        ].to_numpy(dtype=float)
    )

    # Validate saved matrix
    with np.load(
        matrix_output,
        allow_pickle=False
    ) as saved:

        if not np.array_equal(
            saved["distances_m"],
            distances
        ):
            raise ValueError("Saved matrix validation failed.")

        if not np.array_equal(
            saved["candidate_ids"],
            candidates["Candidate_ID"].to_numpy(dtype=str)
        ):
            raise ValueError("Saved candidate order mismatch.")

        if not np.array_equal(
            saved["demand_ids"],
            blocks["GEOID20"].to_numpy(dtype=str)
        ):
            raise ValueError("Saved demand order mismatch.")

    print("Saved matrix and identifiers: PASSED")

    # Export summary tables
    candidate_summary.to_csv(
        candidate_summary_output,
        index=False
    )

    upper_bound_summary.to_csv(
        upper_bound_output,
        index=False
    )

    diagnostics.to_csv(
        diagnostics_output,
        index=False
    )

    print("\nDISTANCE MATRIX DIAGNOSTICS")
    print("-" * 45)

    print(
        diagnostics.T.round(4).to_string(
            header=False
        )
    )

    print("\nTHEORETICAL MAXIMUM POPULATION COVERAGE")
    print("-" * 45)

    print(
        upper_bound_summary.round(3).to_string(
            index=False
        )
    )

    # Display the strongest individual candidates
    primary_candidates = candidate_summary[
        candidate_summary["Radius_km"]
        == primary_radius_m / 1000
    ]

    print(
        f"\nTOP 10 CANDIDATES: "
        f"{primary_radius_m / 1000:g} KM RADIUS"
    )

    print("-" * 45)

    print(
        primary_candidates[[
            "Candidate_ID",
            "City_Name",
            "Covered_Population",
            "Additional_Demand_Points",
            "Additional_Population",
            "Additional_Coverage_Pct_Points"
        ]].head(10).round(3).to_string(index=False)
    )

    print(f"\nDistance matrix saved to: {matrix_output}")

    print(
        f"Compressed matrix size: "
        f"{Path(matrix_output).stat().st_size / 1024**2:.2f} MiB"
    )

    print("\nCandidate network distance preparation completed.")

    return (
        distances,
        candidate_summary,
        upper_bound_summary,
        diagnostics
    )
