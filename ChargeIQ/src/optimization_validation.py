import numpy as np
import pandas as pd
import geopandas as gpd

from pathlib import Path
from time import perf_counter
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, hstack, vstack, eye

from src.optimization import (
    load_optimization_inputs,
    greedy_mclp,
    summarize_scenario
)


def exact_mclp(
    candidates,
    blocks,
    distances,
    k,
    radius,
    time_limit=300
):
    """Solve the maximal covering location problem exactly."""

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

    n_candidates = len(candidates)

    if not isinstance(k, (int, np.integer)):
        raise ValueError("Station count must be an integer.")

    if k < 0 or k > n_candidates:
        raise ValueError("Invalid number of additional stations.")

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid accessibility radius.")

    if distances.shape != (
        n_candidates,
        len(blocks)
    ):
        raise ValueError("Invalid candidate distance matrix.")

    # Identify residential demand not already covered
    baseline_covered = baseline_distances <= radius

    uncovered = ~baseline_covered

    uncovered_population = population[uncovered]

    n_uncovered = int(uncovered.sum())

    # Baseline scenario
    if k == 0:

        return [], {
            "Solver_Status": "Baseline",
            "Solver_Optimal": True,
            "Solver_Time_s": 0.0,
            "Solver_MIP_Gap": 0.0,
            "Solver_Additional_Population": 0.0
        }

    # If existing stations already cover everyone,
    # all candidate combinations have equal coverage.
    if n_uncovered == 0:

        selected_indices = list(range(k))

        return selected_indices, {
            "Solver_Status": "Already fully covered",
            "Solver_Optimal": True,
            "Solver_Time_s": 0.0,
            "Solver_MIP_Gap": 0.0,
            "Solver_Additional_Population": 0.0
        }

    # Candidate-to-uncovered-demand coverage matrix
    coverage = (
        np.isfinite(distances[:, uncovered])
        & (distances[:, uncovered] <= radius)
    )

    # Decision variables:
    # x = candidate selection
    # y = uncovered demand coverage
    #
    # SciPy minimizes an objective, so population
    # weights are multiplied by -1.

    objective = np.concatenate([
        np.zeros(n_candidates),
        -uncovered_population
    ])

    n_variables = n_candidates + n_uncovered

    # Constraint 1:
    # Select exactly k candidate locations
    station_constraint = csr_matrix(
        np.concatenate([
            np.ones(n_candidates),
            np.zeros(n_uncovered)
        ]).reshape(1, -1)
    )

    # Constraint 2:
    # A demand point can only be covered if at least
    # one selected candidate is within the radius.
    #
    # y_i - sum(a_ij * x_j) <= 0

    coverage_constraint = hstack([
        -csr_matrix(coverage.T.astype(float)),
        eye(n_uncovered, format="csr")
    ], format="csr")

    constraint_matrix = vstack([
        station_constraint,
        coverage_constraint
    ], format="csr")

    lower_bounds = np.concatenate([
        [float(k)],
        np.full(n_uncovered, -np.inf)
    ])

    upper_bounds = np.concatenate([
        [float(k)],
        np.zeros(n_uncovered)
    ])

    constraints = LinearConstraint(
        constraint_matrix,
        lower_bounds,
        upper_bounds
    )

    # All variables are binary
    bounds = Bounds(
        np.zeros(n_variables),
        np.ones(n_variables)
    )

    integrality = np.ones(
        n_variables,
        dtype=int
    )

    start_time = perf_counter()

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "time_limit": time_limit,
            "mip_rel_gap": 0.0,
            "disp": False
        }
    )

    elapsed_time = perf_counter() - start_time

    if result.x is None:

        raise RuntimeError(
            f"Exact optimization failed: {result.message}"
        )

    # Only describe the solution as exact if the
    # solver confirms optimality.
    optimal = (
        result.success
        and result.status == 0
    )

    if not optimal:

        raise RuntimeError(
            "Solver did not prove optimality. "
            f"Status: {result.message}"
        )

    if not np.allclose(
        result.x,
        np.round(result.x),
        atol=0.000001,
        rtol=0
    ):

        raise ValueError(
            "Solver returned nonbinary decision variables."
        )

    selected_indices = np.flatnonzero(
        result.x[:n_candidates] > 0.5
    ).tolist()

    if len(selected_indices) != k:

        raise ValueError(
            "Incorrect number of selected candidates."
        )

    # Independently recalculate population coverage
    # using the selected candidate indices.
    newly_covered = coverage[
        selected_indices, :
    ].any(axis=0)

    additional_population = (
        uncovered_population[newly_covered].sum()
    )

    solver_population = -float(result.fun)

    if not np.isclose(
        additional_population,
        solver_population,
        atol=0.0001,
        rtol=0
    ):

        raise ValueError(
            "Solver objective does not match "
            "recalculated population coverage."
        )

    solver_gap = getattr(
        result,
        "mip_gap",
        np.nan
    )

    if solver_gap is None:
        solver_gap = np.nan

    return selected_indices, {
        "Solver_Status": str(result.message),
        "Solver_Optimal": bool(optimal),
        "Solver_Time_s": elapsed_time,
        "Solver_MIP_Gap": float(solver_gap),
        "Solver_Additional_Population": (
            additional_population
        )
    }


def evaluate_selected_locations(
    blocks,
    distances,
    selected_indices,
    radius,
    requested_stations,
    study_area_name
):
    """Evaluate a selected charging station combination."""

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

    scenario_distances = baseline_distances.copy()

    if selected_indices:

        candidate_distances = np.min(
            distances[selected_indices, :],
            axis=0
        )

        scenario_distances = np.minimum(
            baseline_distances,
            candidate_distances
        )

    return summarize_scenario(
        population=population,
        baseline_distances=baseline_distances,
        scenario_distances=scenario_distances,
        radius=radius,
        area_name=study_area_name,
        requested_stations=requested_stations,
        selected_stations=len(selected_indices)
    )


def validate_small_exact_problem():
    """Test exact optimization against a known solution."""

    # Three residential demand points
    # with populations of 100, 80 and 60.
    blocks = pd.DataFrame({
        "Estimated_Population_2024": [
            100.0, 80.0, 60.0
        ],
        "Nearest_Distance_m": [
            10000.0, 10000.0, 10000.0
        ]
    })

    candidates = pd.DataFrame({
        "Candidate_ID": ["A", "B", "C"]
    })

    # Candidate A covers points 1 and 2.
    # Candidate B covers points 1 and 3.
    # Candidate C covers point 3.
    distances = np.array([
        [1000, 1000, 6000],
        [1000, 6000, 1000],
        [6000, 6000, 1000]
    ], dtype=float)

    selected_one, result_one = exact_mclp(
        candidates,
        blocks,
        distances,
        k=1,
        radius=3000
    )

    selected_two, result_two = exact_mclp(
        candidates,
        blocks,
        distances,
        k=2,
        radius=3000
    )

    # Known optimum for one station = 180 residents
    if not np.isclose(
        result_one["Solver_Additional_Population"],
        180.0
    ):
        raise ValueError(
            "Single-station test failed."
        )

    # Known optimum for two stations = 240 residents
    if not np.isclose(
        result_two["Solver_Additional_Population"],
        240.0
    ):
        raise ValueError(
            "Two-station test failed."
        )

    print("Known one-station optimum: PASSED")
    print("Known two-station optimum: PASSED")


def run_optimization_validation(
    candidate_file,
    accessibility_file,
    matrix_file,
    original_scenario_file,
    comparison_output,
    exact_locations_output,
    cross_threshold_output,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios,
    study_area_name="Greater Iowa City Area",
    time_limit=300,
    tie_break="candidate_id"
):
    """Compare greedy and exact location optimization."""

    if tie_break not in ("candidate_id", "distance"):
        raise ValueError("Invalid tie-breaking method.")

    print("\nGREEDY VERSUS EXACT OPTIMIZATION")
    print(f"Greedy tie-breaking: {tie_break}")
    print("-" * 50)

    # Validate the exact solver on a known problem
    print("\nSYNTHETIC OPTIMIZATION TEST")
    print("-" * 50)

    validate_small_exact_problem()

    candidates, blocks, distances = (
        load_optimization_inputs(
            candidate_file,
            accessibility_file,
            matrix_file
        )
    )

    original_scenarios = pd.read_csv(
        original_scenario_file
    )

    comparison_records = []

    exact_location_records = []

    cross_threshold_records = []

    for radius in sorted(
        set(optimization_thresholds)
    ):

        for k in sorted(set(station_scenarios)):

            print(
                f"\nEvaluating {radius / 1000:g} km "
                f"threshold with {k} additional stations"
            )

            # Greedy optimization
            greedy_start = perf_counter()

            greedy_indices, _ = greedy_mclp(
                candidates,
                blocks,
                distances,
                k=k,
                radius=radius,
                tie_break=tie_break
            )

            greedy_time = (
                perf_counter() - greedy_start
            )

            greedy_summary = evaluate_selected_locations(
                blocks,
                distances,
                greedy_indices,
                radius,
                k,
                study_area_name
            )

            # Exact optimization
            exact_indices, solver_info = exact_mclp(
                candidates,
                blocks,
                distances,
                k=k,
                radius=radius,
                time_limit=time_limit
            )

            exact_summary = evaluate_selected_locations(
                blocks,
                distances,
                exact_indices,
                radius,
                k,
                study_area_name
            )

            greedy_gain = greedy_summary[
                "Additional_Population"
            ]

            exact_gain = exact_summary[
                "Additional_Population"
            ]

            # The exact optimum cannot be worse
            # than a feasible greedy solution.
            if exact_gain < greedy_gain - 0.0001:

                raise ValueError(
                    "Exact coverage is below greedy coverage."
                )

            absolute_gap = max(
                0.0,
                exact_gain - greedy_gain
            )

            relative_gap = (
                absolute_gap / exact_gain * 100
                if exact_gain > 0
                else 0.0
            )

            greedy_ids = (
                candidates.iloc[greedy_indices][
                    "Candidate_ID"
                ].astype(str).tolist()
            )

            exact_ids = (
                candidates.iloc[exact_indices][
                    "Candidate_ID"
                ].astype(str).tolist()
            )

            # Check consistency with the primary optimization outputs
            original = original_scenarios[
                (
                    original_scenarios["Radius_km"]
                    == radius / 1000
                )
                & (
                    original_scenarios[
                        "Requested_Additional_Stations"
                    ] == k
                )
            ]

            if len(original) != 1:

                raise ValueError(
                    "Primary scenario record missing "
                    "or duplicated."
                )

            if not np.isclose(
                greedy_gain,
                original.iloc[0][
                    "Additional_Population"
                ],
                atol=0.000001,
                rtol=0
            ):

                raise ValueError(
                    "Greedy coverage differs from primary optimization."
                )

            primary = original.iloc[0]
            primary_ids = (
                "" if pd.isna(primary["Selected_Candidate_IDs"])
                else str(primary["Selected_Candidate_IDs"])
            )

            if primary_ids != ";".join(greedy_ids):
                raise ValueError(
                    "Greedy candidate sequence differs from primary optimization."
                )

            if not np.isclose(
                greedy_summary["Weighted_Mean_Distance_km"],
                primary["Weighted_Mean_Distance_km"],
                atol=0.000001,
                rtol=0,
                equal_nan=True
            ):
                raise ValueError(
                    "Greedy weighted distance differs from primary optimization."
                )

            comparison_records.append({
                "Greedy_Tie_Break": tie_break,
                "Radius_km": radius / 1000,

                "Requested_Additional_Stations": k,

                "Greedy_Selected_Stations": (
                    len(greedy_indices)
                ),

                "Exact_Selected_Stations": (
                    len(exact_indices)
                ),

                "Greedy_Candidate_IDs": (
                    ";".join(greedy_ids)
                ),

                "Exact_Candidate_IDs": (
                    ";".join(exact_ids)
                ),

                "Greedy_Additional_Population": (
                    greedy_gain
                ),

                "Exact_Additional_Population": (
                    exact_gain
                ),

                "Absolute_Optimality_Gap_Population": (
                    absolute_gap
                ),

                "Relative_Optimality_Gap_Pct": (
                    relative_gap
                ),

                "Greedy_Coverage_Pct": (
                    greedy_summary["Coverage_Pct"]
                ),

                "Exact_Coverage_Pct": (
                    exact_summary["Coverage_Pct"]
                ),

                "Coverage_Gap_Pct_Points": (
                    exact_summary["Coverage_Pct"]
                    - greedy_summary["Coverage_Pct"]
                ),

                "Greedy_Uncovered_Population": (
                    greedy_summary[
                        "Uncovered_Population"
                    ]
                ),

                "Exact_Uncovered_Population": (
                    exact_summary[
                        "Uncovered_Population"
                    ]
                ),

                "Greedy_Weighted_Distance_km": (
                    greedy_summary[
                        "Weighted_Mean_Distance_km"
                    ]
                ),

                "Exact_Weighted_Distance_km": (
                    exact_summary[
                        "Weighted_Mean_Distance_km"
                    ]
                ),

                "Greedy_Matches_Optimum": (
                    absolute_gap <= 0.0001
                ),

                "Same_Candidate_Combination": (
                    set(greedy_ids) == set(exact_ids)
                ),

                "Greedy_Time_s": greedy_time,

                **solver_info
            })

            # Store exact candidate locations
            for index in exact_indices:

                candidate = (
                    candidates.iloc[index].to_dict()
                )

                candidate["Optimization_Radius_km"] = (
                    radius / 1000
                )

                candidate["Additional_Stations"] = k

                exact_location_records.append(
                    candidate
                )

            # Evaluate both methods at all thresholds
            for method, indices in [
                ("Greedy", greedy_indices),
                ("Exact", exact_indices)
            ]:

                for evaluation_radius in sorted(
                    set(evaluation_thresholds)
                ):

                    summary = evaluate_selected_locations(
                        blocks,
                        distances,
                        indices,
                        evaluation_radius,
                        k,
                        study_area_name
                    )

                    summary["Method"] = method
                    summary["Greedy_Tie_Break"] = tie_break if method == "Greedy" else "not_applicable"

                    summary["Optimization_Radius_km"] = (
                        radius / 1000
                    )

                    summary["Evaluation_Radius_km"] = (
                        evaluation_radius / 1000
                    )

                    summary["Selected_Candidate_IDs"] = (
                        ";".join(
                            candidates.iloc[indices][
                                "Candidate_ID"
                            ].astype(str)
                        )
                    )

                    cross_threshold_records.append(
                        summary
                    )

            print(
                f"Greedy additional population: "
                f"{greedy_gain:,.4f}"
            )

            print(
                f"Exact additional population: "
                f"{exact_gain:,.4f}"
            )

            print(
                f"Relative optimality gap: "
                f"{relative_gap:.6f}%"
            )

            print(
                f"Solver optimality confirmed: "
                f"{solver_info['Solver_Optimal']}"
            )

    comparison = pd.DataFrame(
        comparison_records
    )

    cross_threshold = pd.DataFrame(
        cross_threshold_records
    )

    exact_locations = gpd.GeoDataFrame(
        exact_location_records,
        geometry="geometry",
        crs=candidates.crs
    )

    # Validate expected scenario counts
    expected_comparisons = (
        len(set(optimization_thresholds))
        * len(set(station_scenarios))
    )

    if len(comparison) != expected_comparisons:

        raise ValueError(
            "Unexpected number of comparison records."
        )

    expected_cross_threshold = (
        expected_comparisons
        * len(set(evaluation_thresholds))
        * 2
    )

    if len(cross_threshold) != expected_cross_threshold:

        raise ValueError(
            "Unexpected cross-threshold record count."
        )

    if not comparison["Solver_Optimal"].all():

        raise ValueError(
            "One or more solutions lack proven optimality."
        )

    # Export results
    for output in [
        comparison_output,
        exact_locations_output,
        cross_threshold_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    comparison.to_csv(
        comparison_output,
        index=False
    )

    exact_locations.to_file(
        exact_locations_output,
        layer="exact_selected_candidates",
        driver="GPKG"
    )

    cross_threshold.to_csv(
        cross_threshold_output,
        index=False
    )

    print("\nOPTIMIZATION VALIDATION SUMMARY")
    print("-" * 50)

    print(
        comparison[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Greedy_Coverage_Pct",
            "Exact_Coverage_Pct",
            "Absolute_Optimality_Gap_Population",
            "Relative_Optimality_Gap_Pct",
            "Greedy_Matches_Optimum"
        ]].round(6).to_string(index=False)
    )

    print("\nSELECTED CANDIDATE COMPARISON")
    print("-" * 50)

    print(
        comparison[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Greedy_Candidate_IDs",
            "Exact_Candidate_IDs",
            "Same_Candidate_Combination"
        ]].to_string(index=False)
    )

    print("\nCOMPUTATIONAL PERFORMANCE")
    print("-" * 50)

    print(
        comparison[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Greedy_Time_s",
            "Solver_Time_s",
            "Solver_MIP_Gap",
            "Solver_Optimal"
        ]].round(6).to_string(index=False)
    )

    print("\nFINAL CROSS-THRESHOLD COMPARISON")
    print("-" * 50)

    final_results = cross_threshold[
        cross_threshold[
            "Requested_Additional_Stations"
        ] == max(station_scenarios)
    ]

    print(
        final_results[[
            "Method",
            "Optimization_Radius_km",
            "Evaluation_Radius_km",
            "Coverage_Pct",
            "Uncovered_Population",
            "Weighted_Mean_Distance_km"
        ]].round(4).to_string(index=False)
    )

    nonbaseline = comparison[
        comparison[
            "Requested_Additional_Stations"
        ] > 0
    ]

    matched = nonbaseline[
        "Greedy_Matches_Optimum"
    ].sum()

    print("\nFINAL VALIDATION CHECKS")
    print("-" * 50)

    print("Synthetic optimization tests: PASSED")
    print("Primary greedy coverage, candidate sequence and distance: PASSED")
    print("Exact objective recalculation: PASSED")
    print("Exact solver optimality: PASSED")
    print("Expected scenario counts: PASSED")

    print(
        f"\nGreedy solutions matching exact optimum: "
        f"{matched}/{len(nonbaseline)}"
    )

    print(
        f"Comparison records: {len(comparison)}"
    )

    print(
        f"Cross-threshold records: "
        f"{len(cross_threshold)}"
    )

    print("\nOptimization validation completed.")

    return (
        comparison,
        exact_locations,
        cross_threshold
    )
