import numpy as np
import pandas as pd
import geopandas as gpd

from pathlib import Path
from time import perf_counter

from src.candidate_preparation import (
    prepare_candidate_locations
)

from src.candidate_distances import (
    compute_candidate_distances
)

from src.optimization import (
    load_optimization_inputs,
    greedy_mclp
)

from src.optimization_validation import (
    exact_mclp,
    evaluate_selected_locations
)


def run_candidate_spacing_sensitivity(
    G,
    boundary_file,
    station_file,
    accessibility_file,
    original_candidate_file,
    original_matrix_file,
    original_scenario_file,
    sensitivity_directory,
    summary_output,
    comparison_output,
    selected_output,
    spacing_values,
    original_spacing,
    station_separation_m,
    optimization_thresholds,
    station_scenarios,
    target_crs,
    random_seed=42,
    weight="length",
    study_area_name="Greater Iowa City Area",
    time_limit=300,
    tie_break="candidate_id"
):
    """Evaluate sensitivity to minimum candidate spacing."""

    print("\nCANDIDATE SPACING SENSITIVITY")
    print("-" * 50)

    if tie_break not in ("candidate_id", "distance"):
        raise ValueError("Invalid tie-breaking method.")

    print(f"Greedy tie-breaking rule: {tie_break}")

    spacing_values = sorted(set(spacing_values))

    if original_spacing not in spacing_values:
        raise ValueError(
            "Original candidate spacing must be included."
        )

    if any(
        not np.isfinite(spacing) or spacing <= 0
        for spacing in spacing_values
    ):
        raise ValueError("Invalid candidate spacing.")

    sensitivity_directory = Path(
        sensitivity_directory
    )

    sensitivity_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load original model inputs
    original_candidates, blocks, original_distances = (
        load_optimization_inputs(
            original_candidate_file,
            accessibility_file,
            original_matrix_file
        )
    )

    original_scenarios = pd.read_csv(
        original_scenario_file
    )

    summary_records = []

    comparison_records = []

    selected_records = []

    for spacing in spacing_values:

        print(
            f"\nCANDIDATE SPACING: {spacing:g} m"
        )

        print("-" * 50)

        start_time = perf_counter()

        # Reuse original candidates and matrix
        # for the reference configuration.
        if spacing == original_spacing:

            candidates = original_candidates.copy()

            distances = original_distances.copy()

            preparation_time = 0.0

            matrix_time = 0.0

            reused_original = True

            print(
                "Reusing original candidates "
                "and distance matrix."
            )

        else:

            reused_original = False

            spacing_directory = (
                sensitivity_directory
                / f"spacing_{spacing:g}m"
            )

            spacing_directory.mkdir(
                parents=True,
                exist_ok=True
            )

            candidate_file = (
                spacing_directory
                / "candidate_locations.gpkg"
            )

            candidate_summary_file = (
                spacing_directory
                / "candidate_summary.csv"
            )

            screening_file = (
                spacing_directory
                / "candidate_screening.csv"
            )

            # Generate alternative candidate locations
            preparation_start = perf_counter()

            prepare_candidate_locations(
                G=G,
                boundary_file=boundary_file,
                station_file=station_file,
                candidate_output=candidate_file,
                summary_output=candidate_summary_file,
                screening_output=screening_file,
                target_crs=target_crs,
                spacing_m=spacing,
                station_separation_m=station_separation_m,
                random_seed=random_seed
            )

            preparation_time = (
                perf_counter() - preparation_start
            )

            candidates = gpd.read_file(
                candidate_file
            )

            candidates = candidates.sort_values(
                "Candidate_ID"
            ).reset_index(drop=True)

            # Calculate candidate-to-demand distances
            matrix_start = perf_counter()

            distances = compute_candidate_distances(
                candidates,
                blocks,
                G,
                weight=weight
            )

            matrix_time = (
                perf_counter() - matrix_start
            )

            # Save alternative distance matrix
            np.savez_compressed(
                spacing_directory
                / "candidate_network_distances.npz",

                distances_m=distances,

                candidate_ids=candidates[
                    "Candidate_ID"
                ].astype(str).to_numpy(dtype=str),

                demand_ids=blocks[
                    "GEOID20"
                ].astype(str).to_numpy(dtype=str),

                candidate_node_ids=candidates[
                    "Node_ID"
                ].to_numpy(dtype=np.int64),

                demand_node_ids=blocks[
                    "Node_ID"
                ].to_numpy(dtype=np.int64),

                population=blocks[
                    "Estimated_Population_2024"
                ].to_numpy(dtype=float),

                existing_distances_m=blocks[
                    "Nearest_Distance_m"
                ].to_numpy(dtype=float)
            )

        # Validate candidate data and matrix
        if candidates.empty:
            raise ValueError(
                "Candidate dataset is empty."
            )

        if candidates.crs != blocks.crs:
            raise ValueError(
                "Candidate and demand CRS mismatch."
            )

        if candidates["Candidate_ID"].duplicated().any():
            raise ValueError(
                "Duplicate candidate identifiers."
            )

        if candidates["Node_ID"].duplicated().any():
            raise ValueError(
                "Duplicate candidate network nodes."
            )

        if distances.shape != (
            len(candidates),
            len(blocks)
        ):
            raise ValueError(
                "Incorrect candidate distance matrix shape."
            )

        if (
            np.isnan(distances).any()
            or (distances < 0).any()
        ):
            raise ValueError(
                "Invalid candidate network distances."
            )

        if len(candidates) < max(station_scenarios):
            raise ValueError(
                "Insufficient candidate locations."
            )

        candidate_counts = candidates[
            "City_Name"
        ].value_counts()

        print(
            f"Total candidates: {len(candidates):,}"
        )

        print(
            f"Distance matrix shape: {distances.shape}"
        )

        print(
            f"Candidate preparation time: "
            f"{preparation_time:.4f} seconds"
        )

        print(
            f"Distance matrix time: "
            f"{matrix_time:.4f} seconds"
        )

        print("\nCandidates by municipality:")

        print(
            candidate_counts.to_string()
        )

        total_greedy_time = 0.0

        total_exact_solver_time = 0.0

        # Evaluate both accessibility thresholds
        for radius in sorted(
            set(optimization_thresholds)
        ):

            for k in sorted(set(station_scenarios)):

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

                total_greedy_time += greedy_time

                greedy_summary = (
                    evaluate_selected_locations(
                        blocks,
                        distances,
                        greedy_indices,
                        radius,
                        k,
                        study_area_name
                    )
                )

                # Exact optimization benchmark
                exact_indices, solver_info = exact_mclp(
                    candidates,
                    blocks,
                    distances,
                    k=k,
                    radius=radius,
                    time_limit=time_limit
                )

                exact_summary = (
                    evaluate_selected_locations(
                        blocks,
                        distances,
                        exact_indices,
                        radius,
                        k,
                        study_area_name
                    )
                )

                total_exact_solver_time += (
                    solver_info["Solver_Time_s"]
                )

                greedy_gain = greedy_summary[
                    "Additional_Population"
                ]

                exact_gain = exact_summary[
                    "Additional_Population"
                ]

                if exact_gain < greedy_gain - 0.0001:

                    raise ValueError(
                        "Exact coverage is below "
                        "greedy coverage."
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

                # Retrieve the corresponding original
                # 500 m spacing scenario.
                reference = original_scenarios[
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

                if len(reference) != 1:

                    raise ValueError(
                        "Original scenario record missing "
                        "or duplicated."
                    )

                reference = reference.iloc[0]

                reference_coverage = reference[
                    "Coverage_Pct"
                ]

                reference_distance = reference[
                    "Weighted_Mean_Distance_km"
                ]

                coverage_change = (
                    greedy_summary["Coverage_Pct"]
                    - reference_coverage
                )

                distance_change = (
                    greedy_summary[
                        "Weighted_Mean_Distance_km"
                    ]
                    - reference_distance
                )

                # Original spacing must reproduce
                # the original optimization results.
                if spacing == original_spacing:

                    if not np.isclose(
                        greedy_gain,
                        reference[
                            "Additional_Population"
                        ],
                        atol=0.000001,
                        rtol=0
                    ):

                        raise ValueError(
                            "Original spacing failed "
                            "population validation."
                        )

                    if not np.isclose(
                        distance_change,
                        0,
                        atol=0.000001,
                        rtol=0
                    ):

                        raise ValueError(
                            "Original spacing failed "
                            "distance validation."
                        )

                greedy_locations = candidates.iloc[
                    greedy_indices
                ]

                exact_locations = candidates.iloc[
                    exact_indices
                ]

                greedy_ids = ";".join(
                    greedy_locations[
                        "Candidate_ID"
                    ].astype(str)
                )

                if spacing == original_spacing:
                    reference_ids = reference["Selected_Candidate_IDs"]
                    reference_ids = "" if pd.isna(reference_ids) else str(reference_ids)
                    if greedy_ids != reference_ids:
                        raise ValueError(
                            "Reference spacing failed candidate sequence validation."
                        )

                exact_ids = ";".join(
                    exact_locations[
                        "Candidate_ID"
                    ].astype(str)
                )

                greedy_cities = ";".join(
                    greedy_locations[
                        "City_Name"
                    ].astype(str)
                )

                exact_cities = ";".join(
                    exact_locations[
                        "City_Name"
                    ].astype(str)
                )

                comparison_records.append({

                    "Candidate_Spacing_m": spacing,
                    "Greedy_Tie_Break": tie_break,

                    "Existing_Station_Separation_m": (
                        station_separation_m
                    ),

                    "Candidate_Count": len(candidates),

                    "Radius_km": radius / 1000,

                    "Requested_Additional_Stations": k,

                    "Greedy_Selected_Stations": (
                        len(greedy_indices)
                    ),

                    "Exact_Selected_Stations": (
                        len(exact_indices)
                    ),

                    "Greedy_Candidate_IDs": greedy_ids,

                    "Exact_Candidate_IDs": exact_ids,

                    "Greedy_Selected_Cities": (
                        greedy_cities
                    ),

                    "Exact_Selected_Cities": (
                        exact_cities
                    ),

                    "Greedy_Additional_Population": (
                        greedy_gain
                    ),

                    "Exact_Additional_Population": (
                        exact_gain
                    ),

                    "Greedy_Coverage_Pct": (
                        greedy_summary["Coverage_Pct"]
                    ),

                    "Exact_Coverage_Pct": (
                        exact_summary["Coverage_Pct"]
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

                    "Absolute_Optimality_Gap_Population": (
                        absolute_gap
                    ),

                    "Relative_Optimality_Gap_Pct": (
                        relative_gap
                    ),

                    "Greedy_Matches_Optimum": (
                        absolute_gap <= 0.0001
                    ),

                    "Coverage_Change_vs_Reference_PP": (
                        coverage_change
                    ),

                    "Distance_Change_vs_Reference_km": (
                        distance_change
                    ),

                    "Greedy_Time_s": greedy_time,

                    **solver_info
                })

                # Save the final selected locations
                # for each spacing and threshold.
                if k == max(station_scenarios):

                    for method, indices in [
                        ("Greedy", greedy_indices),
                        ("Exact", exact_indices)
                    ]:

                        for order, index in enumerate(
                            indices,
                            start=1
                        ):

                            record = (
                                candidates.iloc[index]
                                .to_dict()
                            )

                            record[
                                "Candidate_Spacing_m"
                            ] = spacing

                            record[
                                "Radius_km"
                            ] = radius / 1000

                            record[
                                "Method"
                            ] = method

                            record["Greedy_Tie_Break"] = (
                                tie_break if method == "Greedy" else None
                            )

                            record[
                                "Additional_Stations"
                            ] = k

                            # Exact solutions have no
                            # sequential installation order.
                            record[
                                "Selection_Order"
                            ] = (
                                order
                                if method == "Greedy"
                                else None
                            )

                            selected_records.append(
                                record
                            )

        elapsed_time = (
            perf_counter() - start_time
        )

        summary_record = {

            "Candidate_Spacing_m": spacing,
            "Greedy_Tie_Break": tie_break,

            "Existing_Station_Separation_m": (
                station_separation_m
            ),

            "Candidate_Count": len(candidates),

            "Demand_Points": len(blocks),

            "Distance_Matrix_Pairs": distances.size,

            "Matrix_Size_MiB": (
                distances.nbytes / (1024 ** 2)
            ),

            "Candidate_Preparation_Time_s": (
                preparation_time
            ),

            "Distance_Matrix_Time_s": matrix_time,

            "Total_Greedy_Time_s": total_greedy_time,

            "Total_Exact_Solver_Time_s": (
                total_exact_solver_time
            ),

            "Total_Elapsed_Time_s": elapsed_time,

            "Reused_Original_Inputs": reused_original
        }

        for city in sorted(
            blocks["City_Name"].unique()
        ):

            summary_record[
                f"Candidates_{city.replace(' ', '_')}"
            ] = int(
                candidate_counts.get(city, 0)
            )

        summary_records.append(
            summary_record
        )

    # Convert results into output tables
    summary_table = pd.DataFrame(
        summary_records
    )

    comparison_table = pd.DataFrame(
        comparison_records
    )

    selected_locations = gpd.GeoDataFrame(
        selected_records,
        geometry="geometry",
        crs=original_candidates.crs
    )

    # Validate expected scenario counts
    expected_records = (
        len(spacing_values)
        * len(set(optimization_thresholds))
        * len(set(station_scenarios))
    )

    if len(comparison_table) != expected_records:

        raise ValueError(
            "Unexpected number of sensitivity records."
        )

    if not comparison_table[
        "Solver_Optimal"
    ].all():

        raise ValueError(
            "One or more exact solutions "
            "lack proven optimality."
        )

    # Coverage cannot decrease as stations are added.
    for _, group in comparison_table.groupby([
        "Candidate_Spacing_m",
        "Radius_km"
    ]):

        group = group.sort_values(
            "Requested_Additional_Stations"
        )

        for field in [
            "Greedy_Coverage_Pct",
            "Exact_Coverage_Pct"
        ]:

            if (
                np.diff(group[field])
                < -0.000001
            ).any():

                raise ValueError(
                    f"Nonmonotonic coverage: {field}"
                )

    # Create output directories
    for output in [
        summary_output,
        comparison_output,
        selected_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export results
    summary_table.to_csv(
        summary_output,
        index=False
    )

    comparison_table.to_csv(
        comparison_output,
        index=False
    )

    selected_locations.to_file(
        selected_output,
        layer="spacing_selected_candidates",
        driver="GPKG"
    )

    print("\nCANDIDATE SPACING SUMMARY")
    print("-" * 50)

    print(
        summary_table[[
            "Candidate_Spacing_m",
            "Candidate_Count",
            "Distance_Matrix_Pairs",
            "Matrix_Size_MiB",
            "Candidate_Preparation_Time_s",
            "Distance_Matrix_Time_s",
            "Reused_Original_Inputs"
        ]].round(4).to_string(index=False)
    )

    print("\nSENSITIVITY SCENARIO RESULTS")
    print("-" * 50)

    print(
        comparison_table[[
            "Candidate_Spacing_m",
            "Radius_km",
            "Requested_Additional_Stations",
            "Greedy_Coverage_Pct",
            "Exact_Coverage_Pct",
            "Relative_Optimality_Gap_Pct",
            "Greedy_Weighted_Distance_km",
            "Coverage_Change_vs_Reference_PP"
        ]].round(4).to_string(index=False)
    )

    final_results = comparison_table[
        comparison_table[
            "Requested_Additional_Stations"
        ] == max(station_scenarios)
    ]

    print("\nFINAL THREE-STATION COMPARISON")
    print("-" * 50)

    print(
        final_results[[
            "Candidate_Spacing_m",
            "Radius_km",
            "Candidate_Count",
            "Greedy_Coverage_Pct",
            "Exact_Coverage_Pct",
            "Greedy_Uncovered_Population",
            "Greedy_Weighted_Distance_km",
            "Greedy_Selected_Cities"
        ]].round(4).to_string(index=False)
    )

    print("\nSENSITIVITY VALIDATION")
    print("-" * 50)

    print("Candidate identifiers: PASSED")
    print("Distance matrix dimensions: PASSED")
    print("Reference scenario reproduction (population, distance, IDs): PASSED")
    print("Exact solver optimality: PASSED")
    print("Nondecreasing scenario coverage: PASSED")
    print("Expected scenario counts: PASSED")

    print(
        f"\nSensitivity configurations: "
        f"{len(summary_table)}"
    )

    print(
        f"Scenario comparison records: "
        f"{len(comparison_table)}"
    )

    print(
        f"Selected location records: "
        f"{len(selected_locations)}"
    )

    print(
        "\nCandidate spacing sensitivity completed."
    )

    return (
        summary_table,
        comparison_table,
        selected_locations
    )
