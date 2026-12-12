
import numpy as np
import pandas as pd
import geopandas as gpd

from pathlib import Path
from shapely.geometry import Point
from pyproj import CRS

from src.optimization import (
    load_optimization_inputs,
    greedy_mclp
)

from src.optimization_validation import (
    evaluate_selected_locations
)


def compare_tiebreak_methods(
    candidates,
    blocks,
    distances,
    exact_results,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios,
    study_area_name
):
    """Compare original and distance-based tie-breaking."""

    comparison_records = []

    selection_records = []

    selected_location_records = []

    cross_threshold_records = []

    maximum_stations = max(
        station_scenarios
    )

    for radius in sorted(
        set(optimization_thresholds)
    ):

        # Original candidate-ID tie-breaking
        original_indices, _ = greedy_mclp(
            candidates,
            blocks,
            distances,
            k=maximum_stations,
            radius=radius,
            tie_break="candidate_id"
        )

        # Alternative distance-based tie-breaking
        alternative_indices, alternative_records = (
            greedy_mclp(
                candidates,
                blocks,
                distances,
                k=maximum_stations,
                radius=radius,
                tie_break="distance"
            )
        )

        # Reconstruct distance diagnostics for the selected sequence.
        population = blocks["Estimated_Population_2024"].to_numpy(dtype=float)
        current = blocks["Nearest_Distance_m"].to_numpy(dtype=float).copy()
        available = np.ones(len(candidates), dtype=bool)
        coverage = np.isfinite(distances) & (distances <= radius)
        for index, record in zip(alternative_indices, alternative_records):
            gains = coverage @ np.where(current > radius, population, 0.0)
            tied = np.flatnonzero(available & np.isclose(
                gains, gains[index], atol=1e-8, rtol=0
            ))
            scores = np.array([
                np.average(np.minimum(current, distances[i]), weights=population)
                for i in tied
            ])
            previous = np.average(current, weights=population)
            current = np.minimum(current, distances[index])
            weighted = np.average(current, weights=population)
            record["Distance_Tied_Candidates"] = int(np.isclose(
                scores, scores.min(), atol=1e-6, rtol=0
            ).sum())
            record["Weighted_Mean_Distance_km"] = weighted / 1000
            record["Marginal_Distance_Reduction_m"] = previous - weighted
            available[index] = False
        selection_records.extend(alternative_records)

        for k in sorted(set(station_scenarios)):

            original_selected = (
                original_indices[:k]
            )

            alternative_selected = (
                alternative_indices[:k]
            )

            original = evaluate_selected_locations(
                blocks,
                distances,
                original_selected,
                radius,
                k,
                study_area_name
            )

            alternative = (
                evaluate_selected_locations(
                    blocks,
                    distances,
                    alternative_selected,
                    radius,
                    k,
                    study_area_name
                )
            )

            exact = exact_results[
                (
                    exact_results["Radius_km"]
                    == radius / 1000
                )
                & (
                    exact_results[
                        "Requested_Additional_Stations"
                    ] == k
                )
            ]

            if len(exact) != 1:
                raise ValueError(
                    "Missing exact optimization benchmark."
                )

            exact = exact.iloc[0]

            exact_gain = float(
                exact["Exact_Additional_Population"]
            )

            original_gain = original[
                "Additional_Population"
            ]

            alternative_gain = alternative[
                "Additional_Population"
            ]

            if original_gain > exact_gain + 0.0001:
                raise ValueError("Original coverage exceeds the exact optimum.")

            if exact.get("Greedy_Tie_Break") == "distance":
                expected_ids = ";".join(candidates.iloc[alternative_selected]["Candidate_ID"].astype(str))
                actual_ids = exact["Greedy_Candidate_IDs"]
                actual_ids = "" if pd.isna(actual_ids) else str(actual_ids)
                if expected_ids != actual_ids or not np.isclose(
                    alternative["Weighted_Mean_Distance_km"],
                    exact["Greedy_Weighted_Distance_km"], atol=1e-6, rtol=0
                ):
                    raise ValueError("Distance tie-break does not match the primary validation results.")

            if alternative_gain > (
                exact_gain + 0.0001
            ):
                raise ValueError(
                    "Alternative coverage exceeds "
                    "the exact optimum."
                )

            gap = max(
                0.0,
                exact_gain - alternative_gain
            )

            relative_gap = (
                gap / exact_gain * 100
                if exact_gain > 0
                else 0.0
            )

            original_distance = original[
                "Weighted_Mean_Distance_km"
            ]

            alternative_distance = alternative[
                "Weighted_Mean_Distance_km"
            ]

            distance_improvement = (
                original_distance
                - alternative_distance
            )

            original_locations = candidates.iloc[
                original_selected
            ]

            alternative_locations = candidates.iloc[
                alternative_selected
            ]

            comparison_records.append({

                "Radius_km": radius / 1000,

                "Requested_Additional_Stations": k,

                "Original_Selected_Stations": (
                    len(original_selected)
                ),

                "Alternative_Selected_Stations": (
                    len(alternative_selected)
                ),

                "Original_Candidate_IDs": ";".join(
                    original_locations[
                        "Candidate_ID"
                    ].astype(str)
                ),

                "Alternative_Candidate_IDs": ";".join(
                    alternative_locations[
                        "Candidate_ID"
                    ].astype(str)
                ),

                "Original_Selected_Cities": ";".join(
                    original_locations[
                        "City_Name"
                    ].astype(str)
                ),

                "Alternative_Selected_Cities": ";".join(
                    alternative_locations[
                        "City_Name"
                    ].astype(str)
                ),

                "Original_Coverage_Pct": original[
                    "Coverage_Pct"
                ],

                "Alternative_Coverage_Pct": alternative[
                    "Coverage_Pct"
                ],

                "Coverage_Change_PP": (
                    alternative["Coverage_Pct"]
                    - original["Coverage_Pct"]
                ),

                "Original_Additional_Population": (
                    original_gain
                ),

                "Alternative_Additional_Population": (
                    alternative_gain
                ),

                "Exact_Additional_Population": (
                    exact_gain
                ),

                "Alternative_Optimality_Gap_Pct": (
                    relative_gap
                ),

                "Alternative_Matches_Optimum": (
                    gap <= 0.0001
                ),

                "Original_Weighted_Distance_km": (
                    original_distance
                ),

                "Alternative_Weighted_Distance_km": (
                    alternative_distance
                ),

                "Distance_Improvement_m": (
                    distance_improvement * 1000
                ),

                "Distance_Improvement_Pct": (
                    distance_improvement
                    / original_distance * 100
                    if original_distance > 0
                    else 0.0
                )
            })

            # Evaluate fixed solutions at all thresholds
            for method, indices in [
                ("Original", original_selected),
                ("Distance_Tiebreak", alternative_selected)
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

                    summary["Optimization_Radius_km"] = (
                        radius / 1000
                    )

                    summary["Evaluation_Radius_km"] = (
                        evaluation_radius / 1000
                    )

                    cross_threshold_records.append(
                        summary
                    )

        # Save the final alternative station locations
        for order, index in enumerate(
            alternative_indices,
            start=1
        ):

            record = candidates.iloc[
                index
            ].to_dict()

            record["Radius_km"] = radius / 1000

            record["Selection_Order"] = order

            selected_location_records.append(
                record
            )

    comparison = pd.DataFrame(
        comparison_records
    )

    selection = pd.DataFrame(selection_records, columns=[
        "Radius_km", "Selection_Order", "Candidate_ID", "Node_ID", "City_Name",
        "Marginal_Population", "Tied_Candidates", "Distance_Tied_Candidates",
        "Coverage_Pct", "Weighted_Mean_Distance_km", "Marginal_Distance_Reduction_m"
    ])

    cross_threshold = pd.DataFrame(
        cross_threshold_records
    )

    selected_locations = gpd.GeoDataFrame(
        selected_location_records,
        geometry="geometry",
        crs=candidates.crs
    )

    return (
        comparison,
        selection,
        selected_locations,
        cross_threshold
    )


def assess_network_boundary(
    G,
    blocks,
    buffer_file,
    thresholds,
    study_area_name,
    clearance_margin_m=100
):
    """
    Assess proximity of snapped demand nodes
    to the regional network boundary.

    The clearance margin provides a conservative
    allowance for minor distance-measure differences.
    """

    buffer = gpd.read_file(
        buffer_file
    )

    if buffer.empty:
        raise ValueError(
            "Regional buffer is empty."
        )

    if blocks.crs is None:
        raise ValueError(
            "Demand CRS is missing."
        )

    if not blocks.crs.is_projected:
        raise ValueError(
            "Projected demand coordinates are required."
        )

    if blocks.crs.axis_info[0].unit_name.lower() not in [
        "metre", "meter"
    ]:
        raise ValueError(
            "Projected coordinates must use metres."
        )

    if "crs" not in G.graph:
        raise ValueError(
            "Network CRS is missing."
        )

    if CRS.from_user_input(
        G.graph["crs"]
    ) != CRS.from_user_input(blocks.crs):
        raise ValueError(
            "Network and demand CRS mismatch."
        )

    if buffer.crs != blocks.crs:

        buffer = buffer.to_crs(
            blocks.crs
        )

    if not buffer.geometry.is_valid.all():
        raise ValueError(
            "Invalid regional buffer geometry."
        )

    # Dissolve the buffer into one regional geometry
    regional_geometry = (
        buffer.geometry.union_all()
    )

    boundary = regional_geometry.boundary

    node_points = []

    for node in blocks["Node_ID"].astype(int):

        if node not in G:
            raise ValueError(
                f"Missing network node: {node}"
            )

        node_points.append(
            Point(
                G.nodes[node]["x"],
                G.nodes[node]["y"]
            )
        )

    snapped_points = gpd.GeoSeries(
        node_points,
        index=blocks.index,
        crs=blocks.crs
    )

    inside_buffer = (
        snapped_points.covered_by(
            regional_geometry
        ).to_numpy()
    )

    boundary_clearance = (
        snapped_points.distance(
            boundary
        ).to_numpy(dtype=float)
    )

    # Outside nodes have no guaranteed clearance.
    boundary_clearance = np.where(
        inside_buffer,
        boundary_clearance,
        0.0
    )

    network_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    reachable = np.isfinite(
        network_distances
    )

    # A conservative flag:
    # the existing route distance approaches or
    # exceeds the distance to the network boundary.
    potential_boundary_effect = (
        ~inside_buffer
        | ~reachable
        | (
            network_distances
            + clearance_margin_m
            >= boundary_clearance
        )
    )

    results = blocks.copy()

    results["Snapped_Node_Inside_Buffer"] = (
        inside_buffer
    )

    results["Boundary_Clearance_m"] = (
        boundary_clearance
    )

    results["Clearance_Minus_Route_m"] = (
        boundary_clearance
        - network_distances
    )

    results["Potential_Boundary_Effect"] = (
        potential_boundary_effect
    )

    for threshold in sorted(set(thresholds)):

        field = (
            f"Boundary_Risk_{threshold / 1000:g}km"
        )

        results[field] = (
            ~inside_buffer
            | (
                boundary_clearance
                <= threshold + clearance_margin_m
            )
        )

    records = []

    groups = [
        (study_area_name, results)
    ]

    groups.extend(
        list(results.groupby("City_Name"))
    )

    for area, group in groups:

        weights = group[
            "Estimated_Population_2024"
        ].to_numpy(dtype=float)

        clearance = group[
            "Boundary_Clearance_m"
        ].to_numpy(dtype=float)

        route_distance = group[
            "Nearest_Distance_m"
        ].to_numpy(dtype=float)

        risk = group[
            "Potential_Boundary_Effect"
        ].to_numpy(dtype=bool)

        finite_routes = np.isfinite(
            route_distance
        )

        record = {

            "Area": area,

            "Demand_Points": len(group),

            "Total_Population": weights.sum(),

            "Outside_Buffer_Nodes": int(
                (
                    ~group[
                        "Snapped_Node_Inside_Buffer"
                    ]
                ).sum()
            ),

            "Minimum_Boundary_Clearance_km": (
                clearance.min() / 1000
            ),

            "Weighted_Boundary_Clearance_km": (
                np.average(
                    clearance,
                    weights=weights
                ) / 1000
            ),

            "Maximum_Network_Distance_km": (
                route_distance[finite_routes].max()
                / 1000
                if finite_routes.any()
                else np.nan
            ),

            "Minimum_Clearance_Minus_Route_m": (
                np.min(
                    clearance[finite_routes]
                    - route_distance[finite_routes]
                )
                if finite_routes.any()
                else np.nan
            ),

            "Potential_Boundary_Effect_Points": (
                int(risk.sum())
            ),

            "Potential_Boundary_Effect_Population": (
                weights[risk].sum()
            ),

            "Potential_Boundary_Effect_Pct": (
                weights[risk].sum()
                / weights.sum() * 100
            )
        }

        for threshold in sorted(set(thresholds)):

            field = (
                f"Boundary_Risk_{threshold / 1000:g}km"
            )

            threshold_risk = group[
                field
            ].to_numpy(dtype=bool)

            record[
                f"Boundary_Risk_Points_{threshold / 1000:g}km"
            ] = int(
                threshold_risk.sum()
            )

            record[
                f"Boundary_Risk_Population_{threshold / 1000:g}km"
            ] = weights[
                threshold_risk
            ].sum()

        records.append(record)

    summary = pd.DataFrame(
        records
    )

    return results, summary


def run_final_validation(
    G,
    candidate_file,
    accessibility_file,
    matrix_file,
    exact_comparison_file,
    buffer_file,
    tiebreak_comparison_output,
    tiebreak_selection_output,
    tiebreak_locations_output,
    tiebreak_cross_threshold_output,
    boundary_points_output,
    boundary_summary_output,
    optimization_thresholds,
    evaluation_thresholds,
    station_scenarios,
    study_area_name="Greater Iowa City Area",
    clearance_margin_m=100
):
    """Run the final methodological assessments."""

    print("\nFINAL METHODOLOGICAL VALIDATION")
    print("-" * 55)

    candidates, blocks, distances = (
        load_optimization_inputs(
            candidate_file,
            accessibility_file,
            matrix_file
        )
    )

    exact_results = pd.read_csv(
        exact_comparison_file
    )

    if not exact_results[
        "Solver_Optimal"
    ].all():
        raise ValueError(
            "Exact benchmarks lack proven optimality."
        )

    print("\nDISTANCE-BASED TIE-BREAKING")
    print("-" * 55)

    (
        comparison,
        selection,
        selected_locations,
        cross_threshold
    ) = compare_tiebreak_methods(
        candidates,
        blocks,
        distances,
        exact_results,
        optimization_thresholds,
        evaluation_thresholds,
        station_scenarios,
        study_area_name
    )

    print(
        comparison[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Original_Coverage_Pct",
            "Alternative_Coverage_Pct",
            "Alternative_Optimality_Gap_Pct",
            "Original_Weighted_Distance_km",
            "Alternative_Weighted_Distance_km",
            "Distance_Improvement_m"
        ]].round(4).to_string(index=False)
    )

    print("\nALTERNATIVE SELECTION SEQUENCE")
    print("-" * 55)

    print(
        selection[[
            "Radius_km",
            "Selection_Order",
            "Candidate_ID",
            "City_Name",
            "Tied_Candidates",
            "Distance_Tied_Candidates",
            "Coverage_Pct",
            "Weighted_Mean_Distance_km"
        ]].round(4).to_string(index=False)
    )

    print("\nCANDIDATE COMPARISON")
    print("-" * 55)

    print(
        comparison[[
            "Radius_km",
            "Requested_Additional_Stations",
            "Original_Candidate_IDs",
            "Alternative_Candidate_IDs"
        ]].to_string(index=False)
    )

    print("\nFINAL CROSS-THRESHOLD COMPARISON")
    print("-" * 55)

    final_cross_threshold = cross_threshold[
        cross_threshold[
            "Requested_Additional_Stations"
        ] == max(station_scenarios)
    ]

    print(
        final_cross_threshold[[
            "Method",
            "Optimization_Radius_km",
            "Evaluation_Radius_km",
            "Coverage_Pct",
            "Uncovered_Population",
            "Weighted_Mean_Distance_km"
        ]].round(4).to_string(index=False)
    )

    print("\nNETWORK BOUNDARY ASSESSMENT")
    print("-" * 55)

    boundary_points, boundary_summary = (
        assess_network_boundary(
            G,
            blocks,
            buffer_file,
            evaluation_thresholds,
            study_area_name,
            clearance_margin_m
        )
    )

    print(
        boundary_summary[[
            "Area",
            "Minimum_Boundary_Clearance_km",
            "Maximum_Network_Distance_km",
            "Minimum_Clearance_Minus_Route_m",
            "Potential_Boundary_Effect_Points",
            "Potential_Boundary_Effect_Population"
        ]].round(4).to_string(index=False)
    )

    print("\nTHRESHOLD-SPECIFIC BOUNDARY DIAGNOSTICS")
    print("-" * 55)

    boundary_fields = ["Area"]

    for threshold in sorted(
        set(evaluation_thresholds)
    ):

        boundary_fields.extend([

            f"Boundary_Risk_Points_{threshold / 1000:g}km",

            f"Boundary_Risk_Population_{threshold / 1000:g}km"
        ])

    print(
        boundary_summary[
            boundary_fields
        ].round(4).to_string(index=False)
    )

    # Validate expected record counts
    expected_comparisons = (
        len(set(optimization_thresholds))
        * len(set(station_scenarios))
    )

    if len(comparison) != expected_comparisons:
        raise ValueError(
            "Incorrect tie-break comparison count."
        )

    expected_cross_threshold = (
        expected_comparisons
        * len(set(evaluation_thresholds))
        * 2
    )

    if len(cross_threshold) != (
        expected_cross_threshold
    ):
        raise ValueError(
            "Incorrect cross-threshold record count."
        )

    # Validate municipal population aggregation
    overall = boundary_summary[
        boundary_summary["Area"] == study_area_name
    ].iloc[0]

    municipal = boundary_summary[
        boundary_summary["Area"] != study_area_name
    ]

    if not np.isclose(
        municipal["Total_Population"].sum(),
        overall["Total_Population"],
        atol=0.000001,
        rtol=0
    ):
        raise ValueError(
            "Boundary population aggregation failed."
        )

    if not np.isclose(
        municipal[
            "Potential_Boundary_Effect_Population"
        ].sum(),
        overall[
            "Potential_Boundary_Effect_Population"
        ],
        atol=0.000001,
        rtol=0
    ):
        raise ValueError(
            "Boundary-risk population aggregation failed."
        )

    # Create output directories
    for output in [
        tiebreak_comparison_output,
        tiebreak_selection_output,
        tiebreak_locations_output,
        tiebreak_cross_threshold_output,
        boundary_points_output,
        boundary_summary_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export final validation results
    comparison.to_csv(
        tiebreak_comparison_output,
        index=False
    )

    selection.to_csv(
        tiebreak_selection_output,
        index=False
    )

    selected_locations.to_file(
        tiebreak_locations_output,
        layer="distance_tiebreak_candidates",
        driver="GPKG"
    )

    cross_threshold.to_csv(
        tiebreak_cross_threshold_output,
        index=False
    )

    boundary_points.to_file(
        boundary_points_output,
        layer="network_boundary_diagnostics",
        driver="GPKG"
    )

    boundary_summary.to_csv(
        boundary_summary_output,
        index=False
    )

    expansion = comparison[
        comparison[
            "Requested_Additional_Stations"
        ] > 0
    ]

    matched = expansion[
        "Alternative_Matches_Optimum"
    ].sum()

    print("\nFINAL VALIDATION CHECKS")
    print("-" * 55)

    print("Exact benchmark availability: PASSED")
    print("Alternative coverage upper bound: PASSED")
    print("Expected comparison counts: PASSED")
    print("Municipal population aggregation: PASSED")

    print(
        f"\nAlternative solutions matching optimum: "
        f"{matched}/{len(expansion)}"
    )

    print(
        f"Potential boundary-effect demand points: "
        f"{overall['Potential_Boundary_Effect_Points']}"
    )

    print(
        f"Potential boundary-effect population: "
        f"{overall['Potential_Boundary_Effect_Population']:,.4f}"
    )

    print(
        f"Boundary clearance margin: "
        f"{clearance_margin_m:g} m"
    )

    print("\nFinal methodological validation completed.")

    return (
        comparison,
        selection,
        selected_locations,
        cross_threshold,
        boundary_points,
        boundary_summary
    )
