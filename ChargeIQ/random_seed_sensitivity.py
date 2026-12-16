import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox

from pathlib import Path
from pyproj import CRS

import config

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


def main():

    print("\nRANDOM SEED SENSITIVITY ANALYSIS")
    print("-" * 50)

    seeds = [1, 10, 42, 100, 200]

    output_dir = (
        Path(config.OUTPUT_DIR)
        / "random_seed_sensitivity"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load the existing road network
    G = ox.load_graphml(config.NETWORK_FILE)

    if CRS.from_user_input(G.graph["crs"]) != CRS.from_user_input(
        config.PROJECTED_CRS
    ):
        G = ox.project_graph(
            G,
            to_crs=config.PROJECTED_CRS
        )

    # Load original optimization inputs
    original_candidates, blocks, original_distances = (
        load_optimization_inputs(
            config.CANDIDATE_FILE,
            config.ACCESSIBILITY_FILE,
            config.CANDIDATE_DISTANCE_FILE
        )
    )

    population = blocks[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    baseline_distances = blocks[
        "Nearest_Distance_m"
    ].to_numpy(dtype=float)

    total_population = population.sum()

    if not np.isfinite(baseline_distances).all():
        raise ValueError(
            "Baseline distances contain unreachable demand."
        )

    summary_records = []
    selected_records = []

    # Repeat analysis for each random seed
    for seed in seeds:

        print(f"\nRANDOM SEED: {seed}")
        print("-" * 50)

        seed_dir = output_dir / f"seed_{seed}"

        seed_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        candidate_file = (
            seed_dir / "candidate_locations.gpkg"
        )

        # Generate candidates using the current seed
        prepare_candidate_locations(
            G=G,
            boundary_file=config.STUDY_BOUNDARY_FILE,
            station_file=config.SNAPPED_REGIONAL_STATION_FILE,
            candidate_output=candidate_file,
            summary_output=(
                seed_dir / "candidate_summary.csv"
            ),
            screening_output=(
                seed_dir / "candidate_screening.csv"
            ),
            target_crs=config.PROJECTED_CRS,
            spacing_m=config.CANDIDATE_SPACING_M,
            station_separation_m=(
                config.MIN_EXISTING_STATION_SEPARATION_M
            ),
            random_seed=seed
        )

        candidates = gpd.read_file(candidate_file)

        candidates = candidates.sort_values(
            "Candidate_ID"
        ).reset_index(drop=True)

        # Calculate network distance matrix
        distances = compute_candidate_distances(
            candidates,
            blocks,
            G,
            weight=config.DISTANCE_WEIGHT
        )

        # Validate distance matrix
        if distances.shape != (
            len(candidates),
            len(blocks)
        ):
            raise ValueError(
                "Incorrect distance matrix dimensions."
            )

        if not np.isfinite(distances).all():
            raise ValueError(
                "Unreachable candidate-demand pairs."
            )

        if (distances < 0).any():
            raise ValueError(
                "Negative network distances detected."
            )

        # Confirm reproduction of original seed
        if seed == config.RANDOM_SEED:

            if not np.array_equal(
                candidates["Node_ID"].to_numpy(),
                original_candidates["Node_ID"].to_numpy()
            ):
                raise ValueError(
                    "Original candidate nodes were not reproduced."
                )

            if not np.allclose(
                distances,
                original_distances,
                rtol=0,
                atol=0.000001
            ):
                raise ValueError(
                    "Original distance matrix was not reproduced."
                )

            print("Original seed reproduction: PASSED")

        print(f"Candidate locations: {len(candidates)}")

        # Optimize at each distance threshold
        for radius in config.OPTIMIZATION_THRESHOLDS_M:

            selected_indices, _ = greedy_mclp(
                candidates=candidates,
                blocks=blocks,
                distances=distances,
                k=max(config.STATION_SCENARIOS),
                radius=radius,
                tie_break=config.OPTIMIZATION_TIE_BREAK
            )

            # Record selected candidate locations
            for order, index in enumerate(
                selected_indices,
                start=1
            ):

                candidate = candidates.iloc[index]

                selected_records.append({

                    "Random_Seed": seed,

                    "Radius_km": radius / 1000,

                    "Selection_Order": order,

                    "Candidate_ID": candidate["Candidate_ID"],

                    "Node_ID": candidate["Node_ID"],

                    "City_Name": candidate["City_Name"],

                    "X": candidate.geometry.x,

                    "Y": candidate.geometry.y

                })

            # Evaluate each expansion scenario
            for k in config.STATION_SCENARIOS:

                scenario_indices = selected_indices[:k]

                nearest_distances = (
                    baseline_distances.copy()
                )

                if len(scenario_indices) > 0:

                    new_distances = np.min(
                        distances[scenario_indices, :],
                        axis=0
                    )

                    nearest_distances = np.minimum(
                        baseline_distances,
                        new_distances
                    )

                covered_population = population[
                    nearest_distances <= radius
                ].sum()

                baseline_covered = population[
                    baseline_distances <= radius
                ].sum()

                coverage_pct = (
                    covered_population
                    / total_population
                    * 100
                )

                weighted_distance = np.average(
                    nearest_distances,
                    weights=population
                ) / 1000

                selected_cities = candidates.iloc[
                    scenario_indices
                ]["City_Name"].astype(str)

                summary_records.append({

                    "Random_Seed": seed,

                    "Candidate_Count": len(candidates),

                    "Radius_km": radius / 1000,

                    "Additional_Stations": k,

                    "Actual_Selected_Stations": len(
                        scenario_indices
                    ),

                    "Covered_Population": covered_population,

                    "Additional_Population": (
                        covered_population
                        - baseline_covered
                    ),

                    "Coverage_Pct": coverage_pct,

                    "Weighted_Mean_Distance_km": (
                        weighted_distance
                    ),

                    "Selected_Municipalities": (
                        "; ".join(selected_cities)
                    )

                })

    # Convert results to tables
    results = pd.DataFrame(summary_records)

    selected_locations = pd.DataFrame(
        selected_records
    )

    # Compare final three-station scenarios
    final_results = results[
        results["Additional_Stations"]
        == max(config.STATION_SCENARIOS)
    ].copy()

    # Summarize variation across random seeds
    robustness = final_results.groupby(
        "Radius_km"
    ).agg(

        Seeds_Tested=("Random_Seed", "nunique"),

        Minimum_Candidates=("Candidate_Count", "min"),

        Maximum_Candidates=("Candidate_Count", "max"),

        Minimum_Coverage=("Coverage_Pct", "min"),

        Maximum_Coverage=("Coverage_Pct", "max"),

        Mean_Coverage=("Coverage_Pct", "mean"),

        Coverage_SD=("Coverage_Pct", "std"),

        Minimum_Distance_km=(
            "Weighted_Mean_Distance_km", "min"
        ),

        Maximum_Distance_km=(
            "Weighted_Mean_Distance_km", "max"
        ),

        Mean_Distance_km=(
            "Weighted_Mean_Distance_km", "mean"
        ),

        Distance_SD_km=(
            "Weighted_Mean_Distance_km", "std"
        )

    ).reset_index()

    robustness["Coverage_Range_pp"] = (
        robustness["Maximum_Coverage"]
        - robustness["Minimum_Coverage"]
    )

    # Export results
    results.to_csv(
        output_dir / "seed_scenario_results.csv",
        index=False
    )

    selected_locations.to_csv(
        output_dir / "seed_selected_locations.csv",
        index=False
    )

    final_results.to_csv(
        output_dir / "seed_final_results.csv",
        index=False
    )

    robustness.to_csv(
        output_dir / "seed_robustness_summary.csv",
        index=False
    )

    # Display final results
    print("\nFINAL THREE-STATION SCENARIOS")
    print("-" * 50)

    print(
        final_results[[
            "Random_Seed",
            "Candidate_Count",
            "Radius_km",
            "Coverage_Pct",
            "Weighted_Mean_Distance_km",
            "Selected_Municipalities"
        ]].round(4).to_string(index=False)
    )

    print("\nROBUSTNESS SUMMARY")
    print("-" * 50)

    print(
        robustness.round(4).to_string(index=False)
    )

    print("\nRANDOM SEED SENSITIVITY COMPLETED")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()