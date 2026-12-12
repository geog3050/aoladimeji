
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path
from pyproj import CRS


def validate_capacity_inputs(
    G,
    study,
    regional,
    stations
):
    """Validate datasets required for capacity accessibility."""

    if not G.is_directed():
        raise ValueError("Expected a directed driving network.")

    network_crs = CRS.from_user_input(
        G.graph["crs"]
    )

    for name, dataset in [
        ("Study demand", study),
        ("Regional demand", regional),
        ("Charging stations", stations)
    ]:

        if dataset.empty:
            raise ValueError(f"{name} is empty.")

        if dataset.crs != network_crs:
            raise ValueError(f"{name} CRS mismatch.")

        if "Node_ID" not in dataset.columns:
            raise ValueError(f"{name} missing Node_ID.")

        if not dataset["Node_ID"].isin(G.nodes).all():
            raise ValueError(f"{name} contains invalid nodes.")

    # Validate residential demand
    for dataset in [study, regional]:

        for field in [
            "GEOID20",
            "Estimated_Population_2024"
        ]:

            if field not in dataset.columns:
                raise ValueError(f"Missing field: {field}")

        if dataset["GEOID20"].isna().any():
            raise ValueError("Missing residential IDs.")

        if dataset["GEOID20"].duplicated().any():
            raise ValueError("Duplicate residential IDs.")

        population = dataset[
            "Estimated_Population_2024"
        ]

        if not np.isfinite(population).all():
            raise ValueError("Invalid population estimates.")

        if (population <= 0).any():
            raise ValueError("Population must be positive.")

    if not study["GEOID20"].isin(
        regional["GEOID20"]
    ).all():

        raise ValueError(
            "Study demand is not a subset of regional demand."
        )

    # Check consistency of shared residential records
    matched = study.merge(
        regional[[
            "GEOID20",
            "Node_ID",
            "Estimated_Population_2024"
        ]],
        on="GEOID20",
        suffixes=("_study", "_regional"),
        validate="one_to_one"
    )

    if not (
        matched["Node_ID_study"]
        == matched["Node_ID_regional"]
    ).all():

        raise ValueError("Inconsistent demand node IDs.")

    if not np.allclose(
        matched["Estimated_Population_2024_study"],
        matched["Estimated_Population_2024_regional"],
        rtol=0,
        atol=0.000001
    ):

        raise ValueError("Inconsistent population estimates.")

    if "City_Name" not in study.columns:
        raise ValueError("Missing municipal assignments.")

    if study["City_Name"].isna().any():
        raise ValueError("Missing municipal names.")

    # Validate charging capacity
    for field in ["ID", "Level2_Ports"]:

        if field not in stations.columns:
            raise ValueError(f"Missing station field: {field}")

    if stations["ID"].isna().any():
        raise ValueError("Missing charging station IDs.")

    if stations["ID"].duplicated().any():
        raise ValueError("Duplicate charging station IDs.")

    ports = stations["Level2_Ports"]

    if not np.isfinite(ports).all():
        raise ValueError("Invalid charging port counts.")

    if (ports <= 0).any():
        raise ValueError("Charging capacity must be positive.")


def calculate_2sfca(
    G,
    regional,
    stations,
    radius_m
):
    """Calculate capacity accessibility using network catchments."""

    if radius_m <= 0:
        raise ValueError("Catchment radius must be positive.")

    regional_results = regional.copy()

    station_results = stations.copy()

    # Residential node IDs and population weights
    demand_nodes = regional[
        "Node_ID"
    ].to_numpy()

    population = regional[
        "Estimated_Population_2024"
    ].to_numpy()

    # Initialize residential accessibility indicators
    accessibility = np.zeros(len(regional))

    accessible_stations = np.zeros(
        len(regional),
        dtype=int
    )

    accessible_ports = np.zeros(len(regional))

    # Initialize station catchment indicators
    station_results["Catchment_Population"] = 0.0

    station_results["Catchment_Demand_Points"] = 0

    station_results["Supply_Demand_Ratio"] = 0.0

    station_results["Ports_Per_1000"] = 0.0

    # Reverse the graph to preserve residence-to-station direction
    reversed_graph = G.reverse(copy=False)

    # Stations sharing a node have identical network catchments
    station_groups = station_results.groupby(
        "Node_ID"
    )

    for node_id, group in station_groups:

        # Find network nodes within the catchment radius
        distances = nx.single_source_dijkstra_path_length(
            reversed_graph,
            source=int(node_id),
            cutoff=radius_m,
            weight="length"
        )

        reachable_nodes = list(
            distances.keys()
        )

        # Identify regional residential demand in the catchment
        catchment_mask = np.isin(
            demand_nodes,
            reachable_nodes
        )

        catchment_population = population[
            catchment_mask
        ].sum()

        catchment_points = int(
            catchment_mask.sum()
        )

        # Combined capacity at this network node
        total_ports = group[
            "Level2_Ports"
        ].sum()

        # STEP 1: Station supply-to-demand ratio
        station_results.loc[
            group.index,
            "Catchment_Population"
        ] = catchment_population

        station_results.loc[
            group.index,
            "Catchment_Demand_Points"
        ] = catchment_points

        if catchment_population > 0:

            individual_ratios = (
                group["Level2_Ports"]
                / catchment_population
            )

            station_results.loc[
                group.index,
                "Supply_Demand_Ratio"
            ] = individual_ratios

            station_results.loc[
                group.index,
                "Ports_Per_1000"
            ] = individual_ratios * 1000

            combined_ratio = (
                total_ports / catchment_population
            )

            # STEP 2: Sum ratios at reachable demand points
            accessibility[catchment_mask] += (
                combined_ratio
            )

        # Count reachable stations and charging ports
        accessible_stations[catchment_mask] += (
            len(group)
        )

        accessible_ports[catchment_mask] += (
            total_ports
        )

    # Express residential accessibility per 1,000 residents
    regional_results["Accessibility_2SFCA"] = (
        accessibility * 1000
    )

    regional_results["Accessible_Stations"] = (
        accessible_stations
    )

    regional_results["Accessible_Ports"] = (
        accessible_ports
    )

    regional_results["Catchment_Radius_m"] = (
        radius_m
    )

    station_results["Catchment_Radius_m"] = (
        radius_m
    )

    station_results["Has_Catchment_Demand"] = (
        station_results["Catchment_Population"] > 0
    )

    # Validate nonnegative accessibility
    if not np.isfinite(accessibility).all():
        raise ValueError("Invalid 2SFCA scores.")

    if (accessibility < 0).any():
        raise ValueError("Negative accessibility scores.")

    # Internal supply conservation test
    allocated_supply = np.sum(
        population * accessibility
    )

    expected_supply = station_results.loc[
        station_results["Has_Catchment_Demand"],
        "Level2_Ports"
    ].sum()

    if not np.isclose(
        allocated_supply,
        expected_supply,
        rtol=0,
        atol=0.000001
    ):

        raise ValueError(
            "2SFCA supply conservation failed."
        )

    print(f"\nCATCHMENT RADIUS: {radius_m / 1000:g} km")
    print("-" * 45)

    print(
        f"Unique station nodes: "
        f"{stations['Node_ID'].nunique():,}"
    )

    print(
        f"Total charging ports: "
        f"{stations['Level2_Ports'].sum():,.0f}"
    )

    print(
        f"Stations without catchment demand: "
        f"{(~station_results['Has_Catchment_Demand']).sum()}"
    )

    print(
        f"Ports with catchment demand: "
        f"{expected_supply:,.0f}"
    )

    print(
        f"Allocated charging supply: "
        f"{allocated_supply:,.6f}"
    )

    print("Supply conservation: PASSED")

    return regional_results, station_results


def summarize_capacity_accessibility(
    points,
    area_name,
    radius_m
):
    """Summarize capacity accessibility for an area."""

    population = points[
        "Estimated_Population_2024"
    ]

    scores = points[
        "Accessibility_2SFCA"
    ]

    total_population = population.sum()

    zero_access = scores == 0

    zero_population = population[
        zero_access
    ].sum()

    positive_population = population[
        ~zero_access
    ].sum()

    return {
        "Area": area_name,
        "Catchment_km": radius_m / 1000,
        "Demand_Points": len(points),
        "Total_Population": total_population,
        "Mean_2SFCA": scores.mean(),
        "Weighted_Mean_2SFCA": np.average(
            scores,
            weights=population
        ),
        "Median_2SFCA": scores.median(),
        "Std_2SFCA": scores.std(),
        "Minimum_2SFCA": scores.min(),
        "Maximum_2SFCA": scores.max(),
        "P25_2SFCA": scores.quantile(0.25),
        "P75_2SFCA": scores.quantile(0.75),
        "Zero_Access_Points": int(
            zero_access.sum()
        ),
        "Zero_Access_Population": zero_population,
        "Zero_Access_Pct": (
            zero_population
            / total_population
            * 100
        ),
        "Positive_Access_Population": (
            positive_population
        ),
        "Positive_Access_Pct": (
            positive_population
            / total_population
            * 100
        ),
        "Weighted_Mean_Accessible_Stations": (
            np.average(
                points["Accessible_Stations"],
                weights=population
            )
        ),
        "Weighted_Mean_Accessible_Ports": (
            np.average(
                points["Accessible_Ports"],
                weights=population
            )
        )
    }


def analyze_capacity_accessibility(
    G,
    study_demand_file,
    regional_demand_file,
    regional_station_file,
    accessibility_file,
    capacity_output,
    station_output,
    summary_output,
    station_table_output,
    sensitivity_output,
    primary_radius_m=5000,
    sensitivity_radii_m=(3000, 5000)
):
    """Run primary and sensitivity 2SFCA analyses."""

    study = gpd.read_file(
        study_demand_file
    )

    regional = gpd.read_file(
        regional_demand_file
    )

    stations = gpd.read_file(
        regional_station_file
    )

    distance_results = gpd.read_file(
        accessibility_file
    )

    validate_capacity_inputs(
        G,
        study,
        regional,
        stations
    )

    print("\nCAPACITY-BASED ACCESSIBILITY (2SFCA)")
    print("-" * 45)

    print(
        f"Study demand points: {len(study):,}"
    )

    print(
        f"Regional demand points: {len(regional):,}"
    )

    print(
        f"Regional population: "
        f"{regional['Estimated_Population_2024'].sum():,.2f}"
    )

    print(
        f"Regional charging stations: {len(stations):,}"
    )

    print(
        f"Regional charging ports: "
        f"{stations['Level2_Ports'].sum():,.0f}"
    )

    print("Routing algorithm: Cutoff Dijkstra")

    print("Travel direction: Residence to station")

    print("Accessibility unit: Ports per 1,000 residents")

    # Include the primary radius in sensitivity analysis
    radii = sorted(
        set(sensitivity_radii_m)
        | {primary_radius_m}
    )

    all_summaries = []

    primary_results = None

    primary_stations = None

    primary_summary = None

    for radius_m in radii:

        regional_results, station_results = (
            calculate_2sfca(
                G,
                regional,
                stations,
                radius_m
            )
        )

        # Transfer accessibility scores to study demand points
        score_fields = [
            "GEOID20",
            "Accessibility_2SFCA",
            "Accessible_Stations",
            "Accessible_Ports",
            "Catchment_Radius_m"
        ]

        study_results = study.merge(
            regional_results[score_fields],
            on="GEOID20",
            how="left",
            validate="one_to_one"
        )

        if study_results[
            "Accessibility_2SFCA"
        ].isna().any():

            raise ValueError(
                "Missing residential accessibility scores."
            )

        # Compare positive 2SFCA access with nearest-distance coverage
        comparison = study_results[[
            "GEOID20",
            "Accessibility_2SFCA"
        ]].merge(
            distance_results[[
                "GEOID20",
                "Nearest_Distance_m"
            ]],
            on="GEOID20",
            how="left",
            validate="one_to_one",
            indicator=True
        )

        if not (
            comparison["_merge"] == "both"
        ).all():

            raise ValueError(
                "Missing nearest-distance comparison records."
            )

        expected_access = (
            np.isfinite(
                comparison["Nearest_Distance_m"]
            )
            & (
                comparison["Nearest_Distance_m"]
                <= radius_m
            )
        )

        observed_access = (
            comparison["Accessibility_2SFCA"] > 0
        )

        if not np.array_equal(
            expected_access.to_numpy(),
            observed_access.to_numpy()
        ):

            raise ValueError(
                "2SFCA coverage does not match "
                "nearest-distance coverage."
            )

        print("Nearest-distance coverage check: PASSED")

        # Summarize overall and municipal results
        summaries = [
            summarize_capacity_accessibility(
                study_results,
                "Greater Iowa City Area",
                radius_m
            )
        ]

        for city, subset in study_results.groupby(
            "City_Name"
        ):

            summaries.append(
                summarize_capacity_accessibility(
                    subset,
                    city,
                    radius_m
                )
            )

        all_summaries.extend(summaries)

        summary_table = pd.DataFrame(
            summaries
        )

        print("\nCAPACITY ACCESSIBILITY BY MUNICIPALITY")
        print("-" * 45)

        print(
            summary_table[[
                "Area",
                "Catchment_km",
                "Weighted_Mean_2SFCA",
                "Zero_Access_Population",
                "Positive_Access_Pct",
                "Weighted_Mean_Accessible_Stations",
                "Weighted_Mean_Accessible_Ports"
            ]].round(3).to_string(index=False)
        )

        if radius_m == primary_radius_m:

            primary_results = study_results.copy()

            primary_stations = station_results.copy()

            primary_summary = summary_table.copy()

    sensitivity_table = pd.DataFrame(
        all_summaries
    )

    # Create output directories
    for output in [
        capacity_output,
        station_output,
        summary_output,
        station_table_output,
        sensitivity_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export primary residential accessibility
    primary_results.to_file(
        capacity_output,
        driver="GPKG",
        index=False
    )

    # Export primary station catchment results
    primary_stations.to_file(
        station_output,
        driver="GPKG",
        index=False
    )

    # Export municipal summary
    primary_summary.to_csv(
        summary_output,
        index=False
    )

    # Export station attributes without geometry
    primary_stations.drop(
        columns="geometry"
    ).to_csv(
        station_table_output,
        index=False
    )

    # Export catchment sensitivity results
    sensitivity_table.to_csv(
        sensitivity_output,
        index=False
    )

    print("\nPRIMARY 2SFCA SCORE DISTRIBUTION")
    print("-" * 45)

    print(
        primary_results["Accessibility_2SFCA"]
        .describe()
        .round(4)
    )

    print("\nSTATION CATCHMENT POPULATION STATISTICS")
    print("-" * 45)

    print(
        primary_stations["Catchment_Population"]
        .describe()
        .round(2)
    )

    print("\nSTATION SUPPLY-TO-DEMAND RATIOS")
    print("-" * 45)

    print(
        primary_stations["Ports_Per_1000"]
        .describe()
        .round(4)
    )

    print("\nCapacity accessibility analysis completed.")

    return (
        primary_results,
        primary_stations,
        primary_summary,
        sensitivity_table
    )
