
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path
from scipy.spatial import cKDTree
from pyproj import CRS


def thin_candidate_locations(
    candidates,
    spacing_m,
    random_seed=42
):
    """Retain candidate locations with minimum spatial spacing."""

    if spacing_m <= 0:
        raise ValueError("Candidate spacing must be positive.")

    # Sort before randomization for reproducibility
    candidates = candidates.sort_values(
        "Node_ID"
    ).reset_index(drop=True)

    coordinates = np.column_stack([
        candidates.geometry.x,
        candidates.geometry.y
    ])

    # Spatial index for nearby candidate searches
    tree = cKDTree(coordinates)

    # Reproducible candidate processing order
    rng = np.random.default_rng(random_seed)

    order = rng.permutation(
        len(candidates)
    )

    available = np.ones(
        len(candidates),
        dtype=bool
    )

    selected = []

    for index in order:

        if not available[index]:
            continue

        selected.append(index)

        # Exclude nearby candidates
        nearby = tree.query_ball_point(
            coordinates[index],
            r=spacing_m
        )

        available[nearby] = False

    results = candidates.iloc[
        selected
    ].copy()

    results = results.sort_values(
        "Node_ID"
    ).reset_index(drop=True)

    return results


def prepare_candidate_locations(
    G,
    boundary_file,
    station_file,
    candidate_output,
    summary_output,
    screening_output,
    target_crs,
    spacing_m=500,
    station_separation_m=500,
    random_seed=42
):
    """Generate and screen candidate charging station locations."""

    print("\nCANDIDATE LOCATION PREPARATION")
    print("-" * 45)

    # Validate network and parameters
    if not G.is_directed():
        raise ValueError("Expected a directed network.")

    if G.number_of_nodes() == 0:
        raise ValueError("Driving network is empty.")

    if spacing_m <= 0:
        raise ValueError("Candidate spacing must be positive.")

    if station_separation_m < 0:
        raise ValueError(
            "Station separation cannot be negative."
        )

    network_crs = CRS.from_user_input(
        G.graph["crs"]
    )

    target_crs = CRS.from_user_input(
        target_crs
    )

    if network_crs != target_crs:
        raise ValueError("Network CRS mismatch.")

    if not target_crs.is_projected:
        raise ValueError("Expected a projected CRS.")

    if not np.isclose(
        target_crs.axis_info[0].unit_conversion_factor,
        1.0
    ):
        raise ValueError("Expected CRS units in meters.")

    # Read municipal boundaries and existing stations
    cities = gpd.read_file(
        boundary_file
    )

    stations = gpd.read_file(
        station_file
    )

    for name, dataset in [
        ("Municipal boundaries", cities),
        ("Charging stations", stations)
    ]:

        if dataset.empty:
            raise ValueError(f"{name} is empty.")

        if dataset.crs is None:
            raise ValueError(f"{name} has no CRS.")

        if dataset.geometry.isna().any():
            raise ValueError(f"{name} has missing geometry.")

        if dataset.geometry.is_empty.any():
            raise ValueError(f"{name} has empty geometry.")

        if not dataset.geometry.is_valid.all():
            raise ValueError(f"{name} has invalid geometry.")

    cities = cities.to_crs(
        target_crs
    )

    stations = stations.to_crs(
        target_crs
    )

    if "NAME" not in cities.columns:
        raise ValueError("Missing municipal name field.")

    if "Node_ID" not in stations.columns:
        raise ValueError("Missing station Node_ID field.")

    if not stations["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid existing station nodes.")

    if not stations.geometry.geom_type.eq("Point").all():
        raise ValueError("Expected station point geometry.")

    # Convert network nodes to a GeoDataFrame
    node_records = []

    for node_id, attributes in G.nodes(data=True):

        node_records.append({
            "Node_ID": int(node_id),
            "X": attributes["x"],
            "Y": attributes["y"]
        })

    nodes = pd.DataFrame(
        node_records
    )

    if not np.isfinite(
        nodes[["X", "Y"]].to_numpy()
    ).all():
        raise ValueError("Invalid network node coordinates.")

    nodes = gpd.GeoDataFrame(
        nodes,
        geometry=gpd.points_from_xy(
            nodes["X"],
            nodes["Y"]
        ),
        crs=target_crs
    )

    initial_count = len(nodes)

    screening_records = [{
        "Stage": "Initial network nodes",
        "Remaining_Candidates": initial_count
    }]

    print(f"Initial network nodes: {initial_count:,}")

    # STEP 1: Retain nodes inside municipal boundaries
    candidates = gpd.sjoin(
        nodes,
        cities[["NAME", "geometry"]],
        how="inner",
        predicate="within"
    )

    candidates = candidates.drop(
        columns="index_right"
    ).rename(
        columns={"NAME": "City_Name"}
    )

    if candidates["Node_ID"].duplicated().any():
        raise ValueError(
            "Candidate nodes assigned to multiple cities."
        )

    municipal_count = len(candidates)

    screening_records.append({
        "Stage": "Within municipal boundaries",
        "Remaining_Candidates": municipal_count
    })

    print(
        f"Nodes within municipalities: "
        f"{municipal_count:,}"
    )

    # STEP 2: Retain the largest strongly connected component
    largest_component = max(
        nx.strongly_connected_components(G),
        key=len
    )

    candidates = candidates[
        candidates["Node_ID"].isin(
            largest_component
        )
    ].copy()

    connected_count = len(candidates)

    screening_records.append({
        "Stage": "Largest strongly connected component",
        "Remaining_Candidates": connected_count
    })

    print(
        f"Nodes in largest strongly connected component: "
        f"{connected_count:,}"
    )

    # STEP 3: Exclude existing station nodes
    existing_nodes = set(
        stations["Node_ID"].astype(int)
    )

    candidates = candidates[
        ~candidates["Node_ID"].isin(
            existing_nodes
        )
    ].copy()

    unoccupied_count = len(candidates)

    screening_records.append({
        "Stage": "Exclude existing station nodes",
        "Remaining_Candidates": unoccupied_count
    })

    print(
        f"Nodes after excluding existing station nodes: "
        f"{unoccupied_count:,}"
    )

    if candidates.empty:
        raise ValueError(
            "No candidates remain after node screening."
        )

    # STEP 4: Calculate distance to existing stations
    station_coordinates = np.column_stack([
        stations.geometry.x,
        stations.geometry.y
    ])

    candidate_coordinates = np.column_stack([
        candidates.geometry.x,
        candidates.geometry.y
    ])

    station_tree = cKDTree(
        station_coordinates
    )

    distances, _ = station_tree.query(
        candidate_coordinates,
        k=1
    )

    candidates["Nearest_Existing_Station_m"] = (
        distances
    )

    candidates = candidates[
        candidates["Nearest_Existing_Station_m"]
        >= station_separation_m
    ].copy()

    separated_count = len(candidates)

    screening_records.append({
        "Stage": "Minimum distance from existing stations",
        "Remaining_Candidates": separated_count
    })

    print(
        f"Nodes at least {station_separation_m:g} m "
        f"from existing stations: {separated_count:,}"
    )

    if candidates.empty:
        raise ValueError(
            "No candidates remain after station screening."
        )

    # STEP 5: Apply minimum candidate spacing
    candidates = thin_candidate_locations(
        candidates,
        spacing_m,
        random_seed
    )

    final_count = len(candidates)

    screening_records.append({
        "Stage": "Minimum candidate spacing",
        "Remaining_Candidates": final_count
    })

    print(
        f"Final candidates with {spacing_m:g} m "
        f"minimum spacing: {final_count:,}"
    )

    # Assign unique candidate identifiers
    candidates["Candidate_ID"] = [
        f"C{i:04d}"
        for i in range(1, final_count + 1)
    ]

    # Validate candidate identifiers and nodes
    if candidates["Candidate_ID"].duplicated().any():
        raise ValueError("Duplicate candidate IDs.")

    if candidates["Node_ID"].duplicated().any():
        raise ValueError("Duplicate candidate nodes.")

    if candidates["Node_ID"].isin(existing_nodes).any():
        raise ValueError(
            "Candidate overlaps an existing station node."
        )

    if not candidates["Node_ID"].isin(
        largest_component
    ).all():
        raise ValueError(
            "Candidate outside the main network component."
        )

    if (
        candidates["Nearest_Existing_Station_m"]
        < station_separation_m
    ).any():
        raise ValueError(
            "Minimum station separation check failed."
        )

    # Validate candidate-to-candidate spacing
    final_coordinates = np.column_stack([
        candidates.geometry.x,
        candidates.geometry.y
    ])

    if final_count > 1:

        final_tree = cKDTree(
            final_coordinates
        )

        nearest_distances, _ = final_tree.query(
            final_coordinates,
            k=2
        )

        candidates["Nearest_Candidate_m"] = (
            nearest_distances[:, 1]
        )

        minimum_spacing = candidates[
            "Nearest_Candidate_m"
        ].min()

        if minimum_spacing < spacing_m - 0.000001:
            raise ValueError(
                "Minimum candidate spacing check failed."
            )

    else:

        candidates["Nearest_Candidate_m"] = np.nan

        minimum_spacing = np.nan

    print("\nCANDIDATE VALIDATION")
    print("-" * 45)

    print("Unique candidate IDs: PASSED")
    print("Unique network nodes: PASSED")
    print("Network connectivity: PASSED")
    print("Existing station separation: PASSED")
    print("Minimum candidate spacing: PASSED")

    print(
        f"Observed minimum candidate spacing: "
        f"{minimum_spacing:,.2f} m"
    )

    # Retain required candidate attributes
    candidates = candidates[[
        "Candidate_ID",
        "Node_ID",
        "City_Name",
        "X",
        "Y",
        "Nearest_Existing_Station_m",
        "Nearest_Candidate_m",
        "geometry"
    ]]

    # Municipal candidate summary
    summary = candidates.groupby(
        "City_Name"
    ).agg(
        Candidates=("Candidate_ID", "count"),
        Mean_Distance_From_Station_m=(
            "Nearest_Existing_Station_m",
            "mean"
        ),
        Minimum_Distance_From_Station_m=(
            "Nearest_Existing_Station_m",
            "min"
        ),
        Mean_Candidate_Spacing_m=(
            "Nearest_Candidate_m",
            "mean"
        )
    )

    # Retain municipalities with zero candidates
    summary = summary.reindex(
        cities["NAME"].sort_values()
    )

    summary["Candidates"] = (
        summary["Candidates"]
        .fillna(0)
        .astype(int)
    )

    summary["Candidate_Percentage"] = (
        summary["Candidates"]
        / final_count
        * 100
    )

    summary.index.name = "City_Name"

    summary = summary.reset_index()

    # Create screening summary
    screening = pd.DataFrame(
        screening_records
    )

    screening["Removed_At_Stage"] = (
        screening["Remaining_Candidates"]
        .diff()
        .mul(-1)
        .fillna(0)
        .astype(int)
    )

    screening["Remaining_Percentage"] = (
        screening["Remaining_Candidates"]
        / initial_count
        * 100
    )

    # Create output directories
    for output in [
        candidate_output,
        summary_output,
        screening_output
    ]:

        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Export candidate locations
    candidates.to_file(
        candidate_output,
        driver="GPKG",
        index=False
    )

    summary.to_csv(
        summary_output,
        index=False
    )

    screening.to_csv(
        screening_output,
        index=False
    )

    print("\nCANDIDATE SCREENING SUMMARY")
    print("-" * 45)

    print(
        screening.round(2).to_string(
            index=False
        )
    )

    print("\nCANDIDATES BY MUNICIPALITY")
    print("-" * 45)

    print(
        summary.round(2).to_string(
            index=False
        )
    )

    print("\nDISTANCE FROM EXISTING STATIONS (m)")
    print("-" * 45)

    print(
        candidates["Nearest_Existing_Station_m"]
        .describe()
        .round(2)
    )

    print("\nNEAREST CANDIDATE SPACING (m)")
    print("-" * 45)

    print(
        candidates["Nearest_Candidate_m"]
        .describe()
        .round(2)
    )

    print("\nCandidate location preparation completed.")

    return candidates, summary, screening
