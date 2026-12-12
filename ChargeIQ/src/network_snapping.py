
import geopandas as gpd
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx

from pathlib import Path
from pyproj import CRS


def snap_to_network(points, G, component_lookup,
                    largest_strong, id_field):
    """Associate geographic points with nearest network nodes."""

    # Validate input dataset
    if points.empty:
        raise ValueError("Input point dataset is empty.")

    if points.crs is None:
        raise ValueError("Input dataset has no CRS.")

    if id_field not in points.columns:
        raise ValueError(f"Missing identifier: {id_field}")

    if points[id_field].isna().any():
        raise ValueError(f"Missing values in {id_field}.")

    if points[id_field].duplicated().any():
        raise ValueError(f"Duplicate values in {id_field}.")

    if points.geometry.isna().any():
        raise ValueError("Missing point geometries.")

    if points.geometry.is_empty.any():
        raise ValueError("Empty point geometries.")

    if not points.geometry.geom_type.eq("Point").all():
        raise ValueError("Expected point geometries.")

    # Match network coordinate system
    points = points.to_crs(G.graph["crs"]).copy()

    # Extract projected coordinates
    x = points.geometry.x.to_numpy()
    y = points.geometry.y.to_numpy()

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid point coordinates.")

    # Identify nearest network nodes and distances
    node_ids, distances = ox.distance.nearest_nodes(
        G,
        X=x,
        Y=y,
        return_dist=True
    )

    # Store network attributes
    points["Node_ID"] = np.asarray(
        node_ids, dtype=np.int64
    )

    points["Snap_Distance_m"] = np.asarray(
        distances, dtype=float
    )

    # Store snapped node coordinates
    points["Node_X"] = [
        G.nodes[node]["x"]
        for node in points["Node_ID"]
    ]

    points["Node_Y"] = [
        G.nodes[node]["y"]
        for node in points["Node_ID"]
    ]

    # Identify weakly connected components
    points["Component_ID"] = points["Node_ID"].map(
        component_lookup
    )

    points["In_Largest_Weak"] = (
        points["Component_ID"] == 1
    )

    # Identify membership in largest strong component
    points["In_Largest_Strong"] = points["Node_ID"].isin(
        largest_strong
    )

    # Validate snapping results
    if not points["Node_ID"].isin(G.nodes).all():
        raise ValueError("Invalid snapped network node IDs.")

    if points["Component_ID"].isna().any():
        raise ValueError("Missing network component IDs.")

    if not np.isfinite(points["Snap_Distance_m"]).all():
        raise ValueError("Invalid snapping distances.")

    if (points["Snap_Distance_m"] < 0).any():
        raise ValueError("Negative snapping distances.")

    # Independently verify straight-line snapping distances
    calculated_distance = np.hypot(
        points.geometry.x - points["Node_X"],
        points.geometry.y - points["Node_Y"]
    )

    if not np.allclose(
        calculated_distance,
        points["Snap_Distance_m"],
        rtol=0,
        atol=0.000001
    ):
        raise ValueError("Snapping distance validation failed.")

    return points


def summarize_snapping(points, dataset_name, thresholds):
    """Calculate snapping distance and connectivity statistics."""

    distances = points["Snap_Distance_m"]

    summary = {
        "Dataset": dataset_name,
        "Locations": len(points),
        "Unique_Nodes": points["Node_ID"].nunique(),
        "Mean_m": distances.mean(),
        "Median_m": distances.median(),
        "Std_m": distances.std(),
        "Minimum_m": distances.min(),
        "P95_m": distances.quantile(0.95),
        "Maximum_m": distances.max(),
        "Outside_Largest_Weak": (
            ~points["In_Largest_Weak"]
        ).sum(),
        "Outside_Largest_Strong": (
            ~points["In_Largest_Strong"]
        ).sum()
    }

    # Count locations exceeding diagnostic thresholds
    for threshold in thresholds:

        count = (distances > threshold).sum()

        summary[f"Above_{threshold}m"] = count

        summary[f"Above_{threshold}m_Pct"] = (
            count / len(points) * 100
        )

    # Quantify affected residential population
    if "Estimated_Population_2024" in points.columns:

        population = points["Estimated_Population_2024"]

        summary["Total_Population"] = population.sum()

        summary["Population_Weighted_Snap_m"] = (
            np.average(distances, weights=population)
        )

        summary["Population_Outside_Largest_Weak"] = (
            points.loc[
                ~points["In_Largest_Weak"],
                "Estimated_Population_2024"
            ].sum()
        )

        summary["Population_Outside_Largest_Strong"] = (
            points.loc[
                ~points["In_Largest_Strong"],
                "Estimated_Population_2024"
            ].sum()
        )

    # Quantify affected charging capacity
    if "Level2_Ports" in points.columns:

        summary["Total_Level2_Ports"] = (
            points["Level2_Ports"].sum()
        )

        summary["Ports_Outside_Largest_Weak"] = (
            points.loc[
                ~points["In_Largest_Weak"],
                "Level2_Ports"
            ].sum()
        )

        summary["Ports_Outside_Largest_Strong"] = (
            points.loc[
                ~points["In_Largest_Strong"],
                "Level2_Ports"
            ].sum()
        )

    return summary


def prepare_network_snapping(
    G,
    study_demand_file,
    regional_demand_file,
    study_station_file,
    regional_station_file,
    study_demand_output,
    regional_demand_output,
    study_station_output,
    regional_station_output,
    summary_output,
    diagnostics_output,
    thresholds
):
    """Snap residential demand and charging stations to roads."""

    # Validate network
    if G.number_of_nodes() == 0:
        raise ValueError("Network contains no nodes.")

    if not G.is_directed():
        raise ValueError("Expected a directed network.")

    network_crs = CRS.from_user_input(G.graph["crs"])

    if not network_crs.is_projected:
        raise ValueError("Network must use a projected CRS.")

    if not all(
        np.isclose(axis.unit_conversion_factor, 1)
        for axis in network_crs.axis_info[:2]
    ):
        raise ValueError("Network coordinates must use meters.")

    # Read input datasets
    study_demand = gpd.read_file(study_demand_file)
    regional_demand = gpd.read_file(regional_demand_file)

    study_stations = gpd.read_file(study_station_file)
    regional_stations = gpd.read_file(regional_station_file)

    # Identify weakly connected components
    weak_components = sorted(
        nx.weakly_connected_components(G),
        key=len,
        reverse=True
    )

    component_lookup = {}

    for component_id, component in enumerate(
        weak_components,
        start=1
    ):

        for node in component:
            component_lookup[node] = component_id

    # Identify largest strongly connected component
    largest_strong = max(
        nx.strongly_connected_components(G),
        key=len
    )

    print("\nSNAPPING LOCATIONS TO DRIVING NETWORK")
    print("-" * 45)

    # Snap regional residential demand
    regional_demand = snap_to_network(
        regional_demand,
        G,
        component_lookup,
        largest_strong,
        "GEOID20"
    )

    # Snap regional charging stations
    regional_stations = snap_to_network(
        regional_stations,
        G,
        component_lookup,
        largest_strong,
        "ID"
    )

    # Transfer regional snapping results to study datasets
    # This ensures identical locations use identical nodes.
    snap_fields = [
        "Node_ID",
        "Snap_Distance_m",
        "Node_X",
        "Node_Y",
        "Component_ID",
        "In_Largest_Weak",
        "In_Largest_Strong"
    ]

    study_demand = study_demand.to_crs(network_crs)

    study_demand = study_demand.merge(
        regional_demand[["GEOID20"] + snap_fields],
        on="GEOID20",
        how="left",
        validate="one_to_one"
    )

    study_stations = study_stations.to_crs(network_crs)

    study_stations = study_stations.merge(
        regional_stations[["ID"] + snap_fields],
        on="ID",
        how="left",
        validate="one_to_one"
    )

    # Validate study area joins
    if study_demand["Node_ID"].isna().any():
        raise ValueError("Unmatched study demand points.")

    if study_stations["Node_ID"].isna().any():
        raise ValueError("Unmatched study charging stations.")

    # Organize datasets and output paths
    datasets = [
        (
            "Study demand",
            study_demand,
            study_demand_output,
            "GEOID20"
        ),
        (
            "Regional demand",
            regional_demand,
            regional_demand_output,
            "GEOID20"
        ),
        (
            "Study stations",
            study_stations,
            study_station_output,
            "ID"
        ),
        (
            "Regional stations",
            regional_stations,
            regional_station_output,
            "ID"
        )
    ]

    summaries = []
    diagnostics = []

    # Process each dataset
    for name, points, output, id_field in datasets:

        # Create output directory
        Path(output).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Export original points with snapped attributes
        points.to_file(
            output,
            driver="GPKG",
            index=False
        )

        # Calculate summary statistics
        summary = summarize_snapping(
            points,
            name,
            thresholds
        )

        summaries.append(summary)

        # Store individual snapping diagnostics
        diagnostic = points[
            [id_field] + snap_fields
        ].copy()

        diagnostic = diagnostic.rename(
            columns={id_field: "Location_ID"}
        )

        diagnostic["Dataset"] = name

        diagnostics.append(diagnostic)

        # Display results
        print(f"\n{name.upper()}")
        print("-" * 45)

        print(f"Locations: {len(points):,}")

        print(
            f"Unique network nodes: "
            f"{points['Node_ID'].nunique():,}"
        )

        print(
            f"Mean snapping distance: "
            f"{summary['Mean_m']:.2f} m"
        )

        print(
            f"Median snapping distance: "
            f"{summary['Median_m']:.2f} m"
        )

        print(
            f"95th percentile: "
            f"{summary['P95_m']:.2f} m"
        )

        print(
            f"Maximum snapping distance: "
            f"{summary['Maximum_m']:.2f} m"
        )

        print(
            f"Outside largest weak component: "
            f"{summary['Outside_Largest_Weak']}"
        )

        print(
            f"Outside largest strong component: "
            f"{summary['Outside_Largest_Strong']}"
        )

        for threshold in thresholds:

            count = summary[f"Above_{threshold}m"]
            percent = summary[f"Above_{threshold}m_Pct"]

            print(
                f"Above {threshold} m: "
                f"{count:,} ({percent:.2f}%)"
            )

        if "Total_Population" in summary:

            print(
                f"Total population: "
                f"{summary['Total_Population']:,.2f}"
            )

            print(
                f"Population-weighted snapping distance: "
                f"{summary['Population_Weighted_Snap_m']:.2f} m"
            )

            print(
                f"Population outside largest weak component: "
                f"{summary['Population_Outside_Largest_Weak']:,.2f}"
            )

            print(
                f"Population outside largest strong component: "
                f"{summary['Population_Outside_Largest_Strong']:,.2f}"
            )

        if "Total_Level2_Ports" in summary:

            print(
                f"Total Level 2 ports: "
                f"{summary['Total_Level2_Ports']:,.0f}"
            )

            print(
                f"Ports outside largest weak component: "
                f"{summary['Ports_Outside_Largest_Weak']:,.0f}"
            )

            print(
                f"Ports outside largest strong component: "
                f"{summary['Ports_Outside_Largest_Strong']:,.0f}"
            )

    # Export summary and individual diagnostics
    summary_table = pd.DataFrame(summaries)

    diagnostics_table = pd.concat(
        diagnostics,
        ignore_index=True
    )

    Path(summary_output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(diagnostics_output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_table.to_csv(
        summary_output,
        index=False
    )

    diagnostics_table.to_csv(
        diagnostics_output,
        index=False
    )

    print("\nNetwork snapping completed successfully.")

    return (
        study_demand,
        regional_demand,
        study_stations,
        regional_stations
    )
