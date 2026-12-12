
import geopandas as gpd
import pandas as pd
import osmnx as ox
import networkx as nx
import numpy as np

from pathlib import Path
from pyproj import CRS


def prepare_driving_network(
    buffer_file,
    network_file,
    nodes_output,
    edges_output,
    summary_output,
    connectivity_output,
    target_crs,
    network_type,
    simplify=True,
    retain_all=True,
    force_download=False
):
    """Download, validate and summarize the driving network."""

    # Create output directories
    network_file = Path(network_file)

    for file in [
        network_file,
        nodes_output,
        edges_output,
        summary_output,
        connectivity_output
    ]:
        Path(file).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Read regional analysis boundary
    buffer = gpd.read_file(buffer_file)

    if buffer.crs is None:
        raise ValueError("Regional buffer has no CRS.")

    if buffer.empty:
        raise ValueError("Regional buffer is empty.")

    if not buffer.geometry.is_valid.all():
        raise ValueError("Invalid regional buffer geometry.")

    # Convert boundary to geographic coordinates
    buffer_geo = buffer.to_crs("EPSG:4326")

    polygon = buffer_geo.geometry.union_all()

    # Configure OSMnx
    ox.settings.use_cache = True

    ox.settings.cache_folder = (
        network_file.parent / "cache"
    )

    ox.settings.log_console = True

    ox.settings.requests_timeout = 300

    # Load existing network or download a new one
    if network_file.exists() and not force_download:

        print("\nLoading saved driving network...")

        G = ox.load_graphml(
            filepath=network_file
        )

    else:

        print("\nDownloading OpenStreetMap driving network...")

        G = ox.graph_from_polygon(
            polygon,
            network_type=network_type,
            simplify=simplify,
            retain_all=retain_all,
            truncate_by_edge=True
        )

        print("\nProjecting driving network...")

        G = ox.project_graph(
            G,
            to_crs=target_crs
        )

        # Save network for future use
        ox.save_graphml(
            G,
            filepath=network_file
        )

        print(f"Network saved to: {network_file}")

    # Validate network structure
    if G.number_of_nodes() == 0:
        raise ValueError("Network contains no nodes.")

    if G.number_of_edges() == 0:
        raise ValueError("Network contains no edges.")

    if not G.is_directed():
        raise ValueError("Driving network must be directed.")

    if not G.is_multigraph():
        raise ValueError("Expected a MultiDiGraph network.")

    # Validate projected coordinate system
    network_crs = CRS.from_user_input(
        G.graph["crs"]
    )

    expected_crs = CRS.from_user_input(
        target_crs
    )

    if network_crs != expected_crs:
        raise ValueError(
            "Network CRS does not match the target CRS."
        )

    # Validate edge length attributes
    lengths = np.array([
        data.get("length", np.nan)
        for _, _, _, data in G.edges(
            keys=True,
            data=True
        )
    ], dtype=float)

    if not np.isfinite(lengths).all():
        raise ValueError(
            "Network contains missing or invalid edge lengths."
        )

    if (lengths < 0).any():
        raise ValueError(
            "Network contains negative edge lengths."
        )

    # Convert network to spatial datasets
    nodes, edges = ox.graph_to_gdfs(
        G,
        nodes=True,
        edges=True
    )

    # Weakly connected components
    weak_components = sorted(
        nx.weakly_connected_components(G),
        key=len,
        reverse=True
    )

    # Strongly connected components
    strong_components = sorted(
        nx.strongly_connected_components(G),
        key=len,
        reverse=True
    )

    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()

    largest_weak = len(weak_components[0])
    largest_strong = len(strong_components[0])

    # Assign weak component identifiers
    component_lookup = {}

    component_records = []

    for component_id, component in enumerate(
        weak_components,
        start=1
    ):

        for node in component:
            component_lookup[node] = component_id

        component_records.append({
            "Component_ID": component_id,
            "Nodes": len(component),
            "Node_Percentage": (
                len(component) / total_nodes * 100
            )
        })

    nodes["Component_ID"] = nodes.index.map(
        component_lookup
    )

    # Create connectivity summary
    connectivity = pd.DataFrame(
        component_records
    )

    # Calculate network length statistics
    directed_length_km = lengths.sum() / 1000

    # Convert to undirected representation
    # to avoid counting reciprocal road edges twice
    G_undirected = ox.convert.to_undirected(G)

    street_length_km = sum(
        data["length"]
        for _, _, data in G_undirected.edges(data=True)
    ) / 1000

    # Calculate regional analysis area
    buffer_projected = buffer.to_crs(target_crs)

    area_km2 = (
        buffer_projected.geometry.union_all().area
        / 1_000_000
    )

    # Network descriptive statistics
    statistics = {
        "Network_Type": network_type,
        "Directed": G.is_directed(),
        "Nodes": total_nodes,
        "Directed_Edges": total_edges,
        "Undirected_Edges": (
            G_undirected.number_of_edges()
        ),
        "Directed_Edge_Length_km": directed_length_km,
        "Street_Length_km": street_length_km,
        "Mean_Directed_Edge_Length_m": lengths.mean(),
        "Median_Directed_Edge_Length_m": np.median(lengths),
        "Minimum_Edge_Length_m": lengths.min(),
        "Maximum_Edge_Length_m": lengths.max(),
        "Regional_Area_km2": area_km2,
        "Weakly_Connected_Components": len(weak_components),
        "Strongly_Connected_Components": len(strong_components),
        "Largest_Weak_Component_Nodes": largest_weak,
        "Largest_Weak_Component_Pct": (
            largest_weak / total_nodes * 100
        ),
        "Largest_Strong_Component_Nodes": largest_strong,
        "Largest_Strong_Component_Pct": (
            largest_strong / total_nodes * 100
        ),
        "CRS": target_crs
    }

    summary = pd.DataFrame([statistics])

    # Prepare spatial datasets for export
    nodes_export = nodes.reset_index()

    edges_export = edges.reset_index()

    # Retain essential node attributes
    node_fields = [
        "osmid",
        "x",
        "y",
        "Component_ID",
        "geometry"
    ]

    nodes_export = nodes_export[node_fields]

    # Retain essential edge attributes
    edge_fields = [
        "u",
        "v",
        "key",
        "length",
        "geometry"
    ]

    edges_export = edges_export[edge_fields]

    # Export spatial datasets
    nodes_export.to_file(
        nodes_output,
        driver="GPKG",
        index=False
    )

    edges_export.to_file(
        edges_output,
        driver="GPKG",
        index=False
    )

    # Export descriptive statistics
    summary.to_csv(
        summary_output,
        index=False
    )

    connectivity.to_csv(
        connectivity_output,
        index=False
    )

    # Display network summary
    print("\nDRIVING NETWORK SUMMARY")
    print("-" * 45)

    print(f"Network type: {network_type}")
    print(f"Directed network: {G.is_directed()}")
    print(f"Projected CRS: {target_crs}")

    print(f"Network nodes: {total_nodes:,}")
    print(f"Directed edges: {total_edges:,}")

    print(
        f"Undirected edges: "
        f"{G_undirected.number_of_edges():,}"
    )

    print(
        f"Total directed edge length: "
        f"{directed_length_km:,.2f} km"
    )

    print(
        f"Total street length: "
        f"{street_length_km:,.2f} km"
    )

    print(
        f"Regional analysis area: "
        f"{area_km2:,.2f} km2"
    )

    print("\nNETWORK EDGE LENGTH STATISTICS")
    print("-" * 45)

    print(
        pd.Series(lengths).describe().round(2)
    )

    print("\nNETWORK CONNECTIVITY")
    print("-" * 45)

    print(
        f"Weakly connected components: "
        f"{len(weak_components):,}"
    )

    print(
        f"Strongly connected components: "
        f"{len(strong_components):,}"
    )

    print(
        f"Largest weak component: "
        f"{largest_weak:,} nodes "
        f"({largest_weak / total_nodes * 100:.2f}%)"
    )

    print(
        f"Largest strong component: "
        f"{largest_strong:,} nodes "
        f"({largest_strong / total_nodes * 100:.2f}%)"
    )

    print("\nLARGEST WEAKLY CONNECTED COMPONENTS")

    print(
        connectivity.head(10).round(2).to_string(
            index=False
        )
    )

    print("\nNetwork preparation completed successfully.")

    return G, nodes, edges
