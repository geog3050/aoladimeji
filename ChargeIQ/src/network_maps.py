
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from pyproj import Transformer, Geod


# ChargeIQ map colors
TEAL = "#007F73"
DARK = "#173D43"
ROAD_COLOR = "#9BA9AE"
BOUNDARY_COLOR = "#65747A"
BUFFER_COLOR = "#89969B"


def add_north_arrow(ax, crs):
    """Add a true north arrow to a projected map."""

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    width = xmax - xmin
    height = ymax - ymin

    x = xmax - width * 0.07
    y = ymax - height * 0.13

    to_geo = Transformer.from_crs(
        crs, "EPSG:4326", always_xy=True
    )

    to_projected = Transformer.from_crs(
        "EPSG:4326", crs, always_xy=True
    )

    lon, lat = to_geo.transform(x, y)

    geod = Geod(ellps="WGS84")

    north_lon, north_lat, _ = geod.fwd(
        lon, lat, 0, 1000
    )

    north_x, north_y = to_projected.transform(
        north_lon, north_lat
    )

    direction = np.array([
        north_x - x,
        north_y - y
    ])

    direction = direction / np.linalg.norm(direction)

    perpendicular = np.array([
        -direction[1],
        direction[0]
    ])

    origin = np.array([x, y])

    length = height * 0.055
    half_width = width * 0.012

    tip = origin + direction * length
    left = origin + perpendicular * half_width
    right = origin - perpendicular * half_width
    middle = origin + direction * length * 0.25

    ax.add_patch(
        Polygon(
            [tip, left, middle],
            facecolor=DARK,
            edgecolor=DARK,
            linewidth=0.8,
            zorder=20
        )
    )

    ax.add_patch(
        Polygon(
            [tip, middle, right],
            facecolor="white",
            edgecolor=DARK,
            linewidth=0.8,
            zorder=20
        )
    )

    label = tip + direction * height * 0.018

    ax.text(
        label[0],
        label[1],
        "N",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="center",
        color=DARK,
        zorder=21
    )


def add_scale_bar(ax, length_km=5):
    """Add a segmented scale bar using projected meters."""

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    width = xmax - xmin
    height = ymax - ymin

    length_m = length_km * 1000
    segment = length_m / 4

    x = xmax - width * 0.055 - length_m
    y = ymin + height * 0.055

    bar_height = height * 0.007

    for i in range(4):

        ax.add_patch(
            Rectangle(
                (x + i * segment, y),
                segment,
                bar_height,
                facecolor=DARK if i % 2 == 0 else "white",
                edgecolor=DARK,
                linewidth=0.7,
                zorder=20
            )
        )

    labels = [
        (0, "0"),
        (length_m / 2, f"{length_km / 2:g}"),
        (length_m, f"{length_km:g} km")
    ]

    for offset, label in labels:

        ax.text(
            x + offset,
            y + bar_height + height * 0.009,
            label,
            fontsize=8,
            ha="center",
            va="bottom",
            color=DARK,
            zorder=21
        )


def add_city_labels(ax, cities):
    """Label municipalities with offsets to reduce overlap."""

    offsets = {
        "Iowa City": (35, -25),
        "Coralville": (0, 0),
        "North Liberty": (0, -20),
        "Tiffin": (0, 0),
        "University Heights": (-60, -25)
    }

    for _, city in cities.iterrows():

        point = city.geometry.representative_point()

        name = city["NAME"]

        offset = offsets.get(name, (0, 0))

        arrow = None

        if name == "University Heights":

            arrow = {
                "arrowstyle": "-",
                "color": BOUNDARY_COLOR,
                "linewidth": 0.8
            }

        ax.annotate(
            name,
            xy=(point.x, point.y),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            fontweight="medium",
            color=DARK,
            ha="center",
            va="center",
            arrowprops=arrow,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 1.5
            },
            zorder=15
        )


def prepare_map(cities, buffer, title, subtitle, statistics):
    """Create a consistent ChargeIQ map layout."""

    fig, ax = plt.subplots(
        figsize=(11, 11),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        bottom=0.09,
        top=0.83
    )

    # Municipal areas
    cities.plot(
        ax=ax,
        color="#EDF2F2",
        edgecolor=BOUNDARY_COLOR,
        linewidth=0.9,
        zorder=1
    )

    # Regional buffer boundary
    buffer.boundary.plot(
        ax=ax,
        color=BUFFER_COLOR,
        linewidth=1.1,
        linestyle="--",
        zorder=2
    )

    # Consistent geographic extent
    xmin, ymin, xmax, ymax = buffer.total_bounds

    padding = 1800

    ax.set_xlim(xmin - padding, xmax + padding)
    ax.set_ylim(ymin - padding, ymax + padding)

    ax.set_aspect("equal")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_xlabel("")
    ax.set_ylabel("")

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color(BOUNDARY_COLOR)
        spine.set_linewidth(0.8)

    # Project branding
    fig.text(
        0.05, 0.965,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL,
        va="top"
    )

    # Map title
    fig.text(
        0.05, 0.930,
        title,
        fontsize=23,
        fontweight="bold",
        color=DARK,
        va="top"
    )

    # Map subtitle
    fig.text(
        0.05, 0.890,
        subtitle,
        fontsize=11,
        color=BOUNDARY_COLOR,
        va="top"
    )

    # Summary statistics
    fig.text(
        0.05, 0.855,
        statistics,
        fontsize=11,
        fontweight="medium",
        color=TEAL,
        va="top"
    )

    return fig, ax


def save_map(fig, output_file, source, crs, dpi=300):
    """Save map as PNG and vector PDF."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove automatically generated axis labels and ticks
    for ax in fig.axes:

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])

        ax.xaxis.label.set_visible(False)
        ax.yaxis.label.set_visible(False)

    # Add data sources
    fig.text(
        0.05, 0.065,
        source,
        fontsize=8,
        color=BOUNDARY_COLOR
    )

    # Add coordinate reference system
    fig.text(
        0.05, 0.045,
        f"CRS: {crs} | NAD83 / UTM Zone 15N",
        fontsize=8,
        color=BOUNDARY_COLOR
    )

    # Add author information
    fig.text(
        0.95, 0.045,
        "Akinwale Oladimeji",
        fontsize=8,
        color=BOUNDARY_COLOR,
        ha="right"
    )

    # Save PNG
    fig.savefig(
        output_file,
        dpi=dpi,
        facecolor="white"
    )

    # Save PDF
    pdf_file = output_file.with_suffix(".pdf")

    fig.savefig(
        pdf_file,
        facecolor="white"
    )

    plt.close(fig)

    print(f"\nMap saved to: {output_file}")
    print(f"PDF saved to: {pdf_file}")


def plot_driving_network(
    boundary_file,
    buffer_file,
    nodes_file,
    edges_file,
    station_file,
    summary_file,
    output_file,
    dpi=300
):
    """Map the driving network and disconnected components."""

    cities = gpd.read_file(boundary_file)

    if cities.crs is None:
        raise ValueError("Municipal boundaries have no CRS.")

    crs = cities.crs

    buffer = gpd.read_file(buffer_file).to_crs(crs)

    nodes = gpd.read_file(nodes_file).to_crs(crs)

    edges = gpd.read_file(edges_file).to_crs(crs)

    stations = gpd.read_file(station_file).to_crs(crs)

    summary = pd.read_csv(summary_file).iloc[0]

    # Validate required fields
    for field in ["osmid", "Component_ID"]:

        if field not in nodes.columns:
            raise ValueError(f"Missing node field: {field}")

    for field in ["u", "v", "length"]:

        if field not in edges.columns:
            raise ValueError(f"Missing edge field: {field}")

    if nodes.empty or edges.empty:
        raise ValueError("Network datasets are empty.")

    if len(nodes) != int(summary["Nodes"]):
        raise ValueError("Node count does not match summary.")

    if len(edges) != int(summary["Directed_Edges"]):
        raise ValueError("Edge count does not match summary.")

    # Assign weak component IDs to road edges
    component_lookup = nodes.set_index(
        "osmid"
    )["Component_ID"]

    edges["Component_ID"] = edges["u"].map(
        component_lookup
    )

    if edges["Component_ID"].isna().any():
        raise ValueError("Unmatched road component IDs.")

    # Separate the main network from smaller components
    main_edges = edges[
        edges["Component_ID"] == 1
    ].copy()

    disconnected_edges = edges[
        edges["Component_ID"] != 1
    ].copy()

    disconnected_nodes = nodes[
        nodes["Component_ID"] != 1
    ].copy()

    # Prepare map
    statistics = (
        f"{int(summary['Nodes']):,} nodes  |  "
        f"{int(summary['Directed_Edges']):,} directed edges  |  "
        f"{summary['Street_Length_km']:,.0f} km of streets"
    )

    fig, ax = prepare_map(
        cities,
        buffer,
        title="Driving Network and Connectivity",
        subtitle="Greater Iowa City Area | OpenStreetMap | 2026",
        statistics=statistics
    )

    # Plot main driving network
    main_edges.plot(
        ax=ax,
        color=ROAD_COLOR,
        linewidth=0.45,
        alpha=0.9,
        zorder=3
    )

    # Highlight disconnected road components
    if not disconnected_edges.empty:

        disconnected_edges.plot(
            ax=ax,
            color="#D97706",
            linewidth=1.5,
            zorder=5
        )

    if not disconnected_nodes.empty:

        disconnected_nodes.plot(
            ax=ax,
            color="#D97706",
            markersize=14,
            edgecolor="white",
            linewidth=0.3,
            zorder=6
        )

    # Redraw municipal boundaries
    cities.boundary.plot(
        ax=ax,
        color=BOUNDARY_COLOR,
        linewidth=0.9,
        zorder=7
    )

    # Plot charging stations
    stations.plot(
        ax=ax,
        color=TEAL,
        markersize=22,
        edgecolor="white",
        linewidth=0.5,
        zorder=10
    )

    add_city_labels(ax, cities)

    # Connectivity information
    connectivity_text = (
        "Network connectivity\n"
        f"Weak components: "
        f"{int(summary['Weakly_Connected_Components'])}\n"
        f"Strong components: "
        f"{int(summary['Strongly_Connected_Components'])}\n"
        f"Largest weak: "
        f"{summary['Largest_Weak_Component_Pct']:.2f}%\n"
        f"Largest strong: "
        f"{summary['Largest_Strong_Component_Pct']:.2f}%"
    )

    ax.text(
        0.025, 0.975,
        connectivity_text,
        transform=ax.transAxes,
        fontsize=9,
        color=DARK,
        va="top",
        linespacing=1.5,
        bbox={
            "facecolor": "white",
            "edgecolor": "#CBD5D8",
            "alpha": 0.95,
            "boxstyle": "round,pad=0.6"
        },
        zorder=18
    )

    # Map legend
    handles = [
        Line2D(
            [0], [0],
            color=ROAD_COLOR,
            linewidth=1.5,
            label="Main driving network"
        ),
        Line2D(
            [0], [0],
            color="#D97706",
            linewidth=1.5,
            marker="o",
            markersize=4,
            label="Disconnected components"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor="white",
            markersize=7,
            label="Public Level 2 station"
        ),
        Patch(
            facecolor="#EDF2F2",
            edgecolor=BOUNDARY_COLOR,
            label="Municipal boundary"
        ),
        Line2D(
            [0], [0],
            color=BUFFER_COLOR,
            linestyle="--",
            label="10 km regional buffer"
        )
    ]

    ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=9,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5D8",
        framealpha=0.95,
        borderpad=0.9,
        labelspacing=0.8
    )

    add_north_arrow(ax, crs)

    add_scale_bar(ax, length_km=5)

    print("\nDRIVING NETWORK MAP")
    print("-" * 45)

    print(f"Network nodes: {len(nodes):,}")
    print(f"Directed edges: {len(edges):,}")

    print(
        f"Nodes outside main weak component: "
        f"{len(disconnected_nodes):,}"
    )

    save_map(
        fig,
        output_file,
        source=(
            "Sources: © OpenStreetMap contributors (2026); "
            "U.S. Census TIGER/Line (2024); AFDC (2026)."
        ),
        crs=crs.to_string(),
        dpi=dpi
    )


def plot_snapping_diagnostics(
    boundary_file,
    buffer_file,
    edges_file,
    study_demand_file,
    regional_demand_file,
    output_file,
    dpi=300
):
    """Map residential demand snapping distances."""

    cities = gpd.read_file(boundary_file)

    if cities.crs is None:
        raise ValueError("Municipal boundaries have no CRS.")

    crs = cities.crs

    buffer = gpd.read_file(buffer_file).to_crs(crs)

    edges = gpd.read_file(edges_file).to_crs(crs)

    study = gpd.read_file(
        study_demand_file
    ).to_crs(crs)

    regional = gpd.read_file(
        regional_demand_file
    ).to_crs(crs)

    # Validate snapping attributes
    required = [
        "GEOID20",
        "Snap_Distance_m",
        "Estimated_Population_2024"
    ]

    for field in required:

        if field not in regional.columns:
            raise ValueError(f"Missing snapping field: {field}")

        if field not in study.columns:
            raise ValueError(f"Missing study field: {field}")

    if study.empty or regional.empty:
        raise ValueError("Demand datasets are empty.")

    distances = regional["Snap_Distance_m"]

    if not np.isfinite(distances).all():
        raise ValueError("Invalid snapping distances.")

    if (distances < 0).any():
        raise ValueError("Negative snapping distances.")

    if not study["GEOID20"].isin(
        regional["GEOID20"]
    ).all():
        raise ValueError("Unmatched study demand points.")

    # Snapping distance categories
    classes = [
        (0, 100, "0–100 m", "#168579", 8),
        (100, 250, ">100–250 m", "#91C5A7", 11),
        (250, 500, ">250–500 m", "#E8BC65", 15),
        (500, 1000, ">500–1,000 m", "#E67E22", 19),
        (1000, np.inf, ">1,000 m", "#B52B35", 25)
    ]

    statistics = (
        f"{len(regional):,} regional demand points  |  "
        f"{len(study):,} study demand points  |  "
        f"{distances.median():.1f} m regional median"
    )

    fig, ax = prepare_map(
        cities,
        buffer,
        title="Residential Demand Snapping Diagnostics",
        subtitle="Distance to the nearest driving-network node",
        statistics=statistics
    )

    # Background driving network
    edges.plot(
        ax=ax,
        color="#CBD3D6",
        linewidth=0.35,
        alpha=0.65,
        zorder=3
    )

    # Redraw municipal boundaries
    cities.boundary.plot(
        ax=ax,
        color=BOUNDARY_COLOR,
        linewidth=0.9,
        zorder=4
    )

    handles = []
    classified_count = 0

    print("\nSNAPPING MAP CLASSIFICATION")
    print("-" * 45)

    # Plot classes from smallest to largest distance
    for i, (lower, upper, label, color, size) in enumerate(
        classes
    ):

        if i == 0:

            mask = (
                (distances >= lower)
                & (distances <= upper)
            )

        else:

            mask = (
                (distances > lower)
                & (distances <= upper)
            )

        subset = regional[mask].copy()

        count = len(subset)

        classified_count += count

        if count > 0:

            subset.plot(
                ax=ax,
                color=color,
                markersize=size,
                edgecolor="white",
                linewidth=0.25,
                alpha=0.9,
                zorder=5 + i
            )

        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=color,
                markeredgecolor="white",
                markersize=np.sqrt(size) + 2,
                label=f"{label} ({count:,})"
            )
        )

        print(f"{label}: {count:,} points")

    if classified_count != len(regional):
        raise ValueError(
            "Not all demand points were classified."
        )

    # Calculate study and regional diagnostics
    study_weighted = np.average(
        study["Snap_Distance_m"],
        weights=study["Estimated_Population_2024"]
    )

    regional_weighted = np.average(
        regional["Snap_Distance_m"],
        weights=regional["Estimated_Population_2024"]
    )

    study_above_500 = (
        study["Snap_Distance_m"] > 500
    ).sum()

    regional_above_500 = (
        regional["Snap_Distance_m"] > 500
    ).sum()

    diagnostics_text = (
        "Snapping diagnostics\n"
        f"Study weighted mean: {study_weighted:.1f} m\n"
        f"Regional weighted mean: {regional_weighted:.1f} m\n"
        f"Study points >500 m: {study_above_500:,}\n"
        f"Regional points >500 m: {regional_above_500:,}"
    )

    ax.text(
        0.025, 0.975,
        diagnostics_text,
        transform=ax.transAxes,
        fontsize=9,
        color=DARK,
        va="top",
        linespacing=1.5,
        bbox={
            "facecolor": "white",
            "edgecolor": "#CBD5D8",
            "alpha": 0.95,
            "boxstyle": "round,pad=0.6"
        },
        zorder=18
    )

    # Add contextual legend entries
    handles.extend([
        Line2D(
            [0], [0],
            color="#CBD3D6",
            linewidth=1.2,
            label="Driving network"
        ),
        Patch(
            facecolor="#EDF2F2",
            edgecolor=BOUNDARY_COLOR,
            label="Municipal boundary"
        ),
        Line2D(
            [0], [0],
            color=BUFFER_COLOR,
            linestyle="--",
            label="10 km regional buffer"
        )
    ])

    ax.legend(
        handles=handles,
        title="Snapping distance",
        title_fontsize=10,
        loc="lower left",
        fontsize=9,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5D8",
        framealpha=0.95,
        borderpad=0.9,
        labelspacing=0.7
    )

    add_city_labels(ax, cities)

    add_north_arrow(ax, crs)

    add_scale_bar(ax, length_km=5)

    save_map(
        fig,
        output_file,
        source=(
            "Sources: U.S. Census (2020); ACS (2020–2024); "
            "TIGER/Line (2024); © OpenStreetMap contributors (2026)."
        ),
        crs=crs.to_string(),
        dpi=dpi
    )
