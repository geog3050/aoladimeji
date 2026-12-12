
import geopandas as gpd
import numpy as np

from matplotlib.lines import Line2D

from src.accessibility_maps import (
    create_accessibility_base
)

from src.network_maps import (
    add_north_arrow,
    add_scale_bar,
    save_map
)


# ChargeIQ map colors
DARK = "#173D43"
GRAY = "#65747A"
BLUE = "#397BA6"
TEAL = "#007F73"
RED = "#B52B35"


def plot_candidate_locations(
    boundary_file,
    buffer_file,
    candidate_file,
    station_file,
    accessibility_file,
    edges_file,
    output_file,
    threshold_m=5000,
    spacing_m=500,
    dpi=300
):
    """Map candidate charging locations and underserved demand."""

    # Read spatial datasets
    cities = gpd.read_file(boundary_file)

    buffer = gpd.read_file(buffer_file)

    candidates = gpd.read_file(candidate_file)

    stations = gpd.read_file(station_file)

    demand = gpd.read_file(accessibility_file)

    edges = gpd.read_file(edges_file)

    # Validate spatial datasets
    if cities.crs is None:
        raise ValueError("Missing municipal CRS.")

    for name, dataset in [
        ("Municipal boundaries", cities),
        ("Regional buffer", buffer),
        ("Candidate locations", candidates),
        ("Charging stations", stations),
        ("Residential demand", demand),
        ("Network edges", edges)
    ]:

        if dataset.empty:
            raise ValueError(f"{name} is empty.")

        if dataset.crs != cities.crs:
            raise ValueError(f"{name} CRS mismatch.")

    # Validate candidate attributes
    for field in [
        "Candidate_ID",
        "Node_ID",
        "City_Name",
        "Nearest_Candidate_m"
    ]:

        if field not in candidates.columns:
            raise ValueError(f"Missing field: {field}")

    if candidates["Candidate_ID"].duplicated().any():
        raise ValueError("Duplicate candidate IDs.")

    # Validate demand attributes
    for field in [
        "Estimated_Population_2024",
        "Nearest_Distance_m",
        "Reachable"
    ]:

        if field not in demand.columns:
            raise ValueError(f"Missing field: {field}")

    population = demand[
        "Estimated_Population_2024"
    ]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    # Identify underserved residential demand
    underserved = demand[
        (~demand["Reachable"].astype(bool))
        | (
            demand["Nearest_Distance_m"]
            > threshold_m
        )
    ].copy()

    covered = demand.drop(
        index=underserved.index
    ).copy()

    underserved_population = underserved[
        "Estimated_Population_2024"
    ].sum()

    # Prepare map headings
    statistics = (
        f"{len(candidates):,} candidate locations | "
        f"{underserved_population:,.0f} underserved residents"
    )

    subtitle = (
        f"Minimum candidate spacing: {spacing_m:g} m | "
        f"Coverage threshold: {threshold_m / 1000:g} km"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Candidate Charging Station Locations",
        subtitle,
        statistics
    )

    # Plot covered residential demand as background context
    if not covered.empty:

        covered.plot(
            ax=ax,
            color="#9CAEB8",
            markersize=7,
            alpha=0.55,
            edgecolor="none",
            zorder=4
        )

    # Plot underserved residential demand
    if not underserved.empty:

        underserved.plot(
            ax=ax,
            color=RED,
            markersize=22,
            edgecolor="white",
            linewidth=0.25,
            alpha=0.85,
            zorder=5
        )

    # Plot candidate charging locations
    candidates.plot(
        ax=ax,
        marker="D",
        color=BLUE,
        markersize=30,
        edgecolor="white",
        linewidth=0.5,
        zorder=6
    )

    # Plot existing charging stations
    stations.plot(
        ax=ax,
        marker="^",
        color=TEAL,
        markersize=65,
        edgecolor=DARK,
        linewidth=0.6,
        zorder=7
    )

    # Include all regional charging stations in map extent
    xmin, ymin, xmax, ymax = cities.total_bounds

    sxmin, symin, sxmax, symax = (
        stations.total_bounds
    )

    margin = 1800

    ax.set_xlim(
        min(xmin, sxmin) - margin,
        max(xmax, sxmax) + margin
    )

    ax.set_ylim(
        min(ymin, symin) - margin,
        max(ymax, symax) + margin
    )

    # Offset municipal labels to avoid overlapping symbols
    label_offsets = {
        "Tiffin": (-35, 45),
        "University Heights": (-25, -65),
        "Iowa City": (55, -35),
        "North Liberty": (50, 30),
        "Coralville": (-35, 15)
    }

    for _, city in cities.iterrows():

        name = city["NAME"]

        point = city.geometry.representative_point()

        offset = label_offsets.get(
            name,
            (0, 0)
        )

        ax.annotate(
            name,
            xy=(point.x, point.y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            color=DARK,
            ha="center",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": GRAY,
                "linewidth": 0.9
            },
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.95,
                "pad": 2
            },
            zorder=10
        )

    # Identify stations outside municipal boundaries
    study_geometry = cities.geometry.union_all()

    external = stations[
        ~stations.geometry.intersects(
            study_geometry
        )
    ]

    # Label the external station if there is only one
    if len(external) == 1:

        point = external.geometry.iloc[0]

        ax.annotate(
            "External charging station",
            xy=(point.x, point.y),
            xytext=(-15, -25),
            textcoords="offset points",
            fontsize=8,
            color=GRAY,
            ha="right",
            arrowprops={
                "arrowstyle": "-",
                "color": GRAY,
                "linewidth": 0.8
            },
            zorder=10
        )

    # Create map legend
    legend_handles = [
        Line2D(
            [0], [0],
            marker="D",
            color="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=7,
            label="Candidate charging location"
        ),
        Line2D(
            [0], [0],
            marker="^",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor=DARK,
            markersize=8,
            label="Existing charging station"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=RED,
            markeredgecolor="white",
            markersize=6,
            label="Underserved residential demand"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#9CAEB8",
            markeredgecolor="none",
            markersize=5,
            alpha=0.55,
            label="Covered residential demand"
        ),
        Line2D(
            [0], [0],
            color=GRAY,
            linewidth=1,
            label="Municipal boundary"
        ),
        Line2D(
            [0], [0],
            color="#B8C3C7",
            linewidth=1,
            label="Driving network"
        )
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=9,
        frameon=True
    )

    # Add north arrow and scale bar
    add_north_arrow(
        ax,
        cities.crs
    )

    add_scale_bar(
        ax,
        length_km=2
    )

    # Export map as PNG and PDF
    save_map(
        fig,
        output_file,
        "U.S. Census Bureau, AFDC (2026), OpenStreetMap",
        cities.crs.to_string(),
        dpi
    )

    # Print map statistics
    print("\nCANDIDATE LOCATION MAP")
    print("-" * 45)

    print(
        f"Candidate charging locations: "
        f"{len(candidates):,}"
    )

    print(
        f"Existing regional charging stations: "
        f"{len(stations):,}"
    )

    print(
        f"External charging stations: "
        f"{len(external):,}"
    )

    print(
        f"Covered residential demand points: "
        f"{len(covered):,}"
    )

    print(
        f"Underserved residential demand points: "
        f"{len(underserved):,}"
    )

    print(
        f"Underserved residential population: "
        f"{underserved_population:,.2f}"
    )

    print(
        f"Coverage threshold: "
        f"{threshold_m / 1000:g} km"
    )

    print(
        f"Minimum candidate spacing: "
        f"{spacing_m:g} m"
    )

    print("\nCandidate location map completed.")
