
import geopandas as gpd
import numpy as np

from matplotlib.lines import Line2D

from src.network_maps import (
    prepare_map,
    add_north_arrow,
    add_scale_bar,
    save_map
)


# Map colors
TEAL = "#007F73"
DARK = "#173D43"
RED = "#B52B35"
GRAY = "#65747A"

SOURCE = (
    "Sources: U.S. Census Bureau, AFDC, OpenStreetMap"
)


def load_map_data(
    boundary_file,
    buffer_file,
    accessibility_file,
    station_file,
    edges_file
):
    """Read and validate accessibility mapping datasets."""

    cities = gpd.read_file(boundary_file)

    buffer = gpd.read_file(buffer_file)

    points = gpd.read_file(accessibility_file)

    stations = gpd.read_file(station_file)

    edges = gpd.read_file(edges_file)

    if cities.crs is None:
        raise ValueError("Missing municipal boundary CRS.")

    crs = cities.crs

    # Ensure consistent coordinate reference systems
    buffer = buffer.to_crs(crs)
    points = points.to_crs(crs)
    stations = stations.to_crs(crs)
    edges = edges.to_crs(crs)

    required_fields = [
        "City_Name",
        "Estimated_Population_2024",
        "Nearest_Distance_m",
        "Reachable"
    ]

    for field in required_fields:

        if field not in points.columns:
            raise ValueError(f"Missing field: {field}")

    if points.empty or stations.empty:
        raise ValueError("Empty accessibility or station dataset.")

    population = points["Estimated_Population_2024"]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    if (points["Nearest_Distance_m"] < 0).any():
        raise ValueError("Negative network distances.")

    return cities, buffer, points, stations, edges


def create_accessibility_base(
    cities,
    buffer,
    edges,
    title,
    subtitle,
    statistics
):
    """Create a consistent base for accessibility maps."""

    fig, ax = prepare_map(
        cities,
        buffer,
        title,
        subtitle,
        statistics
    )

    # Remove the regional buffer boundary
    # while retaining municipal polygons
    for collection in list(ax.collections):

        if hasattr(collection, "get_linestyles"):

            styles = collection.get_linestyles()

            if any(
                style[1] is not None
                for style in styles
            ):
                collection.remove()

    # Display roads within the municipalities
    local_edges = gpd.clip(
        edges,
        cities
    )

    if not local_edges.empty:

        local_edges.plot(
            ax=ax,
            color="#B8C3C7",
            linewidth=0.35,
            alpha=0.65,
            zorder=2
        )

    # Display municipal boundaries
    cities.boundary.plot(
        ax=ax,
        color=GRAY,
        linewidth=0.9,
        zorder=3
    )

    # Focus map on the five municipalities
    xmin, ymin, xmax, ymax = cities.total_bounds

    margin = 1800

    ax.set_xlim(
        xmin - margin,
        xmax + margin
    )

    ax.set_ylim(
        ymin - margin,
        ymax + margin
    )

    return fig, ax


def add_charging_stations(ax, stations):
    """Display existing charging station locations."""

    stations.plot(
        ax=ax,
        marker="^",
        color=DARK,
        edgecolor="white",
        linewidth=0.6,
        markersize=35,
        zorder=7
    )

    return Line2D(
        [0], [0],
        marker="^",
        color="none",
        markerfacecolor=DARK,
        markeredgecolor="white",
        markersize=8,
        label="Existing charging station"
    )


def finish_accessibility_map(
    fig,
    ax,
    cities,
    output_file,
    dpi
):
    """Add cartographic elements and save the map."""

    # Custom label positions for congested areas
    label_offsets = {
        "Tiffin": (-35, 45),
        "University Heights": (-25, -65)
    }

    # Add municipal labels
    for _, city in cities.iterrows():

        name = city["NAME"]

        point = city.geometry.representative_point()

        if name in label_offsets:

            ax.annotate(
                name,
                xy=(point.x, point.y),
                xytext=label_offsets[name],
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

        else:

            ax.annotate(
                name,
                xy=(point.x, point.y),
                fontsize=10,
                color=DARK,
                ha="center",
                va="center",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 1.5
                },
                zorder=10
            )

    # Add north arrow
    add_north_arrow(
        ax,
        cities.crs
    )

    # Add scale bar
    add_scale_bar(
        ax,
        length_km=2
    )

    # Save final map
    save_map(
        fig,
        output_file,
        SOURCE,
        cities.crs.to_string(),
        dpi
    )


def plot_nearest_distance(
    cities,
    buffer,
    points,
    stations,
    edges,
    output_file,
    dpi=300
):
    """Map nearest-station network distance categories."""

    reachable = points[
        points["Reachable"]
    ].copy()

    weighted_mean = np.average(
        reachable["Nearest_Distance_m"],
        weights=reachable["Estimated_Population_2024"]
    ) / 1000

    statistics = (
        f"{len(points):,} demand points | "
        f"Weighted mean distance: {weighted_mean:.2f} km"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Nearest-Station Driving Distance",
        "Public Level 2 Charging | Greater Iowa City Area",
        statistics
    )

    # Distance classes based on the threshold analysis
    classes = [
        (0, 1000, "0–1 km", "#168579"),
        (1000, 3000, ">1–3 km", "#91C5A7"),
        (3000, 5000, ">3–5 km", "#E8BC65"),
        (5000, 7000, ">5–7 km", "#E67E22"),
        (7000, np.inf, ">7 km", "#B52B35")
    ]

    legend_handles = []

    print("\nNEAREST-DISTANCE MAP CLASSIFICATION")
    print("-" * 45)

    for lower, upper, label, color in classes:

        if lower == 0:

            subset = reachable[
                reachable["Nearest_Distance_m"] <= upper
            ]

        else:

            subset = reachable[
                (
                    reachable["Nearest_Distance_m"]
                    > lower
                )
                & (
                    reachable["Nearest_Distance_m"]
                    <= upper
                )
            ]

        if not subset.empty:

            subset.plot(
                ax=ax,
                color=color,
                markersize=15,
                edgecolor="white",
                linewidth=0.2,
                zorder=5
            )

        population = (
            subset["Estimated_Population_2024"].sum()
        )

        print(
            f"{label}: {len(subset):,} points | "
            f"{population:,.2f} residents"
        )

        legend_handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=color,
                markeredgecolor="white",
                markersize=8,
                label=label
            )
        )

    # Display unreachable locations, if any
    unreachable = points[
        ~points["Reachable"]
    ]

    if not unreachable.empty:

        unreachable.plot(
            ax=ax,
            color="black",
            marker="x",
            markersize=20,
            zorder=6
        )

        legend_handles.append(
            Line2D(
                [0], [0],
                marker="x",
                color="black",
                linestyle="none",
                label="Unreachable"
            )
        )

    station_handle = add_charging_stations(
        ax,
        stations
    )

    legend_handles.append(station_handle)

    ax.legend(
        handles=legend_handles,
        title="Driving distance",
        loc="lower left",
        fontsize=9,
        title_fontsize=10,
        frameon=True
    )

    finish_accessibility_map(
        fig,
        ax,
        cities,
        output_file,
        dpi
    )


def plot_population_coverage(
    cities,
    buffer,
    points,
    stations,
    edges,
    threshold_m,
    output_file,
    dpi=300
):
    """Map covered and underserved residential demand."""

    covered_mask = (
        points["Reachable"]
        & (
            points["Nearest_Distance_m"]
            <= threshold_m
        )
    )

    covered = points[covered_mask].copy()

    underserved = points[~covered_mask].copy()

    total_population = (
        points["Estimated_Population_2024"].sum()
    )

    covered_population = (
        covered["Estimated_Population_2024"].sum()
    )

    underserved_population = (
        underserved["Estimated_Population_2024"].sum()
    )

    coverage_pct = (
        covered_population / total_population * 100
    )

    radius_km = threshold_m / 1000

    statistics = (
        f"{coverage_pct:.2f}% population covered | "
        f"{underserved_population:,.0f} residents underserved"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        f"Population Coverage Within {radius_km:g} km",
        "Public Level 2 Charging | Greater Iowa City Area",
        statistics
    )

    if not covered.empty:

        covered.plot(
            ax=ax,
            color=TEAL,
            markersize=13,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.2,
            zorder=4
        )

    if not underserved.empty:

        underserved.plot(
            ax=ax,
            color=RED,
            markersize=20,
            edgecolor="white",
            linewidth=0.3,
            zorder=5
        )

    station_handle = add_charging_stations(
        ax,
        stations
    )

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor="white",
            markersize=8,
            label=f"Covered (≤{radius_km:g} km)"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=RED,
            markeredgecolor="white",
            markersize=8,
            label=f"Underserved (>{radius_km:g} km or unreachable)"
        ),
        station_handle
    ]

    ax.legend(
        handles=legend_handles,
        title="Accessibility status",
        loc="lower left",
        fontsize=9,
        title_fontsize=10,
        frameon=True
    )

    print("\nPOPULATION COVERAGE MAP")
    print("-" * 45)

    print(f"Coverage threshold: {radius_km:g} km")
    print(f"Covered demand points: {len(covered):,}")
    print(f"Underserved demand points: {len(underserved):,}")
    print(f"Covered population: {covered_population:,.2f}")
    print(f"Underserved population: {underserved_population:,.2f}")
    print(f"Population coverage: {coverage_pct:.2f}%")

    finish_accessibility_map(
        fig,
        ax,
        cities,
        output_file,
        dpi
    )


def plot_underserved_population(
    cities,
    buffer,
    points,
    stations,
    edges,
    threshold_m,
    output_file,
    dpi=300
):
    """Map underserved population using proportional symbols."""

    covered_mask = (
        points["Reachable"]
        & (
            points["Nearest_Distance_m"]
            <= threshold_m
        )
    )

    underserved = points[
        ~covered_mask
    ].copy()

    covered = points[
        covered_mask
    ].copy()

    population = (
        underserved["Estimated_Population_2024"]
    )

    total_underserved = population.sum()

    radius_km = threshold_m / 1000

    statistics = (
        f"{total_underserved:,.0f} underserved residents | "
        f"{len(underserved):,} residential demand points"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Underserved Residential Population",
        f"Beyond {radius_km:g} km or unreachable | Public Level 2 Charging",
        statistics
    )

    # Display covered locations as background context
    if not covered.empty:

        covered.plot(
            ax=ax,
            color="#B8C3C7",
            markersize=7,
            alpha=0.45,
            zorder=4
        )

    # Scale symbol area directly by residential population
    if not underserved.empty:

        marker_scale = 350 / population.max()

        # Plot larger symbols first to preserve smaller ones
        underserved = underserved.sort_values(
            "Estimated_Population_2024",
            ascending=False
        )

        underserved.plot(
            ax=ax,
            markersize=(
                underserved["Estimated_Population_2024"]
                .to_numpy()
                * marker_scale
            ),
            color=RED,
            edgecolor="#84252C",
            linewidth=0.5,
            alpha=0.65,
            zorder=5
        )

    station_handle = add_charging_stations(
        ax,
        stations
    )

    feature_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#B8C3C7",
            markeredgecolor="none",
            markersize=6,
            label="Covered demand point"
        ),
        station_handle
    ]

    feature_legend = ax.legend(
        handles=feature_handles,
        loc="lower left",
        fontsize=9,
        frameon=True
    )

    ax.add_artist(feature_legend)

    # Population-size legend
    if not underserved.empty:

        reference_values = [
            value
            for value in [25, 50, 100, 250, 500, 1000]
            if value <= population.max()
        ]

        if not reference_values:

            reference_values = [population.max()]

        size_handles = []

        for value in reference_values:

            size_handles.append(
                Line2D(
                    [0], [0],
                    marker="o",
                    color="none",
                    markerfacecolor=RED,
                    markeredgecolor="#84252C",
                    alpha=0.65,
                    markersize=np.sqrt(
                        value * marker_scale
                    ),
                    label=f"{value:,.0f}"
                )
            )

        ax.legend(
            handles=size_handles,
            title="Underserved residents",
            loc="upper left",
            fontsize=9,
            title_fontsize=10,
            labelspacing=1.2,
            frameon=True
        )

    print("\nUNDERSERVED RESIDENTIAL POPULATION")
    print("-" * 45)

    if not underserved.empty:

        summary = underserved.groupby(
            "City_Name"
        ).agg(
            Underserved_Demand_Points=(
                "Estimated_Population_2024",
                "size"
            ),
            Underserved_Population=(
                "Estimated_Population_2024",
                "sum"
            )
        )

        summary["Share_of_Underserved_Pct"] = (
            summary["Underserved_Population"]
            / total_underserved
            * 100
        )

        summary = summary.sort_values(
            "Underserved_Population",
            ascending=False
        )

        print(
            summary.round(2).to_string()
        )

    else:

        print("No underserved residential demand points.")

    finish_accessibility_map(
        fig,
        ax,
        cities,
        output_file,
        dpi
    )


def create_accessibility_maps(
    boundary_file,
    buffer_file,
    accessibility_file,
    station_file,
    edges_file,
    distance_map,
    coverage_map,
    underserved_map,
    threshold_m=5000,
    dpi=300
):
    """Generate all existing accessibility maps."""

    if threshold_m <= 0:
        raise ValueError("Threshold must be positive.")

    cities, buffer, points, stations, edges = (
        load_map_data(
            boundary_file,
            buffer_file,
            accessibility_file,
            station_file,
            edges_file
        )
    )

    plot_nearest_distance(
        cities,
        buffer,
        points,
        stations,
        edges,
        distance_map,
        dpi
    )

    plot_population_coverage(
        cities,
        buffer,
        points,
        stations,
        edges,
        threshold_m,
        coverage_map,
        dpi
    )

    plot_underserved_population(
        cities,
        buffer,
        points,
        stations,
        edges,
        threshold_m,
        underserved_map,
        dpi
    )

    print("\nAccessibility mapping completed.")
