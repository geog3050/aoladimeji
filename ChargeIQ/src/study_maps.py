
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, Polygon
from pyproj import Transformer, Geod


def plot_study_demand(boundary_file, demand_file, output_file):
    """Create a professional residential demand map."""

    # Read spatial datasets
    cities = gpd.read_file(boundary_file)
    demand = gpd.read_file(demand_file).to_crs(cities.crs)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    pop_field = "Estimated_Population_2024"

    # Population classes, colors and marker sizes
    classes = [
        (0, 25, "0–25", "#FDD49E", 8),
        (25, 50, ">25–50", "#FDBB84", 10),
        (50, 100, ">50–100", "#FC8D59", 12),
        (100, 250, ">100–250", "#E34A33", 16),
        (250, 500, ">250–500", "#B30000", 21),
        (500, float("inf"), ">500", "#67000D", 28)
    ]

    # Create figure
    fig, ax = plt.subplots(figsize=(11, 11))
    fig.patch.set_facecolor("white")

    fig.subplots_adjust(
        left=0.06,
        right=0.94,
        top=0.79,
        bottom=0.12
    )

    # Project branding
    fig.text(
        0.06, 0.96,
        "CHARGEIQ  |  SPATIAL DATA ANALYTICS",
        fontsize=10,
        fontweight="bold",
        color="#52727E"
    )

    # Map title
    fig.text(
        0.06, 0.925,
        "Residential Population Distribution",
        fontsize=22,
        fontweight="bold",
        color="#173C4C"
    )

    fig.text(
        0.06, 0.895,
        "Greater Iowa City Area, Iowa | 2024",
        fontsize=13,
        color="#52646D"
    )

    # Population summary indicators
    indicators = [
        (0.06, f"{demand[pop_field].sum():,.0f}",
         "Estimated residents"),

        (0.40, f"{len(demand):,}",
         "Residential demand points"),

        (0.75, str(len(cities)),
         "Municipalities")
    ]

    for x, value, label in indicators:

        fig.text(
            x, 0.845, value,
            fontsize=21,
            fontweight="bold",
            color="#173C4C"
        )

        fig.text(
            x, 0.823, label,
            fontsize=10,
            color="#52646D"
        )

    # Plot municipal boundaries
    cities.plot(
        ax=ax,
        facecolor="#EDF1F3",
        edgecolor="#71838C",
        linewidth=0.8,
        zorder=1
    )

    # Plot classified residential demand points
    legend_items = []

    print("\nPOPULATION MAP CLASSIFICATION")
    print("-" * 45)

    for lower, upper, label, color, size in classes:

        group = demand[
            (demand[pop_field] > lower)
            & (demand[pop_field] <= upper)
        ]

        if not group.empty:

            group.plot(
                ax=ax,
                color=color,
                markersize=size,
                alpha=0.85,
                edgecolor="none",
                zorder=3
            )

        legend_items.append(
            Line2D(
                [0], [0],
                marker="o",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="none",
                markersize=size ** 0.5,
                alpha=0.85,
                label=label
            )
        )

        print(f"{label}: {len(group):,} points")

    # Label municipalities
    for _, city in cities.iterrows():

        point = city.geometry.representative_point()
        name = city["NAME"]

        if name == "University Heights":
            offset = (-55, -25)

        elif name == "Iowa City":
            offset = (40, -25)

        else:
            offset = (0, 0)

        label = ax.annotate(
            name,
            xy=(point.x, point.y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="#173C4C",
            ha="center",
            va="center",
            zorder=5,
            arrowprops=(
                {
                    "arrowstyle": "-",
                    "color": "#71838C",
                    "linewidth": 0.8
                }
                if name == "University Heights"
                else None
            )
        )

        # White outline improves label readability
        label.set_path_effects([
            pe.withStroke(
                linewidth=3,
                foreground="white"
            )
        ])

    # Add municipal boundary to legend
    legend_items.append(
        Patch(
            facecolor="#EDF1F3",
            edgecolor="#71838C",
            label="Municipal boundary"
        )
    )

    # Map legend
    ax.legend(
        handles=legend_items,
        title="Estimated residents per block",
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        fontsize=9,
        title_fontsize=10,
        frameon=True,
        facecolor="white",
        edgecolor="#D4DDE1",
        framealpha=1,
        labelspacing=0.7,
        borderpad=0.8
    )

    # Establish map extent
    ax.set_aspect("equal")
    ax.margins(0.10)

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    width = xmax - xmin
    height = ymax - ymin

    # Graduated 2 km scale bar
    scale_x = xmax - width * 0.07 - 2000
    scale_y = ymin + height * 0.07

    bar_height = height * 0.009

    # Four alternating 500-meter segments
    for i in range(4):

        ax.add_patch(
            Rectangle(
                (scale_x + i * 500, scale_y),
                500,
                bar_height,
                facecolor="black" if i % 2 == 0 else "white",
                edgecolor="black",
                linewidth=0.7,
                zorder=10
            )
        )

# Scale bar distance labels  
    for distance, label in [
        (0, "0"),
        (1000, "1"),
        (2000, "2 km")
    ]:

        ax.text(
            scale_x + distance,
            scale_y - height * 0.012,
            label,
            fontsize=8,
            ha="center",
            va="top",
            color="black",
            zorder=10
        )

    # Calculate true north direction
    to_geo = Transformer.from_crs(
        cities.crs,
        "EPSG:4326",
        always_xy=True
    )

    to_map = Transformer.from_crs(
        "EPSG:4326",
        cities.crs,
        always_xy=True
    )

    # North arrow location
    arrow_x = xmax - width * 0.08
    arrow_y = ymax - height * 0.15

    lon, lat = to_geo.transform(
        arrow_x, arrow_y
    )

    geod = Geod(ellps="WGS84")

    # Calculate a point 1 km toward true north
    north_lon, north_lat, _ = geod.fwd(
        lon, lat, 0, 1000
    )

    north_x, north_y = to_map.transform(
        north_lon, north_lat
    )

    # Calculate arrow direction
    direction = np.array([
        north_x - arrow_x,
        north_y - arrow_y
    ])

    direction = direction / np.linalg.norm(direction)

    # Construct two-tone north arrow
    base = np.array([arrow_x, arrow_y])

    length = height * 0.065

    tip = base + direction * length
    middle = base + direction * length * 0.25

    perpendicular = np.array([
        -direction[1],
        direction[0]
    ])

    left = base + perpendicular * length * 0.23
    right = base - perpendicular * length * 0.23

    # Black half of north arrow
    ax.add_patch(
        Polygon(
            [tip, left, middle],
            facecolor="black",
            edgecolor="black",
            linewidth=0.8,
            zorder=10
        )
    )

    # White half of north arrow
    ax.add_patch(
        Polygon(
            [tip, right, middle],
            facecolor="white",
            edgecolor="black",
            linewidth=0.8,
            zorder=10
        )
    )

    # North arrow label
    label_position = (
        tip + direction * height * 0.015
    )

    ax.text(
        *label_position,
        "N",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="bottom",
        color="black",
        zorder=10
    )

    # Preserve map extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Remove coordinate axes
    ax.set_axis_off()

    # Add rectangular map border (neatline)
    ax.add_patch(
        Rectangle(
            (0, 0),
            1, 1,
            transform=ax.transAxes,
            fill=False,
            edgecolor="#52646D",
            linewidth=1.0,
            clip_on=False,
            zorder=20
        )
    )

    # Footer divider
    fig.add_artist(
        Line2D(
            [0.06, 0.94],
            [0.10, 0.10],
            transform=fig.transFigure,
            color="#CBD5DA",
            linewidth=0.8
        )
    )

    # Data sources
    fig.text(
        0.06, 0.075,
        "Data: U.S. Census Bureau, 2020 Census, "
        "2020–2024 ACS and 2024 TIGER/Line.",
        fontsize=9,
        color="#52646D"
    )

    # Methodological information
    fig.text(
        0.06, 0.055,
        "Population allocated to 2020 Census blocks "
        "and represented by Census internal points.",
        fontsize=9,
        color="#52646D"
    )

    # Coordinate reference system
    fig.text(
        0.06, 0.035,
        "CRS: NAD83 / UTM Zone 15N (EPSG:26915)",
        fontsize=9,
        color="#52646D"
    )

    # Cartographer attribution
    fig.text(
        0.94, 0.035,
        "Akinwale Oladimeji",
        fontsize=9,
        fontweight="bold",
        color="#173C4C",
        ha="right"
    )

    # Export high-resolution PNG
    fig.savefig(
        output_file,
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.2
    )

    # Export vector PDF
    fig.savefig(
        output_file.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.2
    )

    plt.close(fig)

    print(f"\nMap saved to: {output_file}")
    print(f"PDF saved to: {output_file.with_suffix('.pdf')}")
