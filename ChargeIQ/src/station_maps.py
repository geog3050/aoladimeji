
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, Polygon
from pyproj import Transformer, Geod


def plot_charging_stations(boundary_file, buffer_file,
                           demand_file, study_station_file,
                           regional_station_file, output_file):
    """Map existing Level 2 EV charging infrastructure."""

    # Read spatial datasets
    cities = gpd.read_file(boundary_file)
    buffer = gpd.read_file(buffer_file).to_crs(cities.crs)
    demand = gpd.read_file(demand_file).to_crs(cities.crs)

    study = gpd.read_file(
        study_station_file
    ).to_crs(cities.crs)

    regional = gpd.read_file(
        regional_station_file
    ).to_crs(cities.crs)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Identify stations outside municipal boundaries
    external = regional[
        ~regional["ID"].isin(study["ID"])
    ].copy().reset_index(drop=True)

    # Marker area per charging port
    marker_scale = 22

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
        "Existing EV Charging Infrastructure",
        fontsize=22,
        fontweight="bold",
        color="#173C4C"
    )

    fig.text(
        0.06, 0.895,
        "Public Level 2 Charging | Greater Iowa City Area | 2026",
        fontsize=13,
        color="#52646D"
    )

    # Summary indicators
    indicators = [
        (0.06, f"{len(study):,}",
         "Study area stations"),

        (0.40, f"{study['Level2_Ports'].sum():,.0f}",
         "Study area Level 2 ports"),

        (0.75, f"{len(regional):,}",
         "Regional stations")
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

    # Regional buffer
    buffer.plot(
        ax=ax,
        facecolor="#F8FAFB",
        edgecolor="#A0ADB4",
        linewidth=0.8,
        linestyle="--",
        zorder=1
    )

    # Municipal boundaries
    cities.plot(
        ax=ax,
        facecolor="#E6EDF0",
        edgecolor="#71838C",
        linewidth=0.9,
        zorder=2
    )

    # Residential demand points
    demand.plot(
        ax=ax,
        color="#8C9BA3",
        markersize=5,
        alpha=0.45,
        edgecolor="none",
        zorder=3
    )

    # Charging stations within municipalities
    study.plot(
        ax=ax,
        color="#007F73",
        markersize=study["Level2_Ports"].to_numpy() * marker_scale,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.9,
        zorder=5
    )

    # Charging stations outside municipalities
    if not external.empty:

        external.plot(
            ax=ax,
            color="#E49A4C",
            markersize=external["Level2_Ports"].to_numpy() * marker_scale,
            edgecolor="white",
            linewidth=0.6,
            alpha=0.9,
            zorder=5
        )

    # Municipal labels
    for _, city in cities.iterrows():

        point = city.geometry.representative_point()
        name = city["NAME"]

        if name == "University Heights":
            offset = (-60, -25)

        elif name == "Iowa City":
            offset = (35, -25)

        elif name == "North Liberty":
            offset = (0, -20)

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
            zorder=7,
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

    # Charging capacity legend
    capacity_values = sorted(set([
        int(regional["Level2_Ports"].min()),
        int(regional["Level2_Ports"].median()),
        int(regional["Level2_Ports"].max())
    ]))

    capacity_handles = []

    for ports in capacity_values:

        capacity_handles.append(
            Line2D(
                [0], [0],
                marker="o",
                linestyle="none",
                markerfacecolor="#007F73",
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=np.sqrt(ports * marker_scale),
                alpha=0.9,
                label=f"{ports} port" if ports == 1
                else f"{ports} ports"
            )
        )

    capacity_legend = ax.legend(
        handles=capacity_handles,
        title="Level 2 charging capacity",
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        fontsize=9,
        title_fontsize=10,
        frameon=True,
        facecolor="white",
        edgecolor="#D4DDE1",
        framealpha=1,
        labelspacing=1.0,
        borderpad=0.9
    )

    ax.add_artist(capacity_legend)

    # Map feature legend
    feature_handles = [

        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#007F73",
            markeredgecolor="white",
            markersize=7,
            label="Study area station"
        ),

        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#E49A4C",
            markeredgecolor="white",
            markersize=7,
            label="External regional station"
        ),

        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#8C9BA3",
            markeredgecolor="none",
            markersize=np.sqrt(5),
            alpha=0.45,
            label="Residential demand point"
        ),

        Patch(
            facecolor="#E6EDF0",
            edgecolor="#71838C",
            label="Municipal boundary"
        ),

        Patch(
            facecolor="#F8FAFB",
            edgecolor="#A0ADB4",
            linestyle="--",
            label="Regional analysis buffer"
        )
    ]

    ax.legend(
        handles=feature_handles,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        fontsize=9,
        frameon=True,
        facecolor="white",
        edgecolor="#D4DDE1",
        framealpha=1,
        labelspacing=0.8,
        borderpad=0.9
    )

    # Establish map extent
    ax.set_aspect("equal")
    ax.margins(0.05)

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    width = xmax - xmin
    height = ymax - ymin

    # Graduated 5 km scale bar
    scale_length = 5000
    segment_length = 1250

    scale_x = xmax - width * 0.07 - scale_length
    scale_y = ymin + height * 0.07

    bar_height = height * 0.009

    # Alternating black and white segments
    for i in range(4):

        ax.add_patch(
            Rectangle(
                (scale_x + i * segment_length, scale_y),
                segment_length,
                bar_height,
                facecolor="black" if i % 2 == 0 else "white",
                edgecolor="black",
                linewidth=0.7,
                zorder=10
            )
        )

    # Scale bar labels
    for distance, label in [
        (0, "0"),
        (2500, "2.5"),
        (5000, "5 km")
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

    direction = np.array([
        north_x - arrow_x,
        north_y - arrow_y
    ])

    direction = direction / np.linalg.norm(direction)

    # Construct north arrow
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

    # Map border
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
        "Data: U.S. Department of Energy (AFDC, 2026); "
        "U.S. Census Bureau, ACS and TIGER/Line.",
        fontsize=9,
        color="#52646D"
    )

    # Map interpretation
    fig.text(
        0.06, 0.055,
        "Circle area represents reported Level 2 port capacity. "
        "Public operational stations only.",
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

    print(f"\nCharging station map saved to: {output_file}")
    print(f"PDF saved to: {output_file.with_suffix('.pdf')}")
