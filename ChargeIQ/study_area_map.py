
"""
ChargeIQ: Study Area Map

Creates a cartographic map of the five study municipalities,
existing public Level 2 EV charging stations, and driving network.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import osmnx as ox

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from shapely.geometry import box

import config


def create_study_area_map():

    # ==================================================
    # 1. LOAD SPATIAL DATASETS
    # ==================================================

    cities = gpd.read_file(
        config.STUDY_BOUNDARY_FILE
    ).to_crs(config.PROJECTED_CRS)

    stations = gpd.read_file(
        config.STUDY_STATION_FILE
    ).to_crs(config.PROJECTED_CRS)

    graph = ox.load_graphml(
        config.NETWORK_DIR / "driving_network.graphml"
    )

    roads = ox.graph_to_gdfs(
        graph,
        nodes=False,
        edges=True
    ).to_crs(config.PROJECTED_CRS)

    # Identify municipality name field
    name_field = next(
        (
            field for field in ["City_Name", "NAME", "Name"]
            if field in cities.columns
        ),
        None
    )

    if name_field is None:
        raise ValueError(
            "Municipality name field not found."
        )

    # ==================================================
    # 2. MUNICIPALITY COLORS
    # ==================================================

    city_colors = {
        "Iowa City": "#A8D5BA",
        "Coralville": "#A6CEE3",
        "North Liberty": "#FDD49E",
        "Tiffin": "#C5B4E3",
        "University Heights": "#F4A6A6"
    }

    # ==================================================
    # 3. MAP EXTENT
    # ==================================================

    xmin, ymin, xmax, ymax = cities.total_bounds

    padding = 1500

    xmin -= padding
    ymin -= padding
    xmax += padding
    ymax += padding

    extent = box(xmin, ymin, xmax, ymax)

    roads = gpd.clip(roads, extent)

    # ==================================================
    # 4. CREATE MAP CANVAS
    # ==================================================

    fig, ax = plt.subplots(figsize=(12, 10))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F7F8F9")

    # ==================================================
    # 5. PLOT MUNICIPAL BOUNDARIES
    # ==================================================

    for city_name, color in city_colors.items():

        city = cities[
            cities[name_field] == city_name
        ]

        if not city.empty:

            city.plot(
                ax=ax,
                color=color,
                edgecolor="#555555",
                linewidth=0.9,
                alpha=0.85,
                zorder=2
            )

    # ==================================================
    # 6. PLOT DRIVING ROAD NETWORK
    # ==================================================

    roads.plot(
        ax=ax,
        color="#A0A0A0",
        linewidth=0.35,
        alpha=0.65,
        zorder=3
    )

    # Redraw municipal outlines
    cities.boundary.plot(
        ax=ax,
        color="#555555",
        linewidth=0.8,
        zorder=4
    )

    # ==================================================
    # 7. PLOT EXISTING CHARGING STATIONS
    # ==================================================

    stations.plot(
        ax=ax,
        color="#B2182B",
        markersize=32,
        marker="o",
        edgecolor="white",
        linewidth=0.7,
        zorder=5
    )

    # ==================================================
    # 8. ADD MUNICIPALITY LABELS
    # ==================================================

    for city_name in city_colors:

        city = cities[
            cities[name_field] == city_name
        ]

        if city.empty:
            continue

        geometry = city.geometry.union_all()
        point = geometry.representative_point()

        if city_name == "University Heights":

            ax.annotate(
                "University\nHeights",
                xy=(point.x, point.y),
                xytext=(-65, -30),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                ha="right",
                color="#263238",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#333333",
                    "linewidth": 0.8
                },
                path_effects=[
                    pe.withStroke(
                        linewidth=3,
                        foreground="white"
                    )
                ],
                zorder=7
            )

        else:

            label = ax.text(
                point.x,
                point.y,
                city_name,
                fontsize=12,
                fontweight="bold",
                color="#263238",
                ha="center",
                va="center",
                zorder=7
            )

            label.set_path_effects([
                pe.withStroke(
                    linewidth=3,
                    foreground="white"
                )
            ])

    # ==================================================
    # 9. ADD NORTH ARROW (GRID NORTH)
    # ==================================================

    ax.annotate(
        "",
        xy=(0.94, 0.92),
        xytext=(0.94, 0.84),
        xycoords="axes fraction",
        arrowprops={
            "facecolor": "black",
            "edgecolor": "black",
            "width": 3,
            "headwidth": 12
        },
        zorder=10
    )

    ax.text(
        0.94,
        0.94,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        zorder=10
    )

    # ==================================================
    # 10. ADD SCALE BAR
    # ==================================================

    scale_x = xmin + (xmax - xmin) * 0.05
    scale_y = ymin + (ymax - ymin) * 0.06

    segment = 2000
    bar_height = 150

    for i in range(2):

        ax.add_patch(
            plt.Rectangle(
                (scale_x + i * segment, scale_y),
                segment,
                bar_height,
                facecolor="black" if i == 0 else "white",
                edgecolor="black",
                linewidth=0.8,
                zorder=10
            )
        )

    for distance in [0, 2, 4]:

        ax.text(
            scale_x + distance * 1000,
            scale_y - 220,
            str(distance),
            fontsize=9,
            ha="center",
            va="top",
            zorder=10
        )

    ax.text(
        scale_x + 4300,
        scale_y - 220,
        "km",
        fontsize=9,
        va="top",
        zorder=10
    )

    # ==================================================
    # 11. CREATE MAP LEGEND
    # ==================================================

    legend_items = [
        Patch(
            facecolor=color,
            edgecolor="#555555",
            label=city_name
        )
        for city_name, color in city_colors.items()
    ]

    legend_items.extend([

        Line2D(
            [0], [0],
            color="#A0A0A0",
            linewidth=1.2,
            label="Driving road network"
        ),

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#B2182B",
            markeredgecolor="white",
            markersize=8,
            label="Public Level 2 EV station"
        )
    ])

    ax.legend(
        handles=legend_items,
        loc="upper left",
        fontsize=10,
        title="Map legend",
        title_fontsize=11,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CCCCCC"
    )

    # ==================================================
    # 12. OPTIONAL IOWA LOCATOR INSET
    # ==================================================

    state_file = getattr(
        config,
        "STATE_BOUNDARY_FILE",
        config.RAW_DIR / "tl_2024_us_state.zip"
    )

    if state_file.exists():

        states = gpd.read_file(state_file)

        iowa = states[
            states["STATEFP"] == "19"
        ].to_crs(config.PROJECTED_CRS)

        if not iowa.empty:

            inset = ax.inset_axes(
                [0.74, 0.03, 0.24, 0.20]
            )

            inset.set_facecolor("white")

            iowa.plot(
                ax=inset,
                color="#E0E0E0",
                edgecolor="#555555",
                linewidth=0.8
            )

            center = cities.geometry.union_all().centroid

            inset.scatter(
                center.x,
                center.y,
                color="#B2182B",
                s=30,
                edgecolor="white",
                linewidth=0.5,
                zorder=5
            )

            inset.set_title(
                "Location within Iowa",
                fontsize=9,
                fontweight="bold"
            )

            # Remove inset coordinate labels
            inset.set_xlabel("")
            inset.set_ylabel("")
            inset.set_xticks([])
            inset.set_yticks([])
            inset.grid(False)

            inset.xaxis.get_offset_text().set_visible(False)
            inset.yaxis.get_offset_text().set_visible(False)

            for spine in inset.spines.values():
                spine.set_color("#AAAAAA")

    # ==================================================
    # 13. FINAL MAP FORMATTING
    # ==================================================

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    # Remove Easting and Northing labels
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Remove coordinate values and tick marks
    ax.set_xticks([])
    ax.set_yticks([])

    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labeltop=False,
        labelleft=False,
        labelright=False
    )

    # Remove coordinate offsets and scientific notation
    ax.xaxis.get_offset_text().set_visible(False)
    ax.yaxis.get_offset_text().set_visible(False)

    # Remove coordinate gridlines
    ax.grid(False)

    # Retain a clean map border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#555555")
        spine.set_linewidth(0.8)

    # Map title
    ax.set_title(
        "Study Area: Greater Iowa City Area",
        fontsize=21,
        fontweight="bold",
        pad=20
    )

    # Study area summary
    fig.text(
        0.5,
        0.045,
        f"Five municipalities | {len(stations)} public "
        "Level 2 EV charging stations",
        ha="center",
        fontsize=11,
        fontweight="medium"
    )

    # Data sources
    fig.text(
        0.5,
        0.025,
        "Sources: U.S. Census TIGER/Line (2024), "
        "AFDC (2026), OpenStreetMap contributors (2026)",
        ha="center",
        fontsize=8,
        color="#555555"
    )

    # Projection and cartographer
    fig.text(
        0.5,
        0.012,
        "NAD83 / UTM Zone 15N (EPSG:26915) "
        "| Cartography: Akinwale Oladimeji",
        ha="center",
        fontsize=8,
        color="#555555"
    )

    plt.subplots_adjust(
        left=0.04,
        right=0.96,
        top=0.92,
        bottom=0.075
    )

    # ==================================================
    # 14. SAVE MAP OUTPUTS
    # ==================================================

    config.MAP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    png_output = config.MAP_DIR / "study_area_map.png"
    pdf_output = config.MAP_DIR / "study_area_map.pdf"

    fig.savefig(
        png_output,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        pdf_output,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    # ==================================================
    # 15. PRINT COMPLETION SUMMARY
    # ==================================================

    print("\nSTUDY AREA MAP COMPLETED")
    print("-" * 45)
    print(f"Municipalities: {cities[name_field].nunique()}")
    print(f"Charging stations: {len(stations)}")
    print(f"PNG saved to: {png_output}")
    print(f"PDF saved to: {pdf_output}")


if __name__ == "__main__":
    create_study_area_map()
