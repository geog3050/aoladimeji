
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


# ==================================================
# 1. File paths
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "outputs" / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:26915"

BOUNDARY_FILE = PROCESSED_DIR / "study_area_cities.gpkg"
DISTANCE_FILE = PROCESSED_DIR / "existing_accessibility.gpkg"
CAPACITY_FILE = PROCESSED_DIR / "capacity_accessibility.gpkg"
STATION_FILE = PROCESSED_DIR / "study_area_stations.gpkg"


# ==================================================
# 2. Load and validate spatial datasets
# ==================================================

def load_data(file, required_fields):

    if not file.is_file():
        raise FileNotFoundError(f"File not found: {file}")

    data = gpd.read_file(file)

    if data.empty:
        raise ValueError(f"Empty dataset: {file.name}")

    if data.crs is None:
        raise ValueError(f"Missing CRS: {file.name}")

    missing = [
        field for field in required_fields
        if field not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing fields in {file.name}: {missing}"
        )

    if data.geometry.isna().any() or data.geometry.is_empty.any():
        raise ValueError(
            f"Missing or empty geometry: {file.name}"
        )

    return data.to_crs(TARGET_CRS)


cities = load_data(
    BOUNDARY_FILE,
    ["NAME"]
)

distance = load_data(
    DISTANCE_FILE,
    ["GEOID20", "Nearest_Distance_km"]
)

capacity = load_data(
    CAPACITY_FILE,
    [
        "GEOID20",
        "Accessibility_2SFCA",
        "Catchment_Radius_m"
    ]
)

stations = load_data(
    STATION_FILE,
    []
)


# ==================================================
# 3. Validate accessibility results
# ==================================================

capacity = capacity[
    capacity["Catchment_Radius_m"] == 5000
].copy()

if capacity.empty:
    raise ValueError(
        "No capacity results found for the 5 km catchment."
    )

for data, field in [
    (distance, "Nearest_Distance_km"),
    (capacity, "Accessibility_2SFCA")
]:

    data[field] = pd.to_numeric(
        data[field],
        errors="coerce"
    )

    if not np.isfinite(data[field]).all():
        raise ValueError(
            f"Missing or non-finite values in {field}"
        )

    if (data[field] < 0).any():
        raise ValueError(
            f"Negative accessibility values in {field}"
        )

    if data["GEOID20"].duplicated().any():
        raise ValueError(
            f"Duplicate demand points in {field}"
        )

if set(distance["GEOID20"]) != set(capacity["GEOID20"]):
    raise ValueError(
        "Distance and capacity demand points do not match."
    )

print(f"Distance demand points: {len(distance):,}")
print(f"Capacity demand points: {len(capacity):,}")
print(f"Existing stations: {len(stations):,}")

print(
    "Distance range:",
    distance["Nearest_Distance_km"].min(),
    distance["Nearest_Distance_km"].max()
)

print(
    "Capacity range:",
    capacity["Accessibility_2SFCA"].min(),
    capacity["Accessibility_2SFCA"].max()
)


# ==================================================
# 4. Publication settings
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})


# ==================================================
# 5. Consistent map extent
# ==================================================

xmin, ymin, xmax, ymax = cities.total_bounds

padding = 1100

map_bounds = (
    xmin - padding,
    ymin - padding,
    xmax + padding,
    ymax + padding
)


def format_map(ax):

    ax.set_xlim(map_bounds[0], map_bounds[2])
    ax.set_ylim(map_bounds[1], map_bounds[3])

    ax.set_aspect("equal")
    ax.set_axis_off()


# ==================================================
# 6. Municipal labels
# ==================================================

def label_cities(ax):

    offsets = {
        "Iowa City": (24, -15),
        "Coralville": (-8, 8),
        "North Liberty": (0, 7),
        "Tiffin": (-6, 6),
        "University Heights": (-34, -18)
    }

    for _, city in cities.iterrows():

        name = city["NAME"]
        point = city.geometry.representative_point()

        dx, dy = offsets.get(name, (0, 0))

        label = (
            "University\nHeights"
            if name == "University Heights"
            else name
        )

        arrow = (
            {
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.7
            }
            if name == "University Heights"
            else None
        )

        annotation = ax.annotate(
            label,
            xy=(point.x, point.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            fontweight="medium",
            color="#222222",
            ha="center",
            va="center",
            arrowprops=arrow,
            zorder=10
        )

        annotation.set_path_effects([
            pe.withStroke(
                linewidth=2.5,
                foreground="white"
            )
        ])


# ==================================================
# 7. North arrow
# ==================================================

def add_north_arrow(ax):

    ax.annotate(
        "",
        xy=(0.94, 0.94),
        xytext=(0.94, 0.84),
        xycoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "facecolor": "black",
            "edgecolor": "black",
            "linewidth": 1.5,
            "mutation_scale": 14
        },
        zorder=15
    )

    ax.text(
        0.94, 0.96,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )


# ==================================================
# 8. Scale bar
# ==================================================

def add_scale_bar(ax, length_km=5):

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    x = x_min + (x_max - x_min) * 0.05
    y = y_min + (y_max - y_min) * 0.05

    length_m = length_km * 1000

    ax.plot(
        [x, x + length_m],
        [y, y],
        color="black",
        linewidth=2,
        solid_capstyle="butt",
        zorder=15
    )

    tick_height = (y_max - y_min) * 0.008

    for position in [x, x + length_m]:

        ax.plot(
            [position, position],
            [y - tick_height, y + tick_height],
            color="black",
            linewidth=1.2,
            zorder=15
        )

    ax.text(
        x + length_m / 2,
        y + (y_max - y_min) * 0.02,
        f"{length_km} km",
        ha="center",
        fontsize=9,
        fontweight="medium",
        zorder=15
    )


# ==================================================
# 9. Shared map background
# ==================================================

def draw_background(ax):

    cities.plot(
        ax=ax,
        color="#F2F2F2",
        edgecolor="#666666",
        linewidth=0.7,
        zorder=1
    )

    format_map(ax)


def draw_foreground(ax):

    cities.boundary.plot(
        ax=ax,
        color="#555555",
        linewidth=0.7,
        zorder=4
    )

    stations.plot(
        ax=ax,
        marker="^",
        color="#222222",
        edgecolor="white",
        linewidth=0.4,
        markersize=18,
        zorder=5
    )

    label_cities(ax)
    add_north_arrow(ax)
    add_scale_bar(ax, length_km=5)


# ==================================================
# 10. Create two-panel figure
# ==================================================

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(7.5, 5.5),
    facecolor="white"
)


# ==================================================
# 11. Panel A: Nearest-station distance
# ==================================================

draw_background(ax1)

distance_norm = Normalize(
    vmin=0,
    vmax=10
)

distance_plot = ax1.scatter(
    distance.geometry.x,
    distance.geometry.y,
    c=distance["Nearest_Distance_km"],
    cmap="RdYlBu_r",
    norm=distance_norm,
    s=9,
    edgecolors="none",
    alpha=0.95,
    rasterized=False,
    zorder=3
)

draw_foreground(ax1)

ax1.set_title(
    "(a) Nearest-station distance",
    fontsize=12,
    fontweight="bold",
    pad=10
)


# ==================================================
# 12. Panel B: Capacity accessibility
# ==================================================

draw_background(ax2)

capacity_max = max(
    0.5,
    np.ceil(
        capacity["Accessibility_2SFCA"].max() * 2
    ) / 2
)

capacity_norm = Normalize(
    vmin=0,
    vmax=capacity_max
)

capacity_plot = ax2.scatter(
    capacity.geometry.x,
    capacity.geometry.y,
    c=capacity["Accessibility_2SFCA"],
    cmap="YlGnBu",
    norm=capacity_norm,
    s=9,
    edgecolors="none",
    alpha=0.95,
    rasterized=False,
    zorder=3
)

draw_foreground(ax2)

ax2.set_title(
    "(b) Capacity accessibility",
    fontsize=12,
    fontweight="bold",
    pad=10
)


# ==================================================
# 13. Figure layout
# ==================================================

fig.subplots_adjust(
    left=0.025,
    right=0.975,
    top=0.94,
    bottom=0.21,
    wspace=0.08
)


# ==================================================
# 14. Horizontal colour legends
# ==================================================

for ax, plot, label, ticks in [

    (
        ax1,
        distance_plot,
        "Driving distance (km)",
        [0, 2, 4, 6, 8, 10]
    ),

    (
        ax2,
        capacity_plot,
        "Ports per 1,000 residents (5 km)",
        np.linspace(0, capacity_max, 5)
    )

]:

    position = ax.get_position()

    colorbar_ax = fig.add_axes([
        position.x0 + position.width * 0.05,
        position.y0 - 0.065,
        position.width * 0.90,
        0.022
    ])

    colorbar = fig.colorbar(
        plot,
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=ticks
    )

    colorbar.set_label(
        label,
        fontsize=9,
        labelpad=4
    )

    colorbar.ax.tick_params(
        labelsize=9,
        length=3
    )

    colorbar.outline.set_linewidth(0.5)


# ==================================================
# 15. Shared map legend
# ==================================================

legend_elements = [

    Line2D(
        [0], [0],
        marker="^",
        color="none",
        markerfacecolor="#222222",
        markeredgecolor="white",
        markersize=7,
        label="Existing charging station"
    ),

    Line2D(
        [0], [0],
        color="#555555",
        linewidth=1,
        label="Municipal boundary"
    )

]

fig.legend(
    handles=legend_elements,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.025),
    ncol=2,
    fontsize=9,
    frameon=False,
    columnspacing=1.5
)


# ==================================================
# 16. Export true vector graphics
# ==================================================

for extension in ["svg", "pdf", "png"]:

    output_file = REPORT_DIR / f"figure_3.{extension}"

    fig.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white"
    )

    print(f"Saved: {output_file}")

plt.close(fig)

print("\nFigure 3 created successfully.")
