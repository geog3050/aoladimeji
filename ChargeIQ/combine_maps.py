from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

# Input and output folders
data_dir = Path("data/processed")
output_dir = Path("outputs/report")
output_dir.mkdir(parents=True, exist_ok=True)

# Projected coordinate system
crs = "EPSG:26915"

# Load spatial datasets
cities = gpd.read_file(
    data_dir / "study_area_cities.gpkg"
).to_crs(crs)

demand = gpd.read_file(
    data_dir / "study_area_demand.gpkg"
).to_crs(crs)

stations = gpd.read_file(
    data_dir / "study_area_stations.gpkg"
).to_crs(crs)

roads = gpd.read_file(
    data_dir / "network_edges.gpkg"
).to_crs(crs)

buffer = gpd.read_file(
    data_dir / "study_area_buffer.gpkg"
).to_crs(crs)

# Figure settings
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "svg.fonttype": "path",
    "pdf.fonttype": 42
})

# Map colors
boundary_color = "#606060"
municipal_fill = "#F2F2F2"
population_color = "#2166AC"
station_color = "#C43C35"
road_color = "#777777"

# Symbol scaling
population_scale = 0.08
station_scale = 25

demand["Symbol_Size"] = (
    demand["Estimated_Population_2024"] * population_scale
)

stations["Symbol_Size"] = (
    stations["Level2_Ports"] * station_scale
)

# Plot larger symbols first
demand = demand.sort_values(
    "Estimated_Population_2024",
    ascending=False
)

stations = stations.sort_values(
    "Level2_Ports",
    ascending=False
)

# Create horizontal three-panel layout
fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3,
    figsize=(15, 5.5),
    facecolor="white"
)


def format_map(ax, bounds, padding=800):
    """Set map extent and remove axes."""

    xmin, ymin, xmax, ymax = bounds

    ax.set_xlim(xmin - padding, xmax + padding)
    ax.set_ylim(ymin - padding, ymax + padding)
    ax.set_aspect("equal")
    ax.set_axis_off()


def add_scale_bar(ax, length_km=5):
    """Add a scale bar in projected map units."""

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    x = xmin + (xmax - xmin) * 0.05
    y = ymin + (ymax - ymin) * 0.05

    length = length_km * 1000

    ax.plot(
        [x, x + length],
        [y, y],
        color="black",
        linewidth=2.5,
        solid_capstyle="butt",
        zorder=10
    )

    ax.text(
        x + length / 2,
        y + (ymax - ymin) * 0.025,
        f"{length_km} km",
        ha="center",
        fontsize=12,
        zorder=10
    )


def add_north_arrow(ax):
    """Add a grid north arrow."""

    ax.annotate(
        "",
        xy=(0.94, 0.93),
        xytext=(0.94, 0.81),
        xycoords="axes fraction",
        arrowprops={
            "facecolor": "black",
            "edgecolor": "black",
            "width": 2,
            "headwidth": 8,
            "headlength": 10
        }
    )

    ax.text(
        0.94, 0.96,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )


def label_cities(ax):
    """Label the five study municipalities."""

    offsets = {
        "Iowa City": (25, -15),
        "Coralville": (-5, 5),
        "North Liberty": (0, 5),
        "Tiffin": (-5, 5),
        "University Heights": (-30, 15)
    }

    for _, row in cities.iterrows():

        point = row.geometry.representative_point()
        name = row["NAME"]

        dx, dy = offsets.get(name, (0, 0))

        # Add a leader line for University Heights
        arrow = None

        if name == "University Heights":
            arrow = {
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.7
            }

        label = ax.annotate(
            name,
            xy=(point.x, point.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=11,
            fontweight="medium",
            ha="center",
            va="center",
            color="#252525",
            arrowprops=arrow,
            zorder=15
        )

        label.set_path_effects([
            pe.withStroke(
                linewidth=2.5,
                foreground="white"
            )
        ])


# ==========================================
# PANEL A: Residential population
# ==========================================

cities.plot(
    ax=ax1,
    color=municipal_fill,
    edgecolor=boundary_color,
    linewidth=0.8
)

demand.plot(
    ax=ax1,
    color=population_color,
    markersize=demand["Symbol_Size"],
    alpha=0.65,
    edgecolor="none",
    zorder=3
)

format_map(ax1, cities.total_bounds)
label_cities(ax1)
add_scale_bar(ax1)
add_north_arrow(ax1)

ax1.set_title(
    "(a) Residential population",
    fontsize=16,
    fontweight="bold",
    loc="center",
    pad=12
)

# Population symbol legend
population_handles = []

for value in [100, 500, 1000, 2000]:

    handle = Line2D(
        [0], [0],
        marker="o",
        linestyle="none",
        markerfacecolor=population_color,
        markeredgecolor="none",
        markersize=(value * population_scale) ** 0.5,
        alpha=0.65,
        label=f"{value:,}"
    )

    population_handles.append(handle)

ax1.legend(
    handles=population_handles,
    title="Estimated population",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    ncol=4,
    fontsize=12,
    title_fontsize=13,
    frameon=False,
    columnspacing=0.8,
    handletextpad=0.4
)


# ==========================================
# PANEL B: Charging stations
# ==========================================

cities.plot(
    ax=ax2,
    color=municipal_fill,
    edgecolor=boundary_color,
    linewidth=0.8
)

stations.plot(
    ax=ax2,
    color=station_color,
    markersize=stations["Symbol_Size"],
    edgecolor="white",
    linewidth=0.6,
    alpha=0.85,
    zorder=3
)

format_map(ax2, cities.total_bounds)
label_cities(ax2)
add_scale_bar(ax2)
add_north_arrow(ax2)

ax2.set_title(
    "(b) Charging stations",
    fontsize=16,
    fontweight="bold",
    loc="center",
    pad=12
)

# Charging port symbol legend
station_handles = []

for value in [1, 2, 4, 8]:

    handle = Line2D(
        [0], [0],
        marker="o",
        linestyle="none",
        markerfacecolor=station_color,
        markeredgecolor="white",
        markersize=(value * station_scale) ** 0.5,
        alpha=0.85,
        label=str(value)
    )

    station_handles.append(handle)

ax2.legend(
    handles=station_handles,
    title="Level 2 charging ports",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    ncol=4,
    fontsize=12,
    title_fontsize=13,
    frameon=False,
    columnspacing=1.0,
    handletextpad=0.4
)


# ==========================================
# PANEL C: Regional driving network
# ==========================================

buffer.plot(
    ax=ax3,
    color="#F5F5F5",
    edgecolor="#999999",
    linewidth=0.8
)

roads.plot(
    ax=ax3,
    color=road_color,
    linewidth=0.35,
    alpha=0.85,
    zorder=2
)

cities.boundary.plot(
    ax=ax3,
    color=population_color,
    linewidth=1.4,
    zorder=3
)

format_map(
    ax3,
    buffer.total_bounds,
    padding=1000
)

add_scale_bar(ax3, length_km=10)
add_north_arrow(ax3)

ax3.set_title(
    "(c) Driving network",
    fontsize=16,
    fontweight="bold",
    loc="center",
    pad=12
)

# Driving network legend
ax3.legend(
    handles=[
        Line2D(
            [0], [0],
            color=road_color,
            linewidth=1.2,
            label="Driving network"
        ),
        Patch(
            facecolor="none",
            edgecolor=population_color,
            label="Municipal boundary"
        ),
        Patch(
            facecolor="#F5F5F5",
            edgecolor="#999999",
            label="10 km buffer"
        )
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    ncol=2,
    fontsize=12,
    frameon=False,
    columnspacing=0.8,
    handletextpad=0.4
)


# ==========================================
# FINAL LAYOUT AND EXPORT
# ==========================================

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.93,
    bottom=0.20,
    wspace=0.15
)

# Export vector SVG
fig.savefig(
    output_dir / "figure_1.svg",
    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white"
)

# Export vector PDF
fig.savefig(
    output_dir / "figure_1.pdf",
    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white"
)

# Export high-resolution PNG
fig.savefig(
    output_dir / "figure_1.png",
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white"
)

plt.close(fig)

print("Figure 1 successfully generated.")
print(f"Output folder: {output_dir.resolve()}")