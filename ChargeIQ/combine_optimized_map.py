
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.lines import Line2D


# ==================================================
# 1. File paths and settings
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "outputs" / "report"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:26915"
RADIUS_KM = 5

BOUNDARY_FILE = PROCESSED_DIR / "study_area_cities.gpkg"
STATION_FILE = PROCESSED_DIR / "regional_stations.gpkg"
SELECTED_FILE = PROCESSED_DIR / "selected_candidates.gpkg"
SCENARIO_FILE = PROCESSED_DIR / "scenario_accessibility.gpkg"

POPULATION_FIELD = "Estimated_Population_2024"
BASELINE_FIELD = "Covered_5km_S0"
FINAL_FIELD = "Covered_5km_S3"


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

stations = load_data(
    STATION_FILE,
    []
)

selected = load_data(
    SELECTED_FILE,
    [
        "Candidate_ID",
        "City_Name",
        "Selection_Order",
        "Radius_km",
        "Marginal_Population",
        "Coverage_Pct"
    ]
)

demand = load_data(
    SCENARIO_FILE,
    [
        "GEOID20",
        POPULATION_FIELD,
        BASELINE_FIELD,
        FINAL_FIELD
    ]
)


# ==================================================
# 3. Select the 5 km optimization scenario
# ==================================================

selected["Radius_km"] = pd.to_numeric(
    selected["Radius_km"],
    errors="raise"
)

selected["Selection_Order"] = pd.to_numeric(
    selected["Selection_Order"],
    errors="raise"
)

selected = selected[
    (selected["Radius_km"] == RADIUS_KM)
    & (selected["Selection_Order"].isin([1, 2, 3]))
].copy()

selected = selected.sort_values("Selection_Order")

if selected["Selection_Order"].tolist() != [1, 2, 3]:
    raise ValueError(
        "Expected three selected stations in order 1, 2, 3."
    )

if selected["Candidate_ID"].duplicated().any():
    raise ValueError("Duplicate selected candidates.")

if demand["GEOID20"].duplicated().any():
    raise ValueError("Duplicate residential demand points.")

study_geometry = cities.geometry.union_all()

if not selected.geometry.apply(study_geometry.covers).all():
    raise ValueError(
        "Selected station outside study municipalities."
    )


# ==================================================
# 4. Validate population and coverage
# ==================================================

demand[POPULATION_FIELD] = pd.to_numeric(
    demand[POPULATION_FIELD],
    errors="raise"
)

if not np.isfinite(demand[POPULATION_FIELD]).all():
    raise ValueError("Invalid population values.")

if (demand[POPULATION_FIELD] < 0).any():
    raise ValueError("Negative population values.")


def coverage_mask(series):

    values = series.astype(str).str.strip().str.lower()

    converted = values.map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    })

    if converted.isna().any():
        raise ValueError(
            f"Invalid coverage values in {series.name}"
        )

    return converted.astype(bool)


baseline_mask = coverage_mask(demand[BASELINE_FIELD])
final_mask = coverage_mask(demand[FINAL_FIELD])

if (baseline_mask & ~final_mask).any():
    raise ValueError(
        "Previously covered demand became uncovered."
    )

covered = demand[baseline_mask].copy()
underserved = demand[~baseline_mask].copy()

total_population = demand[POPULATION_FIELD].sum()

if total_population <= 0:
    raise ValueError("Total population must be positive.")

baseline_population = covered[POPULATION_FIELD].sum()

final_population = demand.loc[
    final_mask,
    POPULATION_FIELD
].sum()

additional_population = (
    final_population - baseline_population
)

baseline_coverage = (
    baseline_population / total_population * 100
)

final_coverage = (
    final_population / total_population * 100
)

selected["Marginal_Population"] = pd.to_numeric(
    selected["Marginal_Population"],
    errors="raise"
)

selected["Coverage_Pct"] = pd.to_numeric(
    selected["Coverage_Pct"],
    errors="raise"
)

if not np.isfinite(
    selected[["Marginal_Population", "Coverage_Pct"]]
).all().all():
    raise ValueError("Invalid optimization results.")

if not np.isclose(
    selected["Marginal_Population"].sum(),
    additional_population,
    atol=0.1,
    rtol=0
):
    raise ValueError(
        "Marginal population gains do not match "
        "the scenario population gain."
    )

if not np.isclose(
    selected["Coverage_Pct"].iloc[-1],
    final_coverage,
    atol=0.01,
    rtol=0
):
    raise ValueError(
        "Final coverage does not match optimization results."
    )


# ==================================================
# 5. Publication settings
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

BOUNDARY_COLOR = "#74838B"
CITY_FILL = "#F0F3F4"

# Darker covered demand points for improved contrast
COVERED_COLOR = "#829CA9"
UNDERSERVED_COLOR = "#C93646"

EXISTING_COLOR = "#007F83"
SELECTED_COLOR = "#287EAC"

TEXT_COLOR = "#183D47"


# ==================================================
# 6. Compact landscape figure
# ==================================================

fig = plt.figure(
    figsize=(7.5, 4.2),
    facecolor="white"
)

# Left panel: geographical map
ax_map = fig.add_axes([
    0.025, 0.045, 0.55, 0.91
])

# Right panel: results and legend
ax_info = fig.add_axes([
    0.60, 0.045, 0.38, 0.91
])

ax_info.set_xlim(0, 1)
ax_info.set_ylim(0, 1)
ax_info.set_axis_off()


# ==================================================
# 7. Compact geographical extent
# ==================================================

xmin, ymin, xmax, ymax = cities.total_bounds

# Additional space on the western side accommodates
# the Tiffin and University Heights labels.

map_bounds = (
    xmin - 1500,
    ymin - 1100,
    xmax + 900,
    ymax + 900
)

visible_stations = stations.cx[
    map_bounds[0]:map_bounds[2],
    map_bounds[1]:map_bounds[3]
].copy()


# ==================================================
# 8. Draw municipal boundaries
# ==================================================

cities.plot(
    ax=ax_map,
    color=CITY_FILL,
    edgecolor=BOUNDARY_COLOR,
    linewidth=0.7,
    zorder=1
)


# ==================================================
# 9. Draw residential demand points
# ==================================================

if not covered.empty:

    ax_map.scatter(
        covered.geometry.x,
        covered.geometry.y,
        s=5,
        color=COVERED_COLOR,
        alpha=0.85,
        edgecolors="none",
        rasterized=False,
        zorder=2
    )

if not underserved.empty:

    ax_map.scatter(
        underserved.geometry.x,
        underserved.geometry.y,
        s=9,
        color=UNDERSERVED_COLOR,
        alpha=0.95,
        edgecolors="none",
        rasterized=False,
        zorder=3
    )


# ==================================================
# 10. Draw existing charging stations
# ==================================================

if not visible_stations.empty:

    visible_stations.plot(
        ax=ax_map,
        marker="^",
        color=EXISTING_COLOR,
        edgecolor="white",
        linewidth=0.45,
        markersize=27,
        zorder=5
    )


# ==================================================
# 11. Draw selected charging locations
# ==================================================

selected.plot(
    ax=ax_map,
    marker="D",
    color=SELECTED_COLOR,
    edgecolor="white",
    linewidth=0.8,
    markersize=125,
    zorder=8
)

for _, station in selected.iterrows():

    ax_map.text(
        station.geometry.x,
        station.geometry.y,
        str(int(station["Selection_Order"])),
        fontsize=8.5,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=9
    )


# ==================================================
# 12. Set accurate geographical proportions
# ==================================================

ax_map.set_xlim(
    map_bounds[0],
    map_bounds[2]
)

ax_map.set_ylim(
    map_bounds[1],
    map_bounds[3]
)

ax_map.set_aspect("equal")
ax_map.set_axis_off()


# ==================================================
# 13. Improved municipal label placement
# ==================================================

offsets = {
    "Iowa City": (15, -12),
    "Coralville": (-8, 5),
    "North Liberty": (0, 6)
}

for _, city in cities.iterrows():

    name = city["NAME"]
    point = city.geometry.representative_point()

    # Move Tiffin outside its boundary
    if name == "Tiffin":

        annotation = ax_map.annotate(
            "Tiffin",
            xy=(point.x, point.y),
            xytext=(0.025, 0.72),
            textcoords="axes fraction",
            fontsize=9,
            color="#263238",
            ha="left",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.7,
                "shrinkA": 3,
                "shrinkB": 3
            },
            annotation_clip=False,
            zorder=12
        )

    # Move University Heights southwest of its boundary
    elif name == "University Heights":

        annotation = ax_map.annotate(
            "University\nHeights",
            xy=(point.x, point.y),
            xytext=(0.19, 0.16),
            textcoords="axes fraction",
            fontsize=9,
            color="#263238",
            ha="center",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.7,
                "shrinkA": 3,
                "shrinkB": 3
            },
            annotation_clip=False,
            zorder=12
        )

    else:

        dx, dy = offsets.get(name, (0, 0))

        annotation = ax_map.annotate(
            name,
            xy=(point.x, point.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color="#263238",
            ha="center",
            va="center",
            zorder=10
        )

    # White outlines improve readability over demand points
    annotation.set_path_effects([
        pe.withStroke(
            linewidth=2.5,
            foreground="white"
        )
    ])


# ==================================================
# 14. North arrow
# ==================================================

ax_map.annotate(
    "",
    xy=(0.95, 0.94),
    xytext=(0.95, 0.84),
    xycoords="axes fraction",
    arrowprops={
        "arrowstyle": "-|>",
        "color": TEXT_COLOR,
        "linewidth": 1.5,
        "mutation_scale": 14
    },
    zorder=15
)

ax_map.text(
    0.95, 0.96,
    "N",
    transform=ax_map.transAxes,
    ha="center",
    fontsize=11,
    fontweight="bold",
    color=TEXT_COLOR
)


# ==================================================
# 15. Improved 2 km scale bar
# ==================================================

x_min, x_max = ax_map.get_xlim()
y_min, y_max = ax_map.get_ylim()

scale_length = 2000

scale_x = (
    x_max
    - (x_max - x_min) * 0.06
    - scale_length
)

scale_y = y_min + (y_max - y_min) * 0.045

tick_height = (y_max - y_min) * 0.007

for index in range(2):

    start = scale_x + index * 1000
    end = start + 1000

    ax_map.plot(
        [start, end],
        [scale_y, scale_y],
        color=TEXT_COLOR if index == 0 else "#A5B8C2",
        linewidth=3.5,
        solid_capstyle="butt",
        zorder=15
    )

for index in range(3):

    position = scale_x + index * 1000

    ax_map.plot(
        [position, position],
        [
            scale_y - tick_height,
            scale_y + tick_height
        ],
        color=TEXT_COLOR,
        linewidth=0.9,
        zorder=15
    )

# Separate numeric labels prevent the unit from
# overlapping the scale bar tick labels.

for index in range(3):

    position = scale_x + index * 1000

    ax_map.text(
        position,
        scale_y + tick_height * 2.3,
        str(index),
        fontsize=9,
        ha="center",
        va="bottom",
        color=TEXT_COLOR,
        zorder=15
    )

ax_map.text(
    scale_x + scale_length / 2,
    scale_y - tick_height * 2.2,
    "km",
    fontsize=9,
    ha="center",
    va="top",
    color=TEXT_COLOR,
    zorder=15
)


# ==================================================
# 16. Right panel: optimization summary
# ==================================================

ax_info.text(
    0.02, 0.98,
    "5 km optimization threshold",
    fontsize=11,
    fontweight="bold",
    color=TEXT_COLOR,
    va="top"
)

# Display coverage to two decimal places
ax_info.text(
    0.02, 0.87,
    f"{final_coverage:.2f}%",
    fontsize=24,
    fontweight="bold",
    color=EXISTING_COLOR,
    va="center"
)

ax_info.text(
    0.02, 0.80,
    "Final population coverage",
    fontsize=9.5,
    color="#444444"
)

ax_info.text(
    0.02, 0.70,
    f"{additional_population:,.0f}",
    fontsize=22,
    fontweight="bold",
    color=EXISTING_COLOR,
    va="center"
)

ax_info.text(
    0.02, 0.63,
    "Additional residents covered",
    fontsize=9.5,
    color="#444444"
)

ax_info.axhline(
    0.595,
    xmin=0.02,
    xmax=0.98,
    color="#D5DCE0",
    linewidth=0.8
)


# ==================================================
# 17. Recommended installation sequence
# ==================================================

ax_info.text(
    0.02, 0.565,
    "Recommended installation sequence",
    fontsize=9.5,
    fontweight="bold",
    color=TEXT_COLOR
)

for index, (_, station) in enumerate(
    selected.iterrows()
):

    y = 0.49 - index * 0.095

    order = int(station["Selection_Order"])
    city = station["City_Name"]
    candidate = station["Candidate_ID"]
    gain = station["Marginal_Population"]

    ax_info.scatter(
        0.055, y,
        marker="D",
        s=110,
        color=SELECTED_COLOR,
        edgecolor="white",
        linewidth=0.5,
        zorder=3
    )

    ax_info.text(
        0.055, y,
        str(order),
        fontsize=8.5,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=4
    )

    ax_info.text(
        0.13, y + 0.015,
        f"{city} ({candidate})",
        fontsize=9.5,
        fontweight="bold",
        color=TEXT_COLOR,
        va="center"
    )

    ax_info.text(
        0.13, y - 0.027,
        f"+{gain:,.0f} residents",
        fontsize=9,
        color="#555555",
        va="center"
    )


# ==================================================
# 18. Larger and clearer legend
# ==================================================

ax_info.axhline(
    0.245,
    xmin=0.02,
    xmax=0.98,
    color="#D5DCE0",
    linewidth=0.8
)

legend_elements = [

    Line2D(
        [0], [0],
        marker="^",
        color="none",
        markerfacecolor=EXISTING_COLOR,
        markeredgecolor="white",
        markersize=8,
        label="Existing charging station"
    ),

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=UNDERSERVED_COLOR,
        markeredgecolor="none",
        markersize=5.5,
        label="Initially underserved demand"
    ),

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=COVERED_COLOR,
        markeredgecolor="none",
        markersize=5.5,
        label="Initially covered demand"
    ),

    Line2D(
        [0], [0],
        color=BOUNDARY_COLOR,
        linewidth=1.2,
        label="Municipal boundary"
    )

]

ax_info.legend(
    handles=legend_elements,
    loc="lower left",
    bbox_to_anchor=(0.0, 0.0),
    fontsize=9.5,
    frameon=False,
    borderaxespad=0,
    handlelength=1.4,
    handletextpad=0.6,
    labelspacing=0.45
)


# ==================================================
# 19. Export publication-quality figure
# ==================================================

for extension in ["svg", "pdf", "png"]:

    output_file = REPORT_DIR / f"figure_4.{extension}"

    fig.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white"
    )

    if not output_file.is_file():
        raise RuntimeError(
            f"Output was not created: {output_file}"
        )

    print(f"Saved: {output_file}")

plt.close(fig)


# ==================================================
# 20. Print validation summary
# ==================================================

print("\nFIGURE 4 VALIDATION")
print("-" * 45)

print(f"Optimization threshold: {RADIUS_KM} km")
print(f"Demand points: {len(demand):,}")
print(f"Selected stations: {len(selected)}")
print(f"Total population: {total_population:,.2f}")
print(f"Baseline coverage: {baseline_coverage:.2f}%")
print(f"Final coverage: {final_coverage:.2f}%")
print(f"Additional population: {additional_population:,.2f}")

print("\nSelected locations:")

print(
    selected[
        [
            "Selection_Order",
            "Candidate_ID",
            "City_Name",
            "Marginal_Population",
            "Coverage_Pct"
        ]
    ].to_string(index=False)
)

print("\nFigure 4 created successfully.")
