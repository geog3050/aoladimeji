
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

COVERAGE_FIELDS = [
    f"Covered_5km_S{i}" for i in range(4)
]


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
    ["GEOID20", POPULATION_FIELD] + COVERAGE_FIELDS
)


# ==================================================
# 3. Select the 5 km optimization results
# ==================================================

numeric_fields = [
    "Radius_km",
    "Selection_Order",
    "Marginal_Population",
    "Coverage_Pct"
]

for field in numeric_fields:

    selected[field] = pd.to_numeric(
        selected[field],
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

if not np.isfinite(selected[numeric_fields]).all().all():
    raise ValueError("Invalid selected station results.")

if demand["GEOID20"].duplicated().any():
    raise ValueError("Duplicate residential demand points.")

study_geometry = cities.geometry.union_all()

if not selected.geometry.apply(study_geometry.covers).all():
    raise ValueError(
        "Selected station outside study municipalities."
    )


# ==================================================
# 4. Validate residential population
# ==================================================

demand[POPULATION_FIELD] = pd.to_numeric(
    demand[POPULATION_FIELD],
    errors="raise"
)

if not np.isfinite(demand[POPULATION_FIELD]).all():
    raise ValueError("Invalid population values.")

if (demand[POPULATION_FIELD] < 0).any():
    raise ValueError("Negative population values.")

total_population = demand[POPULATION_FIELD].sum()

if total_population <= 0:
    raise ValueError("Total population must be positive.")


# ==================================================
# 5. Convert coverage fields to Boolean values
# ==================================================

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


coverage = [
    coverage_mask(demand[field])
    for field in COVERAGE_FIELDS
]


# ==================================================
# 6. Verify cumulative coverage
# ==================================================

for stage in range(1, 4):

    previous = coverage[stage - 1]
    current = coverage[stage]

    if (previous & ~current).any():

        raise ValueError(
            f"Coverage decreased at scenario {stage}."
        )


# ==================================================
# 7. Classify demand by first coverage stage
# ==================================================

# Stage 0: Initially covered
# Stage 1: First covered after station 1
# Stage 2: First covered after station 2
# Stage 3: First covered after station 3
# Stage 4: Still uncovered after all three stations

demand["Coverage_Stage"] = 4

demand.loc[
    coverage[0],
    "Coverage_Stage"
] = 0

for stage in range(1, 4):

    newly_covered = (
        coverage[stage]
        & ~coverage[stage - 1]
    )

    demand.loc[
        newly_covered,
        "Coverage_Stage"
    ] = stage


# ==================================================
# 8. Calculate population coverage by stage
# ==================================================

stage_population = {}
stage_points = {}
cumulative_population = {}
cumulative_coverage = {}

for stage in range(5):

    stage_mask = demand["Coverage_Stage"] == stage

    stage_population[stage] = demand.loc[
        stage_mask,
        POPULATION_FIELD
    ].sum()

    stage_points[stage] = int(stage_mask.sum())


for stage in range(4):

    cumulative_population[stage] = demand.loc[
        coverage[stage],
        POPULATION_FIELD
    ].sum()

    cumulative_coverage[stage] = (
        cumulative_population[stage]
        / total_population
        * 100
    )


# ==================================================
# 9. Validate against optimization results
# ==================================================

if not np.isclose(
    sum(stage_population.values()),
    total_population,
    atol=0.001,
    rtol=0
):
    raise ValueError(
        "Population is not conserved across coverage stages."
    )

if sum(stage_points.values()) != len(demand):
    raise ValueError(
        "Demand points are not conserved across stages."
    )

for _, station in selected.iterrows():

    stage = int(station["Selection_Order"])

    if not np.isclose(
        stage_population[stage],
        station["Marginal_Population"],
        atol=0.1,
        rtol=0
    ):
        raise ValueError(
            f"Population gain mismatch at stage {stage}."
        )

    if not np.isclose(
        cumulative_coverage[stage],
        station["Coverage_Pct"],
        atol=0.01,
        rtol=0
    ):
        raise ValueError(
            f"Coverage mismatch at stage {stage}."
        )


# ==================================================
# 10. Publication settings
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

EXISTING_COLOR = "#007F83"
SELECTED_COLOR = "#287EAC"

TEXT_COLOR = "#183D47"

STAGE_COLORS = {
    0: "#829CA9",   # Initially covered
    1: "#238B45",   # After station 1
    2: "#E28A25",   # After station 2
    3: "#9149A8",   # After station 3
    4: "#C93646"    # Still uncovered
}

STAGE_SIZES = {
    0: 5,
    1: 13,
    2: 13,
    3: 13,
    4: 13
}


# ==================================================
# 11. Compact landscape layout
# ==================================================

fig = plt.figure(
    figsize=(7.5, 4.2),
    facecolor="white"
)

# Left panel: geographical map
ax_map = fig.add_axes([
    0.025, 0.045, 0.55, 0.91
])

# Right panel: coverage results and shared legend
ax_info = fig.add_axes([
    0.60, 0.045, 0.38, 0.91
])

ax_info.set_xlim(0, 1)
ax_info.set_ylim(0, 1)
ax_info.set_axis_off()


# ==================================================
# 12. Consistent geographical extent
# ==================================================

xmin, ymin, xmax, ymax = cities.total_bounds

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
# 13. Draw municipal boundaries
# ==================================================

cities.plot(
    ax=ax_map,
    color=CITY_FILL,
    edgecolor=BOUNDARY_COLOR,
    linewidth=0.7,
    zorder=1
)


# ==================================================
# 14. Draw cumulative coverage stages
# ==================================================

for stage in range(5):

    stage_data = demand[
        demand["Coverage_Stage"] == stage
    ]

    if stage_data.empty:
        continue

    ax_map.scatter(
        stage_data.geometry.x,
        stage_data.geometry.y,
        s=STAGE_SIZES[stage],
        color=STAGE_COLORS[stage],
        alpha=0.80 if stage == 0 else 0.95,
        edgecolors="none",
        rasterized=False,
        zorder=2 + stage
    )


# ==================================================
# 15. Draw existing charging stations
# ==================================================

if not visible_stations.empty:

    visible_stations.plot(
        ax=ax_map,
        marker="^",
        color=EXISTING_COLOR,
        edgecolor="white",
        linewidth=0.45,
        markersize=27,
        zorder=8
    )


# ==================================================
# 16. Draw selected charging stations
# ==================================================

selected.plot(
    ax=ax_map,
    marker="D",
    color=SELECTED_COLOR,
    edgecolor="white",
    linewidth=0.8,
    markersize=125,
    zorder=9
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
        zorder=10
    )


# ==================================================
# 17. Preserve geographical proportions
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
# 18. Municipal labels
# ==================================================

offsets = {
    "Iowa City": (15, -12),
    "Coralville": (-8, 5),
    "North Liberty": (0, 6)
}

for _, city in cities.iterrows():

    name = city["NAME"]
    point = city.geometry.representative_point()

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
            zorder=12
        )

    annotation.set_path_effects([
        pe.withStroke(
            linewidth=2.5,
            foreground="white"
        )
    ])


# ==================================================
# 19. North arrow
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
# 20. Scale bar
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
# 21. Right panel heading
# ==================================================

ax_info.text(
    0.02, 0.98,
    "Population coverage expansion",
    fontsize=11,
    fontweight="bold",
    color=TEXT_COLOR,
    va="top"
)

ax_info.text(
    0.02, 0.915,
    "5 km driving-network threshold",
    fontsize=9.5,
    color="#555555",
    va="top"
)

ax_info.axhline(
    0.86,
    xmin=0.02,
    xmax=0.98,
    color="#D5DCE0",
    linewidth=0.8
)


# ==================================================
# 22. Coverage stage results and colour legend
# ==================================================

stage_labels = {
    0: "Initially covered",
    1: "After station 1",
    2: "After station 2",
    3: "After station 3"
}

for stage in range(4):

    y = 0.79 - stage * 0.14

    ax_info.scatter(
        0.045, y,
        s=45,
        marker="o",
        color=STAGE_COLORS[stage],
        edgecolor="none",
        zorder=3
    )

    ax_info.text(
        0.105, y,
        stage_labels[stage],
        fontsize=9.5,
        fontweight="bold",
        color=TEXT_COLOR,
        va="center"
    )

    ax_info.text(
        0.98, y,
        f"{cumulative_coverage[stage]:.2f}%",
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="right",
        va="center"
    )

    if stage == 0:

        description = (
            f"{stage_population[stage]:,.0f} residents covered"
        )

    else:

        description = (
            f"+{stage_population[stage]:,.0f} residents"
        )

    ax_info.text(
        0.105, y - 0.052,
        description,
        fontsize=9,
        color="#555555",
        va="center"
    )


# ==================================================
# 23. Remaining uncovered population
# ==================================================

ax_info.axhline(
    0.285,
    xmin=0.02,
    xmax=0.98,
    color="#D5DCE0",
    linewidth=0.8
)

if stage_points[4] > 0:

    ax_info.scatter(
        0.045, 0.24,
        s=35,
        color=STAGE_COLORS[4],
        edgecolor="none"
    )

    ax_info.text(
        0.105, 0.24,
        f"{stage_population[4]:,.0f} residents still uncovered",
        fontsize=9,
        color=STAGE_COLORS[4],
        va="center"
    )

else:

    ax_info.text(
        0.02, 0.24,
        "No demand points remain uncovered",
        fontsize=9,
        fontweight="bold",
        color=EXISTING_COLOR,
        va="center"
    )


# ==================================================
# 24. Shared map legend
# ==================================================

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
        marker="D",
        color="none",
        markerfacecolor=SELECTED_COLOR,
        markeredgecolor="white",
        markersize=8,
        label="Selected station (numbered)"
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
    labelspacing=0.5
)


# ==================================================
# 25. Export publication-quality figure
# ==================================================

for extension in ["svg", "pdf", "png"]:

    output_file = REPORT_DIR / f"figure_5.{extension}"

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
# 26. Print validation summary
# ==================================================

summary_rows = []

for stage in range(4):

    summary_rows.append({
        "Scenario": stage,
        "Demand_Points_First_Covered": stage_points[stage],
        "Population_First_Covered": stage_population[stage],
        "Cumulative_Population": cumulative_population[stage],
        "Coverage_Pct": cumulative_coverage[stage],
        "Uncovered_Population": (
            total_population - cumulative_population[stage]
        )
    })

summary = pd.DataFrame(summary_rows)

print("\nFIGURE 5 VALIDATION")
print("-" * 60)

print(f"Optimization threshold: {RADIUS_KM} km")
print(f"Total demand points: {len(demand):,}")
print(f"Total population: {total_population:,.2f}")
print(f"Selected stations: {len(selected)}")

print(
    f"Remaining uncovered demand points: "
    f"{stage_points[4]:,}"
)

print(
    f"Remaining uncovered population: "
    f"{stage_population[4]:,.2f}"
)

print("\nCoverage expansion summary:")

print(
    summary.round(4).to_string(index=False)
)

print("\nAll coverage validation checks passed.")
print("Figure 5 created successfully.")
