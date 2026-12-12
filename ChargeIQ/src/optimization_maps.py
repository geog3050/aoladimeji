
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.accessibility_maps import create_accessibility_base

from src.network_maps import (
    add_north_arrow,
    add_scale_bar,
    save_map
)


# ChargeIQ colors
TEAL = "#007F73"
DARK = "#173D43"
BLUE = "#397BA6"
RED = "#B52B35"
GRAY = "#65747A"
LIGHT_GRAY = "#9CAEB8"
GREEN = "#79BD91"
ORANGE = "#D97736"

SOURCE = "U.S. Census Bureau, AFDC (2026), OpenStreetMap"


def load_optimization_map_data(
    boundary_file,
    buffer_file,
    station_file,
    selected_file,
    demand_file,
    edges_file
):
    """Load and validate optimization mapping datasets."""

    cities = gpd.read_file(boundary_file)
    buffer = gpd.read_file(buffer_file)
    stations = gpd.read_file(station_file)
    selected = gpd.read_file(selected_file)
    demand = gpd.read_file(demand_file)
    edges = gpd.read_file(edges_file)

    for name, dataset in [
        ("Municipal boundaries", cities),
        ("Regional buffer", buffer),
        ("Existing stations", stations),
        ("Selected candidates", selected),
        ("Residential demand", demand),
        ("Network edges", edges)
    ]:

        if dataset.empty:
            raise ValueError(f"{name} is empty.")

        if dataset.crs is None:
            raise ValueError(f"{name} has no CRS.")

        if dataset.crs != cities.crs:
            raise ValueError(f"{name} CRS mismatch.")

    for field in [
        "Candidate_ID",
        "Selection_Order",
        "Radius_km",
        "Marginal_Population"
    ]:

        if field not in selected.columns:
            raise ValueError(f"Missing selected field: {field}")

    if selected.duplicated(
        subset=["Radius_km", "Candidate_ID"]
    ).any():

        raise ValueError("Duplicate selected candidates.")

    if demand["GEOID20"].duplicated().any():
        raise ValueError("Duplicate residential demand points.")

    population = demand[
        "Estimated_Population_2024"
    ].to_numpy(dtype=float)

    if not np.isfinite(population).all():
        raise ValueError("Invalid residential population.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    return cities, buffer, stations, selected, demand, edges


def add_optimization_city_labels(ax, cities, small=False):
    """Add municipal labels with leader lines."""

    offsets = {
        "Tiffin": (-35, 40),
        "University Heights": (-25, -60),
        "Iowa City": (55, -35),
        "North Liberty": (45, 30),
        "Coralville": (-35, 15)
    }

    factor = 0.65 if small else 1.0

    for _, city in cities.iterrows():

        name = city["NAME"]

        point = city.geometry.representative_point()

        dx, dy = offsets.get(name, (0, 0))

        ax.annotate(
            name,
            xy=(point.x, point.y),
            xytext=(dx * factor, dy * factor),
            textcoords="offset points",
            fontsize=7 if small else 10,
            color=DARK,
            ha="center",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": GRAY,
                "linewidth": 0.7
            },
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.95,
                "pad": 1.5
            },
            zorder=15
        )


def add_existing_stations(ax, stations, size=55):
    """Plot existing charging stations."""

    stations.plot(
        ax=ax,
        marker="^",
        color=TEAL,
        markersize=size,
        edgecolor=DARK,
        linewidth=0.5,
        zorder=7
    )


def add_selected_stations(
    ax,
    selected,
    color=BLUE,
    size=230,
    fontsize=10
):
    """Plot selected stations with numbered symbols."""

    if selected.empty:
        return

    selected.plot(
        ax=ax,
        marker="D",
        color=color,
        markersize=size,
        edgecolor="white",
        linewidth=1.2,
        zorder=11
    )

    for _, station in selected.iterrows():

        ax.text(
            station.geometry.x,
            station.geometry.y,
            str(int(station["Selection_Order"])),
            fontsize=fontsize,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=12
        )


def set_map_extent(ax, cities, stations, margin=1800):
    """Use a consistent map extent including external stations."""

    xmin, ymin, xmax, ymax = cities.total_bounds

    sxmin, symin, sxmax, symax = stations.total_bounds

    ax.set_xlim(
        min(xmin, sxmin) - margin,
        max(xmax, sxmax) + margin
    )

    ax.set_ylim(
        min(ymin, symin) - margin,
        max(ymax, symax) + margin
    )

    ax.set_aspect("equal")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")


def save_optimization_figure(fig, output_file, dpi=300):
    """Export a figure in PNG and PDF formats."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        output_file.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


def plot_optimized_locations(
    cities,
    buffer,
    stations,
    selected,
    demand,
    edges,
    output_file,
    radius_m=5000,
    dpi=300
):
    """Map the primary greedy optimization solution."""

    radius_km = radius_m / 1000

    radius_label = f"{radius_km:g}km"

    baseline_field = f"Covered_{radius_label}_S0"

    if baseline_field not in demand.columns:
        raise ValueError(f"Missing field: {baseline_field}")

    chosen = selected[
        selected["Radius_km"] == radius_km
    ].sort_values("Selection_Order").copy()

    if chosen.empty:
        raise ValueError("No selected locations for primary radius.")

    covered = demand[
        demand[baseline_field].astype(bool)
    ]

    underserved = demand[
        ~demand[baseline_field].astype(bool)
    ]

    newly_covered = chosen[
        "Marginal_Population"
    ].sum()

    total_population = demand[
        "Estimated_Population_2024"
    ].sum()

    baseline_population = covered[
        "Estimated_Population_2024"
    ].sum()

    final_coverage = (
        (baseline_population + newly_covered)
        / total_population * 100
    )

    statistics = (
        f"{len(chosen)} additional stations | "
        f"{newly_covered:,.0f} newly covered residents | "
        f"{final_coverage:.2f}% final coverage"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Optimized Charging Station Locations",
        f"Greedy MCLP | {radius_km:g} km driving threshold",
        statistics
    )

    if not covered.empty:

        covered.plot(
            ax=ax,
            color=LIGHT_GRAY,
            markersize=9,
            alpha=0.75,
            edgecolor="none",
            zorder=4
        )

    if not underserved.empty:

        underserved.plot(
            ax=ax,
            color=RED,
            markersize=25,
            edgecolor="white",
            linewidth=0.3,
            zorder=5
        )

    add_existing_stations(ax, stations)

    add_selected_stations(ax, chosen)

    set_map_extent(ax, cities, stations)

    add_optimization_city_labels(ax, cities)

    # Selected station summary
    summary_lines = ["Recommended installation sequence"]

    for _, station in chosen.iterrows():

        summary_lines.append(
            f"{int(station['Selection_Order'])}. "
            f"{station['City_Name']} "
            f"({station['Candidate_ID']})\n"
            f"    +{station['Marginal_Population']:,.0f} residents"
        )

    ax.text(
        0.025,
        0.975,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        fontsize=9,
        color=DARK,
        va="top",
        linespacing=1.5,
        bbox={
            "facecolor": "white",
            "edgecolor": "#CCD5D8",
            "boxstyle": "round,pad=0.6",
            "alpha": 0.96
        },
        zorder=20
    )

    legend_handles = [
        Line2D(
            [0], [0],
            marker="D",
            color="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=10,
            label="Selected station (numbered by order)"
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
            label="Initially underserved demand"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=LIGHT_GRAY,
            markeredgecolor="none",
            markersize=5,
            label="Initially covered demand"
        ),
        Line2D(
            [0], [0],
            color=GRAY,
            linewidth=1,
            label="Municipal boundary"
        )
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=9,
        frameon=True
    )

    add_north_arrow(ax, cities.crs)

    add_scale_bar(ax, length_km=2)

    save_map(
        fig,
        output_file,
        SOURCE,
        cities.crs.to_string(),
        dpi
    )


def draw_panel_base(ax, cities, stations, edges):
    """Draw a common base for comparison maps."""

    cities.plot(
        ax=ax,
        color="#EDF2F2",
        edgecolor=GRAY,
        linewidth=0.7,
        zorder=1
    )

    study_geometry = cities.geometry.union_all()

    local_edges = gpd.clip(
        edges,
        study_geometry
    )

    if not local_edges.empty:

        local_edges.plot(
            ax=ax,
            color="#B8C3C7",
            linewidth=0.35,
            alpha=0.65,
            zorder=2
        )

    cities.boundary.plot(
        ax=ax,
        color=GRAY,
        linewidth=0.7,
        zorder=3
    )

    set_map_extent(ax, cities, stations)

    for spine in ax.spines.values():

        spine.set_color("#A5B2B7")
        spine.set_linewidth(0.7)


def plot_coverage_expansion(
    cities,
    stations,
    selected,
    demand,
    edges,
    scenario_table,
    output_file,
    radius_m=5000,
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Compare baseline and three expansion scenarios."""

    radius_km = radius_m / 1000

    radius_label = f"{radius_km:g}km"

    chosen = selected[
        selected["Radius_km"] == radius_km
    ].sort_values("Selection_Order")

    summary = scenario_table[
        (scenario_table["Radius_km"] == radius_km)
        & (scenario_table["Area"] == study_area_name)
    ]

    baseline_field = f"Covered_{radius_label}_S0"

    baseline_covered = demand[
        baseline_field
    ].astype(bool)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 14),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.87,
        bottom=0.12,
        wspace=0.08,
        hspace=0.23
    )

    fig.text(
        0.05, 0.97,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.05, 0.935,
        "Residential Coverage Expansion Scenarios",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.05, 0.905,
        f"{radius_km:g} km driving-network threshold | "
        "Greater Iowa City Area",
        fontsize=11,
        color=GRAY
    )

    for k, ax in enumerate(axes.flat):

        field = f"Covered_{radius_label}_S{k}"

        if field not in demand.columns:
            raise ValueError(f"Missing scenario field: {field}")

        current_covered = demand[field].astype(bool)

        if (baseline_covered & ~current_covered).any():
            raise ValueError("Existing coverage was lost.")

        newly_covered = (
            current_covered & ~baseline_covered
        )

        groups = [
            (
                baseline_covered,
                LIGHT_GRAY,
                7
            ),
            (
                newly_covered,
                GREEN,
                18
            ),
            (
                ~current_covered,
                RED,
                19
            )
        ]

        draw_panel_base(
            ax,
            cities,
            stations,
            edges
        )

        for mask, color, size in groups:

            subset = demand[mask]

            if not subset.empty:

                subset.plot(
                    ax=ax,
                    color=color,
                    markersize=size,
                    edgecolor="none",
                    alpha=0.9,
                    zorder=5
                )

        add_existing_stations(
            ax,
            stations,
            size=30
        )

        scenario_selected = chosen[
            chosen["Selection_Order"] <= k
        ]

        add_selected_stations(
            ax,
            scenario_selected,
            size=125,
            fontsize=8
        )

        add_optimization_city_labels(
            ax,
            cities,
            small=True
        )

        row = summary[
            summary["Requested_Additional_Stations"] == k
        ]

        if len(row) != 1:
            raise ValueError("Missing or duplicate scenario summary.")

        row = row.iloc[0]

        title = (
            "Baseline: Existing infrastructure"
            if k == 0
            else f"Scenario {k}: +{len(scenario_selected)} station(s)"
        )

        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            color=DARK,
            pad=24
        )

        ax.text(
            0.5,
            1.015,
            f"{row['Coverage_Pct']:.2f}% coverage | "
            f"{row['Uncovered_Population']:,.0f} underserved",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            color=TEAL
        )

        add_north_arrow(ax, cities.crs)

        add_scale_bar(ax, length_km=2)

    handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=LIGHT_GRAY,
            markeredgecolor="none",
            markersize=6,
            label="Initially covered"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=GREEN,
            markeredgecolor="none",
            markersize=7,
            label="Newly covered"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=RED,
            markeredgecolor="none",
            markersize=7,
            label="Still underserved"
        ),
        Line2D(
            [0], [0],
            marker="^",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor=DARK,
            markersize=7,
            label="Existing station"
        ),
        Line2D(
            [0], [0],
            marker="D",
            color="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=9,
            label="Selected station"
        )
    ]


    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        fontsize=10,
        frameon=False
    )

    fig.text(
        0.05, 0.045,
        f"Sources: {SOURCE}",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.05, 0.025,
        "CRS: NAD83 / UTM Zone 15N (EPSG:26915)",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.95, 0.025,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_optimization_figure(
        fig,
        output_file,
        dpi
    )


def plot_threshold_comparison(
    cities,
    stations,
    selected,
    demand,
    edges,
    scenario_table,
    output_file,
    thresholds,
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Compare independently optimized coverage thresholds."""

    thresholds = sorted(set(thresholds))

    fig, axes = plt.subplots(
        1,
        len(thresholds),
        figsize=(7 * len(thresholds), 9),
        squeeze=False,
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.83,
        bottom=0.15,
        wspace=0.08
    )

    fig.text(
        0.05, 0.97,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.05, 0.93,
        "Sensitivity of Charging Station Locations",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.05, 0.89,
        "Independent greedy MCLP solutions at different "
        "driving-distance thresholds",
        fontsize=11,
        color=GRAY
    )

    for ax, radius in zip(axes.flat, thresholds):

        radius_km = radius / 1000

        chosen = selected[
            selected["Radius_km"] == radius_km
        ].sort_values("Selection_Order")

        summary = scenario_table[
            (scenario_table["Radius_km"] == radius_km)
            & (scenario_table["Area"] == study_area_name)
        ].sort_values("Requested_Additional_Stations")

        if summary.empty:
            raise ValueError("Missing threshold scenario results.")

        final = summary.iloc[-1]

        k = int(final["Requested_Additional_Stations"])

        radius_label = f"{radius_km:g}km"

        field = f"Covered_{radius_label}_S{k}"

        baseline_field = f"Covered_{radius_label}_S0"

        covered = demand[field].astype(bool)

        baseline = demand[baseline_field].astype(bool)

        draw_panel_base(
            ax,
            cities,
            stations,
            edges
        )

        for mask, color, size in [
            (baseline, LIGHT_GRAY, 8),
            (covered & ~baseline, GREEN, 18),
            (~covered, RED, 20)
        ]:

            subset = demand[mask]

            if not subset.empty:

                subset.plot(
                    ax=ax,
                    color=color,
                    markersize=size,
                    edgecolor="none",
                    zorder=5
                )

        add_existing_stations(
            ax,
            stations,
            size=35
        )

        add_selected_stations(
            ax,
            chosen,
            size=155,
            fontsize=9
        )

        add_optimization_city_labels(
            ax,
            cities,
            small=True
        )

        ax.set_title(
            f"{radius_km:g} km optimization",
            fontsize=15,
            fontweight="bold",
            color=DARK,
            pad=25
        )

        ax.text(
            0.5,
            1.015,
            f"{final['Coverage_Pct']:.2f}% coverage | "
            f"{final['Uncovered_Population']:,.0f} underserved",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
            color=TEAL
        )

        add_north_arrow(ax, cities.crs)

        add_scale_bar(ax, length_km=2)

    handles = [
        Line2D(
            [0], [0],
            marker="D",
            color="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=9,
            label="Selected station"
        ),
        Line2D(
            [0], [0],
            marker="^",
            color="none",
            markerfacecolor=TEAL,
            markeredgecolor=DARK,
            markersize=7,
            label="Existing station"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=LIGHT_GRAY,
            markeredgecolor="none",
            markersize=6,
            label="Initially covered"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=GREEN,
            markeredgecolor="none",
            markersize=7,
            label="Newly covered"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=RED,
            markeredgecolor="none",
            markersize=7,
            label="Still underserved"
        )
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        frameon=False,
        fontsize=10
    )

    fig.text(
        0.05, 0.035,
        f"Sources: {SOURCE} | EPSG:26915",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.95, 0.035,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_optimization_figure(
        fig,
        output_file,
        dpi
    )


def plot_population_coverage_improvement(
    scenario_table,
    selection_table,
    output_file,
    primary_radius_m=5000,
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Plot scenario coverage and marginal population benefits."""

    summary = scenario_table[
        scenario_table["Area"] == study_area_name
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        bottom=0.16,
        top=0.77,
        wspace=0.30
    )

    fig.text(
        0.06, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.06, 0.91,
        "Population Coverage Improvement",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.06, 0.865,
        "Accessibility benefits of phased charging "
        "infrastructure expansion",
        fontsize=11,
        color=GRAY
    )

    # Panel A: Coverage by expansion scenario
    ax = axes[0]

    for radius, group in summary.groupby("Radius_km"):

        group = group.sort_values(
            "Requested_Additional_Stations"
        )

        color = (
            TEAL
            if radius == primary_radius_m / 1000
            else ORANGE
        )

        ax.plot(
            group["Requested_Additional_Stations"],
            group["Coverage_Pct"],
            marker="o",
            markersize=7,
            linewidth=2.5,
            color=color,
            label=f"{radius:g} km optimization"
        )

        for _, row in group.iterrows():

            ax.annotate(
                f"{row['Coverage_Pct']:.2f}%",
                (
                    row["Requested_Additional_Stations"],
                    row["Coverage_Pct"]
                ),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color
            )

    ax.set_title(
        "A. Cumulative population coverage",
        loc="left",
        fontweight="bold",
        color=DARK,
        fontsize=12
    )

    ax.set_xlabel("Additional charging stations")

    ax.set_ylabel("Population coverage")

    ax.set_xticks(
        sorted(summary["Requested_Additional_Stations"].unique())
    )

    ax.set_ylim(
        max(0, summary["Coverage_Pct"].min() - 5),
        105
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(100)
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend(
        frameon=False,
        loc="lower right"
    )

    # Panel B: Marginal benefit of selected stations
    ax = axes[1]

    primary = selection_table[
        selection_table["Radius_km"]
        == primary_radius_m / 1000
    ].sort_values("Selection_Order")

    labels = [
        f"{int(row['Selection_Order'])}. {row['City_Name']}\n"
        f"({row['Candidate_ID']})"
        for _, row in primary.iterrows()
    ]

    values = primary[
        "Marginal_Population"
    ].to_numpy()

    bars = ax.bar(
        labels,
        values,
        color=TEAL,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{value:,.0f}" for value in values],
        padding=5,
        fontsize=10,
        color=DARK
    )

    ax.set_title(
        "B. Marginal population benefit",
        loc="left",
        fontweight="bold",
        color=DARK,
        fontsize=12
    )

    ax.set_ylabel("Newly covered residents")

    ax.set_xlabel("Selected charging station")

    ax.set_ylim(
        0,
        max(values) * 1.2
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    for ax in axes:

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.06, 0.065,
        "Coverage is based on residential population "
        "and directed driving-network distances.",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.96, 0.035,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_optimization_figure(
        fig,
        output_file,
        dpi
    )


def plot_municipal_accessibility_improvement(
    municipal_table,
    output_file,
    radius_m=5000,
    dpi=300
):
    """Compare municipal weighted travel distances."""

    radius_km = radius_m / 1000

    primary = municipal_table[
        municipal_table["Radius_km"] == radius_km
    ].copy()

    final_scenario = primary[
        "Requested_Additional_Stations"
    ].max()

    baseline = primary[
        primary["Requested_Additional_Stations"] == 0
    ][[
        "Area",
        "Weighted_Mean_Distance_km"
    ]].rename(columns={
        "Weighted_Mean_Distance_km": "Baseline_km"
    })

    final = primary[
        primary["Requested_Additional_Stations"]
        == final_scenario
    ][[
        "Area",
        "Weighted_Mean_Distance_km"
    ]].rename(columns={
        "Weighted_Mean_Distance_km": "Final_km"
    })

    comparison = baseline.merge(
        final,
        on="Area",
        validate="one_to_one"
    )

    comparison["Reduction_Pct"] = np.where(
        comparison["Baseline_km"] > 0,
        (
            comparison["Baseline_km"]
            - comparison["Final_km"]
        ) / comparison["Baseline_km"] * 100,
        np.nan
    )

    comparison = comparison.sort_values(
        "Baseline_km",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.22,
        right=0.94,
        top=0.76,
        bottom=0.18
    )

    fig.text(
        0.06, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.06, 0.91,
        "Municipal Accessibility Improvement",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.06, 0.865,
        f"Population-weighted nearest-station distance | "
        f"{radius_km:g} km optimization",
        fontsize=11,
        color=GRAY
    )

    y = np.arange(len(comparison))

    height = 0.32

    before = ax.barh(
        y + height / 2,
        comparison["Baseline_km"],
        height=height,
        color="#A5C7C1",
        label="Existing infrastructure"
    )

    after = ax.barh(
        y - height / 2,
        comparison["Final_km"],
        height=height,
        color=TEAL,
        label="After expansion"
    )

    ax.bar_label(
        before,
        fmt="%.2f",
        padding=5,
        fontsize=10
    )

    ax.bar_label(
        after,
        fmt="%.2f",
        padding=5,
        fontsize=10
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        comparison["Area"],
        fontsize=11
    )

    ax.set_xlabel(
        "Population-weighted driving distance (km)"
    )

    ax.set_xlim(
        0,
        comparison["Baseline_km"].max() * 1.22
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False
    )

    fig.text(
        0.06, 0.045,
        "Distances represent shortest directed network paths "
        "to existing or selected stations.",
        fontsize=9,
        color=GRAY
    )

    fig.text(
        0.94, 0.02,
        "Akinwale Oladimeji",
        fontsize=9,
        color=GRAY,
        ha="right"
    )

    save_optimization_figure(
        fig,
        output_file,
        dpi
    )

    print("\nMUNICIPAL DISTANCE IMPROVEMENTS")
    print("-" * 45)

    print(
        comparison.round(3).to_string(index=False)
    )


def create_optimization_visualizations(
    boundary_file,
    buffer_file,
    station_file,
    selected_file,
    demand_file,
    edges_file,
    scenario_file,
    selection_file,
    municipal_file,
    optimized_map,
    expansion_map,
    threshold_map,
    coverage_figure,
    municipal_figure,
    thresholds,
    primary_radius_m=5000,
    study_area_name="Greater Iowa City Area",
    dpi=300
):
    """Generate all optimization maps and figures."""

    print("\nOPTIMIZATION VISUALIZATION")
    print("-" * 45)

    (
        cities,
        buffer,
        stations,
        selected,
        demand,
        edges
    ) = load_optimization_map_data(
        boundary_file,
        buffer_file,
        station_file,
        selected_file,
        demand_file,
        edges_file
    )

    scenario_table = pd.read_csv(scenario_file)

    selection_table = pd.read_csv(selection_file)

    municipal_table = pd.read_csv(municipal_file)

    plot_optimized_locations(
        cities,
        buffer,
        stations,
        selected,
        demand,
        edges,
        optimized_map,
        primary_radius_m,
        dpi
    )

    plot_coverage_expansion(
        cities,
        stations,
        selected,
        demand,
        edges,
        scenario_table,
        expansion_map,
        primary_radius_m,
        study_area_name,
        dpi
    )

    plot_threshold_comparison(
        cities,
        stations,
        selected,
        demand,
        edges,
        scenario_table,
        threshold_map,
        thresholds,
        study_area_name,
        dpi
    )

    plot_population_coverage_improvement(
        scenario_table,
        selection_table,
        coverage_figure,
        primary_radius_m,
        study_area_name,
        dpi
    )

    plot_municipal_accessibility_improvement(
        municipal_table,
        municipal_figure,
        primary_radius_m,
        dpi
    )

    print("\nOptimization visualization completed.")
