
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from src.accessibility_maps import (
    create_accessibility_base,
    finish_accessibility_map,
    add_charging_stations
)

from src.accessibility_diagnostics import save_figure


# ChargeIQ colors
TEAL = "#007F73"
DARK = "#173D43"
GRAY = "#65747A"
RED = "#B52B35"
ORANGE = "#D97736"

CITY_COLORS = {
    "University Heights": "#007F73",
    "Iowa City": "#168579",
    "Coralville": "#79A99E",
    "North Liberty": "#D9AA56",
    "Tiffin": "#B52B35"
}


def plot_capacity_accessibility(
    cities,
    buffer,
    points,
    stations,
    edges,
    output_file,
    dpi=300
):
    """Map residential 2SFCA accessibility scores."""

    scores = points["Accessibility_2SFCA"]

    population = points["Estimated_Population_2024"]

    weighted_mean = np.average(
        scores,
        weights=population
    )

    radius_km = (
        points["Catchment_Radius_m"].iloc[0] / 1000
    )

    statistics = (
        f"{len(points):,} demand points | "
        f"Weighted mean: {weighted_mean:.3f} ports "
        f"per 1,000 residents"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Capacity-Based Charging Accessibility",
        f"Two-Step Floating Catchment Area | "
        f"{radius_km:g} km Driving Catchment",
        statistics
    )

    # Classes informed by observed score quartiles
    classes = [
        (0, 0, "0: No access", "#B52B35"),
        (0, 0.40, ">0–0.40", "#E67E22"),
        (0.40, 0.60, ">0.40–0.60", "#E8BC65"),
        (0.60, 1.15, ">0.60–1.15", "#91C5A7"),
        (1.15, np.inf, ">1.15", "#007F73")
    ]

    legend_handles = []

    print("\nCAPACITY ACCESSIBILITY MAP CLASSIFICATION")
    print("-" * 45)

    for lower, upper, label, color in classes:

        if lower == upper == 0:

            subset = points[scores == 0]

        else:

            subset = points[
                (scores > lower)
                & (scores <= upper)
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

        class_population = subset[
            "Estimated_Population_2024"
        ].sum()

        percentage = (
            class_population
            / population.sum()
            * 100
        )

        print(
            f"{label}: {len(subset):,} points | "
            f"{class_population:,.2f} residents "
            f"({percentage:.2f}%)"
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

    station_handle = add_charging_stations(
        ax,
        stations
    )

    legend_handles.append(station_handle)

    ax.legend(
        handles=legend_handles,
        title="Ports per 1,000 residents",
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



def plot_station_supply_demand(
    cities,
    buffer,
    points,
    stations,
    edges,
    output_file,
    dpi=300
):
    """Map station supply-to-demand ratios."""

    ratios = stations["Ports_Per_1000"]

    radius_km = (
        stations["Catchment_Radius_m"].iloc[0]
        / 1000
    )

    statistics = (
        f"{len(stations):,} regional stations | "
        f"{stations['Level2_Ports'].sum():,.0f} charging ports"
    )

    fig, ax = create_accessibility_base(
        cities,
        buffer,
        edges,
        "Charging Supply Relative to Demand",
        f"Station Supply-to-Demand Ratios | "
        f"{radius_km:g} km Driving Catchment",
        statistics
    )

    # Residential demand point styling
    demand_color = "#3F769E"
    demand_size = 10
    demand_alpha = 0.75

    # Residential locations provide geographical context
    points.plot(
        ax=ax,
        color=demand_color,
        markersize=demand_size,
        alpha=demand_alpha,
        edgecolor="none",
        zorder=4
    )

    # Include all regional stations in the map extent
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

    # Ratio classes informed by observed distribution
    classes = [
        (0, 0.03, "0–0.030", "#E67E22"),
        (0.03, 0.04, ">0.030–0.040", "#E8BC65"),
        (0.04, 0.10, ">0.040–0.100", "#91C5A7"),
        (0.10, np.inf, ">0.100", "#007F73")
    ]

    legend_handles = []

    print("\nSTATION SUPPLY-TO-DEMAND MAP CLASSIFICATION")
    print("-" * 45)

    for lower, upper, label, color in classes:

        if lower == 0:

            subset = stations[
                ratios <= upper
            ].copy()

        else:

            subset = stations[
                (ratios > lower)
                & (ratios <= upper)
            ].copy()

        if not subset.empty:

            subset.plot(
                ax=ax,
                color=color,
                markersize=55,
                edgecolor=DARK,
                linewidth=0.6,
                alpha=0.9,
                zorder=6
            )

        print(
            f"{label}: {len(subset):,} stations | "
            f"{subset['Level2_Ports'].sum():,.0f} ports"
        )

        legend_handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=color,
                markeredgecolor=DARK,
                markersize=8,
                label=label
            )
        )

    # Residential demand legend
    legend_handles.append(
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=demand_color,
            markeredgecolor="none",
            markersize=5,
            alpha=demand_alpha,
            label="Residential demand point"
        )
    )

    ax.legend(
        handles=legend_handles,
        title="Station ports per 1,000\ncatchment residents",
        loc="lower left",
        fontsize=9,
        title_fontsize=10,
        frameon=True
    )

    # Import reusable cartographic functions
    from src.network_maps import (
        add_north_arrow,
        add_scale_bar,
        save_map
    )

    # Custom municipal label positions for this map
    label_offsets = {
        "Tiffin": (-35, 45),
        "University Heights": (-25, -65),
        "Iowa City": (55, -35),
        "North Liberty": (50, 30)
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
        "U.S. Census Bureau, AFDC (2026), OpenStreetMap",
        cities.crs.to_string(),
        dpi
    )



def add_figure_headings(
    fig,
    title,
    subtitle
):
    """Add consistent ChargeIQ figure headings."""

    fig.text(
        0.10, 0.96,
        "ChargeIQ",
        fontsize=15,
        fontweight="bold",
        color=TEAL
    )

    fig.text(
        0.10, 0.91,
        title,
        fontsize=21,
        fontweight="bold",
        color=DARK
    )

    fig.text(
        0.10, 0.865,
        subtitle,
        fontsize=11,
        color=GRAY
    )

    fig.text(
        0.10, 0.055,
        "Sources: U.S. Census Bureau, AFDC, OpenStreetMap",
        fontsize=8,
        color=GRAY
    )

    fig.text(
        0.95, 0.055,
        "Akinwale Oladimeji",
        fontsize=8,
        color=GRAY,
        ha="right"
    )


def plot_municipal_capacity(
    sensitivity,
    primary_radius_m,
    output_file,
    dpi=300
):
    """Compare municipal accessibility across catchment radii."""

    primary_km = primary_radius_m / 1000

    municipal = sensitivity[
        sensitivity["Area"]
        != "Greater Iowa City Area"
    ].copy()

    # Order municipalities by primary accessibility score
    order = municipal[
        municipal["Catchment_km"] == primary_km
    ].sort_values(
        "Weighted_Mean_2SFCA",
        ascending=True
    )["Area"].tolist()

    comparison = municipal.pivot(
        index="Area",
        columns="Catchment_km",
        values="Weighted_Mean_2SFCA"
    ).reindex(order)

    if comparison.isna().any().any():
        raise ValueError(
            "Missing municipal sensitivity results."
        )

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.23,
        right=0.94,
        top=0.79,
        bottom=0.16
    )

    positions = np.arange(len(comparison))

    radii = comparison.columns.tolist()

    bar_height = 0.70 / len(radii)

    for i, radius in enumerate(radii):

        offset = (
            i - (len(radii) - 1) / 2
        ) * bar_height

        color = (
            TEAL
            if radius == primary_km
            else "#A9C9C3"
        )

        bars = ax.barh(
            positions + offset,
            comparison[radius],
            height=bar_height,
            color=color,
            label=f"{radius:g} km catchment"
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
            fontsize=9,
            color=DARK
        )

    # Overall primary accessibility benchmark
    overall = sensitivity[
        (
            sensitivity["Area"]
            == "Greater Iowa City Area"
        )
        & (
            sensitivity["Catchment_km"]
            == primary_km
        )
    ]["Weighted_Mean_2SFCA"].iloc[0]

    ax.axvline(
        overall,
        color=GRAY,
        linestyle="--",
        linewidth=1.5,
        label=f"Overall {primary_km:g} km mean: "
              f"{overall:.3f}"
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        comparison.index,
        fontsize=10
    )

    ax.set_xlabel(
        "Population-weighted 2SFCA score "
        "(ports per 1,000 residents)",
        fontsize=11
    )

    ax.set_xlim(
        0,
        comparison.to_numpy().max() * 1.20
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower right",
        fontsize=9,
        frameon=True
    )

    add_figure_headings(
        fig,
        "Municipal Charging Capacity Accessibility",
        "Population-weighted 2SFCA | "
        "Catchment radius sensitivity"
    )

    save_figure(
        fig,
        output_file,
        dpi
    )


def plot_distance_capacity_comparison(
    capacity_summary,
    distance_summary,
    output_file,
    dpi=300
):
    """Compare distance-based and capacity-based accessibility."""

    comparison = capacity_summary.merge(
        distance_summary[[
            "Area",
            "Weighted_Mean_Distance_m"
        ]],
        on="Area",
        how="left",
        validate="one_to_one"
    )

    if comparison[
        "Weighted_Mean_Distance_m"
    ].isna().any():

        raise ValueError(
            "Missing municipal distance results."
        )

    comparison["Weighted_Distance_km"] = (
        comparison["Weighted_Mean_Distance_m"]
        / 1000
    )

    overall = comparison[
        comparison["Area"]
        == "Greater Iowa City Area"
    ].iloc[0]

    municipal = comparison[
        comparison["Area"]
        != "Greater Iowa City Area"
    ].copy()

    fig, ax = plt.subplots(
        figsize=(11, 7),
        facecolor="white"
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        top=0.79,
        bottom=0.16
    )

    label_offsets = {
        "University Heights": (10, 10),
        "Iowa City": (10, 10),
        "Coralville": (10, -15),
        "North Liberty": (10, -15),
        "Tiffin": (-10, 15)
    }

    for _, row in municipal.iterrows():

        city = row["Area"]

        x = row["Weighted_Distance_km"]

        y = row["Weighted_Mean_2SFCA"]

        ax.scatter(
            x,
            y,
            s=110,
            color=CITY_COLORS.get(city, TEAL),
            edgecolor=DARK,
            linewidth=0.6,
            zorder=5
        )

        offset = label_offsets.get(
            city,
            (10, 10)
        )

        ax.annotate(
            city,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            color=DARK,
            ha="right" if offset[0] < 0 else "left"
        )

    # Overall distance and capacity benchmarks
    ax.axvline(
        overall["Weighted_Distance_km"],
        color=GRAY,
        linestyle="--",
        linewidth=1.2,
        label="Overall weighted mean distance"
    )

    ax.axhline(
        overall["Weighted_Mean_2SFCA"],
        color=TEAL,
        linestyle="--",
        linewidth=1.2,
        label="Overall weighted mean 2SFCA"
    )

    ax.set_xlabel(
        "Population-weighted nearest-station "
        "distance (km)",
        fontsize=11
    )

    ax.set_ylabel(
        "Population-weighted 2SFCA score\n"
        "(ports per 1,000 residents)",
        fontsize=11
    )

    ax.set_xlim(
        0,
        municipal["Weighted_Distance_km"].max()
        * 1.15
    )

    ax.set_ylim(
        0,
        municipal["Weighted_Mean_2SFCA"].max()
        * 1.20
    )

    ax.grid(alpha=0.15)

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True
    )

    radius_km = overall["Catchment_km"]

    add_figure_headings(
        fig,
        "Distance Versus Capacity Accessibility",
        f"Municipal comparison | "
        f"{radius_km:g} km capacity catchment"
    )

    save_figure(
        fig,
        output_file,
        dpi
    )

    print("\nDISTANCE AND CAPACITY COMPARISON")
    print("-" * 45)

    print(
        comparison[[
            "Area",
            "Weighted_Distance_km",
            "Weighted_Mean_2SFCA"
        ]].round(3).to_string(index=False)
    )

    return comparison


def create_capacity_visualizations(
    boundary_file,
    buffer_file,
    capacity_file,
    station_file,
    edges_file,
    capacity_summary_file,
    distance_summary_file,
    sensitivity_file,
    capacity_map,
    station_map,
    municipal_figure,
    comparison_figure,
    primary_radius_m=5000,
    dpi=300
):
    """Generate capacity accessibility maps and charts."""

    cities = gpd.read_file(boundary_file)

    buffer = gpd.read_file(buffer_file)

    points = gpd.read_file(capacity_file)

    stations = gpd.read_file(station_file)

    edges = gpd.read_file(edges_file)

    capacity_summary = pd.read_csv(
        capacity_summary_file
    )

    distance_summary = pd.read_csv(
        distance_summary_file
    )

    sensitivity = pd.read_csv(
        sensitivity_file
    )

    # Validate spatial datasets
    if cities.crs is None:
        raise ValueError("Missing municipal CRS.")

    for name, dataset in [
        ("Cities", cities),
        ("Buffer", buffer),
        ("Demand points", points),
        ("Stations", stations),
        ("Network edges", edges)
    ]:

        if dataset.empty:
            raise ValueError(f"{name} is empty.")

        if dataset.crs != cities.crs:
            raise ValueError(f"{name} CRS mismatch.")

    # Validate residential accessibility fields
    for field in [
        "Accessibility_2SFCA",
        "Estimated_Population_2024",
        "Catchment_Radius_m"
    ]:

        if field not in points.columns:
            raise ValueError(f"Missing field: {field}")

    # Validate station accessibility fields
    for field in [
        "Ports_Per_1000",
        "Level2_Ports",
        "Catchment_Radius_m"
    ]:

        if field not in stations.columns:
            raise ValueError(f"Missing field: {field}")

    for values in [
        points["Accessibility_2SFCA"],
        stations["Ports_Per_1000"]
    ]:

        if not np.isfinite(values).all():
            raise ValueError("Invalid accessibility scores.")

        if (values < 0).any():
            raise ValueError("Negative accessibility scores.")

    if not (
        points["Catchment_Radius_m"]
        == primary_radius_m
    ).all():

        raise ValueError("Residential catchment mismatch.")

    if not (
        stations["Catchment_Radius_m"]
        == primary_radius_m
    ).all():

        raise ValueError("Station catchment mismatch.")

    population = points[
        "Estimated_Population_2024"
    ]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population <= 0).any():
        raise ValueError("Population must be positive.")

    # Generate residential accessibility map
    plot_capacity_accessibility(
        cities,
        buffer,
        points,
        stations,
        edges,
        capacity_map,
        dpi
    )

    # Generate station supply-to-demand map
    plot_station_supply_demand(
        cities,
        buffer,
        points,
        stations,
        edges,
        station_map,
        dpi
    )

    # Generate municipal comparison chart
    plot_municipal_capacity(
        sensitivity,
        primary_radius_m,
        municipal_figure,
        dpi
    )

    # Compare distance and capacity accessibility
    comparison = plot_distance_capacity_comparison(
        capacity_summary,
        distance_summary,
        comparison_figure,
        dpi
    )

    print("\nCapacity accessibility visualization completed.")

    return comparison
