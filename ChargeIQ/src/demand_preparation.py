import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path


def create_demand_points(
    population_file,
    original_block_file,
    output_file,
    target_crs="EPSG:5070"
):
    """
    Generate residential demand points using official
    Census block internal point coordinates.
    """

    # Read allocated population polygons
    blocks = gpd.read_file(population_file)

    # Read original Census internal point coordinates
    coordinates = gpd.read_file(
        original_block_file,
        columns=[
            "GEOID20",
            "INTPTLAT20",
            "INTPTLON20"
        ],
        ignore_geometry=True
    )

    # Validate geographic identifiers
    if blocks["GEOID20"].duplicated().any():
        raise ValueError("Duplicate population block GEOIDs.")

    if coordinates["GEOID20"].duplicated().any():
        raise ValueError("Duplicate coordinate GEOIDs.")

    # Validate estimated population
    population = blocks["Estimated_Population_2024"]

    if not np.isfinite(population).all():
        raise ValueError("Invalid population estimates.")

    if (population < 0).any():
        raise ValueError("Negative population estimates.")

    # Record original allocated population
    original_population = population.sum()

    # Retain populated Census blocks
    populated = blocks[
        blocks["Estimated_Population_2024"] > 0
    ].copy()

    # Join official internal point coordinates
    populated = populated.merge(
        coordinates,
        on="GEOID20",
        how="left",
        validate="one_to_one"
    )

    # Convert coordinate attributes to numeric values
    populated["Latitude"] = pd.to_numeric(
        populated["INTPTLAT20"],
        errors="coerce"
    )

    populated["Longitude"] = pd.to_numeric(
        populated["INTPTLON20"],
        errors="coerce"
    )

    # Check missing coordinates
    if populated[
        ["Latitude", "Longitude"]
    ].isna().any().any():
        raise ValueError("Missing internal point coordinates.")

    # Check valid coordinate ranges
    valid_coordinates = (
        populated["Latitude"].between(-90, 90)
        & populated["Longitude"].between(-180, 180)
    )

    if not valid_coordinates.all():
        raise ValueError("Invalid internal point coordinates.")

    # Create point geometries in NAD83
    point_geometry = gpd.points_from_xy(
        populated["Longitude"],
        populated["Latitude"],
        crs="EPSG:4269"
    )

    # Retain relevant demand attributes
    attributes = populated[[
        "GEOID20",
        "GEOID",
        "POP20",
        "Estimated_Population_2024",
        "Boundary_Flag",
        "Latitude",
        "Longitude"
    ]].copy()

    # Create spatial demand point dataset
    demand = gpd.GeoDataFrame(
        attributes,
        geometry=point_geometry,
        crs="EPSG:4269"
    )

    # Project demand points
    demand = demand.to_crs(target_crs)

    # Validate point locations against block polygons
    populated = populated.to_crs(target_crs)

    inside_blocks = populated.geometry.covers(
        demand.geometry
    )

    outside_count = (~inside_blocks).sum()

    demand["Inside_Block"] = inside_blocks.to_numpy()

    # Validate population conservation
    demand_population = (
        demand["Estimated_Population_2024"].sum()
    )

    if not np.isclose(
        original_population,
        demand_population,
        rtol=0,
        atol=0.000001
    ):
        raise ValueError(
            "Population was lost during point generation."
        )

    # Export demand points
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    demand.to_file(
        output_file,
        layer="residential_demand",
        driver="GPKG"
    )

    # Print descriptive statistics
    print("\nRESIDENTIAL DEMAND POINTS")
    print("-" * 50)

    print(f"Original Census blocks: {len(blocks):,}")

    print(
        f"Populated Census blocks: {len(populated):,}"
    )

    print(
        f"Unpopulated blocks excluded: "
        f"{len(blocks) - len(populated):,}"
    )

    print(f"Demand points generated: {len(demand):,}")

    print(
        f"Original allocated population: "
        f"{original_population:,.6f}"
    )

    print(
        f"Total demand population: "
        f"{demand_population:,.6f}"
    )

    print(
        f"Population difference: "
        f"{demand_population - original_population:.10f}"
    )

    print(f"Points outside their block: {outside_count:,}")

    print(
        f"Population associated with outside points: "
        f"{demand.loc[~demand['Inside_Block'], 'Estimated_Population_2024'].sum():,.2f}"
    )

    print(f"Coordinate system: {demand.crs}")

    print("\nDemand population statistics:")

    print(
        demand["Estimated_Population_2024"].describe()
    )

    print("\nFirst five demand points:")

    print(
        demand[[
            "GEOID20",
            "Estimated_Population_2024",
            "Latitude",
            "Longitude",
            "Inside_Block"
        ]].head().to_string(index=False)
    )

    print(f"\nOutput saved to: {output_file}")

    return demand


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    create_demand_points(
        population_file=(
            project_dir
            / "data/processed/iowa_block_population_2024.gpkg"
        ),
        original_block_file=(
            project_dir
            / "data/raw/tl_2020_19_tabblock20.zip"
        ),
        output_file=(
            project_dir
            / "data/processed/iowa_residential_demand_2024.gpkg"
        )
    )