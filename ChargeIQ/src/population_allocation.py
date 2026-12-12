import geopandas as gpd
import pandas as pd
from pathlib import Path


def check_population_compatibility(block_file, acs_file):
    """
    Compare 2020 Census block groups with ACS 2024
    block group population records.
    """

    # Read the required Census block attributes
    blocks = gpd.read_file(
        block_file,
        columns=["GEOID20", "POP20"],
        ignore_geometry=True
    )

    # Read processed ACS population estimates
    acs = pd.read_csv(
        acs_file,
        dtype={"GEOID": str}
    )

    # Extract block group identifiers
    blocks["GEOID"] = blocks["GEOID20"].str[:12]

    # Aggregate 2020 block populations by block group
    baseline = (
        blocks.groupby("GEOID", as_index=False)
        .agg(
            Population_2020=("POP20", "sum"),
            Number_of_Blocks=("GEOID20", "count")
        )
    )

    # Compare geographic identifiers
    comparison = baseline.merge(
        acs,
        on="GEOID",
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    # Identify matching and unmatched block groups
    matched = comparison[
        comparison["_merge"] == "both"
    ].copy()

    census_only = comparison[
        comparison["_merge"] == "left_only"
    ]

    acs_only = comparison[
        comparison["_merge"] == "right_only"
    ]

    # Identify block groups requiring special treatment
    zero_baseline = matched[
        matched["Population_2020"] == 0
    ]

    new_population = matched[
        (matched["Population_2020"] == 0)
        & (matched["Population_2024"] > 0)
    ]

    # Print compatibility summary
    print("\nPOPULATION COMPATIBILITY CHECK")
    print("-" * 50)

    print(f"2020 Census blocks: {len(blocks):,}")
    print(f"2020 block groups: {len(baseline):,}")
    print(f"2024 ACS block groups: {len(acs):,}")
    print(f"Matching block groups: {len(matched):,}")

    print(
        f"2020-only block groups: "
        f"{len(census_only):,}"
    )

    print(
        f"2024-only block groups: "
        f"{len(acs_only):,}"
    )

    print(
        f"Matching groups with zero baseline population: "
        f"{len(zero_baseline):,}"
    )

    print(
        f"Zero baseline but positive ACS population: "
        f"{len(new_population):,}"
    )

    print(
        f"2020 population in unmatched groups: "
        f"{census_only['Population_2020'].sum():,.0f}"
    )

    print(
        f"ACS population in unmatched groups: "
        f"{acs_only['Population_2024'].sum():,.0f}"
    )

    print("\nUNMATCHED 2020 BLOCK GROUPS")
    print(census_only.to_string(index=False))

    print("\nUNMATCHED 2024 BLOCK GROUPS")
    print(acs_only.to_string(index=False))

    print("\nZERO BASELINE WITH POSITIVE ACS POPULATION")
    print(new_population.to_string(index=False))

    return comparison

def check_boundary_compatibility(
    boundary_2020_file,
    boundary_2024_file,
    output_file,
    target_crs="EPSG:5070"
):
    """
    Compare 2020 and 2024 block group boundaries
    using Intersection over Union (IoU).
    """

    # Read block group boundaries
    bg2020 = gpd.read_file(boundary_2020_file)
    bg2024 = gpd.read_file(boundary_2024_file)

    # Validate coordinate systems and geometries
    for year, bg in [(2020, bg2020), (2024, bg2024)]:

        if bg.crs is None:
            raise ValueError(f"Missing CRS in {year} data.")

        if bg.geometry.is_empty.any():
            raise ValueError(f"Empty geometries in {year} data.")

        if bg.geometry.isna().any():
            raise ValueError(f"Missing geometries in {year} data.")

        if not bg.geometry.is_valid.all():
            raise ValueError(f"Invalid geometries in {year} data.")

    # Retain geographic identifiers and geometries
    bg2020 = bg2020[["GEOID", "geometry"]].copy()
    bg2024 = bg2024[["GEOID", "geometry"]].copy()

    # Project both datasets into an equal-area CRS
    bg2020 = bg2020.to_crs(target_crs)
    bg2024 = bg2024.to_crs(target_crs)

    # Align polygons using GEOID
    bg2020 = bg2020.set_index("GEOID").sort_index()
    bg2024 = bg2024.set_index("GEOID").sort_index()

    if not bg2020.index.is_unique:
        raise ValueError("Duplicate 2020 boundary GEOIDs.")

    if not bg2024.index.is_unique:
        raise ValueError("Duplicate 2024 boundary GEOIDs.")

    if not bg2020.index.equals(bg2024.index):
        raise ValueError(
            "Block group boundary GEOIDs do not match."
        )

    # Calculate intersection and union areas
    intersection_area = (
        bg2020.geometry
        .intersection(bg2024.geometry)
        .area
    )

    union_area = (
        bg2020.geometry
        .union(bg2024.geometry)
        .area
    )

    if (union_area <= 0).any():
        raise ValueError("Invalid union area.")

    # Calculate geographic similarity
    results = pd.DataFrame({
        "Area_2020_km2": bg2020.geometry.area / 1e6,
        "Area_2024_km2": bg2024.geometry.area / 1e6,
        "Intersection_km2": intersection_area / 1e6,
        "Union_km2": union_area / 1e6,
        "IoU": intersection_area / union_area
    })

    results["Boundary_Difference_Pct"] = (
        (1 - results["IoU"]) * 100
    )

    results = results.reset_index()

    # Sort from lowest to highest similarity
    results = results.sort_values("IoU")

    # Export validation results
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(output_file, index=False)

    # Print validation summary
    print("\nBLOCK GROUP BOUNDARY COMPATIBILITY")
    print("-" * 50)

    print(f"2020 block groups: {len(bg2020):,}")
    print(f"2024 block groups: {len(bg2024):,}")
    print(f"Projected CRS: {target_crs}")

    print(f"Mean IoU: {results['IoU'].mean():.6f}")
    print(f"Median IoU: {results['IoU'].median():.6f}")
    print(f"Minimum IoU: {results['IoU'].min():.6f}")

    print(
        "Block groups with IoU >= 0.99: "
        f"{(results['IoU'] >= 0.99).sum():,}"
    )

    print(
        "Block groups with IoU < 0.99: "
        f"{(results['IoU'] < 0.99).sum():,}"
    )

    print(
        "Block groups with IoU < 0.95: "
        f"{(results['IoU'] < 0.95).sum():,}"
    )

    print("\nIoU descriptive statistics:")
    print(results["IoU"].describe())

    print("\nTen block groups with lowest similarity:")
    print(results.head(10).to_string(index=False))

    print(f"\nOutput saved to: {output_file}")

    return results
def allocate_block_population(
    block_file,
    acs_file,
    boundary_validation_file,
    output_file,
    target_crs="EPSG:5070"
):
    """
    Allocate ACS block group population estimates
    to 2020 Census blocks using population shares.
    """

    # Read input datasets
    blocks = gpd.read_file(block_file)

    acs = pd.read_csv(
        acs_file,
        dtype={"GEOID": str}
    )

    boundary_checks = pd.read_csv(
        boundary_validation_file,
        dtype={"GEOID": str}
    )

    # Validate Census block attributes
    required_fields = [
        "GEOID20",
        "POP20",
        "HOUSING20",
        "ALAND20",
        "AWATER20",
        "geometry"
    ]

    missing_fields = [
        field for field in required_fields
        if field not in blocks.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing block fields: {missing_fields}"
        )

    if blocks["GEOID20"].duplicated().any():
        raise ValueError("Duplicate Census block GEOIDs.")

    if blocks["POP20"].isna().any():
        raise ValueError("Missing baseline population.")

    if (blocks["POP20"] < 0).any():
        raise ValueError("Negative baseline population.")

    # Validate block identifiers and spatial data
    if not blocks["GEOID20"].astype("string").str.fullmatch(r"\d{15}").fillna(False).all():
        raise ValueError("Invalid Census block GEOIDs.")

    if blocks.crs is None:
        raise ValueError("Missing Census block CRS.")

    if blocks.geometry.isna().any() or blocks.geometry.is_empty.any():
        raise ValueError("Missing or empty Census block geometries.")

    if not blocks.geometry.is_valid.all():
        raise ValueError("Invalid Census block geometries.")

    # Extract block group identifiers
    blocks["GEOID"] = blocks["GEOID20"].str[:12]

    # Calculate total 2020 population of each block group
    blocks["BG_Population_2020"] = (
        blocks.groupby("GEOID")["POP20"]
        .transform("sum")
    )

    # Join ACS population estimates
    blocks = blocks.merge(
        acs[["GEOID", "Population_2024"]],
        on="GEOID",
        how="left",
        validate="many_to_one"
    )

    if blocks["Population_2024"].isna().any():
        raise ValueError("Unmatched ACS population records.")

    blocks = blocks.rename(columns={
        "Population_2024": "BG_Population_2024"
    })

    # Join boundary validation results
    blocks = blocks.merge(
        boundary_checks[["GEOID", "IoU"]],
        on="GEOID",
        how="left",
        validate="many_to_one"
    )

    if blocks["IoU"].isna().any():
        raise ValueError("Missing boundary validation records.")

    blocks["Boundary_Flag"] = blocks["IoU"] < 0.99

    # Identify zero baseline population groups
    zero_baseline = blocks["BG_Population_2020"] == 0

    unsupported = (
        zero_baseline
        & (blocks["BG_Population_2024"] > 0)
    )

    if unsupported.any():
        raise ValueError(
            "Positive ACS population with zero baseline."
        )

    # Calculate each block's baseline population share
    blocks["Population_Share"] = 0.0

    blocks.loc[
        ~zero_baseline, "Population_Share"
    ] = (
        blocks.loc[~zero_baseline, "POP20"]
        / blocks.loc[~zero_baseline, "BG_Population_2020"]
    )

    # Allocate ACS population estimates
    blocks["Estimated_Population_2024"] = (
        blocks["Population_Share"]
        * blocks["BG_Population_2024"]
    )

    # Validate allocation at block group level
    allocated = (
        blocks.groupby("GEOID", as_index=False)
        ["Estimated_Population_2024"].sum()
    )

    validation = acs.merge(
        allocated,
        on="GEOID",
        how="outer",
        validate="one_to_one"
    )

    if validation[
        ["Population_2024", "Estimated_Population_2024"]
    ].isna().any().any():
        raise ValueError("Incomplete population allocation.")

    validation["Allocation_Error"] = (
        validation["Estimated_Population_2024"]
        - validation["Population_2024"]
    )

    max_error = validation["Allocation_Error"].abs().max()

    if max_error > 0.000001:
        raise ValueError(
            f"Population allocation error: {max_error}"
        )

    # Project spatial data
    blocks = blocks.to_crs(target_crs)

    # Retain relevant attributes
    blocks = blocks[[
        "GEOID20",
        "GEOID",
        "POP20",
        "HOUSING20",
        "ALAND20",
        "AWATER20",
        "BG_Population_2020",
        "BG_Population_2024",
        "Population_Share",
        "Estimated_Population_2024",
        "IoU",
        "Boundary_Flag",
        "geometry"
    ]]

    # Export processed Census blocks
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    blocks.to_file(
        output_file,
        layer="population_blocks",
        driver="GPKG"
    )

    # Print allocation summary
    print("\nBLOCK POPULATION ALLOCATION")
    print("-" * 50)

    print(f"Total Census blocks: {len(blocks):,}")
    print(f"Projected CRS: {blocks.crs}")

    print(
        f"Total 2020 population: "
        f"{blocks['POP20'].sum():,.0f}"
    )

    print(
        f"Total ACS population: "
        f"{acs['Population_2024'].sum():,.0f}"
    )

    print(
        f"Total allocated population: "
        f"{blocks['Estimated_Population_2024'].sum():,.6f}"
    )

    print(
        f"Maximum block group allocation error: "
        f"{max_error:.10f}"
    )

    print(
        f"Blocks with positive estimated population: "
        f"{(blocks['Estimated_Population_2024'] > 0).sum():,}"
    )

    print(
        f"Blocks with zero estimated population: "
        f"{(blocks['Estimated_Population_2024'] == 0).sum():,}"
    )

    print(
        f"Blocks flagged for boundary differences: "
        f"{blocks['Boundary_Flag'].sum():,}"
    )

    print(
        f"Population in flagged blocks: "
        f"{blocks.loc[blocks['Boundary_Flag'], 'Estimated_Population_2024'].sum():,.2f}"
    )

    print("\nEstimated population descriptive statistics:")
    print(blocks["Estimated_Population_2024"].describe())

    print("\nFirst five allocated blocks:")
    print(
        blocks[[
            "GEOID20",
            "POP20",
            "BG_Population_2020",
            "BG_Population_2024",
            "Population_Share",
            "Estimated_Population_2024"
        ]].head().to_string(index=False)
    )

    print(f"\nOutput saved to: {output_file}")

    return blocks

if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    allocate_block_population(
        block_file=(
            project_dir
            / "data/raw/tl_2020_19_tabblock20.zip"
        ),
        acs_file=(
            project_dir
            / "data/processed/iowa_block_group_population_2024.csv"
        ),
        boundary_validation_file=(
            project_dir
            / "outputs/tables/block_group_boundary_validation.csv"
        ),
        output_file=(
            project_dir
            / "data/processed/iowa_block_population_2024.gpkg"
        )
    )