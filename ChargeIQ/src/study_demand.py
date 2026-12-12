
import geopandas as gpd
import numpy as np


def prepare_study_demand(demand_file, boundary_file, buffer_file,
                         study_output, regional_output, table_output,
                         target_crs):
    """Extract residential demand for the study area and region."""

    # Read input datasets
    demand = gpd.read_file(demand_file)
    cities = gpd.read_file(boundary_file)
    buffer = gpd.read_file(buffer_file)

    pop_field = "Estimated_Population_2024"

    # Validate required fields
    for field in ["GEOID20", pop_field]:
        if field not in demand.columns:
            raise ValueError(f"Missing demand field: {field}")

    if demand["GEOID20"].duplicated().any():
        raise ValueError("Duplicate demand points.")

    if not np.isfinite(demand[pop_field]).all():
        raise ValueError("Invalid population estimates.")

    if (demand[pop_field] <= 0).any():
        raise ValueError("Non-positive demand population.")

    # Check and standardize coordinate systems
    for dataset in [demand, cities, buffer]:
        if dataset.crs is None:
            raise ValueError("Missing coordinate system.")

    demand = demand.to_crs(target_crs)
    cities = cities.to_crs(target_crs)
    buffer = buffer.to_crs(target_crs)

    # Extract demand points within the five cities
    study = gpd.sjoin(
        demand,
        cities[["NAME", "geometry"]],
        how="inner",
        predicate="intersects"
    ).drop(columns="index_right")

    study = study.rename(columns={"NAME": "City_Name"})

    # Extract demand points within the regional buffer
    regional = gpd.clip(demand, buffer)

    # Validate extracted datasets
    if study.empty or regional.empty:
        raise ValueError("No demand points extracted.")

    if study["GEOID20"].duplicated().any():
        raise ValueError("Some demand points match multiple cities.")

    if not study["GEOID20"].isin(regional["GEOID20"]).all():
        raise ValueError("Some study points are outside the region.")

    # Summarize demand by municipality
    summary = study.groupby("City_Name").agg(
        Demand_Points=("GEOID20", "count"),
        Estimated_Population=(pop_field, "sum")
    ).reset_index()

    # Compare allocated and official city populations
    summary = summary.merge(
        cities[["NAME", "POPESTIMATE2024"]],
        left_on="City_Name",
        right_on="NAME",
        how="left",
        validate="one_to_one"
    ).drop(columns="NAME")

    summary["Difference_Pct"] = (
        (summary["Estimated_Population"]
         - summary["POPESTIMATE2024"])
        / summary["POPESTIMATE2024"] * 100
    )

    # Export datasets and summary table
    study.to_file(study_output, driver="GPKG", index=False)
    regional.to_file(regional_output, driver="GPKG", index=False)

    summary.to_csv(
        table_output, index=False, float_format="%.2f"
    )

    # Print descriptive statistics
    print("\nRESIDENTIAL DEMAND SUMMARY")
    print("-" * 45)
    print(f"Study area demand points: {len(study):,}")
    print(f"Study area population: {study[pop_field].sum():,.2f}")
    print(f"Regional demand points: {len(regional):,}")
    print(f"Regional population: {regional[pop_field].sum():,.2f}")
    print(f"Projected CRS: {study.crs}")

    print("\nPOPULATION BY CITY")
    print(summary.round(2).to_string(index=False))

    print("\nDEMAND POINT STATISTICS")
    print(study[pop_field].describe().round(2))

    return study, regional
