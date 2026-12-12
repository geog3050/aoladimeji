
import geopandas as gpd
import pandas as pd


def prepare_study_area(boundary_file, population_file, city_names,
                       target_crs, buffer_m, boundary_output,
                       buffer_output, table_output):
    """Prepare municipal boundaries and population statistics."""

    # Read input datasets
    places = gpd.read_file(boundary_file)

    population = pd.read_csv(
        population_file,
        dtype={"SUMLEV": str, "STATE": str, "PLACE": str},
        encoding="latin-1"
    )

    # Check required fields
    for field in ["GEOID", "NAME", "ALAND", "geometry"]:
        if field not in places.columns:
            raise ValueError(f"Missing boundary field: {field}")

    for field in ["SUMLEV", "STATE", "PLACE", "POPESTIMATE2024"]:
        if field not in population.columns:
            raise ValueError(f"Missing population field: {field}")

    # Select the five study cities
    cities = places[places["NAME"].isin(city_names)].copy()

    # Validate selected boundaries
    if set(cities["NAME"]) != set(city_names):
        raise ValueError("Some study cities were not found.")

    if cities.crs is None:
        raise ValueError("Missing coordinate system.")

    if cities.geometry.is_empty.any() or not cities.is_valid.all():
        raise ValueError("Invalid or empty city geometries.")

    # Select incorporated-place population records
    population = population[population["SUMLEV"] == "162"].copy()
    population["GEOID"] = population["STATE"] + population["PLACE"]

    # Join population estimates to city boundaries
    cities = cities.merge(
        population[["GEOID", "POPESTIMATE2024"]],
        on="GEOID",
        how="left",
        validate="one_to_one"
    )

    if cities["POPESTIMATE2024"].isna().any():
        raise ValueError("Missing population estimates.")

    # Project boundaries to UTM Zone 15N
    cities = cities.to_crs(target_crs)

    # Calculate land area and population density
    cities["Land_Area_km2"] = cities["ALAND"] / 1_000_000

    if (cities["Land_Area_km2"] <= 0).any():
        raise ValueError("Invalid land area.")

    cities["Population_Density"] = (
        cities["POPESTIMATE2024"] / cities["Land_Area_km2"]
    )

    # Retain relevant fields
    cities = cities[[
        "GEOID", "NAME", "POPESTIMATE2024",
        "Land_Area_km2", "Population_Density", "geometry"
    ]]

    cities = cities.sort_values(
        "POPESTIMATE2024", ascending=False
    ).reset_index(drop=True)

    # Create a regional buffer
    buffer = gpd.GeoDataFrame(
        {"Buffer_m": [buffer_m]},
        geometry=[cities.geometry.union_all().buffer(buffer_m)],
        crs=cities.crs
    )

    # Export results
    cities.to_file(boundary_output, driver="GPKG", index=False)
    buffer.to_file(buffer_output, driver="GPKG", index=False)

    summary = cities.drop(columns="geometry")
    summary.to_csv(table_output, index=False, float_format="%.2f")

    # Display summary statistics
    print("\nSTUDY AREA SUMMARY")
    print("-" * 45)
    print(f"Number of cities: {len(cities)}")
    print(f"Projected CRS: {cities.crs}")
    print(f"Total population: {cities['POPESTIMATE2024'].sum():,}")
    print(f"Total land area: {cities['Land_Area_km2'].sum():.2f} km2")
    print(f"Regional buffer: {buffer_m / 1000} km")

    print("\nCITY CHARACTERISTICS")
    print(summary.round(2).to_string(index=False))

    return cities, buffer
