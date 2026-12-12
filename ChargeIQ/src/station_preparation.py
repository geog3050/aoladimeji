
import pandas as pd
import geopandas as gpd


def prepare_stations(station_file, boundary_file, buffer_file,
                     study_output, regional_output, table_output,
                     target_crs, access, status, min_ports):
    """Prepare public and operational Level 2 charging stations."""

    # Read input datasets
    stations = pd.read_csv(station_file, low_memory=False)
    cities = gpd.read_file(boundary_file).to_crs(target_crs)
    buffer = gpd.read_file(buffer_file).to_crs(target_crs)

    # Check required fields
    required = [
        "ID", "Station Name", "Fuel Type Code",
        "Access Code", "Status Code", "State",
        "EV Level2 EVSE Num", "Latitude", "Longitude"
    ]

    for field in required:
        if field not in stations.columns:
            raise ValueError(f"Missing station field: {field}")

    original_count = len(stations)

    # Select public and operational electric stations
    stations = stations[
        (stations["Fuel Type Code"] == "ELEC")
        & (stations["State"] == "IA")
        & (stations["Access Code"] == access)
        & (stations["Status Code"] == status)
    ].copy()

    # Convert port counts to numeric values
    stations["Level2_Ports"] = pd.to_numeric(
        stations["EV Level2 EVSE Num"], errors="coerce"
    )

    missing_ports = stations["Level2_Ports"].isna().sum()

    # Retain stations with confirmed Level 2 capacity
    stations = stations[
        stations["Level2_Ports"] >= min_ports
    ].copy()

    # Check duplicate station identifiers
    if stations["ID"].isna().any():
        raise ValueError("Missing station identifiers.")

    if stations["ID"].duplicated().any():
        raise ValueError("Duplicate station identifiers.")

    # Convert coordinates to numeric values
    for field in ["Latitude", "Longitude"]:
        stations[field] = pd.to_numeric(
            stations[field], errors="coerce"
        )

    # Identify valid coordinates
    valid = (
        stations["Latitude"].between(-90, 90)
        & stations["Longitude"].between(-180, 180)
    )

    invalid_coordinates = (~valid).sum()
    stations = stations[valid].copy()

    # Create spatial charging station dataset
    stations = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(
            stations["Longitude"],
            stations["Latitude"]
        ),
        crs="EPSG:4326"
    ).to_crs(target_crs)

    # Extract stations within the regional buffer
    regional = gpd.clip(stations, buffer)

    # Extract stations within municipal boundaries
    study = gpd.sjoin(
        regional,
        cities[["NAME", "geometry"]],
        how="inner",
        predicate="intersects"
    ).drop(columns="index_right")

    study = study.rename(columns={"NAME": "City_Name"})

    # Validate spatial selection
    if regional.empty:
        raise ValueError("No eligible regional charging stations.")

    if study["ID"].duplicated().any():
        raise ValueError("Stations matched multiple municipalities.")

    # Summarize station counts and capacity
    summary = study.groupby("City_Name").agg(
        Stations=("ID", "count"),
        Level2_Ports=("Level2_Ports", "sum")
    )

    # Include municipalities with no charging stations
    summary = summary.reindex(
        cities["NAME"], fill_value=0
    )

    summary.index.name = "City_Name"
    summary = summary.reset_index()

    summary["Stations"] = summary["Stations"].astype(int)
    summary["Level2_Ports"] = summary["Level2_Ports"].astype(int)

    # Export processed datasets
    study.to_file(study_output, driver="GPKG", index=False)
    regional.to_file(regional_output, driver="GPKG", index=False)
    summary.to_csv(table_output, index=False)

    # Display descriptive statistics
    print("\nEV CHARGING STATION SUMMARY")
    print("-" * 45)

    print(f"Original records: {original_count:,}")
    print(f"Missing Level 2 port counts: {missing_ports:,}")
    print(f"Invalid coordinates excluded: {invalid_coordinates:,}")
    print(f"Eligible Iowa stations: {len(stations):,}")
    print(f"Study area stations: {len(study):,}")
    print(f"Regional stations: {len(regional):,}")
    print(f"Study area Level 2 ports: {study['Level2_Ports'].sum():,.0f}")
    print(f"Regional Level 2 ports: {regional['Level2_Ports'].sum():,.0f}")
    print(f"Projected CRS: {regional.crs}")

    print("\nCHARGING INFRASTRUCTURE BY CITY")
    print(summary.to_string(index=False))

    print("\nREGIONAL STATION CAPACITY STATISTICS")
    print(regional["Level2_Ports"].describe().round(2))

    return study, regional
