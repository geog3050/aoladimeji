import json
import pandas as pd
from pathlib import Path


def prepare_acs_population(input_file, output_file):
    """
    Prepare and validate ACS block group population data.

    Parameters
    ----------
    input_file : Path
        Raw Census API JSON file.
    output_file : Path
        Destination for the processed CSV file.

    Returns
    -------
    pandas.DataFrame
        Validated block group population data.
    """

    # Read the Census API response
    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Convert JSON records into a DataFrame
    df = pd.DataFrame(data[1:], columns=data[0])

    # Check required fields
    required_fields = [
        "NAME",
        "B01003_001E",
        "B01003_001M",
        "state",
        "county",
        "tract",
        "block group"
    ]

    missing_fields = [
        field for field in required_fields
        if field not in df.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    # Construct the 12-digit block group GEOID
    df["GEOID"] = (
        df["state"]
        + df["county"]
        + df["tract"]
        + df["block group"]
    )

    # Rename population fields
    df = df.rename(columns={
        "B01003_001E": "Population_2024",
        "B01003_001M": "Population_MOE"
    })

    # Convert population attributes to numeric values
    for field in ["Population_2024", "Population_MOE"]:
        df[field] = pd.to_numeric(
            df[field], errors="coerce"
        )

    # Validate geographic identifiers
    if not df["GEOID"].str.fullmatch(r"\d{12}").all():
        raise ValueError("Invalid block group GEOIDs.")

    if df["GEOID"].duplicated().any():
        raise ValueError("Duplicate block group GEOIDs.")

    # Validate population estimates
    if df["Population_2024"].isna().any():
        raise ValueError("Missing population estimates.")

    if (df["Population_2024"] < 0).any():
        raise ValueError("Negative population estimates.")

    # Flag unavailable margins of error
    df.loc[
        df["Population_MOE"] < 0,
        "Population_MOE"
    ] = float("nan")

    # Retain relevant fields
    df = df[[
        "GEOID",
        "NAME",
        "Population_2024",
        "Population_MOE"
    ]]

    df = df.sort_values("GEOID").reset_index(drop=True)

    # Export processed data
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(output_file, index=False)

    # Print validation summary
    print("\nACS 2024 BLOCK GROUP POPULATION")
    print("-" * 50)

    print(f"Total block groups: {len(df):,}")

    print(
        f"Total estimated population: "
        f"{df['Population_2024'].sum():,}"
    )

    print(
        f"Populated block groups: "
        f"{(df['Population_2024'] > 0).sum():,}"
    )

    print(
        f"Unpopulated block groups: "
        f"{(df['Population_2024'] == 0).sum():,}"
    )

    print(
        f"Duplicate GEOIDs: "
        f"{df['GEOID'].duplicated().sum():,}"
    )

    print(
        f"Missing population estimates: "
        f"{df['Population_2024'].isna().sum():,}"
    )

    print(
        f"Missing margins of error: "
        f"{df['Population_MOE'].isna().sum():,}"
    )

    print("\nPopulation descriptive statistics:")
    print(df["Population_2024"].describe())

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print(f"\nOutput saved to: {output_file}")

    return df


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    prepare_acs_population(
        input_file=(
            project_dir
            / "data/raw/iowa_block_group_population_2024.json"
        ),
        output_file=(
            project_dir
            / "data/processed/iowa_block_group_population_2024.csv"
        )
    )