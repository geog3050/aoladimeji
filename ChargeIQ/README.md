# ChargeIQ: Population-Weighted EV Charging Accessibility and Location Optimization

## 1. Project Overview

ChargeIQ is an automated Python GIS workflow for evaluating accessibility to public Level 2 electric vehicle (EV) charging stations and identifying potential locations for additional charging infrastructure.

The study area comprises Iowa City, Coralville, North Liberty, Tiffin and University Heights in Johnson County, Iowa.

The project has three objectives:

1. Evaluate existing population-weighted accessibility to public Level 2 charging stations using road-network distances, population coverage and charging-port availability.
2. Identify potential charging station locations that maximize residential population coverage.
3. Evaluate accessibility improvements resulting from the addition of one, two or three charging stations.

## 2. Data Sources

The project uses publicly available demographic, geographic, transportation and charging infrastructure datasets.

| Dataset | Source | Year | Required Filename |
|---|---|---|---|
| Census block boundaries and population | U.S. Census Bureau | 2020 | `tl_2020_19_tabblock20.zip` |
| Census block group boundaries | TIGER/Line | 2020 | `tl_2020_19_bg.zip` |
| Census block group boundaries | TIGER/Line | 2024 | `tl_2024_19_bg.zip` |
| Municipal boundaries | TIGER/Line | 2024 | `tl_2024_19_place.zip` |
| Block group population estimates | ACS B01003 | 2020–2024 | `iowa_block_group_population_2024.json` |
| Municipal population estimates | Census Population Estimates Program | 2024 | `iowa_city_population_2024.csv` |
| EV charging infrastructure | Alternative Fuels Data Center | December 11, 2026 | `iowa_ev_charging_stations.csv` |
| Driving road network | OpenStreetMap via OSMnx | December 11, 2026 | `driving_network.graphml` |
| Snapshot dates are based on the creation timestamps of the project input files
### Data Download Sources

- 2020 Iowa Census blocks: https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_19_tabblock20.zip
- 2020 Iowa block groups: https://www2.census.gov/geo/tiger/TIGER2020/BG/tl_2020_19_bg.zip
- 2024 Iowa block groups: https://www2.census.gov/geo/tiger/TIGER2024/BG/tl_2024_19_bg.zip
- 2024 Iowa municipal boundaries: https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_19_place.zip
- ACS population estimates: https://data.census.gov/table/ACSDT5Y2024.B01003
- Census API: https://api.census.gov/data/2024/acs/acs5
- 2024 Iowa municipal population estimates: https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/cities/totals/sub-est2024_19.csv
- EV charging infrastructure: https://afdc.energy.gov/data_download
- OpenStreetMap: https://www.openstreetmap.org/

The ACS dataset contains total population estimates (`B01003_001E`) and margins of error (`B01003_001M`) for Iowa block groups.

Charging infrastructure records are filtered to retain operational, publicly accessible stations with at least one Level 2 charging port.

The original input datasets and cached driving network are to be provided separately in the designated GISIL drive student folder because of GitHub file-size restrictions. These snapshots should be used to reproduce the reported results.
### Data Availability

### Data Availability

### Data Availability

All eight required input files are stored on the University of Iowa GISIL shared drive.

**Location within GISIL:**

`2026_Fall/SEES-3050/STUDENT/aoladimeji/ChargeIQ/data`

The directory contains:

- `raw/`: Seven original input datasets.
- `networks/`: Saved OpenStreetMap driving network.

To reproduce the analysis, copy both subfolders into the local ChargeIQ project's `data/` directory before running `main.py`.

Large input datasets are excluded from GitHub. Processed datasets, maps, figures, and tables are generated automatically during execution.

## 3. Project Structure

```text
ChargeIQ/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
├── data/
│   ├── raw/
│   ├── processed/
│   └── networks/
└── outputs/
    ├── maps/
    ├── figures/
    └── tables/
```

- `main.py`: Executes the complete analytical workflow.
- `config.py`: Centralizes file paths, study area settings and analytical parameters.
- `src/`: Contains reusable analytical and visualization modules.
- `data/raw/`: Stores original input datasets.
- `data/processed/`: Stores intermediate and final spatial datasets.
- `data/networks/`: Stores the cached driving network.
- `outputs/`: Stores generated maps, figures and analytical tables.
- `requirements.txt`: Lists version-pinned Python dependencies.
- `.gitignore`: Excludes large datasets, generated outputs and temporary files from version control.

All project paths are defined relative to the project directory.

## 4. Analytical Workflow

The complete workflow is executed through `main.py` in the following sequence.

| Stage | Method | Principal Output |
|---|---|---|
| Population preparation | Proportional allocation of 2024 ACS block group population estimates using 2020 Census block population shares | Residential demand points |
| Study area preparation | Municipal boundary selection, spatial joins and 10 km regional buffering | Study area and regional demand datasets |
| Charging station preparation | Attribute filtering and spatial selection | Public Level 2 charging stations and port counts |
| Road network preparation | OSMnx network acquisition, projection and connectivity assessment | Directed driving network |
| Network snapping | Nearest-node assignment | Network-linked demand points and charging stations |
| Existing accessibility | Reverse multi-source Dijkstra shortest-path analysis | Nearest-station distances and population coverage |
| Capacity accessibility | Network-based Two-Step Floating Catchment Area (2SFCA) analysis | Potential charging ports per 1,000 residents |
| Candidate generation | Network-node screening and spatial thinning | Potential charging station locations |
| Distance matrix | Candidate-to-demand shortest-path calculations | Precomputed network-distance matrix |
| Location optimization | Greedy Maximal Covering Location Problem (MCLP) | Selected additional charging station locations |
| Scenario evaluation | Baseline and one-, two- and three-station expansion comparisons | Population coverage and distance improvements |
| Validation | Routing verification, exact optimization, sensitivity analysis and boundary diagnostics | Validation tables and figures |

Residential population represents potential charging demand. Network distances are weighted by residential population to account for differences in population distribution.

The optimization maximizes additional population coverage within 3 km and 5 km network-distance thresholds. Candidates providing equivalent coverage are compared using population-weighted mean network distance.

## 5. Code Documentation

The analytical workflow is divided into 26 reusable Python modules located in `src/`.

| Python Module | Purpose |
|---|---|
| `acs_preparation.py` | Extracts, formats and validates ACS block group population estimates. |
| `population_allocation.py` | Checks geographic compatibility, evaluates boundary overlap and allocates population estimates to Census blocks. |
| `demand_preparation.py` | Converts populated Census blocks into residential demand points using Census internal-point coordinates. |
| `study_area.py` | Selects study municipalities, prepares boundaries and creates the regional buffer. |
| `study_demand.py` | Extracts study area and regional residential demand and summarizes municipal population. |
| `study_maps.py` | Maps residential demand and study area boundaries. |
| `station_preparation.py` | Filters charging station records and summarizes station and port availability. |
| `station_maps.py` | Maps existing charging infrastructure. |
| `network_preparation.py` | Downloads or loads the driving network, projects it and evaluates network connectivity. |
| `network_snapping.py` | Snaps demand points and charging stations to network nodes and evaluates snapping distances. |
| `network_maps.py` | Visualizes the driving network and network snapping results. |
| `accessibility.py` | Calculates nearest-station network distances, weighted mean distances and population coverage. |
| `accessibility_diagnostics.py` | Evaluates distance distributions, weighted percentiles and accessibility thresholds. |
| `accessibility_maps.py` | Maps existing accessibility, population coverage and underserved locations. |
| `capacity_accessibility.py` | Calculates network-based 2SFCA accessibility using Level 2 charging-port supply and residential demand. |
| `capacity_maps.py` | Visualizes capacity-based accessibility and charging supply-to-demand relationships. |
| `candidate_preparation.py` | Generates and screens potential charging station locations using network nodes and spatial separation criteria. |
| `candidate_maps.py` | Maps potential charging station locations. |
| `candidate_distances.py` | Computes, validates and stores the candidate-to-demand network-distance matrix. |
| `optimization.py` | Implements greedy MCLP and calculates infrastructure expansion outcomes. |
| `optimization_maps.py` | Visualizes optimized locations and accessibility improvements. |
| `scenario_evaluation.py` | Compares optimization scenarios across accessibility thresholds. |
| `network_validation.py` | Compares network and Euclidean distances and verifies shortest-path calculations. |
| `optimization_validation.py` | Compares greedy optimization results with exact mixed-integer linear programming solutions. |
| `candidate_sensitivity.py` | Evaluates optimization sensitivity to alternative candidate spacing values. |
| `final_validation.py` | Evaluates optimization tie-breaking methods and potential network boundary effects. |

### Key Reusable Functions

| Function | Purpose |
|---|---|
| `prepare_acs_population()` | Prepares ACS population estimates. |
| `allocate_block_population()` | Allocates population estimates to Census blocks. |
| `create_demand_points()` | Generates residential demand points. |
| `nearest_station_distance()` | Calculates shortest network distances to existing charging stations. |
| `coverage_by_threshold()` | Calculates population coverage within specified distances. |
| `prepare_candidate_locations()` | Generates screened candidate locations. |
| `compute_candidate_distances()` | Calculates candidate-to-demand network distances. |
| `greedy_mclp()` | Selects additional stations that maximize population coverage. |
| `exact_mclp()` | Solves the coverage optimization problem using mixed-integer linear programming. |
| `evaluate_cross_thresholds()` | Evaluates selected locations across multiple accessibility thresholds. |
| `verify_shortest_paths()` | Verifies network-distance calculations using forward shortest-path routing. |

## 6. Configuration Parameters

The principal analytical settings are defined in `config.py`.

| Parameter | Setting |
|---|---|
| Geographic CRS | EPSG:4326 |
| Statewide population processing CRS | EPSG:5070 |
| Study area projected CRS | EPSG:26915 |
| Regional buffer | 10 km |
| Road network | Directed driving network |
| Network edge weight | Road-segment length |
| Accessibility thresholds | 3, 5 and 10 km |
| Capacity analysis thresholds | 3 and 5 km |
| Optimization thresholds | 3 and 5 km |
| Reference candidate spacing | 500 m |
| Minimum separation from existing stations | 500 m |
| Candidate spacing sensitivity | 250, 500 and 1,000 m |
| Additional station scenarios | 0, 1, 2 and 3 |
| Optimization tie-breaking | Population-weighted mean distance |
| Random seed | 42 |
| Routing validation sample size | 30 |
| Exact optimization time limit | 300 seconds |
| Network boundary clearance margin | 100 m |
| Map resolution | 300 DPI |

The accessibility thresholds are informed by the empirical population-weighted network-distance distribution. The baseline 75th and 95th percentiles are approximately 2.80 km and 5.28 km, respectively.

## 7. Software Requirements

The project was developed using **Python 3.12.16**.

The principal Python libraries are:

| Library | Version | Application |
|---|---|---|
| pandas | 3.1.2 | Tabular data processing |
| GeoPandas | 1.2.1 | Spatial data processing |
| NumPy | 2.5.5 | Numerical calculations |
| OSMnx | 2.2.0 | Road network acquisition |
| NetworkX | 3.7 | Network analysis and shortest-path routing |
| SciPy | 1.18.1 | Spatial indexing and exact optimization |
| Shapely | 2.2.0 | Geometric operations |
| PyProj | 3.8.0 | Coordinate transformations |
| Matplotlib | 3.11.2 | Maps and statistical figures |
| Pyogrio | 0.13.0 | Geospatial file input and output |
| PyArrow | 26.0.1 | Data input and output support |

The complete list of version-pinned packages and supporting dependencies is provided in `requirements.txt`.

## 8. Installation and Execution

### Step 1: Obtain the Project

Clone or download the GitHub repository and navigate to the ChargeIQ project directory.

### Step 2: Create a Python Environment

```bash
python3.12 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Prepare Input Data

Create the `data/raw/` and `data/networks/` directories if they do not already exist.

Place the seven original input files in `data/raw/` using the filenames specified in Section 2. The Census shapefiles should remain in their ZIP archives.

Place the cached driving network in:

```text
data/networks/driving_network.graphml
```

The cached network preserves the road network used in the original analysis. If it is unavailable, the workflow can download a new network from OpenStreetMap. Internet access is required for network downloading, and updated network data may produce different results.

### Step 5: Review Configuration

Review `config.py` to confirm the input paths, study municipalities and analytical parameters.

No changes are required when reproducing the original analysis using the supplied datasets.

### Step 6: Run the Complete Workflow

From the ChargeIQ project directory, execute:

```bash
python main.py
```

The script performs the complete analysis from population preparation to final methodological validation. Processing summaries and validation results are displayed in the terminal.

Intermediate datasets, maps, figures and analytical tables are saved in their respective project directories.

## 9. Generated Outputs

The workflow generates 13 maps, nine statistical figures and 36 CSV tables, together with intermediate and final spatial datasets.

Selected principal outputs include:

| Output File | Description |
|---|---|
| `outputs/maps/residential_demand.png` | Residential population distribution |
| `outputs/maps/charging_stations.png` | Existing charging infrastructure |
| `outputs/maps/driving_network.png` | Driving road network |
| `outputs/maps/nearest_station_distance.png` | Existing network accessibility |
| `outputs/maps/capacity_accessibility.png` | Capacity-based accessibility |
| `outputs/maps/candidate_locations.png` | Potential charging station locations |
| `outputs/maps/optimized_station_locations.png` | Selected charging station locations |
| `outputs/maps/coverage_expansion_scenarios.png` | Infrastructure expansion scenarios |
| `outputs/figures/population_coverage_curves.png` | Population coverage across distance thresholds |
| `outputs/figures/weighted_distance_improvement.png` | Weighted network-distance improvements |
| `outputs/tables/existing_accessibility_summary.csv` | Baseline accessibility statistics |
| `outputs/tables/capacity_accessibility_summary.csv` | Capacity-based accessibility statistics |
| `outputs/tables/optimization_scenarios.csv` | Regional optimization results |
| `outputs/tables/municipal_optimization_scenarios.csv` | Municipal accessibility improvements |
| `outputs/tables/optimization_selected_stations.csv` | Selected candidate locations |
| `outputs/tables/optimization_validation.csv` | Greedy and exact optimization comparisons |
| `outputs/tables/candidate_spacing_comparison.csv` | Candidate spacing sensitivity results |
| `outputs/tables/network_boundary_summary.csv` | Network boundary diagnostics |

Maps and figures are exported in PNG and PDF formats. Spatial datasets are primarily stored in GeoPackage format, while the candidate-to-demand distance matrix is stored in compressed NumPy format.

## 10. Validation and Reproducibility

The workflow incorporates automated checks for required attributes, coordinate reference systems, duplicate identifiers, missing values, geographic compatibility, population conservation, network connectivity and distance-matrix consistency.

The following methodological tests were conducted:

| Validation Test | Result |
|---|---|
| Population allocation | Allocated population totals preserved within the numerical tolerance. |
| Routing verification | All 30 sampled forward shortest-path calculations matched the primary routing results. |
| Exact optimization | Greedy population coverage matched the exact optimal coverage in all six reference expansion scenarios. |
| Candidate spacing sensitivity | The 500 m reference spacing produced similar coverage to the finer 250 m spacing with fewer candidates. |
| Optimization tie-breaking | Distance-based tie-breaking improved secondary accessibility outcomes while preserving coverage in the tested scenarios. |
| Network boundary assessment | No study-area demand points were flagged for potential boundary effects on existing nearest-station distances under the adopted criterion. |

Fixed random seeds, centralized configuration, reusable functions and version-pinned dependencies support reproducibility.

The original datasets are kept separate from generated outputs and are not modified during processing. Large datasets, cached networks and generated outputs are excluded from GitHub using `.gitignore`.

## 11. Limitations

- Residential population represents potential charging demand rather than actual EV ownership or charging behavior.
- Population allocation assumes that relative population distribution within block groups remains consistent with the 2020 Census.
- Census internal points and network snapping introduce spatial approximations.
- Network accessibility is measured using distance rather than travel time or traffic congestion.
- Charging infrastructure and road network data represent specific snapshots.
- Capacity-based accessibility measures potential supply relative to residential demand rather than observed charging utilization.
- Candidate locations do not account for land ownership, zoning, construction costs or electrical grid capacity.
- The analysis focuses on public Level 2 charging infrastructure rather than highway-oriented fast charging.

Selected charging station locations represent preliminary planning alternatives requiring further site-specific feasibility assessments.

## 12. References

Boeing, G. (2017). OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks. *Computers, Environment and Urban Systems, 65*, 126–139. https://doi.org/10.1016/j.compenvurbsys.2017.05.004

Church, R., & ReVelle, C. (1974). The maximal covering location problem. *Papers of the Regional Science Association, 32*, 101–118. https://doi.org/10.1111/j.1435-5597.1974.tb00902.x

Luo, W., & Wang, F. (2003). Measures of spatial accessibility to health care in a GIS environment: Synthesis and a case study in the Chicago region. *Environment and Planning B: Planning and Design, 30*(6), 865–884. https://doi.org/10.1068/b29120

Road network data © OpenStreetMap contributors. https://www.openstreetmap.org/copyright

## Author

**Akinwale Oladimeji**

PhD Student, School of Earth, Environment, and Sustainability  
University of Iowa

Individual course project for SEES:3050 Geospatial Programming.