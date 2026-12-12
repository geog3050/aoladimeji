
"""
ChargeIQ: Central project configuration.

Stores file paths, study area settings,
coordinate systems, and analytical parameters.
"""

from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
NETWORK_DIR = DATA_DIR / "networks"

OUTPUT_DIR = PROJECT_DIR / "outputs"
MAP_DIR = OUTPUT_DIR / "maps"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"


# ==================================================
# 2. STUDY AREA
# ==================================================

STATE_NAME = "Iowa"
STATE_FIPS = "19"

STUDY_CITIES = [
    "Iowa City",
    "Coralville",
    "North Liberty",
    "Tiffin",
    "University Heights"
]

STUDY_AREA_NAME = "Greater Iowa City Area"


# ==================================================
# 3. COORDINATE SYSTEMS
# ==================================================

GEOGRAPHIC_CRS = "EPSG:4326"

# NAD83 / UTM Zone 15N
PROJECTED_CRS = "EPSG:26915"

# NAD83 / Conus Albers: statewide equal-area analysis
STATEWIDE_CRS = "EPSG:5070"


# ==================================================
# 4. EXISTING INPUT DATA
# ==================================================

CITY_POPULATION_FILE = (
    RAW_DIR / "iowa_city_population_2024.csv"
)

MUNICIPAL_BOUNDARY_FILE = (
    RAW_DIR / "tl_2024_19_place.zip"
)


# Raw Census and ACS population inputs
CENSUS_BLOCK_FILE = RAW_DIR / "tl_2020_19_tabblock20.zip"
BLOCK_GROUP_2020_FILE = RAW_DIR / "tl_2020_19_bg.zip"
BLOCK_GROUP_2024_FILE = RAW_DIR / "tl_2024_19_bg.zip"
ACS_RAW_FILE = RAW_DIR / "iowa_block_group_population_2024.json"

# Statewide population preparation outputs
ACS_POPULATION_FILE = PROCESSED_DIR / "iowa_block_group_population_2024.csv"
BLOCK_BOUNDARY_VALIDATION_FILE = TABLE_DIR / "block_group_boundary_validation.csv"
BLOCK_POPULATION_FILE = PROCESSED_DIR / "iowa_block_population_2024.gpkg"

STATEWIDE_DEMAND_FILE = (
    PROCESSED_DIR
    / "iowa_residential_demand_2024.gpkg"
)


# ==================================================
# 5. STUDY AREA OUTPUT FILES
# ==================================================

STUDY_BOUNDARY_FILE = (
    PROCESSED_DIR / "study_area_cities.gpkg"
)

STUDY_BUFFER_FILE = (
    PROCESSED_DIR / "study_area_buffer.gpkg"
)

STUDY_DEMAND_FILE = (
    PROCESSED_DIR / "study_area_demand.gpkg"
)

REGIONAL_DEMAND_FILE = (
    PROCESSED_DIR / "regional_demand.gpkg"
)


# ==================================================
# 6. CHARGING STATION SETTINGS
# ==================================================

STATION_ACCESS = "public"
STATION_STATUS = "E"
MIN_LEVEL2_PORTS = 1


# ==================================================
# 7. ROAD NETWORK SETTINGS
# ==================================================

NETWORK_TYPE = "drive"
NETWORK_DIRECTED = True
DISTANCE_WEIGHT = "length"

# Initial surrounding buffer in meters
BUFFER_M = 10000


# ==================================================
# 8. ACCESSIBILITY PARAMETERS
# ==================================================

# Initial thresholds in meters
ACCESSIBILITY_THRESHOLDS_M = [
    3000,
    5000,
    10000
]

# Initial 2SFCA catchment radius
CAPACITY_RADIUS_M = 5000


# ==================================================
# 9. LOCATION OPTIMIZATION PARAMETERS
# ==================================================

# Initial maximal coverage radius
OPTIMIZATION_RADIUS_M = 5000

# Initial minimum candidate spacing
CANDIDATE_SPACING_M = 500

# Number of additional stations across study area
STATION_SCENARIOS = [0, 1, 2, 3]


# ==================================================
# 10. VALIDATION SETTINGS
# ==================================================

RANDOM_SEED = 42
VALIDATION_SAMPLE_SIZE = 30
POPULATION_TOLERANCE = 0.000001


# ==================================================
# 11. VISUALIZATION SETTINGS
# ==================================================

MAP_DPI = 300

# ==================================================
# EV charging station datasets
# ==================================================
STATION_FILE = RAW_DIR / "iowa_ev_charging_stations.csv"

STUDY_STATION_FILE = PROCESSED_DIR / "study_area_stations.gpkg"

REGIONAL_STATION_FILE = PROCESSED_DIR / "regional_stations.gpkg"

STATION_SUMMARY_FILE = TABLE_DIR / "charging_station_summary.csv"

# Driving network datasets
NETWORK_FILE = NETWORK_DIR / "driving_network.graphml"

NETWORK_NODES_FILE = PROCESSED_DIR / "network_nodes.gpkg"

NETWORK_EDGES_FILE = PROCESSED_DIR / "network_edges.gpkg"

NETWORK_SUMMARY_FILE = TABLE_DIR / "network_summary.csv"

NETWORK_CONNECTIVITY_FILE = TABLE_DIR / "network_connectivity.csv"

# Network download settings
NETWORK_SIMPLIFY = True
NETWORK_RETAIN_ALL = True
NETWORK_FORCE_DOWNLOAD = False

# Network snapping datasets
SNAPPED_STUDY_DEMAND_FILE = PROCESSED_DIR / "snapped_study_demand.gpkg"

SNAPPED_REGIONAL_DEMAND_FILE = PROCESSED_DIR / "snapped_regional_demand.gpkg"

SNAPPED_STUDY_STATION_FILE = PROCESSED_DIR / "snapped_study_stations.gpkg"

SNAPPED_REGIONAL_STATION_FILE = PROCESSED_DIR / "snapped_regional_stations.gpkg"

SNAPPING_SUMMARY_FILE = TABLE_DIR / "network_snapping_summary.csv"

SNAPPING_DIAGNOSTICS_FILE = TABLE_DIR / "network_snapping_diagnostics.csv"

# Snapping diagnostic thresholds in meters
SNAP_DISTANCE_THRESHOLDS_M = [100, 250, 500, 1000]

# Driving network and snapping maps
NETWORK_MAP_FILE = MAP_DIR / "driving_network.png"

SNAPPING_MAP_FILE = MAP_DIR / "network_snapping.png"

# Existing charging accessibility outputs
ACCESSIBILITY_FILE = PROCESSED_DIR / "existing_accessibility.gpkg"

ACCESSIBILITY_SUMMARY_FILE = TABLE_DIR / "existing_accessibility_summary.csv"

COVERAGE_SUMMARY_FILE = TABLE_DIR / "population_coverage.csv"

# Accessibility threshold sensitivity parameters
THRESHOLD_STEP_M = 500
THRESHOLD_MAX_M = 10000

# Accessibility diagnostic tables
THRESHOLD_SENSITIVITY_FILE = (
    TABLE_DIR / "threshold_sensitivity.csv"
)

WEIGHTED_PERCENTILES_FILE = (
    TABLE_DIR / "weighted_distance_percentiles.csv"
)

# Accessibility diagnostic figures
COVERAGE_CURVE_FILE = (
    FIGURE_DIR / "population_coverage_curves.png"
)

DISTANCE_DISTRIBUTION_FILE = (
    FIGURE_DIR / "distance_distribution.png"
)
# Primary accessibility mapping threshold
PRIMARY_ACCESSIBILITY_THRESHOLD_M = 5000

# Accessibility map outputs
NEAREST_DISTANCE_MAP_FILE = (
    MAP_DIR / "nearest_station_distance.png"
)

POPULATION_COVERAGE_MAP_FILE = (
    MAP_DIR / "population_coverage_5km.png"
)

UNDERSERVED_POPULATION_MAP_FILE = (
    MAP_DIR / "underserved_population.png"
)

# Capacity accessibility sensitivity analysis
CAPACITY_SENSITIVITY_RADII_M = [3000, 5000]

# Capacity accessibility spatial outputs
CAPACITY_ACCESSIBILITY_FILE = (
    PROCESSED_DIR / "capacity_accessibility.gpkg"
)

STATION_SUPPLY_DEMAND_FILE = (
    PROCESSED_DIR / "station_supply_demand.gpkg"
)

# Capacity accessibility tables
CAPACITY_SUMMARY_FILE = (
    TABLE_DIR / "capacity_accessibility_summary.csv"
)

STATION_SUPPLY_DEMAND_TABLE = (
    TABLE_DIR / "station_supply_demand.csv"
)

CAPACITY_SENSITIVITY_FILE = (
    TABLE_DIR / "capacity_sensitivity.csv"
)

# Capacity accessibility maps
CAPACITY_MAP_FILE = (
    MAP_DIR / "capacity_accessibility.png"
)

STATION_SUPPLY_DEMAND_MAP_FILE = (
    MAP_DIR / "station_supply_demand.png"
)

# Capacity accessibility figures
MUNICIPAL_CAPACITY_FIGURE_FILE = (
    FIGURE_DIR / "municipal_capacity_comparison.png"
)

DISTANCE_CAPACITY_FIGURE_FILE = (
    FIGURE_DIR / "distance_capacity_comparison.png"
)

# Minimum separation from existing charging stations
MIN_EXISTING_STATION_SEPARATION_M = 500

# Candidate location outputs
CANDIDATE_FILE = (
    PROCESSED_DIR / "candidate_locations.gpkg"
)

CANDIDATE_SUMMARY_FILE = (
    TABLE_DIR / "candidate_summary.csv"
)

CANDIDATE_SCREENING_FILE = (
    TABLE_DIR / "candidate_screening.csv"
)

# Candidate location map
CANDIDATE_MAP_FILE = (
    MAP_DIR / "candidate_locations.png"
)

# Candidate network distance outputs
CANDIDATE_DISTANCE_FILE = (
    PROCESSED_DIR / "candidate_network_distances.npz"
)

CANDIDATE_COVERAGE_FILE = (
    TABLE_DIR / "candidate_coverage_summary.csv"
)

CANDIDATE_UPPER_BOUND_FILE = (
    TABLE_DIR / "candidate_coverage_upper_bound.csv"
)

CANDIDATE_DISTANCE_DIAGNOSTICS_FILE = (
    TABLE_DIR / "candidate_distance_diagnostics.csv"
)

# Optimization coverage thresholds
OPTIMIZATION_THRESHOLDS_M = [3000, 5000]

# Greedy location optimization outputs
SELECTED_CANDIDATES_FILE = (
    PROCESSED_DIR / "selected_candidates.gpkg"
)

SCENARIO_ACCESSIBILITY_FILE = (
    PROCESSED_DIR / "scenario_accessibility.gpkg"
)

OPTIMIZATION_SELECTION_FILE = (
    TABLE_DIR / "optimization_selected_stations.csv"
)

OPTIMIZATION_SCENARIO_FILE = (
    TABLE_DIR / "optimization_scenarios.csv"
)

MUNICIPAL_SCENARIO_FILE = (
    TABLE_DIR / "municipal_optimization_scenarios.csv"
)
# Optimization visualization outputs

OPTIMIZED_STATIONS_MAP_FILE = (
    MAP_DIR / "optimized_station_locations.png"
)

COVERAGE_EXPANSION_MAP_FILE = (
    MAP_DIR / "coverage_expansion_scenarios.png"
)

OPTIMIZATION_THRESHOLD_MAP_FILE = (
    MAP_DIR / "optimization_threshold_comparison.png"
)

COVERAGE_IMPROVEMENT_FIGURE_FILE = (
    FIGURE_DIR / "population_coverage_improvement.png"
)

MUNICIPAL_IMPROVEMENT_FIGURE_FILE = (
    FIGURE_DIR / "municipal_accessibility_improvement.png"
)

# Final scenario evaluation outputs

CROSS_THRESHOLD_SCENARIO_FILE = (
    TABLE_DIR / "cross_threshold_scenarios.csv"
)

CROSS_THRESHOLD_MUNICIPAL_FILE = (
    TABLE_DIR / "cross_threshold_municipal.csv"
)

CROSS_THRESHOLD_FIGURE_FILE = (
    FIGURE_DIR / "cross_threshold_comparison.png"
)

WEIGHTED_DISTANCE_IMPROVEMENT_FILE = (
    FIGURE_DIR / "weighted_distance_improvement.png"
)
# Network distance validation outputs

NETWORK_VALIDATION_FILE = (
    PROCESSED_DIR / "network_distance_validation.gpkg"
)

DISTANCE_VALIDATION_SUMMARY_FILE = (
    TABLE_DIR / "distance_validation_summary.csv"
)

COVERAGE_VALIDATION_FILE = (
    TABLE_DIR / "coverage_validation.csv"
)

ROUTING_VALIDATION_FILE = (
    TABLE_DIR / "independent_routing_validation.csv"
)

NETWORK_VALIDATION_FIGURE_FILE = (
    FIGURE_DIR / "network_distance_validation.png"
)
# Exact optimization validation

EXACT_SOLVER_TIME_LIMIT_S = 300

OPTIMIZATION_VALIDATION_FILE = (
    TABLE_DIR / "optimization_validation.csv"
)

EXACT_SELECTED_CANDIDATES_FILE = (
    PROCESSED_DIR / "exact_selected_candidates.gpkg"
)

EXACT_CROSS_THRESHOLD_FILE = (
    TABLE_DIR / "exact_cross_threshold_comparison.csv"
)
# Candidate spacing sensitivity

CANDIDATE_SPACING_VALUES_M = [
    250,
    500,
    1000
]

CANDIDATE_SENSITIVITY_DIR = (
    PROCESSED_DIR / "candidate_sensitivity"
)

CANDIDATE_SENSITIVITY_SUMMARY_FILE = (
    TABLE_DIR / "candidate_spacing_summary.csv"
)

CANDIDATE_SENSITIVITY_COMPARISON_FILE = (
    TABLE_DIR / "candidate_spacing_comparison.csv"
)

CANDIDATE_SENSITIVITY_SELECTED_FILE = (
    PROCESSED_DIR / "candidate_spacing_selected.gpkg"
)
# Final methodological validation

BOUNDARY_CLEARANCE_MARGIN_M = 100

TIEBREAK_COMPARISON_FILE = (
    TABLE_DIR / "tiebreak_comparison.csv"
)

TIEBREAK_SELECTION_FILE = (
    TABLE_DIR / "tiebreak_selection.csv"
)

TIEBREAK_LOCATIONS_FILE = (
    PROCESSED_DIR / "distance_tiebreak_candidates.gpkg"
)

TIEBREAK_CROSS_THRESHOLD_FILE = (
    TABLE_DIR / "tiebreak_cross_threshold.csv"
)

BOUNDARY_DIAGNOSTICS_FILE = (
    PROCESSED_DIR / "network_boundary_diagnostics.gpkg"
)

BOUNDARY_SUMMARY_FILE = (
    TABLE_DIR / "network_boundary_summary.csv"
)
# Optimization tie-breaking settings

OPTIMIZATION_TIE_BREAK = "distance"

REFERENCE_TIE_BREAK = "candidate_id"