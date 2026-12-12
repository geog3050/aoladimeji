from src.acs_preparation import prepare_acs_population
from src.population_allocation import (
    check_population_compatibility,
    check_boundary_compatibility,
    allocate_block_population
)
from src.demand_preparation import create_demand_points
from src.final_validation import run_final_validation
from src.candidate_sensitivity import (
    run_candidate_spacing_sensitivity
)
from src.optimization_validation import run_optimization_validation
from src.network_validation import run_network_validation
from src.scenario_evaluation import run_scenario_evaluation
from src.optimization_maps import (
    create_optimization_visualizations
)
from src.optimization import run_location_optimization
from src.candidate_distances import (
    prepare_candidate_distances
)
from src.candidate_maps import plot_candidate_locations
from src.candidate_preparation import (
    prepare_candidate_locations
)
from src.capacity_maps import create_capacity_visualizations
from src.capacity_accessibility import (
    analyze_capacity_accessibility
)
from src.accessibility_maps import create_accessibility_maps
from src.accessibility_diagnostics import (
    analyze_accessibility_diagnostics
)
from src.accessibility import analyze_existing_accessibility
from src.network_maps import (
    plot_driving_network,
    plot_snapping_diagnostics
)
from src.network_snapping import prepare_network_snapping
from src.network_preparation import prepare_driving_network
from src.station_maps import plot_charging_stations
from src.station_preparation import prepare_stations
from src.study_maps import plot_study_demand
import config
from src.study_area import prepare_study_area
from src.study_demand import prepare_study_demand


def main():

    print("ChargeIQ: EV Charging Accessibility Analysis")

    # Stage A: Rebuild statewide population inputs from raw data
    prepare_acs_population(
        input_file=config.ACS_RAW_FILE,
        output_file=config.ACS_POPULATION_FILE
    )

    compatibility = check_population_compatibility(
        block_file=config.CENSUS_BLOCK_FILE,
        acs_file=config.ACS_POPULATION_FILE
    )
    if not (compatibility["_merge"] == "both").all():
        raise ValueError("Unmatched Census and ACS block groups.")
    if ((compatibility["Population_2020"] == 0)
            & (compatibility["Population_2024"] > 0)).any():
        raise ValueError("Positive ACS population with zero baseline.")

    check_boundary_compatibility(
        boundary_2020_file=config.BLOCK_GROUP_2020_FILE,
        boundary_2024_file=config.BLOCK_GROUP_2024_FILE,
        output_file=config.BLOCK_BOUNDARY_VALIDATION_FILE,
        target_crs=config.STATEWIDE_CRS
    )

    allocate_block_population(
        block_file=config.CENSUS_BLOCK_FILE,
        acs_file=config.ACS_POPULATION_FILE,
        boundary_validation_file=config.BLOCK_BOUNDARY_VALIDATION_FILE,
        output_file=config.BLOCK_POPULATION_FILE,
        target_crs=config.STATEWIDE_CRS
    )

    demand = create_demand_points(
        population_file=config.BLOCK_POPULATION_FILE,
        original_block_file=config.CENSUS_BLOCK_FILE,
        output_file=config.STATEWIDE_DEMAND_FILE,
        target_crs=config.STATEWIDE_CRS
    )
    if not demand["Inside_Block"].all():
        raise ValueError("Residential demand points outside their Census blocks.")
    del demand

    # Stage B: Study area accessibility and optimization
    # Step 1: Prepare study area
    cities, buffer = prepare_study_area(
        boundary_file=config.MUNICIPAL_BOUNDARY_FILE,
        population_file=config.CITY_POPULATION_FILE,
        city_names=config.STUDY_CITIES,
        target_crs=config.PROJECTED_CRS,
        buffer_m=config.BUFFER_M,
        boundary_output=config.STUDY_BOUNDARY_FILE,
        buffer_output=config.STUDY_BUFFER_FILE,
        table_output=config.TABLE_DIR / "study_area_characteristics.csv"
    )

    # Step 2: Prepare residential demand
    study, regional = prepare_study_demand(
        demand_file=config.STATEWIDE_DEMAND_FILE,
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        study_output=config.STUDY_DEMAND_FILE,
        regional_output=config.REGIONAL_DEMAND_FILE,
        table_output=config.TABLE_DIR / "study_area_population.csv",
        target_crs=config.PROJECTED_CRS
    )
    # Step 3: Map residential demand
    plot_study_demand(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        demand_file=config.STUDY_DEMAND_FILE,
        output_file=config.MAP_DIR / "residential_demand.png"
    )
    # Step 4: Prepare EV charging stations
    study_stations, regional_stations = prepare_stations(
        station_file=config.STATION_FILE,
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        study_output=config.STUDY_STATION_FILE,
        regional_output=config.REGIONAL_STATION_FILE,
        table_output=config.STATION_SUMMARY_FILE,
        target_crs=config.PROJECTED_CRS,
        access=config.STATION_ACCESS,
        status=config.STATION_STATUS,
        min_ports=config.MIN_LEVEL2_PORTS
    )

    # Step 5: Map existing charging infrastructure
    plot_charging_stations(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        demand_file=config.REGIONAL_DEMAND_FILE,
        study_station_file=config.STUDY_STATION_FILE,
        regional_station_file=config.REGIONAL_STATION_FILE,
        output_file=config.MAP_DIR / "charging_stations.png"
    )

    # Step 6: Prepare driving network
    G, nodes, edges = prepare_driving_network(
        buffer_file=config.STUDY_BUFFER_FILE,
        network_file=config.NETWORK_FILE,
        nodes_output=config.NETWORK_NODES_FILE,
        edges_output=config.NETWORK_EDGES_FILE,
        summary_output=config.NETWORK_SUMMARY_FILE,
        connectivity_output=config.NETWORK_CONNECTIVITY_FILE,
        target_crs=config.PROJECTED_CRS,
        network_type=config.NETWORK_TYPE,
        simplify=config.NETWORK_SIMPLIFY,
        retain_all=config.NETWORK_RETAIN_ALL,
        force_download=config.NETWORK_FORCE_DOWNLOAD
    )

    # Step 7: Snap demand and stations to driving network
    (
        snapped_study_demand,
        snapped_regional_demand,
        snapped_study_stations,
        snapped_regional_stations
    ) = prepare_network_snapping(
        G=G,
        study_demand_file=config.STUDY_DEMAND_FILE,
        regional_demand_file=config.REGIONAL_DEMAND_FILE,
        study_station_file=config.STUDY_STATION_FILE,
        regional_station_file=config.REGIONAL_STATION_FILE,
        study_demand_output=config.SNAPPED_STUDY_DEMAND_FILE,
        regional_demand_output=config.SNAPPED_REGIONAL_DEMAND_FILE,
        study_station_output=config.SNAPPED_STUDY_STATION_FILE,
        regional_station_output=config.SNAPPED_REGIONAL_STATION_FILE,
        summary_output=config.SNAPPING_SUMMARY_FILE,
        diagnostics_output=config.SNAPPING_DIAGNOSTICS_FILE,
        thresholds=config.SNAP_DISTANCE_THRESHOLDS_M
    )

    # Step 8: Visualize the driving network
    plot_driving_network(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        nodes_file=config.NETWORK_NODES_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        summary_file=config.NETWORK_SUMMARY_FILE,
        output_file=config.NETWORK_MAP_FILE,
        dpi=config.MAP_DPI
    )

    # Step 9: Visualize snapping diagnostics
    plot_snapping_diagnostics(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        study_demand_file=config.SNAPPED_STUDY_DEMAND_FILE,
        regional_demand_file=config.SNAPPED_REGIONAL_DEMAND_FILE,
        output_file=config.SNAPPING_MAP_FILE,
        dpi=config.MAP_DPI
    )

    # Step 10: Analyze existing charging accessibility
    accessibility, accessibility_summary, coverage = (
        analyze_existing_accessibility(
            G=G,
            study_demand_file=config.SNAPPED_STUDY_DEMAND_FILE,
            regional_station_file=config.SNAPPED_REGIONAL_STATION_FILE,
            accessibility_output=config.ACCESSIBILITY_FILE,
            summary_output=config.ACCESSIBILITY_SUMMARY_FILE,
            coverage_output=config.COVERAGE_SUMMARY_FILE,
            thresholds=config.ACCESSIBILITY_THRESHOLDS_M
        )
    )
    # Step 11: Evaluate accessibility thresholds
    threshold_table, percentile_table = (
        analyze_accessibility_diagnostics(
            accessibility_file=config.ACCESSIBILITY_FILE,
            threshold_output=config.THRESHOLD_SENSITIVITY_FILE,
            percentile_output=config.WEIGHTED_PERCENTILES_FILE,
            coverage_figure=config.COVERAGE_CURVE_FILE,
            distribution_figure=config.DISTANCE_DISTRIBUTION_FILE,
            reference_thresholds=config.ACCESSIBILITY_THRESHOLDS_M,
            step_m=config.THRESHOLD_STEP_M,
            maximum_m=config.THRESHOLD_MAX_M,
            dpi=config.MAP_DPI
        )
    )
    # Step 12: Generate accessibility maps
    create_accessibility_maps(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        distance_map=config.NEAREST_DISTANCE_MAP_FILE,
        coverage_map=config.POPULATION_COVERAGE_MAP_FILE,
        underserved_map=config.UNDERSERVED_POPULATION_MAP_FILE,
        threshold_m=config.PRIMARY_ACCESSIBILITY_THRESHOLD_M,
        dpi=config.MAP_DPI
    )
    # Step 13: Capacity-based accessibility
    (
        capacity_results,
        station_capacity,
        capacity_summary,
        capacity_sensitivity
    ) = analyze_capacity_accessibility(
        G=G,
        study_demand_file=config.SNAPPED_STUDY_DEMAND_FILE,
        regional_demand_file=config.SNAPPED_REGIONAL_DEMAND_FILE,
        regional_station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        capacity_output=config.CAPACITY_ACCESSIBILITY_FILE,
        station_output=config.STATION_SUPPLY_DEMAND_FILE,
        summary_output=config.CAPACITY_SUMMARY_FILE,
        station_table_output=config.STATION_SUPPLY_DEMAND_TABLE,
        sensitivity_output=config.CAPACITY_SENSITIVITY_FILE,
        primary_radius_m=config.CAPACITY_RADIUS_M,
        sensitivity_radii_m=config.CAPACITY_SENSITIVITY_RADII_M
    )
    # Step 14: Visualize capacity-based accessibility
    create_capacity_visualizations(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        capacity_file=config.CAPACITY_ACCESSIBILITY_FILE,
        station_file=config.STATION_SUPPLY_DEMAND_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        capacity_summary_file=config.CAPACITY_SUMMARY_FILE,
        distance_summary_file=config.ACCESSIBILITY_SUMMARY_FILE,
        sensitivity_file=config.CAPACITY_SENSITIVITY_FILE,
        capacity_map=config.CAPACITY_MAP_FILE,
        station_map=config.STATION_SUPPLY_DEMAND_MAP_FILE,
        municipal_figure=config.MUNICIPAL_CAPACITY_FIGURE_FILE,
        comparison_figure=config.DISTANCE_CAPACITY_FIGURE_FILE,
        primary_radius_m=config.CAPACITY_RADIUS_M,
        dpi=config.MAP_DPI
    )
    # Step 15: Generate candidate charging locations
    (
        candidates,
        candidate_summary,
        candidate_screening
    ) = prepare_candidate_locations(
        G=G,
        boundary_file=config.STUDY_BOUNDARY_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        candidate_output=config.CANDIDATE_FILE,
        summary_output=config.CANDIDATE_SUMMARY_FILE,
        screening_output=config.CANDIDATE_SCREENING_FILE,
        target_crs=config.PROJECTED_CRS,
        spacing_m=config.CANDIDATE_SPACING_M,
        station_separation_m=(
            config.MIN_EXISTING_STATION_SEPARATION_M
        ),
        random_seed=config.RANDOM_SEED
    )
    # Step 16: Visualize candidate charging locations
    plot_candidate_locations(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        candidate_file=config.CANDIDATE_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        output_file=config.CANDIDATE_MAP_FILE,
        threshold_m=config.OPTIMIZATION_RADIUS_M,
        spacing_m=config.CANDIDATE_SPACING_M,
        dpi=config.MAP_DPI
    )
    # Step 17: Precompute candidate network distances
    (
        candidate_distances,
        candidate_coverage,
        candidate_upper_bound,
        candidate_distance_diagnostics
    ) = prepare_candidate_distances(
        G=G,
        candidate_file=config.CANDIDATE_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        matrix_output=config.CANDIDATE_DISTANCE_FILE,
        candidate_summary_output=config.CANDIDATE_COVERAGE_FILE,
        upper_bound_output=config.CANDIDATE_UPPER_BOUND_FILE,
        diagnostics_output=(
            config.CANDIDATE_DISTANCE_DIAGNOSTICS_FILE
        ),
        thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        primary_radius_m=config.OPTIMIZATION_RADIUS_M,
        weight=config.DISTANCE_WEIGHT,
        validation_sample_size=config.VALIDATION_SAMPLE_SIZE,
        random_seed=config.RANDOM_SEED
    )
    # Step 18: Greedy charging station location optimization
    (
        selected_locations,
        optimization_selections,
        optimization_scenarios,
        municipal_scenarios,
        scenario_accessibility
    ) = run_location_optimization(
        candidate_file=config.CANDIDATE_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        matrix_file=config.CANDIDATE_DISTANCE_FILE,
        selected_output=config.SELECTED_CANDIDATES_FILE,
        selection_table_output=config.OPTIMIZATION_SELECTION_FILE,
        scenario_output=config.OPTIMIZATION_SCENARIO_FILE,
        municipal_output=config.MUNICIPAL_SCENARIO_FILE,
        demand_output=config.SCENARIO_ACCESSIBILITY_FILE,
        thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        station_scenarios=config.STATION_SCENARIOS,
        primary_radius_m=config.OPTIMIZATION_RADIUS_M,
        study_area_name=config.STUDY_AREA_NAME,
        tie_break=config.OPTIMIZATION_TIE_BREAK
    )
    # Step 19: Visualize optimization results
    create_optimization_visualizations(
        boundary_file=config.STUDY_BOUNDARY_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        selected_file=config.SELECTED_CANDIDATES_FILE,
        demand_file=config.SCENARIO_ACCESSIBILITY_FILE,
        edges_file=config.NETWORK_EDGES_FILE,
        scenario_file=config.OPTIMIZATION_SCENARIO_FILE,
        selection_file=config.OPTIMIZATION_SELECTION_FILE,
        municipal_file=config.MUNICIPAL_SCENARIO_FILE,
        optimized_map=config.OPTIMIZED_STATIONS_MAP_FILE,
        expansion_map=config.COVERAGE_EXPANSION_MAP_FILE,
        threshold_map=config.OPTIMIZATION_THRESHOLD_MAP_FILE,
        coverage_figure=config.COVERAGE_IMPROVEMENT_FIGURE_FILE,
        municipal_figure=config.MUNICIPAL_IMPROVEMENT_FIGURE_FILE,
        thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        primary_radius_m=config.OPTIMIZATION_RADIUS_M,
        study_area_name=config.STUDY_AREA_NAME,
        dpi=config.MAP_DPI
    )
    # Step 20: Final cross-threshold scenario evaluation
    (
        cross_threshold_scenarios,
        cross_threshold_municipal
    ) = run_scenario_evaluation(
        candidate_file=config.CANDIDATE_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        matrix_file=config.CANDIDATE_DISTANCE_FILE,
        selection_file=config.OPTIMIZATION_SELECTION_FILE,
        original_scenario_file=config.OPTIMIZATION_SCENARIO_FILE,
        overall_output=config.CROSS_THRESHOLD_SCENARIO_FILE,
        municipal_output=config.CROSS_THRESHOLD_MUNICIPAL_FILE,
        comparison_figure=config.CROSS_THRESHOLD_FIGURE_FILE,
        distance_figure=config.WEIGHTED_DISTANCE_IMPROVEMENT_FILE,
        optimization_thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        evaluation_thresholds=config.ACCESSIBILITY_THRESHOLDS_M,
        station_scenarios=config.STATION_SCENARIOS,
        primary_radius_m=config.OPTIMIZATION_RADIUS_M,
        study_area_name=config.STUDY_AREA_NAME,
        dpi=config.MAP_DPI
    )
    # Step 21: Network distance validation
    (
        validation_points,
        distance_validation_summary,
        coverage_validation,
        routing_validation
    ) = run_network_validation(
        G=G,
        accessibility_file=config.ACCESSIBILITY_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        distance_output=config.NETWORK_VALIDATION_FILE,
        summary_output=config.DISTANCE_VALIDATION_SUMMARY_FILE,
        coverage_output=config.COVERAGE_VALIDATION_FILE,
        routing_output=config.ROUTING_VALIDATION_FILE,
        figure_output=config.NETWORK_VALIDATION_FIGURE_FILE,
        thresholds=config.ACCESSIBILITY_THRESHOLDS_M,
        sample_size=config.VALIDATION_SAMPLE_SIZE,
        random_seed=config.RANDOM_SEED,
        weight=config.DISTANCE_WEIGHT,
        study_area_name=config.STUDY_AREA_NAME,
        dpi=config.MAP_DPI
    )
    # Step 22: Greedy versus exact optimization
    (
        optimization_validation,
        exact_selected_locations,
        exact_cross_threshold
    ) = run_optimization_validation(
        candidate_file=config.CANDIDATE_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        matrix_file=config.CANDIDATE_DISTANCE_FILE,
        original_scenario_file=config.OPTIMIZATION_SCENARIO_FILE,
        comparison_output=config.OPTIMIZATION_VALIDATION_FILE,
        exact_locations_output=config.EXACT_SELECTED_CANDIDATES_FILE,
        cross_threshold_output=config.EXACT_CROSS_THRESHOLD_FILE,
        optimization_thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        evaluation_thresholds=config.ACCESSIBILITY_THRESHOLDS_M,
        station_scenarios=config.STATION_SCENARIOS,
        study_area_name=config.STUDY_AREA_NAME,
        time_limit=config.EXACT_SOLVER_TIME_LIMIT_S,
        tie_break=config.OPTIMIZATION_TIE_BREAK
    )
    # Step 23: Candidate spacing sensitivity
    (
        spacing_summary,
        spacing_comparison,
        spacing_selected_locations
    ) = run_candidate_spacing_sensitivity(
        G=G,
        boundary_file=config.STUDY_BOUNDARY_FILE,
        station_file=config.SNAPPED_REGIONAL_STATION_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        original_candidate_file=config.CANDIDATE_FILE,
        original_matrix_file=config.CANDIDATE_DISTANCE_FILE,
        original_scenario_file=config.OPTIMIZATION_SCENARIO_FILE,
        sensitivity_directory=config.CANDIDATE_SENSITIVITY_DIR,
        summary_output=config.CANDIDATE_SENSITIVITY_SUMMARY_FILE,
        comparison_output=config.CANDIDATE_SENSITIVITY_COMPARISON_FILE,
        selected_output=config.CANDIDATE_SENSITIVITY_SELECTED_FILE,
        spacing_values=config.CANDIDATE_SPACING_VALUES_M,
        original_spacing=config.CANDIDATE_SPACING_M,
        station_separation_m=config.MIN_EXISTING_STATION_SEPARATION_M,
        optimization_thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        station_scenarios=config.STATION_SCENARIOS,
        target_crs=config.PROJECTED_CRS,
        random_seed=config.RANDOM_SEED,
        weight=config.DISTANCE_WEIGHT,
        study_area_name=config.STUDY_AREA_NAME,
        time_limit=config.EXACT_SOLVER_TIME_LIMIT_S,
        tie_break=config.OPTIMIZATION_TIE_BREAK
    )
    # Step 24: Final methodological validation
    (
        tiebreak_comparison,
        tiebreak_selection,
        tiebreak_locations,
        tiebreak_cross_threshold,
        boundary_diagnostics,
        boundary_summary
    ) = run_final_validation(
        G=G,
        candidate_file=config.CANDIDATE_FILE,
        accessibility_file=config.ACCESSIBILITY_FILE,
        matrix_file=config.CANDIDATE_DISTANCE_FILE,
        exact_comparison_file=config.OPTIMIZATION_VALIDATION_FILE,
        buffer_file=config.STUDY_BUFFER_FILE,
        tiebreak_comparison_output=config.TIEBREAK_COMPARISON_FILE,
        tiebreak_selection_output=config.TIEBREAK_SELECTION_FILE,
        tiebreak_locations_output=config.TIEBREAK_LOCATIONS_FILE,
        tiebreak_cross_threshold_output=config.TIEBREAK_CROSS_THRESHOLD_FILE,
        boundary_points_output=config.BOUNDARY_DIAGNOSTICS_FILE,
        boundary_summary_output=config.BOUNDARY_SUMMARY_FILE,
        optimization_thresholds=config.OPTIMIZATION_THRESHOLDS_M,
        evaluation_thresholds=config.ACCESSIBILITY_THRESHOLDS_M,
        station_scenarios=config.STATION_SCENARIOS,
        study_area_name=config.STUDY_AREA_NAME,
        clearance_margin_m=config.BOUNDARY_CLEARANCE_MARGIN_M
    )
    
if __name__ == "__main__":
    main()
