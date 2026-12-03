#include <cmath>
#include <cstdio>
#include <string>
using std::string;

#include <vector>
using std::vector;

#include "process_arguments.hxx"
#include "rnn/generate_nn.hxx"

EXAMM* generate_examm_from_arguments(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, WeightRules* weight_rules,
    RNN_Genome* seed_genome
) {
    Log::info("Getting arguments for EXAMM\n");
    int32_t island_size;
    get_argument(arguments, "--island_size", true, island_size);
    int32_t number_islands;
    get_argument(arguments, "--number_islands", true, number_islands);
    int32_t max_genomes;
    get_argument(arguments, "--max_genomes", true, max_genomes);
    string output_directory = "";
    get_argument(arguments, "--output_directory", false, output_directory);
    vector<string> possible_node_types;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_types);
    string save_genome_option = "all_best_genomes";
    get_argument(arguments, "--save_genome_option", false, save_genome_option);

    Log::info(
        "Setting up examm with %d islands, island size %d, and max_genome %d\n", number_islands, island_size,
        max_genomes
    );

    // random_sequence_length = argument_exists(arguments, "--random_sequence_length");
    // get_argument(arguments, "--sequence_length_lower_bound", false, sequence_length_lower_bound);
    // get_argument(arguments, "--sequence_length_upper_bound", false, sequence_length_upper_bound);

    vector<string> dnas_node_type_strings;
    get_argument_vector(arguments, "--dnas_node_types", false, dnas_node_type_strings);
    if (dnas_node_type_strings.size() != 0) {
        dnas_node_types.clear();
        for (auto node_type : dnas_node_type_strings) {
            dnas_node_types.push_back(node_type_from_string(node_type));
        }

        Log::info("Using following node types for dnas: ");
        for (auto s : dnas_node_type_strings) {
            Log::info_no_header("%s", s.c_str());
        }
        Log::info_no_header("\n");
    }

    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->generate_genome_property_from_arguments(arguments);
    genome_property->get_time_series_parameters(time_series_sets);

    SpeciationStrategy* speciation_strategy = generate_speciation_strategy_from_arguments(arguments, seed_genome);

    // RNG seed for reproducibility (optional — defaults to time-based)
    int32_t rng_seed = -1;
    get_argument(arguments, "--seed", false, rng_seed);
    if (rng_seed >= 0) {
        Log::info("RNG seed set to %d\n", rng_seed);
    }

    // SHY homeostasis arguments (optional — defaults to disabled)
    int32_t homeostasis_interval = -1;
    get_argument(arguments, "--homeostasis_interval", false, homeostasis_interval);
    double homeostasis_factor = 1.0;
    get_argument(arguments, "--homeostasis_factor", false, homeostasis_factor);
    double homeostasis_adaptive_target = -1.0;
    get_argument(arguments, "--homeostasis_adaptive_target", false, homeostasis_adaptive_target);

    if (homeostasis_interval > 0) {
        if (homeostasis_adaptive_target > 0.0) {
            Log::info(
                "SHY Homeostasis enabled (adaptive): interval K=%d, target mean |w|=%.4f\n",
                homeostasis_interval, homeostasis_adaptive_target
            );
        } else {
            Log::info(
                "SHY Homeostasis enabled: interval K=%d, factor s=%.4f\n",
                homeostasis_interval, homeostasis_factor
            );
        }
    } else {
        Log::info("SHY Homeostasis disabled (baseline mode)\n");
    }

    EXAMM* examm = new EXAMM(
        island_size, number_islands, max_genomes, speciation_strategy, weight_rules, genome_property, output_directory,
        save_genome_option, homeostasis_interval, homeostasis_factor, homeostasis_adaptive_target, rng_seed
    );
    if (possible_node_types.size() > 0) {
        examm->set_possible_node_types(possible_node_types);
    }

    return examm;
}

SpeciationStrategy* generate_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    SpeciationStrategy* speciation_strategy = NULL;
    string speciation_method = "";
    get_argument(arguments, "--speciation_method", false, speciation_method);

    if (is_island_strategy(speciation_method)) {
        Log::info("Using Island speciation strategy\n");
        speciation_strategy = generate_island_speciation_strategy_from_arguments(arguments, seed_genome);
    } else if (is_neat_strategy(speciation_method)) {
        if (seed_genome->get_objective_policies().size() >= 2) {
            Log::fatal("ERROR: --objectives (multi-objective search) needs the island speciation strategy, not NEAT\n");
            exit(1);
        }
        Log::info("Using Neat speciation strategy\n");
        speciation_strategy = generate_neat_speciation_strategy_from_arguments(arguments, seed_genome);
    } else {
        Log::fatal("Wrong speciation strategy method %s\n", speciation_method.c_str());
        exit(1);
    }
    return speciation_strategy;
}

IslandSpeciationStrategy* generate_island_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    int32_t island_size;
    get_argument(arguments, "--island_size", true, island_size);
    int32_t number_islands;
    get_argument(arguments, "--number_islands", true, number_islands);
    int32_t max_genomes;
    get_argument(arguments, "--max_genomes", true, max_genomes);
    int32_t extinction_event_generation_number = 0;
    get_argument(arguments, "--extinction_event_generation_number", false, extinction_event_generation_number);
    int32_t islands_to_exterminate = 0;
    get_argument(arguments, "--islands_to_exterminate", false, islands_to_exterminate);
    string island_ranking_method = "";
    get_argument(arguments, "--island_ranking_method", false, island_ranking_method);
    string repopulation_method = "";
    get_argument(arguments, "--repopulation_method", false, repopulation_method);
    int32_t num_mutations = 1;
    get_argument(arguments, "--num_mutations", false, num_mutations);

    double mutation_rate = 0.70, intra_island_co_rate = 0.20, inter_island_co_rate = 0.10;

    if (number_islands == 1) {
        inter_island_co_rate = 0.0;
        intra_island_co_rate = 0.30;
    }

    bool repeat_extinction = argument_exists(arguments, "--repeat_extinction");
    string transfer_learning_version = "";
    bool transfer_learning = get_argument(arguments, "--transfer_learning_version", false, transfer_learning_version);
    int32_t seed_stirs = 0;
    get_argument(arguments, "--seed_stirs", false, seed_stirs);
    bool start_filled = argument_exists(arguments, "--start_filled");
    bool tl_epigenetic_weights = argument_exists(arguments, "--tl_epigenetic_weights");

    IslandSpeciationStrategy* island_strategy = new IslandSpeciationStrategy(
        number_islands, island_size, mutation_rate, intra_island_co_rate, inter_island_co_rate, seed_genome,
        island_ranking_method, repopulation_method, extinction_event_generation_number, num_mutations,
        islands_to_exterminate, max_genomes, repeat_extinction, start_filled, transfer_learning,
        transfer_learning_version, seed_stirs, tl_epigenetic_weights
    );
    if (seed_genome->get_objective_policies().size() >= 2) {  // the run's EvaluationPlan, attached to the seed
        island_strategy->enable_multi_objective();
        int32_t pareto_archive_size = 50;
        get_argument(arguments, "--pareto_archive_size", false, pareto_archive_size);
        island_strategy->set_pareto_archive_size(pareto_archive_size);
        Log::info("Pareto archive of up to %d genomes\n", pareto_archive_size);
    }

    return island_strategy;
}

NeatSpeciationStrategy* generate_neat_speciation_strategy_from_arguments(
    const vector<string>& arguments, RNN_Genome* seed_genome
) {
    // bool seed_genome_was_minimal = true;
    double species_threshold = 0.0;
    get_argument(arguments, "--species_threshold", false, species_threshold);
    double fitness_threshold = 100;
    get_argument(arguments, "--fitness_threshold", false, fitness_threshold);
    double neat_c1 = 1;
    get_argument(arguments, "--neat_c1", false, neat_c1);
    double neat_c2 = 1;
    get_argument(arguments, "--neat_c2", false, neat_c2);
    double neat_c3 = 1;
    get_argument(arguments, "--neat_c3", false, neat_c3);
    double mutation_rate = 0.70, intra_island_co_rate = 0.20, inter_island_co_rate = 0.10;

    NeatSpeciationStrategy* neat_strategy = new NeatSpeciationStrategy(
        mutation_rate, intra_island_co_rate, inter_island_co_rate, seed_genome, species_threshold, fitness_threshold,
        neat_c1, neat_c2, neat_c3
    );
    return neat_strategy;
}

bool is_island_strategy(string strategy_name) {
    if (strategy_name.compare("") == 0 || strategy_name.compare("island") == 0) {
        return true;
    } else {
        return false;
    }
}

bool is_neat_strategy(string strategy_name) {
    if (strategy_name.compare("neat") == 0) {
        return true;
    } else {
        return false;
    }
}

void write_time_series_to_file(const vector<string>& arguments, TimeSeriesSets* time_series_sets) {
    if (argument_exists(arguments, "--write_time_series")) {
        string base_filename;
        get_argument(arguments, "--write_time_series", true, base_filename);
        time_series_sets->write_time_series_sets(base_filename);
    }
}

void get_train_validation_data(
    const vector<string>& arguments, TimeSeriesSets* time_series_sets, vector<vector<vector<double> > >& train_inputs,
    vector<vector<vector<double> > >& train_outputs, vector<vector<vector<double> > >& validation_inputs,
    vector<vector<vector<double> > >& validation_outputs
) {
    int32_t time_offset = 1;
    get_argument(arguments, "--time_offset", true, time_offset);

    time_series_sets->export_training_series(time_offset, train_inputs, train_outputs);
    time_series_sets->export_test_series(time_offset, validation_inputs, validation_outputs);

    int32_t sequence_length = 0;
    if (get_argument(arguments, "--train_sequence_length", false, sequence_length)) {
        Log::info("Slicing input training data with time sequence length: %d\n", sequence_length);
        slice_input_data(train_inputs, train_outputs, sequence_length);
    }

    int32_t validation_sequence_length = 0;
    if (get_argument(arguments, "--validation_sequence_length", false, validation_sequence_length)) {
        Log::info("Slicing input validation data with time sequence length: %d\n", validation_sequence_length);
        slice_input_data(validation_inputs, validation_outputs, validation_sequence_length);
    }

    Log::info("Generating time series data finished! \n");
}

void slice_input_data(
    vector<vector<vector<double> > >& inputs, vector<vector<vector<double> > >& outputs, int32_t sequence_length
) {
    vector<vector<vector<double> > > sliced_inputs;
    vector<vector<vector<double> > > sliced_outputs;
    for (int32_t n = 0; n < (int32_t) inputs.size(); n++) {
        int32_t num_row = (int32_t) inputs[n][0].size();
        int32_t num_inputs = (int32_t) inputs[n].size();
        int32_t num_outputs = (int32_t) outputs[n].size();
        int32_t current_row = 0;
        while (current_row + sequence_length <= num_row) {
            vector<vector<double> > current_time_series_input;   // <each parameter <time series values>>
            vector<vector<double> > current_time_series_output;  // <each parameter <time series values>>
            current_time_series_input = slice_time_series(current_row, sequence_length, num_inputs, inputs[n]);
            current_time_series_output = slice_time_series(current_row, sequence_length, num_outputs, outputs[n]);
            sliced_inputs.push_back(current_time_series_input);
            sliced_outputs.push_back(current_time_series_output);
            current_row = current_row + sequence_length;
        }
        Log::info("Before slicing, original time series %d has %d parameters, and %d length\n", n, num_inputs, num_row);
    }

    inputs.clear();
    outputs.clear();

    inputs.assign(sliced_inputs.begin(), sliced_inputs.end());
    outputs.assign(sliced_outputs.begin(), sliced_outputs.end());
    Log::info(
        "After slicing, sliced training input data has %d sets, and %d parameters and length %d \n", inputs.size(),
        inputs[0].size(), inputs[0][0].size()
    );
    Log::info(
        "After slicing, sliced training output data has %d sets, and %d parameters and length %d \n", outputs.size(),
        outputs[0].size(), outputs[0][0].size()
    );
}

vector<vector<double> > slice_time_series(
    int32_t start_index, int32_t sequence_length, int32_t num_parameter, const vector<vector<double> >& time_series
) {
    vector<vector<double> > current_time_series;
    for (int32_t j = 0; j < num_parameter; j++) {
        vector<double> current_parameter_slice;
        current_parameter_slice.assign(
            time_series[j].begin() + start_index, time_series[j].begin() + start_index + sequence_length
        );
        current_time_series.push_back(current_parameter_slice);
    }
    return current_time_series;
}

bool normalize_for_evaluation(const vector<string>& arguments, RNN_Genome* genome, TimeSeriesSets* evaluated) {
    string normalize_type = genome->get_normalize_type();
    map<string, double> mins = genome->get_normalize_mins(), maxs = genome->get_normalize_maxs();
    map<string, double> avgs = genome->get_normalize_avgs(), std_devs = genome->get_normalize_std_devs();

    vector<string> normalization_files;
    bool recompute = get_argument_vector(arguments, "--normalization_files", false, normalization_files)
                     && normalize_type != "none" && normalize_type != "";
    if (recompute) {
        // the same construction as the search: TimeSeriesSets::generate_from_arguments over the same files, in order
        vector<string> search_arguments{"normalization", "--filenames"};
        search_arguments.insert(search_arguments.end(), normalization_files.begin(), normalization_files.end());
        search_arguments.push_back("--input_parameter_names");
        for (const string& name : genome->get_input_parameter_names()) {
            search_arguments.push_back(name);
        }
        search_arguments.push_back("--output_parameter_names");
        for (const string& name : genome->get_output_parameter_names()) {
            search_arguments.push_back(name);
        }
        search_arguments.push_back("--normalize");
        search_arguments.push_back(normalize_type);
        TimeSeriesSets* search_sets = TimeSeriesSets::generate_from_arguments(search_arguments);

        // the recomputed statistics must agree with the genome's (rounded) ones to about 6 digits. Differences are
        // measured against each field's range (max - min), not against the value itself: an average that is
        // essentially zero (e.g. 1e-17 for a column that is already centered) differs between machines and compilers
        // in its last bits, which is meaningless for the normalization but huge relative to the value. The spread
        // statistic is compared with itself.
        map<string, double> exact_mins = search_sets->get_normalize_mins(),
                            exact_maxs = search_sets->get_normalize_maxs();
        map<string, double> exact_avgs = search_sets->get_normalize_avgs();
        map<string, double> exact_std_devs = search_sets->get_normalize_std_devs();
        double worst = 0.0;
        string worst_field;
        auto compare = [&](const map<string, double>& stored, const map<string, double>& exact, bool own_scale) {
            for (auto& kv : stored) {
                auto it = exact.find(kv.first);
                if (it == exact.end()) {
                    continue;
                }
                double range = exact_maxs.count(kv.first) && exact_mins.count(kv.first)
                                   ? std::fabs(exact_maxs[kv.first] - exact_mins[kv.first])
                                   : 0.0;
                double scale =
                    std::max(own_scale ? std::fabs(it->second) : std::max(range, std::fabs(it->second)), 1e-300);
                double rel = std::fabs(kv.second - it->second) / scale;
                if (rel > worst) {
                    worst = rel;
                    worst_field = kv.first;
                }
            }
        };
        compare(mins, exact_mins, false);
        compare(maxs, exact_maxs, false);
        compare(avgs, exact_avgs, false);
        compare(std_devs, exact_std_devs, true);
        if (worst > 1e-4) {
            Log::fatal(
                "ERROR: the statistics recomputed from --normalization_files differ from the genome's by %g (field "
                "%s): these are not the files the genome was trained on\n",
                worst, worst_field.c_str()
            );
            exit(1);
        }
        Log::info(
            "normalization recomputed from %d files (largest difference to the genome's stored statistics, relative to "
            "each field's range: "
            "%g)\n",
            (int32_t) normalization_files.size(), worst
        );
        mins = search_sets->get_normalize_mins();
        maxs = search_sets->get_normalize_maxs();
        avgs = search_sets->get_normalize_avgs();
        std_devs = search_sets->get_normalize_std_devs();
        delete search_sets;
        genome->set_normalize_bounds(normalize_type, mins, maxs, avgs, std_devs);
    }

    if (normalize_type.compare("min_max") == 0) {
        evaluated->normalize_min_max(mins, maxs);
    } else if (normalize_type.compare("avg_std_dev") == 0) {
        evaluated->normalize_avg_std_dev(avgs, std_devs, mins, maxs);
    }
    return recompute;
}

int32_t repair_node_order_for_evaluation(const vector<string>& arguments, RNN_Genome* genome) {
    if (!argument_exists(arguments, "--repair_node_order")) {
        return -2;
    }
    vector<string> validation_files;
    get_argument_vector(arguments, "--repair_validation_files", true, validation_files);
    int32_t time_offset = 1;
    get_argument(arguments, "--time_offset", false, time_offset);
    double tolerance = 1e-6;
    get_argument(arguments, "--repair_tolerance", false, tolerance);

    TimeSeriesSets* sets = TimeSeriesSets::generate_test(
        validation_files, genome->get_input_parameter_names(), genome->get_output_parameter_names()
    );
    string normalize_type = genome->get_normalize_type();
    if (normalize_type.compare("min_max") == 0) {
        sets->normalize_min_max(genome->get_normalize_mins(), genome->get_normalize_maxs());
    } else if (normalize_type.compare("avg_std_dev") == 0) {
        sets->normalize_avg_std_dev(
            genome->get_normalize_avgs(), genome->get_normalize_std_devs(), genome->get_normalize_mins(),
            genome->get_normalize_maxs()
        );
    }
    vector<vector<vector<double> > > inputs, outputs;
    sets->export_test_series(time_offset, inputs, outputs);
    delete sets;

    double stored = genome->get_best_validation_mse(), found = 0.0;
    int32_t max_sorts = 1000;
    get_argument(arguments, "--repair_max_sorts", false, max_sorts);
    int32_t k = genome->repair_node_order(inputs, outputs, max_sorts, tolerance, found);
    if (k == 0) {
        printf("node order: as saved (validation MSE %.10g = stored %.10g)\n", found, stored);
    } else if (k > 0) {
        printf("node order: REPAIRED (%d sorts replayed; validation MSE %.10g = stored %.10g)\n", k, found, stored);
    } else {
        printf("node order: NOT REPAIRABLE (stored validation MSE %.10g, closest candidate %.10g)\n", stored, found);
    }
    fflush(stdout);
    return k;
}
