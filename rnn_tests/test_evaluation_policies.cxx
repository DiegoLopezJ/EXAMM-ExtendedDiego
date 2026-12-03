// Tests for the separated evaluation responsibilities (training loss / checkpoint selection / fitness), as an
// EvaluationPlan (rnn/evaluation.hxx); complements test_loss_checkpoint_fitness:
//   1. defaults: a genome without a plan is ranked by validation MSE; the default plan is mse / mse / mse; the
//      default loss reproduces the established MSE gradient scaling exactly
//   2. gradient checks: analytic (backprop) vs numerical gradients for MSE and a custom loss, on recurrent networks
//      with one and several outputs
//   3. checkpoint selection follows its own metric
//   4. fitness follows its own metric, independently of checkpoint selection
//   5. changing checkpoint selection / fitness does not change training; a custom loss does
//   6. serialization (the path genomes take between the MPI coordinator and its workers) keeps the weights and
//      validation scores but not the policies, which each rank attaches from its own plan; genome files written
//      before (no block, or the older EVL1/EVL2/EVL3 blocks that also stored the policies) still load
// Exits with status 1 if any check fails.
//
//   ./rnn_tests/test_evaluation_policies [--std_message_level INFO]

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using std::make_shared;
using std::shared_ptr;
using std::string;
using std::vector;

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "rnn/evaluation.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/rnn.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"
#include "weights/weight_update.hxx"

typedef vector<vector<double> > Series;
typedef vector<Series> SeriesSet;

static int32_t failures = 0;
static int32_t checks = 0;

static void check(bool condition, const string& what) {
    checks++;
    if (!condition) {
        failures++;
        Log::error("FAILED: %s\n", what.c_str());
    } else {
        Log::debug("passed: %s\n", what.c_str());
    }
}

static std::mt19937 generator(20261119);

static Series random_series(int32_t n_parameters, int32_t length) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Series s(n_parameters, vector<double>(length));
    for (auto& row : s) {
        for (auto& v : row) {
            v = u(generator);
        }
    }
    return s;
}

static vector<double> random_parameters(int32_t n) {
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    vector<double> p(n);
    for (auto& v : p) {
        v = u(generator);
    }
    return p;
}

// A custom, smooth loss with a plain gradient: sum over outputs of mean_j log(cosh(y - t)).
class LogCoshLoss : public TrainingLoss {
   public:
    string name() const override {
        return "test_log_cosh";
    }
    LossEvaluation evaluate(RNN& rnn, const Series& expected) const override {
        Series predicted = rnn.get_output_values();
        double sum = 0.0;
        for (size_t i = 0; i < expected.size(); i++) {
            double total = 0.0;
            for (size_t j = 0; j < expected[i].size(); j++) {
                total += std::log(std::cosh(predicted[i][j] - expected[i][j]));
            }
            sum += total / (double) expected[i].size();
        }
        return {sum};
    }
    double optimization_objective(double reported_value) const override {
        return reported_value;
    }
    void backward(
        RNN& rnn, const Series& expected, const LossEvaluation& evaluation, bool using_dropout, bool training,
        double dropout_probability
    ) const override {
        (void) evaluation;
        Series predicted = rnn.get_output_values();
        Series gradients(expected.size());
        for (size_t i = 0; i < expected.size(); i++) {
            double n = (double) expected[i].size();
            for (size_t j = 0; j < expected[i].size(); j++) {
                gradients[i].push_back(std::tanh(predicted[i][j] - expected[i][j]) / n);
            }
        }
        rnn.backward_pass(gradients, using_dropout, training, dropout_probability);
    }
};

// MSE with the textbook gradient 2 (y - t) / T and no extra scaling, to pin down EXAMM's established scaling:
// the default MSE gradient must equal loss x this gradient.
class PlainMSELoss : public TrainingLoss {
   public:
    string name() const override {
        return "test_plain_mse";
    }
    LossEvaluation evaluate(RNN& rnn, const Series& expected) const override {
        Series predicted = rnn.get_output_values();
        double sum = 0.0;
        for (size_t i = 0; i < expected.size(); i++) {
            double total = 0.0;
            for (size_t j = 0; j < expected[i].size(); j++) {
                double d = predicted[i][j] - expected[i][j];
                total += d * d;
            }
            sum += total / (double) expected[i].size();
        }
        return {sum};
    }
    double optimization_objective(double reported_value) const override {
        return reported_value;
    }
    void backward(
        RNN& rnn, const Series& expected, const LossEvaluation& evaluation, bool using_dropout, bool training,
        double dropout_probability
    ) const override {
        (void) evaluation;
        Series predicted = rnn.get_output_values();
        Series gradients(expected.size());
        for (size_t i = 0; i < expected.size(); i++) {
            double n = (double) expected[i].size();
            for (size_t j = 0; j < expected[i].size(); j++) {
                gradients[i].push_back(2.0 * (predicted[i][j] - expected[i][j]) / n);
            }
        }
        rnn.backward_pass(gradients, using_dropout, training, dropout_probability);
    }
};

static const LogCoshLoss log_cosh_loss;
static const PlainMSELoss plain_mse_loss;

// a plan with the given loss, checkpoint and fitness ("mse", "mae", "return")
static shared_ptr<const EvaluationPlan> plan(
    shared_ptr<const TrainingLoss> loss, const string& checkpoint, const string& fitness
) {
    shared_ptr<const CheckpointPolicy> c;
    if (checkpoint == "mae") {
        c = make_shared<MinimumValidationMAECheckpointPolicy>();
    } else if (checkpoint == "return") {
        c = make_shared<MaximumValidationReturnCheckpointPolicy>();
    } else {
        c = make_shared<MinimumValidationMSECheckpointPolicy>();
    }
    return make_shared<EvaluationPlan>(loss, c, fitness_policy_from_name(fitness));
}

static bool close(double a, double b, double abs_tol, double rel_tol) {
    return std::fabs(a - b) <= abs_tol + rel_tol * std::max(std::fabs(a), std::fabs(b));
}

// ---------------------------------------------------------------------------------------------------------------
// 1 + 2: defaults, established scaling, gradient checks
// ---------------------------------------------------------------------------------------------------------------

static void test_gradients(const string& name, RNN_Genome* genome, int32_t length) {
    genome->set_stochastic(false);
    int32_t n_in = genome->get_number_inputs();
    int32_t n_out = genome->get_number_outputs();
    RNN* rnn = genome->get_rnn();

    for (int32_t attempt = 0; attempt < 3; attempt++) {
        Series inputs = random_series(n_in, length);
        Series outputs = random_series(n_out, length);
        vector<double> parameters = random_parameters(rnn->get_number_weights());

        vector<double> analytic, empirical, explicit_mse, plain;
        double loss_a, loss_e, loss_x, loss_p;

        // MSE (default): analytic vs numerical, and the default equals the explicit MSE loss bit for bit
        rnn->get_analytic_gradient(parameters, inputs, outputs, loss_a, analytic, false, true, 0.0);
        rnn->get_empirical_gradient(parameters, inputs, outputs, loss_e, empirical, false, true, 0.0);
        rnn->get_analytic_gradient(parameters, inputs, outputs, loss_x, explicit_mse, false, true, 0.0, MSELoss());
        bool ok = loss_a == loss_e && loss_a == loss_x && analytic == explicit_mse;
        for (size_t j = 0; j < analytic.size(); j++) {
            ok = ok && close(analytic[j], empirical[j], 1e-9, 1e-6);
        }
        check(ok, name + ": MSE analytic gradient matches the numerical gradient and the explicit MSE loss");

        // established scaling: default MSE gradient == loss * (textbook MSE gradient)
        rnn->get_analytic_gradient(parameters, inputs, outputs, loss_p, plain, false, true, 0.0, plain_mse_loss);
        ok = close(loss_p, loss_a, 0.0, 1e-12);
        for (size_t j = 0; j < analytic.size(); j++) {
            ok = ok && close(analytic[j], loss_a * plain[j], 1e-14, 1e-9);
        }
        check(ok, name + ": default MSE keeps the established gradient scaling (loss x dMSE/dw)");

        // custom loss: analytic vs numerical
        rnn->get_analytic_gradient(parameters, inputs, outputs, loss_a, analytic, false, true, 0.0, log_cosh_loss);
        rnn->get_empirical_gradient(parameters, inputs, outputs, loss_e, empirical, false, true, 0.0, log_cosh_loss);
        ok = loss_a == loss_e;
        for (size_t j = 0; j < analytic.size(); j++) {
            ok = ok && close(analytic[j], empirical[j], 1e-8, 1e-6);
        }
        check(ok, name + ": custom loss analytic gradient matches the numerical gradient");
    }
    delete rnn;
}

static void test_defaults(WeightRules* weight_rules) {
    const EvaluationPlan& d = default_evaluation_plan();
    check(
        d.training_loss().name() == "mse" && d.checkpoint_policy().name() == "minimum_validation_mse"
            && d.fitness_policy().name() == "validation_mse" && !d.is_multi_objective(),
        "the default plan is mse / lowest validation mse / validation mse, single-objective"
    );
    shared_ptr<const EvaluationPlan> parsed = evaluation_plan_from_arguments({"examm"});
    check(
        parsed->training_loss().name() == "mse" && parsed->checkpoint_policy().name() == "minimum_validation_mse"
            && parsed->fitness_policy().name() == "validation_mse" && parsed->objectives().empty(),
        "no arguments give the default plan"
    );

    RNN_Genome* genome = create_lstm(vector<string>{"a", "b"}, 1, 2, vector<string>{"y"}, 2, weight_rules);
    genome->set_validation_metrics({0.25, 0.5});
    check(genome->get_fitness() == 0.25, "a genome without a plan is ranked by validation MSE");
    check(genome->get_objective_values().empty(), "a genome without a plan has no search objectives");
    genome->set_evaluation_plan(*plan(make_shared<MSELoss>(), "mse", "mae"));
    RNN_Genome* copy = genome->copy();
    check(copy->get_fitness() == 0.5, "copy() keeps the attached fitness policy");
    delete copy;
    delete genome;

    check(fitness_policy_from_name("MSE")->metric_name() == "mse", "parse 'MSE'");
    check(fitness_policy_from_name("mae")->metric_name() == "mae", "parse 'mae'");
    check(fitness_policy_from_name("rmse") == nullptr, "reject 'rmse'");
}

// ---------------------------------------------------------------------------------------------------------------
// 3 + 4: checkpoint selection and fitness follow their own metrics
// ---------------------------------------------------------------------------------------------------------------

static void test_checkpoint_and_fitness(WeightRules* weight_rules) {
    RNN_Genome* genome = create_elman(vector<string>{"a", "b"}, 1, 3, vector<string>{"y1", "y2"}, 2, weight_rules);
    genome->set_stochastic(false);
    int32_t n = genome->get_number_weights();

    SeriesSet validation_inputs{random_series(2, 30), random_series(2, 30)};
    SeriesSet validation_outputs{random_series(2, 30), random_series(2, 30)};

    // two parameter vectors that the metrics rank differently: A has the lower MSE, B the lower MAE
    vector<vector<double> > candidates;
    vector<double> mses, maes;
    for (int32_t i = 0; i < 200; i++) {
        candidates.push_back(random_parameters(n));
        mses.push_back(genome->get_mse(candidates.back(), validation_inputs, validation_outputs));
        maes.push_back(genome->get_mae(candidates.back(), validation_inputs, validation_outputs));
    }
    int32_t a = -1, b = -1;
    for (int32_t i = 0; i < 200 && a < 0; i++) {
        for (int32_t j = 0; j < 200; j++) {
            if (mses[i] < mses[j] && maes[i] > maes[j]) {
                a = i;
                b = j;
                break;
            }
        }
    }
    check(a >= 0, "found two weight vectors ranked differently by MSE and MAE");
    if (a < 0) {
        delete genome;
        return;
    }

    const string metrics[2] = {"mse", "mae"};
    ValidationMetrics at_a = {mses[a], maes[a]}, at_b = {mses[b], maes[b]};
    for (const string& checkpoint : metrics) {
        for (const string& fitness : metrics) {
            string tag = "checkpoint " + checkpoint + ", fitness " + fitness;
            shared_ptr<const EvaluationPlan> p = plan(make_shared<MSELoss>(), checkpoint, fitness);
            RNN_Genome* g = genome->copy();
            g->set_evaluation_plan(*p);

            // epoch 1 kept A; epoch 2 sees B (as backpropagate_stochastic does at each epoch)
            g->set_validation_metrics(at_a);
            g->set_best_parameters(candidates[a]);
            bool kept_b = p->checkpoint_policy().should_replace(at_b, g->get_validation_metrics());
            if (kept_b) {
                g->set_validation_metrics(at_b);
                g->set_best_parameters(candidates[b]);
            }

            int32_t expected = checkpoint == "mse" ? a : b;
            check(
                kept_b == (expected == b), tag + ": the second epoch is kept only if it improves the checkpoint metric"
            );
            check(
                g->get_best_parameters() == candidates[expected], tag + ": kept weights follow the checkpoint metric"
            );
            double expected_fitness = fitness == "mse" ? mses[expected] : maes[expected];
            check(g->get_fitness() == expected_fitness, tag + ": fitness follows the fitness metric");
            delete g;
        }
    }
    ValidationMetrics undefined = {NAN, NAN};
    check(
        !MinimumValidationMSECheckpointPolicy().should_replace(undefined, at_a)
            && !MinimumValidationMAECheckpointPolicy().should_replace(undefined, at_a),
        "an undefined (NaN) validation error is never kept"
    );
    delete genome;
}

// ---------------------------------------------------------------------------------------------------------------
// 5 + 6: training is unaffected by checkpoint / fitness; serialization
// ---------------------------------------------------------------------------------------------------------------

static RNN_Genome* round_trip(RNN_Genome* genome) {
    char* bytes;
    int32_t length;
    genome->write_to_array(&bytes, length);
    RNN_Genome* copy = new RNN_Genome(bytes, length);
    free(bytes);
    return copy;
}

// training MSE and validation MSE per epoch, from the genome's log file
static vector<string> epoch_losses(const string& log_filename) {
    vector<string> rows;
    std::ifstream in(log_filename);
    string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        // iteration, milliseconds, training mse, validation mse, ...
        size_t c1 = line.find(',');
        size_t c2 = line.find(',', c1 + 1);
        size_t c3 = line.find(',', c2 + 1);
        size_t c4 = line.find(',', c3 + 1);
        rows.push_back(line.substr(c2 + 1, c4 - c2 - 1));
    }
    return rows;
}

static void train(
    RNN_Genome* genome, const string& log_filename, const SeriesSet& ti, const SeriesSet& to, const SeriesSet& vi,
    const SeriesSet& vo, const EvaluationPlan& evaluation_plan
) {
    WeightUpdate weight_update;
    genome->set_log_filename(log_filename);
    genome->backpropagate_stochastic(ti, to, vi, vo, &weight_update, evaluation_plan);
}

static void test_training_and_serialization(WeightRules* weight_rules, const string& directory) {
    RNN_Genome* base = create_jordan(vector<string>{"a", "b"}, 1, 3, vector<string>{"y1", "y2"}, 3, weight_rules);
    base->initialize_randomly();
    vector<double> initial;
    base->get_weights(initial);
    base->set_initial_parameters(initial);
    base->set_bp_iterations(8);

    SeriesSet ti{random_series(2, 40), random_series(2, 40), random_series(2, 40)};
    SeriesSet to{random_series(2, 40), random_series(2, 40), random_series(2, 40)};
    SeriesSet vi{random_series(2, 40), random_series(2, 40)};
    SeriesSet vo{random_series(2, 40), random_series(2, 40)};

    // serialized copies keep the random generator, so all of them shuffle the training series identically
    RNN_Genome* mse_genome = round_trip(base);
    RNN_Genome* mae_genome = round_trip(base);
    RNN_Genome* custom_genome = round_trip(base);
    shared_ptr<const EvaluationPlan> mae_plan = plan(make_shared<MSELoss>(), "mae", "mae");
    shared_ptr<const EvaluationPlan> custom_plan = plan(make_shared<LogCoshLoss>(), "mse", "mse");

    train(mse_genome, directory + "/policy_test_mse.csv", ti, to, vi, vo, default_evaluation_plan());
    train(mae_genome, directory + "/policy_test_mae.csv", ti, to, vi, vo, *mae_plan);
    train(custom_genome, directory + "/policy_test_custom.csv", ti, to, vi, vo, *custom_plan);

    vector<string> mse_epochs = epoch_losses(directory + "/policy_test_mse.csv");
    vector<string> mae_epochs = epoch_losses(directory + "/policy_test_mae.csv");
    vector<string> custom_epochs = epoch_losses(directory + "/policy_test_custom.csv");
    check(mse_epochs.size() == 8, "training ran all epochs");
    check(
        mse_epochs == mae_epochs,
        "changing checkpoint selection and fitness to MAE leaves training (per-epoch train / validation MSE) unchanged"
    );
    check(mse_epochs != custom_epochs, "a custom training loss changes training");

    // the kept weights carry the recorded values
    check(
        mae_genome->get_best_validation_mae() == mae_genome->get_mae(mae_genome->get_best_parameters(), vi, vo)
            && mae_genome->get_best_validation_mse() == mae_genome->get_mse(mae_genome->get_best_parameters(), vi, vo),
        "MAE checkpoint: recorded validation MSE / MAE belong to the kept weights"
    );
    check(mae_genome->get_fitness() == mae_genome->get_best_validation_mae(), "MAE fitness after training");
    check(mse_genome->get_fitness() == mse_genome->get_best_validation_mse(), "MSE fitness after training");
    check(
        mae_genome->get_best_validation_mae() <= mse_genome->get_best_validation_mae(),
        "the MAE checkpoint keeps weights with validation MAE no worse than the MSE checkpoint's"
    );
    check(
        mse_genome->get_best_validation_mse() <= mae_genome->get_best_validation_mse(),
        "the MSE checkpoint keeps weights with validation MSE no worse than the MAE checkpoint's"
    );

    // serialization (what examm_mpi sends between coordinator and workers): weights and scores, not policies
    mae_genome->set_validation_metrics(
        {mae_genome->get_best_validation_mse(), mae_genome->get_best_validation_mae(), 0.125, 1.5}
    );
    RNN_Genome* received = round_trip(mae_genome);
    check(
        received->get_best_parameters() == mae_genome->get_best_parameters()
            && received->get_best_validation_mse() == mae_genome->get_best_validation_mse()
            && received->get_best_validation_mae() == mae_genome->get_best_validation_mae()
            && received->get_best_validation_return() == 0.125 && received->get_best_validation_ls_sharpe() == 1.5,
        "serialization keeps the weights and all four validation scores"
    );
    check(
        received->get_fitness() == mae_genome->get_best_validation_mse(),
        "policies are not serialized: a received genome without a plan is ranked by validation MSE"
    );
    received->set_evaluation_plan(*mae_plan);
    check(
        received->get_fitness() == mae_genome->get_fitness(),
        "a received genome with the run's plan attached (as examm_mpi does) has the sender's fitness"
    );
    delete received;

    // older genome files: the same bytes with the trailing block removed, or replaced by an older block
    char* bytes;
    int32_t length;
    mae_genome->write_to_array(&bytes, length);
    const int32_t block = 4 + 8 + 8;  // "VAL1", return, LS Sharpe
    check(length > block && memcmp(bytes + length - block, "VAL1", 4) == 0, "new genomes end with a VAL1 block");
    string body(bytes, length - block);
    free(bytes);

    RNN_Genome* old_format = new RNN_Genome((char*) body.data(), (int32_t) body.size());
    check(
        old_format->get_best_parameters() == mae_genome->get_best_parameters()
            && old_format->get_best_validation_mse() == mae_genome->get_best_validation_mse()
            && old_format->get_best_validation_return() == -EXAMM_MAX_DOUBLE
            && std::isnan(old_format->get_best_validation_ls_sharpe())
            && old_format->get_fitness() == mae_genome->get_best_validation_mse(),
        "a genome without a block (older file) keeps its weights, has no trading scores, is ranked by MSE"
    );
    delete old_format;

    for (const char* marker : {"EVL1", "EVL2", "EVL3"}) {
        std::ostringstream evl;
        evl.write(body.data(), body.size());
        int32_t marker_value = 0x45564C30 + (marker[3] - '0');  // written as an int32, as the old code did
        evl.write((char*) &marker_value, 4);
        int32_t name_length = 3, checkpoint_value = 1, fitness_value = 1;  // "mse", MAE, MAE
        evl.write((char*) &name_length, 4);
        evl.write("mse", 3);
        evl.write((char*) &checkpoint_value, 4);
        evl.write((char*) &fitness_value, 4);
        double r = 0.25, ls = 2.5;
        if (marker[3] != '1') {
            evl.write((char*) &r, 8);
        }
        if (marker[3] == '3') {
            evl.write((char*) &ls, 8);
        }
        string file = evl.str();
        RNN_Genome* g = new RNN_Genome((char*) file.data(), (int32_t) file.size());
        bool ok = g->get_best_parameters() == mae_genome->get_best_parameters()
                  && g->get_best_validation_mse() == mae_genome->get_best_validation_mse()
                  && g->get_best_validation_return() == (marker[3] == '1' ? -EXAMM_MAX_DOUBLE : 0.25)
                  && (marker[3] == '3' ? g->get_best_validation_ls_sharpe() == 2.5
                                       : std::isnan(g->get_best_validation_ls_sharpe()))
                  && g->get_fitness() == mae_genome->get_best_validation_mse();
        check(ok, string("an older ") + marker + " genome loads its scores; its stored policies are not used");
        delete g;
    }

    delete base;
    delete mse_genome;
    delete mae_genome;
    delete custom_genome;
}

int main(int argc, char** argv) {
    vector<string> arguments = vector<string>(argv, argv + argc);
    string directory = "./test_evaluation_policies_output";
    if (!argument_exists(arguments, "--output_directory")) {
        arguments.push_back("--output_directory");
        arguments.push_back(directory);
    } else {
        get_argument(arguments, "--output_directory", true, directory);
    }
    if (!argument_exists(arguments, "--std_message_level")) {
        arguments.push_back("--std_message_level");
        arguments.push_back("ERROR");
    }
    if (!argument_exists(arguments, "--file_message_level")) {
        arguments.push_back("--file_message_level");
        arguments.push_back("NONE");
    }
    mkdir(directory.c_str(), 0755);

    Log::initialize(arguments);
    Log::set_id("main");

    WeightRules* weight_rules = new WeightRules();
    weight_rules->initialize_from_args(arguments);

    test_defaults(weight_rules);

    vector<string> one_in{"a"}, two_in{"a", "b"}, one_out{"y"}, two_out{"y1", "y2"};
    for (int32_t depth = 1; depth <= 3; depth++) {
        string d = " (max recurrent depth " + std::to_string(depth) + ")";
        RNN_Genome* g;
        g = create_jordan(one_in, 1, 2, one_out, depth, weight_rules);
        test_gradients("Jordan 1x2, 1 output" + d, g, 12);
        delete g;
        g = create_jordan(two_in, 2, 2, two_out, depth, weight_rules);
        test_gradients("Jordan 2x2, 2 outputs" + d, g, 12);
        delete g;
        g = create_elman(two_in, 1, 3, two_out, depth, weight_rules);
        test_gradients("Elman 1x3, 2 outputs" + d, g, 12);
        delete g;
        g = create_lstm(two_in, 1, 2, two_out, depth, weight_rules);
        test_gradients("LSTM 1x2, 2 outputs" + d, g, 12);
        delete g;
        g = create_gru(one_in, 1, 2, two_out, depth, weight_rules);
        test_gradients("GRU 1x2, 2 outputs" + d, g, 12);
        delete g;
    }

    test_checkpoint_and_fitness(weight_rules);
    test_training_and_serialization(weight_rules, directory);

    delete weight_rules;
    printf("%d of %d checks passed\n", checks - failures, checks);
    if (failures > 0) {
        printf("SOME FAILED\n");
        return 1;
    }
    printf("ALL PASSED\n");
    return 0;
}
