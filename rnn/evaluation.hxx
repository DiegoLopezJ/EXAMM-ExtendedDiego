#ifndef EXAMM_EVALUATION_HXX
#define EXAMM_EVALUATION_HXX

#include <limits>

#include <memory>
using std::shared_ptr;

#include <string>
using std::string;

#include <vector>
using std::vector;

class RNN;

// the same value as in rnn_genome.hxx (an identical macro redefinition is allowed)
#define EXAMM_MAX_DOUBLE 10000000

/**
 * The value reported for a training loss.  Some historical losses optimize a
 * transformation of this value; optimization_objective() makes that explicit
 * so numerical gradient checks can verify the same objective as BPTT.
 */
struct LossEvaluation {
    double reported_value;
};

/**
 * Metrics measured on one validation checkpoint.
 *
 * trading_return and ls_sharpe are the validation trading scores of rnn/trading_metric.hxx (they need
 * --trading_file): the net return of the paper's long-short rule with costs (0.05 = +5 %), and the daily
 * long-short Sharpe (top k minus bottom k every day, no costs, no sign check). Both are higher-is-better.
 * trading_return is -EXAMM_MAX_DOUBLE when it was not computed, ls_sharpe is NaN; either is NaN when undefined.
 */
struct ValidationMetrics {
    double mse;
    double mae;
    double trading_return = -EXAMM_MAX_DOUBLE;
    double ls_sharpe = std::numeric_limits<double>::quiet_NaN();
};

/**
 * A training loss prepares the output-node error values and starts BPTT.
 * Custom implementations can inspect RNN::get_output_values() and send their
 * own derivatives through RNN::backward_pass(output_gradients, ...).
 */
class TrainingLoss {
   public:
    virtual ~TrainingLoss() = default;

    virtual string name() const = 0;

    virtual LossEvaluation evaluate(RNN& rnn, const vector<vector<double> >& expected_outputs) const = 0;

    virtual double optimization_objective(double reported_value) const = 0;

    virtual void backward(
        RNN& rnn, const vector<vector<double> >& expected_outputs, const LossEvaluation& evaluation, bool using_dropout,
        bool training, double dropout_probability
    ) const = 0;
};

/**
 * The mean-squared-error loss used by EXAMM.
 *
 * It reports MSE and preserves EXAMM's established BPTT scaling. Consequently
 * its optimization objective is one half of the square of the reported MSE,
 * rather than textbook MSE itself.
 */
class MSELoss final : public TrainingLoss {
   public:
    string name() const override;

    LossEvaluation evaluate(RNN& rnn, const vector<vector<double> >& expected_outputs) const override;

    double optimization_objective(double reported_value) const override;

    void backward(
        RNN& rnn, const vector<vector<double> >& expected_outputs, const LossEvaluation& evaluation, bool using_dropout,
        bool training, double dropout_probability
    ) const override;
};

/** Chooses whether a validation checkpoint replaces the current best one. */
class CheckpointPolicy {
   public:
    virtual ~CheckpointPolicy() = default;

    virtual string name() const = 0;
    virtual bool should_replace(const ValidationMetrics& candidate, const ValidationMetrics& current_best) const = 0;

    // true if should_replace() reads trading_return, which then has to be computed at every checkpoint
    virtual bool needs_trading_return() const {
        return false;
    }
};

/** Preserves the historical strict lower-validation-MSE checkpoint rule. */
class MinimumValidationMSECheckpointPolicy final : public CheckpointPolicy {
   public:
    string name() const override;
    bool should_replace(const ValidationMetrics& candidate, const ValidationMetrics& current_best) const override;
};

/** Selects checkpoints using strictly lower validation MAE. */
class MinimumValidationMAECheckpointPolicy final : public CheckpointPolicy {
   public:
    string name() const override;
    bool should_replace(const ValidationMetrics& candidate, const ValidationMetrics& current_best) const override;
};

/** Selects checkpoints using strictly higher validation trading return (needs --trading_file). */
class MaximumValidationReturnCheckpointPolicy final : public CheckpointPolicy {
   public:
    string name() const override;
    bool should_replace(const ValidationMetrics& candidate, const ValidationMetrics& current_best) const override;
    bool needs_trading_return() const override;
};

/**
 * Maps checkpoint metrics to a scalar score, lower is better. It is used as the genome's fitness and, in a
 * multi-objective search, as one of the search objectives (EvaluationPlan::objectives()).
 */
class FitnessPolicy {
   public:
    virtual ~FitnessPolicy() = default;

    virtual string name() const = 0;
    virtual double score(const ValidationMetrics& metrics) const = 0;

    // the metric's short name, as given to --fitness_metric / --objectives ("mse", "ls_sharpe", ...)
    virtual string metric_name() const = 0;
    // the metric in its own units (score() may negate it so that lower is better)
    virtual double reported_value(const ValidationMetrics& metrics) const {
        return score(metrics);
    }
    // true if the metric is a trading score (needs --trading_file)
    virtual bool needs_trading_data() const {
        return false;
    }
};

/** Preserves the historical scalar validation-MSE fitness. */
class ValidationMSEFitnessPolicy final : public FitnessPolicy {
   public:
    string name() const override;
    double score(const ValidationMetrics& metrics) const override;
    string metric_name() const override;
};

/** Uses validation MAE as the scalar fitness score. */
class ValidationMAEFitnessPolicy final : public FitnessPolicy {
   public:
    string name() const override;
    double score(const ValidationMetrics& metrics) const override;
    string metric_name() const override;
};

/** Validation trading return, negated (higher return is better); not computed (-EXAMM_MAX_DOUBLE) is the worst. */
class ValidationReturnFitnessPolicy final : public FitnessPolicy {
   public:
    string name() const override;
    double score(const ValidationMetrics& metrics) const override;
    string metric_name() const override;
    double reported_value(const ValidationMetrics& metrics) const override;
    bool needs_trading_data() const override;
};

/** Validation daily long-short Sharpe, negated (higher is better); not computed or undefined is the worst. */
class ValidationLSSharpeFitnessPolicy final : public FitnessPolicy {
   public:
    string name() const override;
    double score(const ValidationMetrics& metrics) const override;
    string metric_name() const override;
    double reported_value(const ValidationMetrics& metrics) const override;
    bool needs_trading_data() const override;
};

// The fitness policy for a metric name ("mse", "mae", "return", "ls_sharpe", case-insensitive); nullptr if unknown.
shared_ptr<const FitnessPolicy> fitness_policy_from_name(const string& metric);

/**
 * Immutable run-level objective configuration.
 *
 * Loss, checkpoint choice, and population fitness are intentionally separate:
 * changing one does not silently change either of the other two.
 *
 * objectives() are the search objectives (--objectives mse,ls_sharpe). With fewer than two the search is
 * single-objective and islands rank genomes by the scalar fitness, as in the original EXAMM. With two or more,
 * islands keep and select genomes by Pareto rank on these scores (NSGA-II) and a global Pareto archive is kept;
 * the fitness is then the first objective (global best genome, island extinction ranking, logs).
 */
class EvaluationPlan {
   private:
    shared_ptr<const TrainingLoss> training_loss_value;
    shared_ptr<const CheckpointPolicy> checkpoint_policy_value;
    shared_ptr<const FitnessPolicy> fitness_policy_value;
    vector<shared_ptr<const FitnessPolicy> > objectives_value;

   public:
    EvaluationPlan(
        shared_ptr<const TrainingLoss> training_loss, shared_ptr<const CheckpointPolicy> checkpoint_policy,
        shared_ptr<const FitnessPolicy> fitness_policy, vector<shared_ptr<const FitnessPolicy> > objectives = {}
    );

    const TrainingLoss& training_loss() const;
    const CheckpointPolicy& checkpoint_policy() const;
    const FitnessPolicy& fitness_policy() const;
    shared_ptr<const FitnessPolicy> fitness_policy_handle() const;
    const vector<shared_ptr<const FitnessPolicy> >& objectives() const;
    bool is_multi_objective() const;
};

/** The default plan, retaining EXAMM's current behavior exactly. */
const EvaluationPlan& default_evaluation_plan();

/**
 * Builds a run-level plan from optional MPI arguments:
 *   --training_loss mse
 *   --checkpoint_metric mse|mae|return
 *   --fitness_metric mse|mae|return|ls_sharpe
 *   --objectives <two or more of mse, mae, return, ls_sharpe>   (fitness becomes the first)
 * return and ls_sharpe need --trading_file (checked by configure_trading_from_arguments, trading_metric.hxx).
 * Exits with an error message on an unknown or conflicting setting.
 */
shared_ptr<const EvaluationPlan> evaluation_plan_from_arguments(const vector<string>& arguments);

#endif
