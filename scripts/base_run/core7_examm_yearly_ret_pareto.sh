#!/bin/bash -l
#SBATCH -J examm_core7_ret_pareto
#SBATCH -A cis251123
#SBATCH -p wholenode
#SBATCH --ntasks=128
#SBATCH -t 6:00:00
#SBATCH -o /anvil/scratch/x-dlopez6/experiments/examm_results/examm_%x_%A_%a.output
#SBATCH -e /anvil/scratch/x-dlopez6/experiments/examm_results/examm_%x_%A_%a.error
#SBATCH --mail-user=rsch_lopedieg@kean.edu
#SBATCH --mail-type=ALL
#
# MULTI-OBJECTIVE (validation MSE and validation return, Pareto) version of core7_examm_yearly_ret.sh: same data,
# folds (train <= Y-2, val = Y-1, test = Y + 40-day warm-up), inputs, RET target, settings and repeats 15..24, run
# with the EXAMM-refactor build and
#   --objectives mse,return     islands keep and select genomes by Pareto rank on (lower validation MSE, higher
#                               validation return), ties by crowding distance (NSGA-II; ported from EXAMM-MO)
#   --trading_file              <fold>/<set>/trading_validation.csv; the return is the paper's long-short 10/10 rule
#                               (sign check, costs on both legs) on the validation year (rnn/trading_metric.hxx)
# Training is MSE. Checkpoint selection (which epoch's weights each network keeps) is the lowest validation MSE,
# unless CHECKPOINT=return is exported. Fitness for the global best genome / extinction ranking / fitness_log.csv is
# the first objective, validation MSE. Each run also saves its Pareto archive: pareto_genome_<id>.bin (+ .gv, .txt)
# and pareto_front.csv (genome_id, val_mse, val_return, val_ls_sharpe, sizes), next to global_best_genome_<id>.bin.
# val_ls_sharpe is the daily long-short Sharpe of the same kept weights on the validation year (top 10 minus bottom
# 10 every day, no costs, no sign check); an objective with SECOND=ls_sharpe, otherwise reported only.
# The flags build the run's EvaluationPlan (rnn/evaluation.hxx): every MPI rank builds it from these arguments.
# Uses the EXAMM-refactor build; reads the data from EXAMM-Extended; writes its results to
#   EXAMM-refactor/test_output/core7_examm_ret_pareto_<YEAR>/<set>/<repeat>/        (CHECKPOINT=mse, the default)
#   EXAMM-refactor/test_output/core7_examm_ret_pareto_ckret_<YEAR>/<set>/<repeat>/  (CHECKPOINT=return)
#   sbatch --array=1-4 --export=ALL,YEAR=2022 scripts/base_run/core7_examm_yearly_ret_pareto.sh
# A repeat of the search next to the finished one (own folders):
#   sbatch --array=1-4 --export=ALL,YEAR=2022,RUN_TAG=v2 scripts/base_run/core7_examm_yearly_ret_pareto.sh
# MSE and the daily long-short Sharpe as the objectives (core7_examm_ret_pareto_lssharpe_<YEAR>):
#   sbatch --array=1-4 --export=ALL,YEAR=2022,SECOND=ls_sharpe scripts/base_run/core7_examm_yearly_ret_pareto.sh
# Small test first (one set, one repeat, 500 genomes; output ..._test_<YEAR>):
#   sbatch --array=1 --ntasks=16 -t 0:45:00 --export=ALL,YEAR=2022,PARETO_TEST=1 scripts/base_run/core7_examm_yearly_ret_pareto.sh
# A folder whose run already finished is skipped, so resubmitting only redoes missing or incomplete repeats.
# On the shared partition (fewer cores, starts sooner), e.g. 64 cores per set:
#   sbatch -p shared --ntasks=64 -t 36:00:00 --array=1-4 --export=ALL,YEAR=2022,SECOND=ls_sharpe,RUN_TAG=v2 scripts/base_run/core7_examm_yearly_ret_pareto.sh
# Optional: FOLDERS="15 16 17 18 19" runs only those repeats (split a set over two jobs; same output folders);
#   RUN_TIMEOUT=240m overrides the per-run limit (default 90 minutes at 128 cores, scaled up for fewer cores).

module load gcc/11.2.0 openmpi/4.1.6

EXAMM="/anvil/scratch/x-dlopez6/experiments/EXAMM-Extended"        # data only
REFACTOR="/anvil/scratch/x-dlopez6/experiments/EXAMM-refactor"     # build and results
YEAR="${YEAR:?set YEAR, e.g. sbatch --export=ALL,YEAR=2022 ...}"
SET="set${SLURM_ARRAY_TASK_ID:-1}"
FOLDERS="${FOLDERS:-15 16 17 18 19 20 21 22 23 24}"
MAX_GENOME=10000
CHECKPOINT="${CHECKPOINT:-mse}"
case "$CHECKPOINT" in
  mse)    RUN_NAME="core7_examm_ret_pareto" ;;
  return) RUN_NAME="core7_examm_ret_pareto_ckret" ;;
  *)      echo "CHECKPOINT must be mse or return, not '$CHECKPOINT'" >&2; exit 1 ;;
esac
# SECOND: the second objective next to validation MSE -- return (the default: the paper's rule, costs on) or
#   ls_sharpe (the daily long-short Sharpe: top 10 minus bottom 10 every day, no costs, no sign check);
#   SECOND=ls_sharpe writes to core7_examm_ret_pareto_lssharpe_<YEAR> (+ _ckret / RUN_TAG as usual)
SECOND="${SECOND:-return}"
case "$SECOND" in
  return)    ;;
  ls_sharpe) RUN_NAME="${RUN_NAME}_lssharpe" ;;
  *)         echo "SECOND must be return or ls_sharpe, not '$SECOND'" >&2; exit 1 ;;
esac
# RUN_TAG: a separate output folder for a new search, so finished runs are never skipped or overwritten
#   RUN_TAG=v2 -> core7_examm_ret_pareto_v2_<YEAR> (letters, digits, - and _ only)
if [ -n "$RUN_TAG" ]; then
    case "$RUN_TAG" in
      *[!A-Za-z0-9_-]*) echo "RUN_TAG may contain only letters, digits, - and _, not '$RUN_TAG'" >&2; exit 1 ;;
    esac
    RUN_NAME="${RUN_NAME}_${RUN_TAG}"
fi
if [ -n "$PARETO_TEST" ]; then
    FOLDERS="15"
    MAX_GENOME=500
    RUN_NAME="${RUN_NAME}_test"
fi
RUN_NAME="${RUN_NAME}_$YEAR"

DATAPATH="$EXAMM/datasets/panels_core7_examm_$YEAR/$SET"
TRADING_FILE="$DATAPATH/trading_validation.csv"
if ! ls $DATAPATH/*_train.csv >/dev/null 2>&1 || ! ls $DATAPATH/*_val.csv >/dev/null 2>&1; then
    echo "no train/val files in $DATAPATH -- run: python3 data_prep/split_core7_yearly.py --years $YEAR" >&2
    exit 1
fi
if [ ! -f "$TRADING_FILE" ]; then
    echo "no $TRADING_FILE -- run: python3 scripts/data_prep/write_core7_trading_files.py --years $YEAR" >&2
    exit 1
fi
if [ ! -x "$REFACTOR/build/mpi/examm_mpi" ]; then
    echo "no $REFACTOR/build/mpi/examm_mpi -- build EXAMM-refactor first" >&2
    exit 1
fi

INPUT_PARAMETERS="RET RET_CS_IN BA_SPREAD ILLIQUIDITY REV21_1 TURN_RATIO VOL21"
OUTPUT_PARAMETERS="RET"

# per-run limit: 90 minutes at 128 cores, scaled for fewer (64 cores -> 180m); RUN_TIMEOUT overrides it
RUN_TIMEOUT="${RUN_TIMEOUT:-$(( 90 * 128 / ${SLURM_NTASKS:-128} ))m}"
echo "$SET: repeats $FOLDERS on ${SLURM_NTASKS:-4} cores, at most $RUN_TIMEOUT per run"

failed=""
for FOLDER in $FOLDERS; do
    exp_name="$REFACTOR/test_output/$RUN_NAME/$SET/$FOLDER"

    # skip a repeat that already finished (fitness log reached max genomes)
    if [ -f "$exp_name/fitness_log.csv" ] && \
       [ "$(tail -1 "$exp_name/fitness_log.csv" | cut -d, -f1)" -ge $MAX_GENOME ] 2>/dev/null; then
        echo "$SET folder $FOLDER already finished, skipping"
        continue
    fi

    # retry up to 3 times if examm crashes; each attempt starts from an empty folder
    for attempt in 1 2 3; do
        rm -rf "$exp_name"
        mkdir -p "$exp_name"
        echo "Running EXAMM (Pareto on validation MSE and $SECOND, checkpoint: $CHECKPOINT) on $SET (folder $FOLDER, attempt $attempt), results: $exp_name"
        echo "###-------------------###"

        # timeout: safety net in case a crashed run hangs; the return is one extra validation pass per genome
        # (every epoch with CHECKPOINT=return), so allow more than the MSE runs' 45 minutes; fewer cores -> longer
        time timeout $RUN_TIMEOUT mpirun -np ${SLURM_NTASKS:-4} $REFACTOR/build/mpi/examm_mpi \
        --training_filenames $DATAPATH/*_train.csv \
        --validation_filenames $DATAPATH/*_val.csv \
        --trading_file $TRADING_FILE \
        --trading_k 10 \
        --objectives mse,$SECOND \
        --pareto_archive_size 50 \
        --checkpoint_metric $CHECKPOINT \
        --time_offset 1 \
        --input_parameter_names $INPUT_PARAMETERS \
        --output_parameter_names $OUTPUT_PARAMETERS \
        --normalize avg_std_dev \
        --number_islands 10 \
        --island_size 10 \
        --max_genomes $MAX_GENOME \
        --bp_iterations 20 \
        --num_mutations 2 \
        --learning_rate 0.001 \
        --extinction_event_generation_number 500 \
        --repeat_extinction \
        --island_ranking_method "EraseWorst" \
        --repopulation_method "bestGenome" \
        --islands_to_exterminate 1 \
        --save_genome_option the_best \
        --possible_node_types simple UGRNN MGU GRU delta LSTM \
        --output_directory $exp_name \
        --std_message_level ERROR \
        --file_message_level ERROR && break

        echo "$SET folder $FOLDER: attempt $attempt failed" >&2
        if [ $attempt -eq 3 ]; then
            failed="$failed $FOLDER"
        fi
    done
done

if [ -n "$failed" ]; then
    echo "$SET folders that failed all 3 attempts:$failed" >&2
    exit 1
fi
echo "$SET: all folders $FOLDERS finished ($RUN_NAME)"
