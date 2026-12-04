#!/bin/bash -l
#SBATCH -J examm_core7_exact_eval
#SBATCH -A cis251123
#SBATCH -p wholenode
#SBATCH --ntasks=128
#SBATCH -t 4:00:00
#SBATCH -o /anvil/scratch/x-dlopez6/experiments/examm_results/examm_%x_%A.output
#SBATCH -e /anvil/scratch/x-dlopez6/experiments/examm_results/examm_%x_%A.error
#SBATCH --mail-user=rsch_lopedieg@kean.edu
#SBATCH --mail-type=ALL
#
# Re-evaluates the core7 genomes as their search scored them:
#   --normalization_files   the normalization statistics recomputed exactly from the fold's *_train.csv then *_val.csv
#                           (older genome files store them rounded to 6 digits)
#   --repair_node_order     older genome files can hold their weights in a node order the old code later changed
#                           (copy() / write_equations() re-sorted equal-depth nodes without moving the weights); the
#                           order is restored and accepted only if the genome reproduces its stored validation MSE.
#                           A genome that cannot be repaired gets no forecasts and is reported as failed.
# Each finished folder records the genome's status in NODE_ORDER.txt; the job ends by writing node_order_summary.csv
# (in EXAMM-refactor/test_output) with one line per evaluated folder.
#
# Writes the forecasts into the same folders the Mac pipeline reads (existing forecasts there are replaced):
#   core7-ret   EXAMM-Extended/test_output/core7_examm_ret_<F>/<set>/<repeat>/  (final global best genome)
#                 evaluation_val/       fold F's validation year      (core7_main_results.py --pareto)
#                 evaluation_test/      test year F                   (retrain every year, mean over seeds)
#                 evaluation_test_y<Y>/ later test years Y > F        (never retrain)
#   Pareto      EXAMM-refactor/test_output/core7_examm_ret_pareto_<F>/<set>/<repeat>/  (every front genome + global best)
#                 evaluation_g<id>_val/, evaluation_g<id>_test/
# Each finished folder gets a marker file EVALUATED_EXACT_REPAIRED; a rerun skips those, so resubmitting only redoes
# what is missing (folders from the earlier version of this job, marked NORMALIZATION_EXACT, are redone). Runs ${SLURM_NTASKS} evaluations at a time (one evaluate_rnn per core).
#   sbatch scripts/rnn_examples/evaluate_core7_exact.sh                              (both experiments)
#   sbatch --export=ALL,ONLY=ret    scripts/rnn_examples/evaluate_core7_exact.sh    (core7-ret only)
#   sbatch --export=ALL,ONLY=pareto scripts/rnn_examples/evaluate_core7_exact.sh    (Pareto only)
#   sbatch --export=ALL,ONLY=pareto,PARETO_RUN=core7_examm_ret_pareto_lssharpe scripts/rnn_examples/evaluate_core7_exact.sh
# Do not change the locale (LC_ALL / LC_COLLATE) for this job: it decides the file order, as in the original runs.
# On a Mac (no Slurm): EXAMM_DIR=~/EXAMM-Extended REFACTOR_DIR=~/EXAMM-Extended \
#   EVALUATE=~/EXAMM-refactor/build/rnn_examples/evaluate_rnn SLURM_NTASKS=$(sysctl -n hw.ncpu) \
#   bash scripts/rnn_examples/evaluate_core7_exact.sh

command -v module >/dev/null 2>&1 && module load gcc/11.2.0 openmpi/4.1.6   # Anvil; skipped elsewhere (e.g. a Mac)

EXAMM="${EXAMM_DIR:-/anvil/scratch/x-dlopez6/experiments/EXAMM-Extended}"      # data and core7-ret runs
REFACTOR="${REFACTOR_DIR:-/anvil/scratch/x-dlopez6/experiments/EXAMM-refactor}"  # build and Pareto runs
EVALUATE="${EVALUATE:-$REFACTOR/build/rnn_examples/evaluate_rnn}"
YEARS="${YEARS:-2022 2023 2024}"
SETS="${SETS:-set1 set2 set3 set4}"
REPEATS="${REPEATS:-15 16 17 18 19 20 21 22 23 24}"
ONLY="${ONLY:-all}"
PARETO_RUN="${PARETO_RUN:-core7_examm_ret_pareto}"   # e.g. core7_examm_ret_pareto_lssharpe (SECOND=ls_sharpe runs)
PARALLEL="${SLURM_NTASKS:-8}"
# a path given as `env VAR=~/...` (zsh does not expand ~ there) arrives with a literal ~
EXAMM="${EXAMM/#\~/$HOME}"; REFACTOR="${REFACTOR/#\~/$HOME}"; EVALUATE="${EVALUATE/#\~/$HOME}"

if [ ! -x "$EVALUATE" ]; then
    echo "no $EVALUATE -- build EXAMM-refactor first" >&2; exit 1
fi
# an evaluate_rnn built before the fix silently ignores --normalization_files and would write rounded-normalization
# forecasts marked as exact
if ! grep -q "normalization_files" "$EVALUATE" || ! grep -q "repair_node_order" "$EVALUATE"; then
    echo "$EVALUATE does not support --normalization_files / --repair_node_order -- rebuild it from the latest code" >&2
    exit 1
fi

# one line per evaluation: genome | output folder | fold data folder (normalization) | evaluated data folder | split
tasks=$(mktemp)
add_task() {   # genome out fold_dir data_dir split
    [ -f "$2/EVALUATED_EXACT_REPAIRED" ] && return
    echo "$1|$2|$3|$4|$5" >> "$tasks"
}
final_best() { ls "$1"/global_best_genome_*.bin 2>/dev/null | sed 's/.*global_best_genome_\([0-9]*\)\.bin$/\1/' | sort -n | tail -1; }

missing=0
for F in $YEARS; do
    for s in $SETS; do
        fold="$EXAMM/datasets/panels_core7_examm_$F/$s"
        if ! ls "$fold"/*_train.csv >/dev/null 2>&1; then echo "!! no training files in $fold" >&2; missing=$((missing + 1)); continue; fi
        for r in $REPEATS; do
            if [ "$ONLY" != "pareto" ]; then
                run="$EXAMM/test_output/core7_examm_ret_$F/$s/$r"
                id=$(final_best "$run")
                if [ -z "$id" ]; then echo "!! core7-ret $F $s/$r: no global_best_genome" >&2; missing=$((missing + 1))
                else
                    g="$run/global_best_genome_$id.bin"
                    add_task "$g" "$run/evaluation_val" "$fold" "$fold" val
                    add_task "$g" "$run/evaluation_test" "$fold" "$fold" test
                    for Y in $YEARS; do
                        [ "$Y" -gt "$F" ] && add_task "$g" "$run/evaluation_test_y$Y" "$fold" "$EXAMM/datasets/panels_core7_examm_$Y/$s" test
                    done
                fi
            fi
            if [ "$ONLY" != "ret" ]; then
                run="$REFACTOR/test_output/${PARETO_RUN}_$F/$s/$r"
                if [ ! -f "$run/pareto_front.csv" ]; then echo "!! Pareto $F $s/$r: no pareto_front.csv" >&2; missing=$((missing + 1))
                else
                    ids=$( (tail -n +2 "$run/pareto_front.csv" | cut -d, -f1; final_best "$run") | sort -un)
                    for id in $ids; do
                        if [ -f "$run/pareto_genome_$id.bin" ]; then g="$run/pareto_genome_$id.bin"; else g="$run/global_best_genome_$id.bin"; fi
                        add_task "$g" "$run/evaluation_g${id}_val" "$fold" "$fold" val
                        add_task "$g" "$run/evaluation_g${id}_test" "$fold" "$fold" test
                    done
                fi
            fi
        done
    done
done

evaluate_one() {   # one task line
    IFS='|' read -r genome out fold data split <<< "$1"
    rm -rf "$out"; mkdir -p "$out"
    n_expected=$(ls "$data"/*_${split}.csv | wc -l)
    "$EVALUATE" --genome_file "$genome" \
        --testing_filenames "$data"/*_${split}.csv \
        --normalization_files "$fold"/*_train.csv "$fold"/*_val.csv \
        --repair_node_order --repair_validation_files "$fold"/*_val.csv \
        --time_offset 1 --output_directory "$out" \
        --std_message_level ERROR --file_message_level NONE > "$out/evaluate.err" 2>&1
    n=$(ls "$out"/*_${split}_predictions.csv 2>/dev/null | wc -l)
    if [ "$n" -eq "$n_expected" ]; then
        grep "node order:" "$out/evaluate.err" > "$out/NODE_ORDER.txt"
        rm -f "$out/evaluate.err" "$out/NORMALIZATION_EXACT"; touch "$out/EVALUATED_EXACT_REPAIRED"; echo ok
    else
        echo "FAILED $genome -> $out ($n of $n_expected files): $(head -c 300 "$out/evaluate.err")" >&2; echo failed
    fi
}
export -f evaluate_one
export EVALUATE

total=$(wc -l < "$tasks")
echo "$total evaluations to do ($PARALLEL at a time); $missing item(s) missing"
# one task per call; NUL-separated so it works with both GNU (Linux) and BSD (macOS) xargs
results=$(tr '\n' '\0' < "$tasks" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'evaluate_one "$1"' _)
rm -f "$tasks"
ok=$(echo "$results" | grep -c '^ok$'); failed=$(echo "$results" | grep -c '^failed$')
summary="$REFACTOR/test_output/node_order_summary.csv"
echo "folder,status" > "$summary"
# (sort -u: on a Mac both directories are usually the same, and each folder must be counted once)
for f in $(find "$EXAMM/test_output" "$REFACTOR/test_output" -name NODE_ORDER.txt 2>/dev/null | sort -u); do
    echo "$(dirname "$f"),$(sed 's/^node order: //; s/ (.*//' "$f")" >> "$summary"
done
echo "node order per evaluated folder: $summary"
echo "  as saved: $(grep -c ',as saved$' "$summary")  repaired: $(grep -c ',REPAIRED$' "$summary")  not repairable: $(grep -c 'NOT REPAIRABLE' "$summary")"
echo "evaluated $ok, failed $failed, missing $missing (already done before this run were skipped)"
[ "$failed" -eq 0 ] && [ "$missing" -eq 0 ]
