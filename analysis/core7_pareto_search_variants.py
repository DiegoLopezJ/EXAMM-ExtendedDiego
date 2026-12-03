#!/usr/bin/env python3
"""PARETO SEARCH, secondary analysis: two other ways of choosing from the same Pareto runs.

SECONDARY: chosen after the main results were seen, so these are a sensitivity check, not the protocol's result
(PARETO_SEARCH_PROTOCOL.md section 2 stays the main choice). Nothing is re-traded: every front genome's validation
and test scores are already in results/core7_pareto_search_genomes.csv (core7_pareto_search_results.py). Choices use
EXAMM's own validation numbers (val_mse_examm, val_return_examm_%), as the main choice does.

  main  (the protocol)  per run, the lowest rank sum among its own front, ranks over the fronts of all 10 runs;
                        mean over the 10 runs
  1a    the old method on the new runs: each run offers ONLY its lowest-validation-MSE genome (10 candidates per
        panel-year, all chosen by MSE); frontier of the 10 on (val MSE, val return); one pick = lowest rank sum
        (ranks among the 10, ties -> lower MSE). Reported as the paper's two cases:
          best case     the pick              vs  the lowest-val-MSE candidate
          average case  the frontier's mean   vs  the mean of the 10 candidates
  1b    the main choice, but only among front genomes whose validation MSE is within CAP of the panel-year's best
        (default 5 %; --cap 0.10 for 10 %); ranks over the eligible genomes of all runs; a run with no eligible
        genome is left out; mean over the runs

Run on the Mac:   cd ~/Financial_toolbox && python3 core7_pareto_search_variants.py [--cap 0.05]
Writes results/core7_pareto_search_variants.csv (per panel-year and variant) and _variants_summary.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv[:-1] else "core7_examm_ret_pareto"
OUT = RUN.replace("core7_examm_ret_pareto", "core7_pareto_search")
CAP = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv[:-1] else 0.05
OBJ2 = "val_return_examm_%"
TEST = ["total_return_%", "sharpe", "max_dd_%", "test_rank_ic", "test_ic_pearson", "test_mse"]


def frontier(c):
    """Candidates no other candidate beats on both lower validation MSE and higher validation return."""
    m, r = c["val_mse_examm"].to_numpy(), c[OBJ2].to_numpy()
    keep = [not np.any((m <= m[i]) & (r >= r[i]) & ((m < m[i]) | (r > r[i]))) for i in range(len(c))]
    return c[keep]


def rank_sum_pick(c, pool):
    """The lowest rank sum in c, ranks taken over pool (ties -> lower validation MSE). Returns one row of c."""
    score = (pool["val_mse_examm"].rank(method="min") + pool[OBJ2].rank(method="min", ascending=False))
    own = c.assign(score=score.loc[c.index])
    tied = own[own["score"] == own["score"].min()]
    return tied.loc[tied["val_mse_examm"].idxmin()]


def main():
    path = RESULTS / f"{OUT}_genomes.csv"
    if not path.exists():
        sys.exit(f"missing {path} -- run: python3 core7_pareto_search_results.py")
    G = pd.read_csv(path)
    G["chosen_as"] = G["chosen_as"].fillna("")
    global OBJ2   # the run's second objective (LS Sharpe runs: val_objective2_examm), else the return
    OBJ2 = "val_objective2_examm" if "val_objective2_examm" in G and G["val_objective2_examm"].notna().any() \
        else "val_return_examm_%"
    rows = []

    def add(variant, y, s, panel, picked, n_candidates):
        rows.append({"variant": variant, "test_year": y, "set": s, "panel": panel, "n_picked": len(picked),
                     "n_candidates": n_candidates, "val_mse": picked["val_mse_examm"].mean(),
                     "val_return_%": picked["val_return_examm_%"].mean(), **picked[TEST].mean().to_dict()})

    for (y, s), cell in G.groupby(["test_year", "set"]):
        panel = cell["panel"].iloc[0]
        # main: the protocol's per-run choice (already in the genomes file)
        add("main: per-run choice, mean of runs", y, s, panel,
            cell[cell["chosen_as"].str.contains("Pareto choice", regex=False)], len(cell))

        # 1a: one candidate per run, its lowest-MSE genome
        cand = cell.loc[cell.groupby("repeat")["val_mse_examm"].idxmin()]
        front = frontier(cand)
        pick = rank_sum_pick(front, cand)
        add("1a best case: Pareto pick of the 10 run-best-MSE genomes", y, s, panel, pick.to_frame().T, len(cand))
        add("1a best case: lowest val MSE of the 10", y, s, panel,
            cand.loc[[cand["val_mse_examm"].idxmin()]], len(cand))
        add("1a average case: mean of the frontier", y, s, panel, front, len(cand))
        add("1a average case: mean of the 10 candidates", y, s, panel, cand, len(cand))

        # 1b: the main choice among genomes within CAP of the panel-year's best validation MSE
        ok = cell[cell["val_mse_examm"] <= cell["val_mse_examm"].min() * (1 + CAP)]
        picks = [rank_sum_pick(g, ok) for _, g in ok.groupby("repeat")]
        add(f"1b: per-run choice within {CAP:.0%} of best val MSE, mean of runs", y, s, panel,
            pd.DataFrame(picks), len(ok))

    V = pd.DataFrame(rows)
    for c in TEST + ["val_mse", "val_return_%"]:
        V[c] = V[c].astype(float)
    order = list(dict.fromkeys(V["variant"]))
    V["variant"] = pd.Categorical(V["variant"], order)
    V = V.sort_values(["variant", "test_year", "set"])

    base_path = RESULTS / "core7_main_repeats.csv"
    base_cells = None
    if base_path.exists():
        b = pd.read_csv(base_path)
        b = b[b["design"] == "retrain every year"]
        base_cells = b.groupby(["test_year", "set"])["total_return_%"].mean().rename("core7-ret mean of seeds (%)")

    S = V.groupby("variant", observed=True).agg(
        **{"val return (%)": ("val_return_%", "mean"), "test return (%)": ("total_return_%", "mean"),
           "Sharpe (mean of cells)": ("sharpe", "mean"), "Rank IC": ("test_rank_ic", "mean"),
           "networks per panel-year": ("n_picked", "mean"), "candidates per panel-year": ("n_candidates", "mean")})
    if base_cells is not None:
        wide = V.pivot_table(index=["test_year", "set"], columns="variant", values="total_return_%", observed=True)
        diff = wide.sub(base_cells.reindex(wide.index), axis=0)
        S["better than core7-ret (of 12)"] = (diff > 0).sum().reindex(S.index)
        S["minus core7-ret (pp)"] = diff.mean().reindex(S.index)
        print(f"core7-ret, mean of seeds: {base_cells.mean():.2f} % test return")

    pd.set_option("display.width", 220)
    print(f"\nSECONDARY ANALYSIS (chosen after the main results; the protocol's choice is 'main'), cap for 1b = {CAP:.0%}")
    print("Mean over the 12 panel-years:\n" + S.round(3).to_string())
    print("\nTest net return % per panel-year:\n"
          + V.pivot_table(index=["test_year", "panel"], columns="variant", values="total_return_%", observed=True)
          .round(2).to_string())
    V.to_csv(RESULTS / f"{OUT}_variants.csv", index=False)
    S.reset_index().to_csv(RESULTS / f"{OUT}_variants_summary.csv", index=False)
    print(f"\nSaved {RESULTS / f'{OUT}_variants.csv'} and _variants_summary.csv "
          "(make_core7_pareto_search_workbook.py adds them as the 'Choice variants' sheet)")


if __name__ == "__main__":
    main()
