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
  2a    fewest days traded: per run, the front genome whose book was re-formed on the fewest validation days (its
        forecasts passed the sign check least often, so it paid the fewest transaction costs); ties -> lower
        validation MSE; mean over the runs. From core7_volatility_check.py: the share of validation days traded was
        the one validation score that predicted test return / Sharpe (fewer -> better) in both Pareto searches.
  2b    2a, but only among the run's front genomes whose validation MSE is within CAP of the panel-year's best (as
        1b); a run with no eligible genome is left out
The validation days traded come from core7_pareto_search_results.py's trade cache
(results/genome_frontier/pareto_search_trades.npz).

Against core7-ret (results/core7_main_repeats.csv, mean of seeds per panel-year), every variant gets: how many of
the 12 panel-years it beats, the mean difference, and the paired Wilcoxon signed-rank test over the 12 panel-years;
the per-run variants (main, 1b, 2a, 2b) also get a Mann-Whitney U test per panel-year (their runs vs the seeds).

Run on the Mac:   cd ~/Financial_toolbox && python3 core7_pareto_search_variants.py [--run <RUN>] [--cap 0.05]
Writes results/core7_pareto_search_variants.csv (per panel-year and variant), _variants_summary.csv and
_variants_tests.csv (Mann-Whitney per panel-year).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

RESULTS = Path(__file__).resolve().parent / "results"
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv[:-1] else "core7_examm_ret_pareto"
OUT = RUN.replace("core7_examm_ret_pareto", "core7_pareto_search")
CAP = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv[:-1] else 0.05
OBJ2 = "val_return_examm_%"
CACHE = RESULTS / "genome_frontier" / "pareto_search_trades.npz"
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


def add_val_days_traded(G):
    """val_trade_frac: share of the validation days on which the genome's book was re-formed (from the trade cache
    core7_pareto_search_results.py wrote). NaN where the cache has no entry."""
    if not CACHE.exists():
        sys.exit(f"missing {CACHE} -- run: python3 core7_pareto_search_results.py --run {RUN}")
    npz = np.load(CACHE)
    have = set(npz.files)
    frac = []
    for y, s, r, gid in zip(G["test_year"], G["set"], G["repeat"], G["genome_id"]):
        key = f"{RUN}|{int(y)}|{s}|{int(r)}|{int(gid)}|val|trades"
        if key in have:
            n_traded, n_days = npz[key]
            frac.append(n_traded / n_days if n_days else np.nan)
        else:
            frac.append(np.nan)
    G["val_trade_frac"] = frac
    n_missing = int(G["val_trade_frac"].isna().sum())
    if n_missing:
        print(f"!! {n_missing} of {len(G)} genome(s) have no cached validation trades (left out of 2a/2b) -- rerun "
              f"core7_pareto_search_results.py --run {RUN}")
    return G


def fewest_days_pick(c):
    """The genome of c with the lowest val_trade_frac (ties -> lower validation MSE). Returns one row."""
    c = c.dropna(subset=["val_trade_frac"])
    tied = c[c["val_trade_frac"] == c["val_trade_frac"].min()]
    return tied.loc[tied["val_mse_examm"].idxmin()]


def main():
    path = RESULTS / f"{OUT}_genomes.csv"
    if not path.exists():
        sys.exit(f"missing {path} -- run: python3 core7_pareto_search_results.py")
    G = pd.read_csv(path)
    G["chosen_as"] = G["chosen_as"].fillna("")
    G = add_val_days_traded(G)
    global OBJ2   # the run's second objective (LS Sharpe runs: val_objective2_examm), else the return
    OBJ2 = "val_objective2_examm" if "val_objective2_examm" in G and G["val_objective2_examm"].notna().any() \
        else "val_return_examm_%"
    rows, per_run = [], []

    def add(variant, y, s, panel, picked, n_candidates, runs=False):
        if runs:   # one pick per run: kept for the Mann-Whitney test against core7-ret's seeds
            per_run.extend({"variant": variant, "test_year": y, "set": s, "panel": panel,
                            "total_return_%": float(v)} for v in picked["total_return_%"])
        rows.append({"variant": variant, "test_year": y, "set": s, "panel": panel, "n_picked": len(picked),
                     "n_candidates": n_candidates, "val_mse": picked["val_mse_examm"].mean(),
                     "val_return_%": picked["val_return_examm_%"].mean(),
                     "val_days_traded_%": picked["val_trade_frac"].astype(float).mean() * 100,
                     **picked[TEST].astype(float).mean().to_dict()})

    for (y, s), cell in G.groupby(["test_year", "set"]):
        panel = cell["panel"].iloc[0]
        # main: the protocol's per-run choice (already in the genomes file)
        add("main: per-run choice, mean of runs", y, s, panel,
            cell[cell["chosen_as"].str.contains("Pareto choice", regex=False)], len(cell), runs=True)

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
            pd.DataFrame(picks), len(ok), runs=True)

        # 2a: per run, the front genome traded on the fewest validation days
        traded = cell.dropna(subset=["val_trade_frac"])
        if len(traded):
            picks = [fewest_days_pick(g) for _, g in traded.groupby("repeat")]
            add("2a: per-run fewest val days traded, mean of runs", y, s, panel, pd.DataFrame(picks), len(traded),
                runs=True)
        # 2b: 2a among the genomes within CAP of the panel-year's best validation MSE
        ok = traded[traded["val_mse_examm"] <= cell["val_mse_examm"].min() * (1 + CAP)]
        if len(ok):
            picks = [fewest_days_pick(g) for _, g in ok.groupby("repeat")]
            add(f"2b: per-run fewest val days traded within {CAP:.0%} of best val MSE, mean of runs", y, s, panel,
                pd.DataFrame(picks), len(ok), runs=True)

    V = pd.DataFrame(rows)
    for c in TEST + ["val_mse", "val_return_%", "val_days_traded_%"]:
        V[c] = V[c].astype(float)
    order = list(dict.fromkeys(V["variant"]))
    V["variant"] = pd.Categorical(V["variant"], order)
    V = V.sort_values(["variant", "test_year", "set"])

    base_path = RESULTS / "core7_main_repeats.csv"
    base_cells, b = None, None
    if base_path.exists():
        b = pd.read_csv(base_path)
        b = b[b["design"] == "retrain every year"]
        base_cells = b.groupby(["test_year", "set"])["total_return_%"].mean().rename("core7-ret mean of seeds (%)")

    S = V.groupby("variant", observed=True).agg(
        **{"val return (%)": ("val_return_%", "mean"), "test return (%)": ("total_return_%", "mean"),
           "Sharpe (mean of cells)": ("sharpe", "mean"), "max DD (%)": ("max_dd_%", "mean"),
           "Rank IC": ("test_rank_ic", "mean"), "val days traded (%)": ("val_days_traded_%", "mean"),
           "networks per panel-year": ("n_picked", "mean"), "candidates per panel-year": ("n_candidates", "mean")})
    if base_cells is not None:
        wide = V.pivot_table(index=["test_year", "set"], columns="variant", values="total_return_%", observed=True)
        diff = wide.sub(base_cells.reindex(wide.index), axis=0)
        S["better than core7-ret (of 12)"] = (diff > 0).sum().reindex(S.index)
        S["minus core7-ret (pp)"] = diff.mean().reindex(S.index)
        S["Wilcoxon p (12 panel-years)"] = pd.Series(
            {v: (wilcoxon(diff[v].dropna()).pvalue if diff[v].notna().sum() >= 6 and (diff[v].dropna() != 0).any()
                 else np.nan) for v in diff.columns}).reindex(S.index)
        print(f"core7-ret, mean of seeds: {base_cells.mean():.2f} % test return")

    pd.set_option("display.width", 220)
    print(f"\nSECONDARY ANALYSIS (chosen after the main results; the protocol's choice is 'main'), cap for 1b = {CAP:.0%}")
    print("Mean over the 12 panel-years:\n" + S.round(3).to_string())
    print("\nTest net return % per panel-year:\n"
          + V.pivot_table(index=["test_year", "panel"], columns="variant", values="total_return_%", observed=True)
          .round(2).to_string())
    T = pd.DataFrame()
    if b is not None and per_run:
        PR = pd.DataFrame(per_run)
        tests = []
        for (v, y, s), grp in PR.groupby(["variant", "test_year", "set"], sort=False):
            seeds = b[(b["test_year"] == y) & (b["set"] == s)]["total_return_%"].astype(float)
            if len(seeds) and len(grp):
                stat, p = mannwhitneyu(grp["total_return_%"], seeds, alternative="two-sided")
                tests.append({"variant": v, "test_year": y, "panel": grp["panel"].iloc[0], "n_runs": len(grp),
                              "n_core7_ret": len(seeds), "mean variant (%)": grp["total_return_%"].mean(),
                              "mean core7-ret (%)": seeds.mean(), "U": stat, "p": p})
        T = pd.DataFrame(tests)
        if len(T):
            print("\nMann-Whitney U per panel-year (the variant's runs vs core7-ret's seeds), p < 0.05 cells:")
            sig = T[T["p"] < 0.05]
            print(sig.round(4).to_string(index=False) if len(sig) else "  none")
            print("  (12 cells per variant: about 0.6 cells under 0.05 by chance; Bonferroni needs p < 0.0042)")
    V.to_csv(RESULTS / f"{OUT}_variants.csv", index=False)
    if len(T):
        T.to_csv(RESULTS / f"{OUT}_variants_tests.csv", index=False)
    S.reset_index().to_csv(RESULTS / f"{OUT}_variants_summary.csv", index=False)
    print(f"\nSaved {RESULTS / f'{OUT}_variants.csv'}, _variants_summary.csv and _variants_tests.csv "
          "(make_core7_pareto_search_workbook.py adds them as the 'Choice variants' sheet)")


if __name__ == "__main__":
    main()
