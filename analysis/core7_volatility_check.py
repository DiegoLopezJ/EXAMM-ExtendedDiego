#!/usr/bin/env python3
"""VOLATILITY CHECK: which validation score of a network predicts how it does on the test year?

Question: would a volatility objective (or the paper rule's Sharpe) make a better second search objective than
validation return or the daily long-short Sharpe? Answered with the networks already searched, before any new run.

For every front network of the given Pareto run(s), from the daily net returns that core7_pareto_search_results.py
cached (the paper's rule: K = 10, sign check, costs on -- the test rule), on the validation year:
    val_vol_%              annualized volatility of the daily net returns        (lower = better)
    val_downside_vol_%     annualized volatility of the negative days only       (lower = better)
    val_max_dd_%           maximum drawdown                                      (lower = better)
    val_paper_sharpe       Sharpe of the daily net returns (return / volatility) (higher = better)
    val_trade_frac         share of days the book was re-formed (low = timid: the sign check mostly held)
next to the scores the runs already have: val_mse (lower = better), val_return_% and val_ls_sharpe (higher = better),
val_rank_ic (higher = better). Each is set against the network's test year: test return, Sharpe, volatility and
max drawdown.

Networks are compared WITHIN each panel and test year (12 groups: a panel-year's level of return and volatility
says nothing about a network), as
    Spearman correlation of the validation score with the test outcome, per group, then the mean over the groups,
      oriented so that > 0 means "better on validation -> better on test" (lower-is-better scores are flipped)
    groups positive: in how many of the 12 groups that oriented correlation is > 0
    p (sign test): two-sided binomial test of that count against 6 of 12 (chance)
    top - bottom 20%: mean test outcome of the networks in the best fifth on the validation score minus the worst
      fifth, per group, then the mean over the groups (in the outcome's units)

Run on the Mac, after core7_pareto_search_results.py (it reads its genomes file and trade cache):
    cd ~/Financial_toolbox && python3 core7_volatility_check.py --run core7_examm_ret_pareto_lssharpe_v2
    python3 core7_volatility_check.py --run core7_examm_ret_pareto_lssharpe_v2 --run core7_examm_ret_pareto
      (several runs: each is reported on its own, then all together)
Writes results/core7_volatility_check_<runs>.csv (the table) and _genomes.csv (every network's scores).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

RESULTS = Path(__file__).resolve().parent / "results"
CACHE = RESULTS / "genome_frontier" / "pareto_search_trades.npz"
TRADING_DAYS = 252
GROUP = ["test_year", "set"]

# validation score -> (label, True if higher is better)
SCORES = {
    "val_mse": ("val MSE", False),
    "val_return_%": ("val return (paper rule)", True),
    "val_ls_sharpe": ("val LS Sharpe (daily, no costs)", True),
    "val_rank_ic": ("val rank IC", True),
    "val_paper_sharpe": ("val Sharpe (paper rule)", True),
    "val_vol_%": ("val volatility (paper rule)", False),
    "val_downside_vol_%": ("val downside volatility", False),
    "val_max_dd_%": ("val max drawdown", False),
    "val_trade_frac": ("val share of days traded", True),
}
# test outcome -> (label, True if higher is better)
OUTCOMES = {
    "total_return_%": ("test return %", True),
    "sharpe": ("test Sharpe", True),
    "test_vol_%": ("test volatility %", False),
    "max_dd_%": ("test max drawdown %", False),
}


def runs_from_args():
    runs = [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--run"]
    if not runs:
        sys.exit("usage: python3 core7_volatility_check.py --run <RUN> [--run <RUN> ...]\n"
                 "  e.g. --run core7_examm_ret_pareto_lssharpe_v2 --run core7_examm_ret_pareto")
    return runs


def ann_vol(r):
    return float(np.std(r) * math.sqrt(TRADING_DAYS) * 100) if len(r) > 1 else np.nan


def downside_vol(r):
    neg = np.minimum(r, 0.0)   # the semideviation: positive days count as 0
    return float(np.sqrt(np.mean(neg ** 2)) * math.sqrt(TRADING_DAYS) * 100) if len(r) > 1 else np.nan


def max_dd(r):
    value = np.cumprod(1 + r)
    return float((1 - value / np.maximum.accumulate(value)).max() * 100) if len(r) else np.nan


def sharpe(r):
    sd = np.std(r)
    return float(np.mean(r) / sd * math.sqrt(TRADING_DAYS)) if len(r) > 1 and sd > 1e-12 else np.nan


def load_run(run, cache):
    out = run.replace("core7_examm_ret_pareto", "core7_pareto_search")
    path = RESULTS / f"{out}_genomes.csv"
    if not path.exists():
        sys.exit(f"missing {path} -- run: python3 core7_pareto_search_results.py --run {run}")
    G = pd.read_csv(path)
    G["run"] = run
    # the daily LS Sharpe as EXAMM saved it (runs built before the column have none)
    G["val_ls_sharpe"] = G["val_ls_sharpe_examm"] if "val_ls_sharpe_examm" in G else np.nan
    rows, missing = [], 0
    for _, g in G.iterrows():
        key = f"{run}|{int(g['test_year'])}|{g['set']}|{int(g['repeat'])}|{int(g['genome_id'])}"
        if f"{key}|val" not in cache or f"{key}|test" not in cache:
            missing += 1
            rows.append({})
            continue
        v = np.asarray(cache[f"{key}|val"], dtype=float)
        t = np.asarray(cache[f"{key}|test"], dtype=float)
        n_traded, n_days = cache[f"{key}|val|trades"]
        rows.append({"val_vol_%": ann_vol(v), "val_downside_vol_%": downside_vol(v), "val_max_dd_%": max_dd(v),
                     "val_paper_sharpe": sharpe(v), "val_trade_frac": n_traded / n_days if n_days else np.nan,
                     "test_vol_%": ann_vol(t)})
    if missing:
        print(f"!! {run}: {missing} of {len(G)} network(s) have no cached trades -- rerun "
              f"core7_pareto_search_results.py --run {run} (left out)")
    G = pd.concat([G.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return G.dropna(subset=["val_vol_%"])


def predictiveness(G):
    """One row per validation score x test outcome: within-group correlations and top-bottom spreads."""
    rows = []
    for score, (slabel, s_up) in SCORES.items():
        for outcome, (olabel, o_up) in OUTCOMES.items():
            sign = (1 if s_up else -1) * (1 if o_up else -1)   # > 0: better on validation -> better on test
            rhos, spreads = [], []
            for _, grp in G.groupby(GROUP):
                d = grp[[score, outcome]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(d) < 10 or d[score].nunique() < 3:
                    continue
                rho = spearmanr(d[score], d[outcome]).correlation
                if np.isfinite(rho):
                    rhos.append(sign * rho)
                ranked = d[score].rank(pct=True, ascending=s_up)   # high pct = better on validation
                best, worst = d.loc[ranked > 0.8, outcome], d.loc[ranked <= 0.2, outcome]
                if len(best) and len(worst):
                    spreads.append(best.mean() - worst.mean())
            if not rhos:
                continue
            pos = int(sum(r > 0 for r in rhos))
            rows.append({"validation score": slabel, "test outcome": olabel, "groups": len(rhos),
                         "mean oriented Spearman": np.mean(rhos), "groups positive": pos,
                         "p (sign test)": binomtest(pos, len(rhos), 0.5).pvalue,
                         "top - bottom 20% (outcome units)": np.mean(spreads) if spreads else np.nan,
                         "score": score, "outcome": outcome})
    return pd.DataFrame(rows)


def show(P, title):
    print(f"\n{title}")
    print("  oriented Spearman > 0 = better on validation -> better on test (mean over panel-years);"
          " top-bottom = best fifth minus worst fifth on the validation score")
    for outcome, (olabel, _) in OUTCOMES.items():
        t = P[P["outcome"] == outcome].sort_values("mean oriented Spearman", ascending=False)
        if t.empty:
            continue
        print(f"\n  -> {olabel}")
        print(t[["validation score", "mean oriented Spearman", "groups positive", "groups", "p (sign test)",
                 "top - bottom 20% (outcome units)"]].round(4).to_string(index=False))


def timidity(G):
    """Is low validation volatility just trading less? Within-group Spearman of val volatility with the share of
    days traded and with the size of the forecasts' bets (val return magnitude)."""
    rows = []
    for _, grp in G.groupby(GROUP):
        d = grp[["val_vol_%", "val_trade_frac", "total_return_%", "test_vol_%"]].dropna()
        if len(d) >= 10:
            rows.append({"vol~days traded": spearmanr(d["val_vol_%"], d["val_trade_frac"]).correlation,
                         "val vol~test vol": spearmanr(d["val_vol_%"], d["test_vol_%"]).correlation})
    return pd.DataFrame(rows).mean()


def main():
    runs = runs_from_args()
    if not CACHE.exists():
        sys.exit(f"missing {CACHE} -- run core7_pareto_search_results.py first")
    cache = np.load(CACHE)
    cache = {k: cache[k] for k in cache.files}
    frames = [load_run(r, cache) for r in runs]
    tables = []
    for run, G in zip(runs, frames):
        P = predictiveness(G).assign(run=run)
        show(P, f"=== {run}: {len(G)} networks, {G.groupby(GROUP).ngroups} panel-years ===")
        t = timidity(G)
        print(f"\n  timidity check (mean within-group Spearman): val volatility vs share of days traded "
              f"{t.get('vol~days traded', np.nan):+.3f}; val volatility vs test volatility (persistence) "
              f"{t.get('val vol~test vol', np.nan):+.3f}")
        tables.append(P)
    if len(frames) > 1:
        # pooled: a panel-year of each run stays its own group (the runs searched different objectives)
        A = pd.concat(frames, ignore_index=True)
        A["set"] = A["run"] + "|" + A["set"].astype(str)
        P = predictiveness(A).assign(run="all runs")
        show(P, f"=== all runs together: {len(A)} networks, {A.groupby(GROUP).ngroups} run x panel-years ===")
        tables.append(P)
        A["set"] = A["set"].str.split("|").str[-1]
        G_all = A
    else:
        G_all = frames[0]
    tag = "_".join(r.replace("core7_examm_ret_pareto", "").strip("_") or "return" for r in runs)
    out = RESULTS / f"core7_volatility_check_{tag}.csv"
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    keep = ["run", "test_year", "set", "repeat", "genome_id", "chosen_as"] + list(SCORES) + list(OUTCOMES)
    G_all[[c for c in keep if c in G_all]].to_csv(out.with_name(out.stem + "_genomes.csv"), index=False)
    print(f"\nSaved {out} and {out.with_name(out.stem + '_genomes.csv').name}")
    print("Reading it: a validation score is worth searching on only if its oriented Spearman with TEST RETURN or "
          "TEST SHARPE is clearly > 0 in most panel-years (groups positive near 12, small p). A score that only "
          "predicts test volatility / drawdown predicts risk, not profit.")


if __name__ == "__main__":
    main()
