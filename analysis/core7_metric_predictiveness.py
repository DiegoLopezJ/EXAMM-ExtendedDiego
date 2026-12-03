#!/usr/bin/env python3
"""Which VALIDATION metric best predicts TEST performance? (to choose objectives for a future EXAMM search)

Nothing is re-trained or re-traded. For every genome that already has validation and test forecasts, computes
candidate validation metrics from its validation forecasts, then measures how well each metric ranks the genomes by
their test outcome (test net return, Sharpe and Rank IC of the paper's rule, already in the result CSVs).

Datasets (each used if present):
  pareto   every front genome of the Pareto search (results/core7_pareto_search_genomes.csv;
           test_output/core7_examm_ret_pareto_<Y>/<set>/<repeat>/evaluation_g<id>_{val,test})
  ret      core7-ret's final genome per seed (results/core7_main_repeats.csv, retrain every year;
           test_output/core7_examm_ret_<Y>/<set>/<repeat>/evaluation_{val,test}) -- searched by MSE only, so its
           validation returns were never optimized: the less biased of the two
Validation metrics (oriented so HIGHER = better; MSEs are negated):
  val_mse            MSE of the raw daily-return forecast (EXAMM's criterion, raw units)
  val_cs_mse         cross-sectional MSE: forecast and actual each minus that day's mean over the stocks
  val_rank_ic        mean daily Spearman correlation of forecast and next-day return across the stocks
  val_pearson_ic     the same, Pearson (the paper's IC)
  val_icir           mean daily Rank IC / its standard deviation (consistency)
  val_worst_q_ic     lowest of the four quarterly mean Rank ICs (robustness over the year)
  val_sign_acc       share of stock-days with the forecast's sign right
  val_hit_rate       share of days the predicted top K beat the predicted bottom K (gross)
  val_ls_mean        mean daily top-K minus bottom-K return, every day, no costs, no sign check (%/yr)
  val_ls_sharpe      Sharpe of that daily long-short spread
  val_return         the paper's rule on validation, costs on (total %, what the Pareto search optimized)
  val_paper_sharpe   Sharpe of the paper's rule on validation (pareto dataset, from the trade cache if present)
Scores per metric and test outcome, per dataset:
  mean Spearman      within each panel-year, Spearman correlation across genomes of the metric and the test outcome;
                     averaged over the 12 panel-years, with the number of positive panel-years and a t statistic
  choice gain        test net return of choosing by the metric minus the average genome (pp): pareto = the best
                     genome of each run's front (mean over runs); ret = the best of the 10 seeds
Caveat: the Pareto fronts were selected on validation MSE and return, so within them those two metrics have a
restricted range; the ret dataset has only 10 genomes per panel-year. Read the two together.

Run on the Mac:   cd ~/Financial_toolbox && python3 core7_metric_predictiveness.py [--k 10]
Writes results/core7_metric_predictiveness.csv (summary), _per_cell.csv and _genomes.csv (every genome's metrics).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core7_genome_frontier import EXAMM, RESULTS, WORK, read_predictions, ret_stats, scored_mask

K = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv[:-1] else 10
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv[:-1] else "core7_examm_ret_pareto"
OUT = RUN.replace("core7_examm_ret_pareto", "core7_pareto_search")
OUTCOMES = {"test_return": "total_return_%", "test_sharpe": "sharpe", "test_rank_ic": "test_rank_ic"}
DAYS = 252


def val_metrics(P, y, s):
    """Candidate validation metrics of one genome from its validation forecasts (P: days x stocks, EXAMM units)."""
    st = ret_stats(s)
    rows, keep = scored_mask(y, s, "val", len(P))
    F = (P * st["iqr"] + st["median"]).to_numpy()[keep]
    A = np.column_stack([rows[f"RET_raw_{t}"].to_numpy() for t in P.columns])[keep]
    ok = np.isfinite(F).all(axis=1) & np.isfinite(A).all(axis=1)
    F, A = F[ok], A[ok]
    rf = F.argsort(axis=1).argsort(axis=1).astype(float)
    ra = A.argsort(axis=1).argsort(axis=1).astype(float)

    def rowcorr(x, z):
        x = x - x.mean(axis=1, keepdims=True)
        z = z - z.mean(axis=1, keepdims=True)
        den = np.sqrt((x ** 2).sum(axis=1) * (z ** 2).sum(axis=1))
        return np.where(den > 0, (x * z).sum(axis=1) / np.where(den > 0, den, 1), np.nan)

    ric, pic = rowcorr(rf, ra), rowcorr(F, A)
    order = F.argsort(axis=1)
    top = np.take_along_axis(A, order[:, -K:], axis=1).mean(axis=1)
    bottom = np.take_along_axis(A, order[:, :K], axis=1).mean(axis=1)
    ls = top - bottom
    quarters = [q for q in np.array_split(ric, 4) if len(q)]
    return {
        "val_mse": -float(((F - A) ** 2).mean()),
        "val_cs_mse": -float((((F - F.mean(axis=1, keepdims=True)) - (A - A.mean(axis=1, keepdims=True))) ** 2).mean()),
        "val_rank_ic": float(np.nanmean(ric)),
        "val_pearson_ic": float(np.nanmean(pic)),
        "val_icir": float(np.nanmean(ric) / np.nanstd(ric)) if np.nanstd(ric) > 0 else np.nan,
        "val_worst_q_ic": float(min(np.nanmean(q) for q in quarters)),
        "val_sign_acc": float((np.sign(F) == np.sign(A)).mean()),
        "val_hit_rate": float((ls > 0).mean()),
        "val_ls_mean": float(ls.mean() * DAYS * 100),
        "val_ls_sharpe": float(ls.mean() / ls.std() * np.sqrt(DAYS)) if ls.std() > 0 else np.nan,
    }


def pareto_dataset():
    path = RESULTS / f"{OUT}_genomes.csv"
    if not path.exists():
        print(f"(no {path.name}: pareto dataset skipped)")
        return None
    G = pd.read_csv(path)
    cache_path = WORK / "pareto_search_trades.npz"
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    rows, missing = [], 0
    for _, g in G.iterrows():
        y, s, r, gid = int(g["test_year"]), g["set"], str(int(g["repeat"])), int(g["genome_id"])
        P = read_predictions(EXAMM / "test_output" / f"{RUN}_{y}" / s / r / f"evaluation_g{gid}_val", "val")
        if P is None:
            missing += 1
            continue
        m = val_metrics(P, y, s)
        vr = cache.get(f"{RUN}|{y}|{s}|{r}|{gid}|val")
        m["val_paper_sharpe"] = (float(vr.mean() / vr.std() * np.sqrt(DAYS))
                                 if vr is not None and vr.std() > 0 else np.nan)
        m["val_return"] = g["val_return_examm_%"]
        rows.append({"dataset": "pareto", "test_year": y, "set": s, "repeat": r, "genome": gid, **m,
                     **{o: g[c] for o, c in OUTCOMES.items()}})
    if missing:
        print(f"!! pareto: {missing} genome(s) without validation forecasts left out")
    return pd.DataFrame(rows)


def ret_dataset():
    path = RESULTS / "core7_main_repeats.csv"
    if not path.exists():
        print(f"(no {path.name}: ret dataset skipped)")
        return None
    B = pd.read_csv(path)
    B = B[(B["design"] == "retrain every year") & (B["fold"] == B["test_year"])]
    rows, missing = [], 0
    for _, b in B.iterrows():
        y, s, r = int(b["test_year"]), b["set"], str(int(b["repeat"]))
        P = read_predictions(EXAMM / "test_output" / f"core7_examm_ret_{y}" / s / r / "evaluation_val", "val")
        if P is None:
            missing += 1
            continue
        m = val_metrics(P, y, s)
        rows.append({"dataset": "ret", "test_year": y, "set": s, "repeat": r, "genome": -1, **m,
                     **{o: b[c] for o, c in OUTCOMES.items()}})
    if missing:
        print(f"!! ret: {missing} seed(s) without validation forecasts left out "
              "(sh scripts/rnn_examples/evaluate_core7_exact.sh writes evaluation_val)")
    return pd.DataFrame(rows)


def ret_val_return(D):
    """core7-ret's validation return and Sharpe of the paper's rule, per seed, from core7_main_results.py --pareto."""
    p = RESULTS / "core7_main_pareto.csv"
    if not p.exists():
        print("(no core7_main_pareto.csv: core7-ret's val_return / val_paper_sharpe left out -- "
              "run python3 core7_main_results.py --pareto)")
        return D
    v = pd.read_csv(p)
    v = v.assign(repeat=v["repeat"].astype(int).astype(str))[["test_year", "set", "repeat", "val_return_%", "val_sharpe"]]
    v = v.drop_duplicates(["test_year", "set", "repeat"]).rename(
        columns={"val_return_%": "val_return", "val_sharpe": "val_paper_sharpe"})
    return D.merge(v, on=["test_year", "set", "repeat"], how="left")


def score(D, metrics):
    cells, summary = [], []
    for (ds, y, s), c in D.groupby(["dataset", "test_year", "set"]):
        for m in metrics:
            if c[m].notna().sum() < 3:
                continue
            for o in OUTCOMES:
                rho = spearmanr(c[m], c[o], nan_policy="omit").statistic
                cells.append({"dataset": ds, "test_year": y, "set": s, "metric": m, "outcome": o, "spearman": rho})
            # choice gain: pick by the metric (pareto: per run, mean over runs; ret: best of the seeds)
            pool = c.dropna(subset=[m])
            if ds == "pareto":
                picks = pool.loc[pool.groupby("repeat")[m].idxmax()]
                gain = picks["test_return"].mean() - pool["test_return"].mean()
            else:
                gain = pool.loc[pool[m].idxmax(), "test_return"] - pool["test_return"].mean()
            cells.append({"dataset": ds, "test_year": y, "set": s, "metric": m, "outcome": "choice_gain_pp",
                          "spearman": gain})
    C = pd.DataFrame(cells)
    for (ds, m, o), g in C.groupby(["dataset", "metric", "outcome"]):
        v = g["spearman"].dropna()
        t = v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 and v.std(ddof=1) > 0 else np.nan
        summary.append({"dataset": ds, "metric": m, "outcome": o, "mean": v.mean(), "positive_cells": int((v > 0).sum()),
                        "cells": len(v), "t_stat": t})
    return pd.DataFrame(summary), C


def main():
    parts = [d for d in (pareto_dataset(), ret_dataset()) if d is not None and len(d)]
    if not parts:
        sys.exit("no genomes with validation forecasts found")
    if any((p["dataset"] == "ret").any() for p in parts):
        parts = [ret_val_return(p) if (p["dataset"] == "ret").all() else p for p in parts]
    D = pd.concat(parts, ignore_index=True)
    metrics = [c for c in D.columns if c.startswith("val_") and D[c].notna().any()]
    S, C = score(D, metrics)

    pd.set_option("display.width", 220)
    print(f"Genomes: " + ", ".join(f"{ds} {n}" for ds, n in D["dataset"].value_counts().items())
          + f"; K = {K}; higher metric = better (MSEs negated)")
    for ds in S["dataset"].unique():
        s = S[S["dataset"] == ds]
        wide = s.pivot(index="metric", columns="outcome", values="mean")
        pos = s.pivot(index="metric", columns="outcome", values="positive_cells")
        tst = s.pivot(index="metric", columns="outcome", values="t_stat")
        n = int(s["cells"].max())
        table = pd.DataFrame({
            "rho test return": wide.get("test_return"), "cells > 0": pos.get("test_return"),
            "t": tst.get("test_return"), "rho test Sharpe": wide.get("test_sharpe"),
            "rho test Rank IC": wide.get("test_rank_ic"), "choice gain (pp)": wide.get("choice_gain_pp"),
            "gain > 0": pos.get("choice_gain_pp")}).sort_values("rho test return", ascending=False)
        print(f"\n=== {ds}: mean over {n} panel-years of the within-cell Spearman correlation (validation metric vs "
              f"test outcome); choice gain = test return of choosing by the metric minus the average genome")
        print(table.round(3).to_string())
    print("\nRead: a useful objective has a positive correlation with test return in most of the 12 panel-years "
          "(|t| > ~2.2 for 11 degrees of freedom) in BOTH datasets, and a positive choice gain.")
    S.to_csv(RESULTS / "core7_metric_predictiveness.csv", index=False)
    C.to_csv(RESULTS / "core7_metric_predictiveness_per_cell.csv", index=False)
    D.to_csv(RESULTS / "core7_metric_predictiveness_genomes.csv", index=False)
    print(f"\nSaved {RESULTS / 'core7_metric_predictiveness.csv'}, _per_cell.csv and _genomes.csv")


if __name__ == "__main__":
    main()
