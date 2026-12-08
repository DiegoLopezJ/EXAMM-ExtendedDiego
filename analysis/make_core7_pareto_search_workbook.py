#!/usr/bin/env python3
"""PARETO SEARCH, step 4 (workbook): the Pareto EXAMM search next to core7-ret and the paper, in the layout of
core7_main.xlsx (make_core7_main_workbook.py). Nothing is re-traded.

Reads (results/):
  core7_pareto_search_genomes.csv, _repeats.csv        core7_pareto_search_results.py
  genome_frontier/pareto_search_trades.npz             its daily returns (for the 2022-2024 joined Sharpe / MDD)
  core7_main_repeats.csv, _repeats_table8.csv          core7_main_results.py --pareto (core7-ret, mean of the seeds)
  core7_main_benchmarks.csv                            your buy-and-hold / equal weight (optional)
  core7_volatility_check_*.csv                         core7_volatility_check.py (optional: the Score vs test sheet)
Writes results/core7_pareto_search.xlsx:
  Summary          paper, core7-ret and the Pareto search per test year and 2022-2024 (return, Sharpe, MDD, IC);
                   Sharpe twice: over 2022-2024 joined, and the mean over the 12 panel-years (the poster's Sharpe)
  Compare          core7_pareto_search_compare.py's T2 (what it prints to step8_compare.log): every metric as the
                   mean over the runs / seeds, per test year, per panel and overall
  Per set          V1-V4 separately and averaged, per design and test year (paper's Table 7 style)
  Table 5          every panel and test year next to the paper's Table 5, with a bar chart
  Table 8          per panel, then averaged over V1-V4 (paper's Table 8 style)
  Tests            Mann-Whitney U per panel-year (10 core7-ret seeds vs 10 Pareto-choice runs), paired Wilcoxon
  Val vs test      the Pareto search's validation return against its test return
  Model size       the chosen genomes' size, mean over the runs
  Pareto repeats   every run and test year: the Pareto choice and the two front ends
  Front genomes    every genome of every front: EXAMM's and Python's validation return, test scores
  Score vs test    which validation score predicts test return / Sharpe / risk: mean within-panel-year Spearman
                   (core7_volatility_check.py, this run's rows; left out when that CSV is missing)
  Notes            method and caveats
Run on the Mac after core7_pareto_search_results.py and core7_main_results.py --pareto:
    cd ~/Financial_toolbox && python3 make_core7_pareto_search_workbook.py
    python3 make_core7_pareto_search_workbook.py --run core7_examm_ret_pareto_ckret   (CHECKPOINT=return runs)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from core7_genome_frontier import metrics
from core7_pareto_search_compare import aggregated, tests, val_vs_test
from core7_pareto_search_compare import load as load_compare

RESULTS = Path(__file__).resolve().parent / "results"
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv[:-1] else "core7_examm_ret_pareto"
OUT = RUN.replace("core7_examm_ret_pareto", "core7_pareto_search")
XLSX = RESULTS / f"{OUT}.xlsx"
YEARS = [2022, 2023, 2024]
PANELS = ["V1", "V2", "V3", "V4"]
# the paper's numbers (as make_core7_main_workbook.py)
PAPER = {"2022": 15.46, "2023": 9.07, "2024": 8.52, "mean": 11.02, "ic": 0.0106, "sharpe": 0.74, "mdd": -10.76}
PAPER_EW = {"2022": -17.39, "2023": 3.99, "2024": -0.93, "mean": -4.78}
SHOW_PAPER_EW = False      # the paper's equal-weight row in Summary; set True (or pass --paper-ew) to show it
SHOW_PAPER_EW = SHOW_PAPER_EW or "--paper-ew" in sys.argv
PAPER_T5 = {("V1", 2022): (-7.16, -14.26, -4.63), ("V1", 2023): (5.18, -1.67, 21.34), ("V1", 2024): (-4.73, -9.92, 17.19),
            ("V2", 2022): (-11.42, -18.91, 35.22), ("V2", 2023): (15.37, 7.40, 16.92), ("V2", 2024): (12.13, 3.46, 13.80),
            ("V3", 2022): (-11.39, -19.08, 36.68), ("V3", 2023): (14.77, 7.05, -3.82), ("V3", 2024): (13.11, 3.89, -2.88),
            ("V4", 2022): (-10.25, -17.33, -5.43), ("V4", 2023): (9.41, 3.16, 1.84), ("V4", 2024): (6.69, -1.14, 5.96)}

BASE = "core7-ret: MSE search, MEAN OF 10 SEEDS"
HIGH = f"highest val {'LS Sharpe' if 'lssharpe' in RUN else 'return'} end"   # the front's other end
CHOICE_LABEL = {"Pareto choice": "Pareto search: Pareto choice, MEAN OF 10 RUNS",
                "lowest val MSE end": "Pareto search: lowest val MSE end, mean of 10 runs",
                HIGH: f"Pareto search: {HIGH}, mean of 10 runs"}
DESIGNS = [BASE] + list(CHOICE_LABEL.values())

F = "Arial"
HDR_FILL, HDR_FONT = PatternFill("solid", fgColor="1F3864"), Font(name=F, bold=True, color="FFFFFF")
GOOD, BAD, PAPER_FILL, FLAG = (PatternFill("solid", fgColor=c) for c in ("E2EFDA", "FBE5E5", "DDEBF7", "FFF2CC"))
MAIN_FILL = PatternFill("solid", fgColor="FFF8E1")      # the main comparison rows (core7-ret and the Pareto choice)
CHOSEN = PatternFill("solid", fgColor="FCE4D6")
EDGE = Side(style="thin", color="BFBFBF")
BORDER = Border(left=EDGE, right=EDGE, top=EDGE, bottom=EDGE)


def need(name, how):
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"missing {path} -- run: {how}")
    return pd.read_csv(path)


genomes = need(f"{OUT}_genomes.csv", "python3 core7_pareto_search_results.py")
new = need(f"{OUT}_repeats.csv", "python3 core7_pareto_search_results.py")
base_all = need("core7_main_repeats.csv", "python3 core7_main_results.py --pareto")
base = base_all[base_all["design"] == "retrain every year"].copy()
base8_path = RESULTS / "core7_main_repeats_table8.csv"
base8 = pd.read_csv(base8_path) if base8_path.exists() else None
bench_path = RESULTS / "core7_main_benchmarks.csv"
bench = pd.read_csv(bench_path) if bench_path.exists() else None
cache_path = RESULTS / "genome_frontier" / "pareto_search_trades.npz"
cache = dict(np.load(cache_path)) if cache_path.exists() else None
if cache is None:
    print(f"!! {cache_path} missing -- the Pareto search's 2022-2024 Sharpe / MDD are left empty "
          "(rerun core7_pareto_search_results.py)")
genomes["chosen_as"] = genomes["chosen_as"].fillna("")
vname = {s: f"V{i + 1}" for i, s in enumerate(sorted(base["set"].unique()))}

# every design as one table: design, test_year, set, panel, repeat + metrics
new["design"] = new["choice"].map(CHOICE_LABEL)
base["design"] = BASE
COLS = ["design", "test_year", "set", "panel", "repeat", "total_return_%", "sharpe", "max_dd_%", "test_mse",
        "test_rank_ic", "test_ic_pearson"]
both = pd.concat([base[COLS], new[COLS + ["genome_id"]]], ignore_index=True)


def table7(design):
    d = both[both["design"] == design]
    t = d.pivot_table(index="test_year", columns="panel", values="total_return_%", aggfunc="mean")
    t = t[[p for p in PANELS if p in t.columns]]
    t["Average V1-V4"] = t.mean(axis=1)
    t.loc["Mean"] = t.mean(axis=0)
    return t


def table8(design):
    """Per panel and run: Rank IC, Pearson IC and net return as the mean of the years, Sharpe and MDD over 2022-2024
    joined (the runs paired by repeat number across the folds, as core7_main_results.py pairs the seeds); then the
    mean over the runs, then over V1-V4."""
    if design == BASE:
        if base8 is None:
            return None
        t = base8[base8["design"] == "retrain every year"].drop(columns="design").set_index("panel")
        return t
    choice = next(c for c, label in CHOICE_LABEL.items() if label == design)
    d = new[new["choice"] == choice]
    rows = []
    for (s, r), g in d.groupby(["set", "repeat"]):
        row = {"panel": vname[s], "Rank IC (Spearman)": g["test_rank_ic"].mean(), "IC (Pearson)": g["test_ic_pearson"].mean(),
               "Net (%) mean of years": g["total_return_%"].mean(), "Sharpe (2022-24)": np.nan, "MDD (%)": np.nan}
        if cache is not None and g["test_year"].nunique() == len(YEARS):
            keys = [f"{RUN}|{y}|{s}|{r}|{int(g.loc[g['test_year'] == y, 'genome_id'].iloc[0])}|test" for y in YEARS]
            if all(k in cache for k in keys):
                m = metrics(np.concatenate([cache[k] for k in keys]))
                row["Sharpe (2022-24)"], row["MDD (%)"] = m["sharpe"], -m["max_dd_%"]
        rows.append(row)
    pr = pd.DataFrame(rows)
    t = pr.groupby("panel").mean()
    t["Sharpe sd over repeats"] = pr.groupby("panel")["Sharpe (2022-24)"].std()
    t.loc["Average V1-V4"] = t.mean(axis=0)
    return t


T7 = {d: table7(d) for d in DESIGNS}

# core7_pareto_search_compare.py's T2 (step8_compare.log): every metric as the mean over all rows (run x panel x year)
T2 = aggregated(load_compare()[2])
T2_NAME = {BASE: "core7-ret (mean of seeds)", **{label: f"Pareto search: {c}" for c, label in CHOICE_LABEL.items()}}
t2_all = T2[T2["level"] == "overall"].set_index("experiment")


def t2(design, col):
    name = T2_NAME[design]
    return float(t2_all.loc[name, col]) if name in t2_all.index else None
T8 = {d: table8(d) for d in DESIGNS}


def t8(design, col, panel="Average V1-V4"):
    t = T8[design]
    return float(t.loc[panel, col]) if t is not None and panel in t.index and col in t else None


# ---------------------------------------------------------------- Summary ----
rows = [{"Strategy": "Paper: EXAMM (Tables 7-8)", **{f"{y} return (%)": PAPER[str(y)] for y in YEARS},
         "Mean return (%)": PAPER["mean"], "Sharpe (2022-24)": PAPER["sharpe"], "Max drawdown (%)": PAPER["mdd"],
         "IC (Pearson)": PAPER["ic"]}]
if SHOW_PAPER_EW:
    rows.append({"Strategy": "Paper: equal weight", **{f"{y} return (%)": PAPER_EW[str(y)] for y in YEARS},
                 "Mean return (%)": PAPER_EW["mean"]})
for d in DESIGNS:
    t = T7[d]
    sel = both[both["design"] == d]
    val = new[new["design"] == d]["val_return_%"].mean() if d != BASE else None
    rows.append({"Strategy": d, **{f"{y} return (%)": t.loc[y, "Average V1-V4"] for y in YEARS},
                 "Mean return (%)": t.loc["Mean", "Average V1-V4"], "Sharpe (2022-24)": t8(d, "Sharpe (2022-24)"),
                 "Sharpe (mean of 12 panel-years)": t2(d, "sharpe"),
                 "Max drawdown (%)": t8(d, "MDD (%)"), "IC (Pearson)": t8(d, "IC (Pearson)"),
                 "Rank IC": t8(d, "Rank IC (Spearman)"), "Test MSE": sel["test_mse"].mean(),
                 "Validation return (%)": val})
summary = pd.DataFrame(rows)
cols = list(summary.columns)
cols.remove("Sharpe (mean of 12 panel-years)")
cols.insert(cols.index("Sharpe (2022-24)") + 1, "Sharpe (mean of 12 panel-years)")
summary = summary[cols]

# ---------------------------------------------------------------- Per set ----
parts = []
for d in DESIGNS:
    t = T7[d].reset_index().rename(columns={"test_year": "Test year"})
    t.insert(0, "Design", d)
    parts.append(t)
per_set = pd.concat(parts, ignore_index=True)

# ---------------------------------------------------------------- Table 5 ----
def own_bench(panel, year, col):
    if bench is None:
        return None
    s = {v: k for k, v in vname.items()}[panel]
    r = bench[(bench["set"] == s) & (bench["test_year"] == year)]
    return float(r[col].iloc[0]) if len(r) and col in r else None


T5_COLS = {BASE: "core7-ret (mean of 10 seeds)", CHOICE_LABEL["Pareto choice"]: "Pareto choice (mean of 10 runs)",
           CHOICE_LABEL["lowest val MSE end"]: "Lowest val MSE end (mean of 10 runs)",
           CHOICE_LABEL[HIGH]: HIGH[0].upper() + HIGH[1:] + " (mean of 10 runs)"}
t5 = []
for v in PANELS:
    for y in YEARS:
        bh, ew, ex = PAPER_T5[(v, y)]
        row = {"Panel": v, "Test yr": y, "Paper B&H": bh, "Paper EW": ew, "Paper EXAMM": ex}
        for d, col in T5_COLS.items():
            row[col] = T7[d].loc[y, v] if v in T7[d] else None
        row["Pareto choice minus core7-ret"] = row[T5_COLS[CHOICE_LABEL["Pareto choice"]]] - row[T5_COLS[BASE]]
        row["Pareto choice minus paper EXAMM"] = row[T5_COLS[CHOICE_LABEL["Pareto choice"]]] - ex
        if bench is not None:
            row["Yours: B&H"], row["Yours: EW"] = own_bench(v, y, "bh_total_%"), own_bench(v, y, "ew_total_%")
        t5.append(row)
table5 = pd.DataFrame(t5)
means = table5.drop(columns=["Panel", "Test yr"]).mean()
table5 = pd.concat([table5, pd.DataFrame([{"Panel": "Mean", "Test yr": "", **means.to_dict()}])], ignore_index=True)

# ---------------------------------------------------------------- Table 8 ----
parts = [pd.DataFrame([{"Design": "Paper: EXAMM (Table 8)", "Portfolio": "Average V1-V4", "IC (Pearson)": PAPER["ic"],
                        "Net (%) mean of years": PAPER["mean"], "Sharpe (2022-24)": PAPER["sharpe"], "MDD (%)": PAPER["mdd"]}])]
for d in DESIGNS:
    t = T8[d]
    if t is None:
        continue
    t = t.reset_index().rename(columns={"panel": "Portfolio", "index": "Portfolio"})
    t.insert(0, "Design", d)
    parts.append(t)
table8_sheet = pd.concat(parts, ignore_index=True)
table8_sheet = table8_sheet[[c for c in ["Design", "Portfolio", "Rank IC (Spearman)", "IC (Pearson)", "Net (%) mean of years",
                                         "Sharpe (2022-24)", "MDD (%)", "Sharpe sd over repeats"] if c in table8_sheet]]

# ---------------------------------------------------------------- Compare (T2) ----
compare = T2.rename(columns={"level": "Level", "experiment": "Strategy", "test_year": "Test year", "panel": "Panel",
                             "total_return_%": "Return (%)", "sharpe": "Sharpe (mean of cells)",
                             "max_dd_%": "Max drawdown (%)", "test_rank_ic": "Rank IC", "test_ic_pearson": "IC (Pearson)",
                             "test_mse": "Test MSE"})
compare["Max drawdown (%)"] = -compare["Max drawdown (%)"]
compare = compare[["Level", "Test year", "Panel", "Strategy", "Return (%)", "Sharpe (mean of cells)", "Max drawdown (%)",
                   "Rank IC", "IC (Pearson)", "Test MSE"]]
compare["Level"] = pd.Categorical(compare["Level"], ["overall", "per test year", "per panel"])
compare = compare.sort_values(["Level", "Test year", "Panel", "Strategy"]).reset_index(drop=True)
compare["Level"] = compare["Level"].astype(str)

# ---------------------------------------------------------------- Score vs test ----
score_sheet, score_src = None, None
for f in sorted(RESULTS.glob("core7_volatility_check_*.csv"), key=lambda f: f.stat().st_mtime, reverse=True):
    if f.name.endswith("_genomes.csv"):
        continue
    t = pd.read_csv(f)
    if "run" in t and (t["run"] == RUN).any():
        score_sheet, score_src = t[t["run"] == RUN].copy(), f.name      # the newest file that has this run
        break
if score_sheet is not None:
    order = ["test return %", "test Sharpe", "test volatility %", "test max drawdown %"]
    score_sheet["test outcome"] = pd.Categorical(score_sheet["test outcome"],
                                                 order + sorted(set(score_sheet["test outcome"]) - set(order)))
    score_sheet = score_sheet.sort_values(["test outcome", "mean oriented Spearman"], ascending=[True, False])
    score_sheet["test outcome"] = score_sheet["test outcome"].astype(str)
    score_sheet = score_sheet[["test outcome", "validation score", "mean oriented Spearman", "groups positive", "groups",
                               "p (sign test)", "top - bottom 20% (outcome units)"]]
    score_sheet.columns = ["Test outcome", "Validation score", "Mean Spearman (oriented)", "Groups positive",
                           "Groups", "p (sign test)", "Top - bottom 20% (outcome units)"]
else:
    print("!! no core7_volatility_check_*.csv with this run -- Score vs test sheet left out "
          f"(run: python3 core7_volatility_check.py --run {RUN})")

# ---------------------------------------------------------------- Tests ----
T3 = tests(base, new).rename(columns={
    "test": "Test", "test_year": "Test year", "panel": "Panel", "n_core7_ret": "Seeds core7-ret", "n_pareto": "Runs Pareto",
    "mean_core7_ret_%": "core7-ret mean return (%)", "mean_pareto_%": "Pareto choice mean return (%)",
    "statistic": "Statistic", "p_value": "p-value"})
T3 = T3[["Test", "Test year", "Panel", "Seeds core7-ret", "Runs Pareto", "core7-ret mean return (%)",
         "Pareto choice mean return (%)", "Statistic", "p-value"]]
T3.insert(7, "Pareto minus core7-ret (pp)", T3["Pareto choice mean return (%)"] - T3["core7-ret mean return (%)"])

# ---------------------------------------------------------------- Val vs test ----
T4 = val_vs_test(new)
overall = new.groupby("choice")[["val_return_%", "total_return_%"]].mean().reset_index()
overall = overall.rename(columns={"total_return_%": "test_return_%"})
overall["test_year"] = "Mean"
overall["test - validation (pp)"] = overall["test_return_%"] - overall["val_return_%"]
T4 = pd.concat([T4, overall], ignore_index=True)
T4["choice"] = pd.Categorical(T4["choice"], list(CHOICE_LABEL))
T4 = T4.sort_values(["choice", "test_year"], key=lambda s: s.astype(str)).reset_index(drop=True)
T4.columns = ["Choice", "Test year", "Validation return (%)", "Test return (%)", "Test minus validation (pp)"]

# ---------------------------------------------------------------- Model size ----
size_cols = [c for c in ("enabled_nodes", "enabled_edges", "enabled_recurrent_edges") if c in genomes and genomes[c].notna().any()]
size_sheet = None
if size_cols:
    parts = []
    for choice in CHOICE_LABEL:
        g = genomes[genomes["chosen_as"].str.contains(choice, regex=False)]
        t = g.groupby(["test_year", "set"])[size_cols].mean().reset_index()
        t.insert(0, "Choice", choice)
        parts.append(t)
    size_sheet = pd.concat(parts, ignore_index=True)
    size_sheet.columns = ["Choice", "Test year (fold)", "Set"] + [
        {"enabled_nodes": "Enabled nodes (mean of runs)", "enabled_edges": "Enabled edges (mean of runs)",
         "enabled_recurrent_edges": "Enabled recurrent edges (mean of runs)"}[c] for c in size_cols]
    if {"enabled_edges", "enabled_recurrent_edges"} <= set(size_cols):
        size_sheet["connections (edges + recurrent)"] = (size_sheet["Enabled edges (mean of runs)"]
                                                         + size_sheet["Enabled recurrent edges (mean of runs)"])

# ---------------------------------------------------------------- Pareto repeats ----
rep = new.sort_values(["test_year", "set", "repeat", "choice"])[[
    "test_year", "set", "repeat", "choice", "genome_id", "front_size", "val_mse", "val_return_%", "total_return_%",
    "sharpe", "max_dd_%", "test_mse", "test_rank_ic", "test_ic_pearson", "test_days_traded"]].copy()
rep["max_dd_%"] = -rep["max_dd_%"]
rep.columns = ["Test year", "Set", "Repeat", "Choice", "Genome", "Front size", "Val MSE", "Val net (%)", "Test net (%)",
               "Test Sharpe", "Test max DD (%)", "Test MSE", "Test Rank IC", "Test IC (Pearson)", "Test days traded"]

# ---------------------------------------------------------------- Front genomes ----
fg = genomes.sort_values(["test_year", "set", "repeat", "val_mse_examm"])[[
    "test_year", "set", "repeat", "genome_id", "chosen_as", "val_mse_examm", "val_return_examm_%", "val_return_%",
    "val_check_diff_pp", "val_rank_ic", "total_return_%", "sharpe", "max_dd_%", "test_mse", "test_rank_ic",
    "test_ic_pearson"]].copy()
fg["max_dd_%"] = -fg["max_dd_%"]
fg.columns = ["Test year", "Set", "Repeat", "Genome", "Chosen as", "Val MSE (EXAMM)", "Val net, EXAMM (%)",
              "Val net, Python (%)", "Val check difference (pp)", "Val Rank IC", "Test net (%)", "Test Sharpe",
              "Test max DD (%)", "Test MSE", "Test Rank IC", "Test IC (Pearson)"]

# ---------------------------------------------------------------- Notes ----
n_off = int((genomes["val_check_diff_pp"] > 0.01).sum())
n_off_chosen = int(((genomes["val_check_diff_pp"] > 0.01) & (genomes["chosen_as"] != "")).sum())
wil = T3[T3["Test"].str.startswith("paired")]
notes = [
    "MAIN COMPARISON = Pareto choice (mean of the 10 runs) vs core7-ret (mean of its 10 seeds), retrain every year, "
    "test years 2022-2024. Both rows are highlighted. Only the test years are evidence: the Pareto search used the "
    "validation year to keep networks that trade well, so its validation returns are optimistic.",
    "Pareto search (scripts/base_run/core7_examm_yearly_ret_pareto.sh): the same data, folds (train <= Y-2, validation "
    "Y-1, test Y), 7 core7 inputs, RET target, settings and repeats 15-24 as core7-ret. Training loss MSE; checkpoint "
    "= lowest validation MSE; the islands keep and select genomes by Pareto rank on (validation MSE, validation trading "
    "return), ties by crowding distance (NSGA-II). Each run saves its Pareto front.",
    "Choice (PARETO_SEARCH_PROTOCOL.md, fixed before the test year, validation only): per run, among its own front, "
    "the lowest sum of the ranks of validation MSE (ascending) and validation return (descending), both ranked over the "
    "fronts of all 10 runs of that panel and fold; ties -> lower validation MSE. The run's lowest-MSE and "
    "highest-return ends are reported too. The ranks use EXAMM's own validation numbers (pareto_front.csv).",
    "Trading: the paper's Algorithm 1 (paper_long_short.py), long the 10 highest and short the 10 lowest forecasts, "
    "rebalanced only when the 10th-highest forecast is > 0 and the 10th-lowest < 0; forecasts converted to raw daily "
    "returns (x IQR + median); costs on both legs (corrected stock.py); capital 1000. Net return per test year = "
    "(C - C0) / C0, as the paper reports it.",
    "Sharpe (mean of 12 panel-years), Summary and Compare: the Sharpe of each run's test year, averaged over all "
    "runs, panels and years -- the Sharpe core7_pareto_search_compare.py prints (step8_compare.log, T2 overall) and the "
    "poster reports. Sharpe (2022-24) instead joins each run's three test years into one series first.",
    "Sharpe (2022-24) and MDD: per panel and run (core7-ret: seed) over 2022-2024 joined, runs paired by repeat number "
    "across the folds, then the mean over the runs, then over V1-V4 (as core7_main.xlsx). IC (Pearson) is the paper's "
    "IC; Rank IC = mean daily cross-sectional Spearman correlation. Test MSE in raw daily-return units.",
    "Tests: per panel and year, two-sided Mann-Whitney U of the 10 core7-ret seeds vs the 10 Pareto-choice runs (test "
    "net return); over the 12 panel-years, the paired Wilcoxon signed-rank test on the per-cell means"
    + (f" (p = {wil['p-value'].iloc[0]:.2f})." if len(wil) else "."),
    "Forecasts (scripts/rnn_examples/evaluate_core7_exact.sh): every genome evaluated with the normalization recomputed "
    "exactly from its fold's files and, for genome files the old code saved in a shuffled node order, the node order "
    "repaired (accepted only when the genome reproduces its stored validation MSE). core7-ret's numbers therefore "
    "differ from earlier versions of core7_main.xlsx where a seed's genome was affected.",
    f"Validation check: EXAMM's in-search validation return reproduced in Python for "
    f"{len(genomes) - n_off} of {len(genomes)} front genomes (within 0.01 pp); the remaining {n_off} (yellow in Front "
    f"genomes) come from forecasts stored at 6 significant digits, where a near-tie can flip one day's ranking; "
    f"{n_off_chosen} of them chosen.",
    "Colours: blue = the paper's numbers; cream = the main comparison; green / red = positive / negative return; "
    "orange (Pareto repeats, Front genomes) = the Pareto choice; yellow (Front genomes) = validation check above 0.01 pp.",
    "Caveats: three test years and four panels only; the per-cell tests have 10 vs 10 runs; the highest-return end "
    "shows that a high validation return does not carry over to the test year.",
    f"Source: {OUT}_genomes.csv, {OUT}_repeats.csv (core7_pareto_search_results.py, run {RUN}); core7_main_repeats.csv "
    "and _repeats_table8.csv (core7_main_results.py --pareto); core7_main_benchmarks.csv.",
]

# ---------------------------------------------------------------- write and format ----
sheets = [("Summary", summary, "[L/S 10/10] Pareto EXAMM search (validation MSE and return) next to core7-ret and the "
                               "paper (test 2022-2024, retrain every year, costs on)"),
          ("Compare", compare, "[L/S 10/10] core7_pareto_search_compare.py T2 (step8_compare.log): mean over the runs "
                               "/ seeds, overall, per test year and per panel"),
          ("Per set", per_set, "[L/S 10/10] Net return (%) per panel set V1-V4 and their average, mean over the runs / seeds"),
          ("Table 5", table5, "[L/S 10/10] Net return (%) per panel (V1-V4) and test year: paper's Table 5 next to "
                              "core7-ret and the Pareto search (mean over the runs / seeds)"),
          ("Table 8", table8_sheet, "[L/S 10/10] Model summary per panel and averaged over V1-V4 (paper's Table 8 style)"),
          ("Tests", T3, "[L/S 10/10] Pareto choice vs core7-ret: Mann-Whitney U per panel-year, paired Wilcoxon over the "
                        "12 panel-years (test net return)"),
          ("Val vs test", T4, "[L/S 10/10] Pareto search: validation return (used by the search) vs test return, mean over "
                              "panels and runs")]
if size_sheet is not None:
    sheets.append(("Model size", size_sheet, "[L/S 10/10] The chosen genomes' size, mean over the 10 runs (paper's "
                                             "EXAMM: 66 parameters on average)"))
sheets += [("Pareto repeats", rep, "[L/S 10/10] Every run and test year: the Pareto choice and the two ends of its front"),
           ("Front genomes", fg, "[L/S 10/10] Every genome of every Pareto front: EXAMM's and Python's validation return, "
                                 "test scores")]
if score_sheet is not None:
    sheets.append(("Score vs test", score_sheet, f"[L/S 10/10] Validation score vs test outcome: mean Spearman within "
                                                 f"the 12 panel-years, > 0 = better on validation -> better on test "
                                                 f"({score_src}, run {RUN})"))
var_s, var_c = RESULTS / f"{OUT}_variants_summary.csv", RESULTS / f"{OUT}_variants.csv"
if var_s.exists() and var_c.exists():          # core7_pareto_search_variants.py (secondary analysis)
    vs = pd.read_csv(var_s).rename(columns={"variant": "Choice (SECONDARY: chosen after the main results)"})
    vc = pd.read_csv(var_c).pivot_table(index=["test_year", "panel"], columns="variant", values="total_return_%",
                                        sort=False).reset_index()
    vc = vc.rename(columns={"test_year": "Test year", "panel": "Panel"})
    sheets.append(("Choice variants", vs, "[L/S 10/10] SECONDARY: other ways of choosing from the same Pareto runs "
                                          "(1a = the old method on the run-best-MSE genomes, 1b = MSE cap), mean over "
                                          "the 12 panel-years"))
    sheets.append(("Variants per cell", vc, "[L/S 10/10] SECONDARY: test net return (%) per panel-year of every "
                                            "choice variant"))
    notes.insert(-1, "Choice variants (core7_pareto_search_variants.py, SECONDARY, chosen after the main results): "
                     "1a = each run offers only its lowest-validation-MSE genome; Pareto pick of those 10 (best case, vs "
                     "the lowest-MSE one) and the frontier mean (average case, vs the mean of the 10), as the paper's "
                     "method. 1b = the main choice among genomes within the MSE cap of the panel-year's best.")
RESULTS.mkdir(exist_ok=True)
with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
    for name, df, _ in sheets:
        df.to_excel(xw, sheet_name=name, index=False, startrow=1)
    pd.DataFrame({"Notes": notes}).to_excel(xw, sheet_name="Notes", index=False)

wb = load_workbook(XLSX)
titles = {name: title for name, _, title in sheets}
MAIN_ROWS = (BASE, CHOICE_LABEL["Pareto choice"])
NOT_NUMBERS = {"test year", "test yr", "repeat", "test year (fold)", "genome", "front size", "seeds core7-ret",
               "runs pareto", "test days traded", "groups", "groups positive"}
for ws in wb.worksheets:
    hdr = 2 if ws.title in titles else 1
    if ws.title in titles:
        ws["A1"] = titles[ws.title]
        ws["A1"].font = Font(name=F, bold=True, size=13)
    headers = [c.value for c in ws[hdr]]
    for c in ws[hdr]:
        c.font, c.fill, c.border = HDR_FONT, HDR_FILL, BORDER
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for row in ws.iter_rows(min_row=hdr + 1):
        first = str(row[0].value or "")
        main_row = first in MAIN_ROWS
        for c in row:
            h = str(headers[c.column - 1])
            c.font, c.border = Font(name=F), BORDER
            if ws.title == "Notes":
                c.alignment = Alignment(wrap_text=True, vertical="top")
                continue
            if c.column == 1:
                c.alignment = Alignment(wrap_text=True, vertical="center")
            is_num = isinstance(c.value, (int, float)) and not isinstance(c.value, bool)
            if is_num and h.strip().lower() not in NOT_NUMBERS:
                if "Spearman" in h:
                    c.number_format = "+0.0000;-0.0000"
                elif "MSE" in h:
                    c.number_format = "[<0.01]0.000000;[<10]0.0000;0.00"
                elif "IC" in h:
                    c.number_format = "+0.0000;-0.0000"
                elif "p-value" in h:
                    c.number_format = "0.000"
                elif any(k in h.lower() for k in ("enabled", "connections")):
                    c.number_format = "0.0"
                elif "Statistic" in h:
                    c.number_format = "0.0"
                else:
                    c.number_format = "+0.00;-0.00" if ("%" in h or "(pp)" in h or "return" in h.lower() or "minus" in h
                                                        or h.startswith(("V", "Average", "Paper", "core7", "Pareto",
                                                                         "Lowest", "Highest", "Yours"))) else "0.00"
                c.alignment = Alignment(horizontal="right", vertical="center")
            elif is_num:
                c.number_format = "0" if float(c.value).is_integer() else "0.00"
            if main_row:
                c.font = Font(name=F, bold=True)
        if first.startswith("Paper"):
            for c in row:
                c.fill = PAPER_FILL
                c.font = Font(name=F, bold=True)
        if main_row:
            for c in row:
                c.fill = MAIN_FILL
        if first == "Mean" or str(row[1].value if len(row) > 1 else "") == "Mean" or first.startswith("paired"):
            for c in row:
                c.font = Font(name=F, bold=True, italic=c.font.italic, color=c.font.color)
                c.border = Border(left=EDGE, right=EDGE, top=Side(style="medium", color="808080"), bottom=EDGE)
        vals = {h: row[i].value for i, h in enumerate(headers)}
        if ws.title in ("Pareto repeats", "Front genomes"):
            chosen = vals.get("Choice") == "Pareto choice" or "Pareto choice" in str(vals.get("Chosen as") or "")
            if chosen:
                for c in row:
                    c.fill = CHOSEN
            for i, h in enumerate(headers):
                if h == "Val check difference (pp)" and isinstance(row[i].value, (int, float)) and row[i].value > 0.01:
                    for c in row:
                        c.fill = FLAG
                if str(h).startswith("Test net") and isinstance(row[i].value, (int, float)) and not chosen:
                    row[i].fill = GOOD if row[i].value > 0 else BAD
        if ws.title == "Tests":
            p = vals.get("p-value")
            if isinstance(p, float) and p < 0.05:
                for c in row:
                    c.fill = GOOD
    for i, h in enumerate(headers, 1):
        col = ws[get_column_letter(i)][hdr:]
        data = max([len(f"{c.value:+.4f}" if isinstance(c.value, float) else str(c.value or "")) for c in col] or [0])
        longest_word = max((len(w) for w in str(h or "").split()), default=0)
        if ws.title == "Notes":
            width = 140
        elif i == 1:
            width = min(max(data, longest_word) + 2, 52)
        else:
            width = min(max(data, longest_word, 9) + 3, 22)
        ws.column_dimensions[get_column_letter(i)].width = width
    longest_hdr = max((len(str(h or "")) / max(ws.column_dimensions[get_column_letter(i)].width - 2, 1)
                       for i, h in enumerate(headers, 1)), default=1)
    ws.row_dimensions[hdr].height = 16 * max(2, min(5, math.ceil(longest_hdr)))
    if ws.title != "Notes":
        ws.freeze_panes = ws.cell(row=hdr + 1, column=2)

# Table 5: returns green / red and a bar chart (paper EXAMM, core7-ret, Pareto choice, paper EW)
from openpyxl.chart import BarChart, Reference
ws = wb["Table 5"]
hdrs = [c.value for c in ws[2]]
for row in ws.iter_rows(min_row=3):
    for c in row[2:]:
        if isinstance(c.value, float):
            c.fill = GOOD if c.value > 0 else BAD
n = len(table5) - 1
chart = BarChart()
chart.type, chart.grouping = "col", "clustered"
chart.title = "Net return (%) per panel and test year"
chart.y_axis.title = "Net return (%)"
for name in ("Paper EXAMM", T5_COLS[BASE], T5_COLS[CHOICE_LABEL["Pareto choice"]], "Paper EW"):
    col = hdrs.index(name) + 1
    chart.add_data(Reference(ws, min_col=col, min_row=2, max_row=2 + n), titles_from_data=True)
chart.set_categories(Reference(ws, min_col=1, max_col=2, min_row=3, max_row=2 + n))
chart.height, chart.width = 11, 30
ws.add_chart(chart, f"A{n + 6}")
wb.save(XLSX)
print(f"Saved {XLSX}")
print("Blue rows: the paper. Cream: the main comparison (core7-ret, Pareto choice). Orange: the Pareto choice "
      "(Pareto repeats, Front genomes). Yellow: validation check above 0.01 pp.")
