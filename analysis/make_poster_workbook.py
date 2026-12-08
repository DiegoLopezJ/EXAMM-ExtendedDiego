#!/usr/bin/env python3
"""Workbook that matches the search poster (Pareto_Search_EXAMM_Poster.pdf), sheet by sheet. Nothing is re-traded.

Sheets, in the poster's reading order:
  Checklist          every number printed on the poster (and the talk script), the exact value behind it, the value
                     rounded as the poster rounds it, and whether they match (live Excel formulas into the sheets below)
  1 Earns the most   chart "The Pareto choice earns the most": test return and Sharpe of the four choices
  2 Wins 8 of 12     chart "Wins in 8 of 12 panel-years": MSE-only vs Pareto choice per panel and test year
  3 One run's front  chart "One run's Pareto front (V1, 2024)": every network on that front
  4 MSE side         chart "Why the MSE side matters": validation score vs test return, Spearman
  Q&A numbers        numbers used only when answering questions (not printed on the poster)
  Sources            the file and script behind every sheet

Reads (results/), all written by earlier steps:
  core7_main_repeats.csv                core7_main_results.py --pareto        (MSE-only EXAMM, core7-ret)
  core7_pareto_search_repeats.csv       core7_pareto_search_results.py        (Pareto choice and the two front ends)
  core7_pareto_search_genomes.csv       core7_pareto_search_results.py        (every front network)
  core7_volatility_check_*.csv          core7_volatility_check.py             (chart 4; optional)
Writes results/Pareto_Search_Poster_Data.xlsx.

Run on the Mac:   cd ~/Financial_toolbox && python3 make_poster_workbook.py
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from core7_pareto_search_compare import aggregated, load, per_cell, tests

RESULTS = Path(__file__).resolve().parent / "results"
RUN = "core7_examm_ret_pareto"
OUT = RESULTS / "Pareto_Search_Poster_Data.xlsx"
EXAMPLE = (2024, "set1", 18)          # chart 3: panel V1 (set1), test year 2024, run folder 18
BASE = "core7-ret (mean of seeds)"

F = "Arial"
HDR_FILL, HDR_FONT = PatternFill("solid", fgColor="1F3864"), Font(name=F, bold=True, color="FFFFFF")
PARETO_FILL = PatternFill("solid", fgColor="FCE4D6")
GOOD, BAD = PatternFill("solid", fgColor="E2EFDA"), PatternFill("solid", fgColor="FBE5E5")
EDGE = Side(style="thin", color="BFBFBF")
BORDER = Border(left=EDGE, right=EDGE, top=EDGE, bottom=EDGE)

base, new, both = load()
T1 = per_cell(both)
T2 = aggregated(both)
overall = T2[T2["level"] == "overall"].set_index("experiment")
genomes = pd.read_csv(RESULTS / "core7_pareto_search_genomes.csv")
genomes["chosen_as"] = genomes["chosen_as"].fillna("")

wb = Workbook()
wb.remove(wb.active)
checks = []          # (poster element, text on poster, sheet, cell, decimals, poster value, where)


def sheet(name, title, headers, widths):
    ws = wb.create_sheet(name)
    ws["A1"] = title
    ws["A1"].font = Font(name=F, bold=True, size=13)
    for i, (h, w) in enumerate(zip(headers, widths), 1):
        c = ws.cell(2, i, h)
        c.font, c.fill, c.border = HDR_FONT, HDR_FILL, BORDER
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[2].height = 34
    ws.freeze_panes = "A3"
    return ws


def put(ws, r, values, fmts=None, fill=None, bold=False):
    for i, v in enumerate(values, 1):
        c = ws.cell(r, i, None if (isinstance(v, float) and pd.isna(v)) else v)
        c.font, c.border = Font(name=F, bold=bold), BORDER
        if fmts and fmts[i - 1]:
            c.number_format = fmts[i - 1]
        if fill:
            c.fill = fill
    return r + 1


# ---------------------------------------------------------------- 1 Earns the most ----
ws = sheet("1 Earns the most", "Chart: The Pareto choice earns the most -- test net return and Sharpe, mean over the "
           "12 panel-years and the 10 runs / seeds (retrain every year)",
           ["Bar on poster", "Role (Method step 3 table)", "Test net return (%)", "Sharpe (mean of 12 panel-years)",
            "Max drawdown (%)", "Rank IC", "Label on poster"], [26, 22, 16, 18, 16, 12, 30])
rows = [("MSE-only EXAMM", "baseline (10 runs)", BASE, 2.61, 0.18),
        ("Lowest val. MSE end", "error end", "Pareto search: lowest val MSE end", 3.18, 0.26),
        ("Pareto choice", "main result", "Pareto search: Pareto choice", 3.59, 0.30),
        ("Highest val. return end", "return end", "Pareto search: highest val return end", 1.44, 0.14)]
r = 3
for bar, role, exp, pr, ps in rows:
    o = overall.loc[exp]
    put(ws, r, [bar, role, o["total_return_%"], o["sharpe"], -o["max_dd_%"], o["test_rank_ic"],
                f"+{pr:.2f}%, Sharpe {ps:.2f}"],
        [None, None, "+0.0000;-0.0000", "0.0000", "0.00", "+0.0000;-0.0000", None],
        PARETO_FILL if bar == "Pareto choice" else None, bar == "Pareto choice")
    checks.append(("Chart 1", f"{bar}: return {pr:.2f}%", ws.title, f"C{r}", 2, pr, "poster (chart, abstract)"))
    checks.append(("Chart 1", f"{bar}: Sharpe {ps:.2f}", ws.title, f"D{r}", 2, ps, "poster (chart)"))
    r += 1
ws.cell(r + 1, 1, "Return and Sharpe: core7_pareto_search_compare.py T2 overall (the same numbers it prints to "
                  "step8_compare.log). Sharpe = the Sharpe of each run's test year, averaged.").font = Font(name=F, italic=True)

# ---------------------------------------------------------------- 2 Wins 8 of 12 ----
ws = sheet("2 Wins 8 of 12", "Chart: Wins in 8 of 12 panel-years -- test net return (%) per panel and test year, "
           "mean over the 10 runs / seeds",
           ["Test year", "Panel", "MSE-only EXAMM (%)", "Pareto choice (%)", "Difference (pp)", "Pareto wins?",
            "Difference on poster"], [11, 9, 18, 16, 15, 13, 18])
r = 3
first = r
for _, row in T1.sort_values(["test_year", "panel"]).iterrows():
    b, p = row[BASE], row["Pareto search: Pareto choice"]
    put(ws, r, [int(row["test_year"]), row["panel"], b, p, f"=D{r}-C{r}", f'=IF(E{r}>0,"yes","no")', None],
        [None, None, "+0.00;-0.00", "+0.00;-0.00", "+0.0000;-0.0000", None, "+0.0;-0.0"])
    ws.cell(r, 5).fill = GOOD if p > b else BAD
    r += 1
last = r - 1
poster_delta = {(2022, "V1"): -2.0, (2022, "V2"): -4.7, (2022, "V3"): -7.1, (2022, "V4"): 1.9,
                (2023, "V1"): -6.5, (2023, "V2"): 4.0, (2023, "V3"): 8.4, (2023, "V4"): 0.9,
                (2024, "V1"): 2.8, (2024, "V2"): 2.0, (2024, "V3"): 5.0, (2024, "V4"): 7.0}
for rr in range(first, last + 1):
    key = (ws.cell(rr, 1).value, ws.cell(rr, 2).value)
    if key in poster_delta:
        ws.cell(rr, 7, poster_delta[key]).number_format = "+0.0;-0.0"
        checks.append(("Chart 2", f"{key[1]} {key[0]}: {poster_delta[key]:+.1f}", ws.title, f"E{rr}", 1,
                       poster_delta[key], "poster (chart)"))
r += 1
put(ws, r, ["Wins (of 12)", None, None, None, f'=COUNTIF(F{first}:F{last},"yes")'], [None] * 5, bold=True)
checks.append(("Chart 2", "Wins in 8 of 12 panel-years", ws.title, f"E{r}", 0, 8, "poster (title, conclusion)"))
r += 1
put(ws, r, ["Wins in 2024 (of 4)", None, None, None, f'=COUNTIFS(A{first}:A{last},2024,F{first}:F{last},"yes")'],
    [None] * 5, bold=True)
checks.append(("Chart 2", "Wins all four panels in 2024", ws.title, f"E{r}", 0, 4, "poster (bullet)"))
r += 1
put(ws, r, ["Panel-years", None, None, None, f"=COUNT(E{first}:E{last})"], [None] * 5, bold=True)
checks.append(("Abstract", "Across 12 CRSP panel-years", ws.title, f"E{r}", 0, 12, "poster (abstract)"))

# ---------------------------------------------------------------- 3 One run's front ----
y, s, rep = EXAMPLE
g = genomes[(genomes["test_year"] == y) & (genomes["set"] == s) & (genomes["repeat"] == rep)].sort_values("val_mse_examm")
ws = sheet("3 One run's front", f"Chart: One run's Pareto front (V1, {y}) -- every network on the front of run "
           f"{rep}, sorted by validation MSE (the dots, left to right)",
           ["Genome", "Validation MSE (x10^-3)", "Validation return (%)", "On poster as", "Test net return (%)"],
           [12, 20, 20, 22, 18])
r = 3
for _, row in g.iterrows():
    role = {"lowest val MSE end": "Lowest MSE (error end)", "highest val return end": "Highest return (return end)"}
    ch = row["chosen_as"]
    label = "Pareto choice" if "Pareto choice" in ch else next((v for k, v in role.items() if k in ch), "")
    put(ws, r, [int(row["genome_id"]), row["val_mse_examm"] * 1e3, row["val_return_examm_%"], label,
                row["total_return_%"]], [None, "0.0000", "+0.00;-0.00", None, "+0.00;-0.00"],
        PARETO_FILL if label == "Pareto choice" else None, label == "Pareto choice")
    if label == "Pareto choice":
        checks.append(("Chart 3", "Pareto choice is genome 8165", ws.title, f"A{r}", 0, 8165, "talk script"))
        checks.append(("Chart 3", "Pareto choice: val return 40.5%", ws.title, f"C{r}", 1, 40.5, "talk script"))
    elif label.startswith("Lowest"):
        checks.append(("Chart 3", "Error end: val return 3.9%", ws.title, f"C{r}", 1, 3.9, "talk script"))
    elif label.startswith("Highest"):
        checks.append(("Chart 3", "Return end: val return 53.6%", ws.title, f"C{r}", 1, 53.6, "talk script"))
    r += 1
r += 1
put(ws, r, ["Networks on the front", None, f"=COUNT(A3:A{r - 2})"], [None] * 3, bold=True)
checks.append(("Chart 3", "13 networks on the front", ws.title, f"C{r}", 0, 13, "talk script"))
ws.cell(r + 2, 1, "Validation numbers are EXAMM's own (pareto_front.csv), as the chart plots them. Test return is "
                  "not on the poster.").font = Font(name=F, italic=True)

# ---------------------------------------------------------------- 4 MSE side ----
POSTER_SCORE = [("val MSE", "MSE ↓", 0.12), ("val volatility (paper rule)", "Volatility ↓", 0.06),
                ("val downside volatility", "Downside vol. ↓", 0.05), ("val max drawdown", "Max drawdown ↓", 0.03),
                ("val Sharpe (paper rule)", "Sharpe ↑", -0.04), ("val return (paper rule)", "Return ↑", -0.05),
                ("val rank IC", "Rank IC ↑", -0.06)]
score, src = None, None
for f in sorted(RESULTS.glob("core7_volatility_check_*.csv"), key=lambda f: f.stat().st_mtime, reverse=True):
    if not f.name.endswith("_genomes.csv"):
        t = pd.read_csv(f)
        if "run" in t and ((t["run"] == RUN) & (t["outcome"] == "total_return_%")).any():
            score, src = t[(t["run"] == RUN) & (t["outcome"] == "total_return_%")].set_index("validation score"), f.name
            break
ws = sheet("4 MSE side", "Chart: Why the MSE side matters -- validation score vs test return: Spearman correlation "
           "within each of the 12 panel-years, then the mean (> 0 = better on validation, better on test)",
           ["Bar on poster", "Validation score", "Spearman (mean of 12)", "Panel-years positive (of 12)",
            "p (sign test)", "Label on poster"], [18, 28, 18, 16, 12, 14])
r = 3
if score is None:
    ws.cell(3, 1, f"core7_volatility_check_*.csv with run {RUN} not found -- run: "
                  f"python3 core7_volatility_check.py --run {RUN}").font = Font(name=F, bold=True, color="C00000")
else:
    for key, bar, pv in POSTER_SCORE:
        o = score.loc[key] if key in score.index else None
        put(ws, r, [bar, key, None if o is None else o["mean oriented Spearman"],
                    None if o is None else int(o["groups positive"]), None if o is None else o["p (sign test)"], pv],
            [None, None, "+0.0000;-0.0000", None, "0.000", "+0.00;-0.00"], None, key == "val MSE")
        checks.append(("Chart 4", f"{bar}: {pv:+.2f}", ws.title, f"C{r}", 2, pv,
                       "poster (chart" + (", bullet)" if key == "val MSE" else ")")))
        r += 1
    ws.cell(r + 1, 1, f"From {src}, rows run = {RUN}, test outcome = test return %.").font = Font(name=F, italic=True)

# ---------------------------------------------------------------- Q&A numbers ----
T3 = tests(base, new)
wil = T3[T3["test"].str.startswith("paired")]
ws = sheet("Q&A numbers", "Numbers used only when answering questions (not printed on the poster)",
           ["Question", "Number", "Value", "Note"], [34, 30, 12, 60])
r = 3
if len(wil):
    put(ws, r, ["Is the gain significant?", "Paired Wilcoxon p, 12 panel-years", float(wil["p_value"].iloc[0]),
                "Pareto choice vs MSE-only, per panel-year means"], [None, None, "0.000", None])
    checks.append(("Q&A", "p = 0.52", ws.title, f"C{r}", 2, 0.52, "talk script (Q&A)"))
    r += 1
nt = new[new["choice"] == "Pareto choice"]
put(ws, r, ["How many runs?", "Pareto search runs per panel-year", nt.groupby(["test_year", "panel"]).size().median(),
            "MSE-only EXAMM: the same number of seeds"], [None, None, "0", None])
r += 1
fs = new.groupby(["test_year", "set", "repeat"])["front_size"].first()
put(ws, r, ["How big is a front?", "Networks per front (median)", float(fs.median()),
            f"range {int(fs.min())}-{int(fs.max())}"], [None, None, "0", None])
r += 1
for who, d in (("MSE-only EXAMM", base), ("Pareto choice", nt)):
    put(ws, r, ["Why do returns vary so much?", f"{who}: runs with a test return of exactly 0",
                int((d["total_return_%"] == 0).sum()),
                f"of {len(d)} runs x panel-years: the sign check never let the book trade"], [None, None, "0", None])
    r += 1

# ---------------------------------------------------------------- Checklist (first sheet) ----
ws = sheet("Checklist", "Every number on the search poster and in the talk script, the exact value behind it, and "
           "whether it matches (formulas: change a data sheet and this sheet follows)",
           ["Poster element", "Text on poster / in script", "Where it appears", "Poster value", "Exact value",
            "Rounded as on poster", "Match?", "Source cell"], [14, 40, 24, 12, 14, 14, 10, 26])
wb.move_sheet(ws, offset=-(len(wb.sheetnames) - 1))
r = 3
for elem, text, sh, ref, nd, pv, where in checks:
    src_ref = f"'{sh}'!{ref}"
    put(ws, r, [elem, text, where, pv, f"={src_ref}", f"=ROUND(E{r},{nd})", f'=IF(F{r}=D{r},"yes","CHECK")', src_ref],
        [None, None, None, "0.00" if nd >= 2 else ("0.0" if nd == 1 else "0"), "0.0000",
         "0.00" if nd >= 2 else ("0.0" if nd == 1 else "0"), None, None])
    r += 1
ws.cell(r + 1, 1, '"CHECK" = the poster shows a different rounding of the exact value; open the source cell.').font = \
    Font(name=F, italic=True)

# ---------------------------------------------------------------- Sources ----
ws = sheet("Sources", "Where every sheet's numbers come from", ["Sheet", "File (results/)", "Written by"], [20, 48, 44])
r = 3
for row in [("1 Earns the most", "core7_pareto_search_repeats.csv, core7_main_repeats.csv",
             "core7_pareto_search_compare.py T2 overall (step8_compare.log)"),
            ("2 Wins 8 of 12", "core7_pareto_search_repeats.csv, core7_main_repeats.csv",
             "core7_pareto_search_compare.py T1"),
            ("3 One run's front", "core7_pareto_search_genomes.csv", "core7_pareto_search_results.py"),
            ("4 MSE side", src or "core7_volatility_check_*.csv (missing)", "core7_volatility_check.py"),
            ("Q&A numbers", "core7_pareto_search_repeats.csv, core7_main_repeats.csv",
             "core7_pareto_search_compare.py T3")]:
    r = put(ws, r, list(row))

for w in wb.worksheets:
    for row in w.iter_rows(min_row=3):
        for c in row:
            if c.column == 1 or isinstance(c.value, str):
                c.alignment = Alignment(wrap_text=True, vertical="center")
wb.save(OUT)
print(f"Saved {OUT} ({len(checks)} poster numbers on the Checklist sheet)")
