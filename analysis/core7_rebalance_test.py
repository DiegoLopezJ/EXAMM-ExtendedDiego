#!/usr/bin/env python3
"""SLOWER REBALANCING TEST: do the core7 designs gain from trading less often, and does the Pareto search still add
anything once every design trades the better way?

Why: in both Pareto searches, choosing the front network that re-formed its book on the fewest validation days
(core7_pareto_search_variants.py, 2a / 2b) beat core7-ret in 9 of 12 panel-years. Traded with slower rules, core7-ret's
own forecasts gained as much (first version of this script), so the gain was mostly turnover. This version:
  1. trades every design with the same rules, so the designs are compared on equal terms:
       core7-ret                every seed 15..24 (its final global best), retrain every year
       --run <Pareto run>       per run: the protocol's Pareto choice, and 2b (the front network traded on the fewest
                                validation days among those within 5 % of the panel-year's best val MSE)
  2. chooses the holding period ON VALIDATION: per design and panel-year, the N in {1, 5, 10, 20} (re-form only every
     N-th day, only the changes traded) whose mean validation-year net return over that design's networks is the
     highest (ties -> the smaller N); that N is then traded on the test year ("validation-chosen N"). Nothing about
     it looks at the test year, unlike "every 5 days", which was picked after seeing the test results.

Every network is traded with the paper's book (K = 10 long / 10 short, costs on, capital 1000) under:
  daily (paper rule)        the paper's Algorithm 1 exactly (paper_long_short.py): every day, if the 10th-highest
                            forecast > 0 and the 10th-lowest < 0, close everything and re-open the book at C / K
                            per name; otherwise keep yesterday's positions. Checked against paper_long_short.py and
                            results/core7_main_repeats.csv.
  every N days              the same, but the book may be re-formed only every N-th day (t = 0, N, 2N, ...)
  margin M bp               the daily rule, but the sign check needs > +M and < -M (raw daily-return units)
  ..., only changes         re-forming moves each name only to its new size (Stock.rebalance_to: costs on the change
                            only) instead of closing everything and buying it all back
  validation-chosen N       see 2. above (only changes)

Reported: per design, every rule against that design's daily rule; then every Pareto design against core7-ret under
the SAME rule (better in how many of the 12 panel-years, mean difference, paired Wilcoxon over the 12 panel-years);
and the N each design chose on validation, per panel-year.

Run on the Mac (after core7_main_results.py, and for --run after core7_pareto_search_results.py --run <RUN>):
    cd ~/Financial_toolbox && python3 core7_rebalance_test.py                       (core7-ret only)
    python3 core7_rebalance_test.py --run core7_examm_ret_pareto_lssharpe_v2 --run core7_examm_ret_pareto
Needs the validation forecasts too: core7-ret's evaluation_val/ and the Pareto networks' evaluation_g<id>_val/
(scripts/rnn_examples/evaluate_core7_exact.sh writes both).
Writes results/core7_rebalance_test.csv (every design x network x rule x panel-year, test year),
_summary.csv (per design and rule), _vs_core7_ret.csv (Pareto designs vs core7-ret, same rule) and
_valchoice.csv (the N chosen on validation). Trades are cached in results/genome_frontier/rebalance_test_trades.npz
(delete it if forecasts or stock.py change).
"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from core7_genome_frontier import (EXAMM, RESULTS, SETS, WORK, YEARS, metrics, prediction_dir, price_dir,
                                   read_predictions, ret_stats)

K = 10
REPEATS = [str(r) for r in range(15, 25)]
TRADING_DAYS = 252
CAP = 0.05   # 2b: within 5 % of the panel-year's best validation MSE (as core7_pareto_search_variants.py)
# name -> (every N days, margin in raw daily-return units, move only the changes)
RULES = {
    "daily (paper rule)": (1, 0.0, False),
    "every 5 days": (5, 0.0, False),
    "every 10 days": (10, 0.0, False),
    "every 20 days": (20, 0.0, False),
    "margin 10 bp": (1, 0.0010, False),
    "margin 25 bp": (1, 0.0025, False),
    "margin 50 bp": (1, 0.0050, False),
    "daily, only changes": (1, 0.0, True),
    "every 5 days, only changes": (5, 0.0, True),
    "every 10 days, only changes": (10, 0.0, True),
    "every 20 days, only changes": (20, 0.0, True),
}
BASE = "daily (paper rule)"
# the holding periods the validation choice picks from (only changes), in tie-break order
VAL_RULES = ["daily, only changes", "every 5 days, only changes", "every 10 days, only changes",
             "every 20 days, only changes"]
VAL_CHOSEN = "validation-chosen N, only changes"
CORE7 = "core7-ret"
# rules shown in the printed comparison with core7-ret (all are saved)
SHOW = [BASE, "daily, only changes", "every 5 days, only changes", VAL_CHOSEN]


def build_portfolio(pred_d, price_d):
    """A Portfolio of one set's 50 stocks with the forecasts and prices loaded, costs on (as paper_returns)."""
    from Logger import Logger
    from portfolio import Portfolio
    from stock import Stock
    names = sorted(f.name[:-len("_predictions.csv")] for f in pred_d.glob("*_predictions.csv"))
    logger = Logger()
    logger.set_level("ERROR")
    with contextlib.redirect_stdout(io.StringIO()):
        portfolio = Portfolio(names)
        portfolio.set_initial_spend_per_stock(100)
        portfolio.set_initial_capital(1000)
        portfolio.set_logger(logger)
        for n in names:
            c = Stock(n)
            c.read_return_prediction(str(pred_d / f"{n}_predictions.csv"))
            c.read_stock_price(str(price_d / f"{n}.csv"))
            portfolio.add_company_to_protfolio(c)
            c.set_logger(logger)
        portfolio.set_use_TC(True)
        portfolio.set_trade_with_bid_ask(False)
    return portfolio


def slow_long_short(portfolio, every=1, margin=0.0, only_changes=False, k=K):
    """See _slow_long_short; Stock prints every trade, so its output is discarded (as paper_returns does)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return _slow_long_short(portfolio, every, margin, only_changes, k)


def _slow_long_short(portfolio, every=1, margin=0.0, only_changes=False, k=K):
    """paper_long_short.paper_long_short_daily_values with three changes, each off by default (then identical):
    re-form only on days t % every == 0; the sign check needs > +margin / < -margin; only_changes moves each name to
    its new size (Stock.rebalance_to) instead of closing everything and re-opening. Returns the daily returns
    (account marked to market every day) and the number of days the book was re-formed."""
    companies = portfolio.portfolio_list
    for c in companies:
        c.reset()
    cash = float(portfolio.initial_capital)
    period = companies[0].testing_period
    preds = np.column_stack([np.asarray(c.return_prediction, dtype=float)[:period] for c in companies])
    held, values, trades = [], [], 0

    def mark(t):
        return cash + sum(c.get_notional(t) for c in companies)

    for t in range(period - 1):
        values.append(mark(t))
        if t % every:
            continue
        order = np.argsort(preds[t], kind="stable")          # ascending: lowest first
        longs = [companies[i] for i in order[::-1][:k]]
        shorts = [companies[i] for i in order[:k]]
        if not (preds[t, order[::-1][k - 1]] > margin and preds[t, order[k - 1]] < -margin):
            continue                                          # no trade: keep the positions
        if only_changes:
            capital = mark(t)
            target = {id(c): capital / k for c in longs}
            target.update({id(c): -capital / k for c in shorts})
            for c in companies:
                cash += c.rebalance_to(target.get(id(c), 0.0), t)
        else:
            for c in held:
                cash += c.clear_holdings(t)
            capital = cash
            for c in longs:
                c.buy_stock(capital / k, t)
                cash -= capital / k
            for c in shorts:
                cash += c.short_stock(capital / k, t)
        held = longs + shorts
        trades += 1
    t = period - 1
    for c in companies:
        cash += c.clear_holdings(t)
    values.append(cash)
    values = np.asarray(values, dtype=float)
    return values[1:] / values[:-1] - 1, trades


def total_return(r):
    return (float(np.prod(1 + np.asarray(r, dtype=float))) - 1) * 100


def runs_from_args():
    return [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--run"]


def run_label(run):
    base = "Pareto MSE+LS Sharpe" if "lssharpe" in run else "Pareto MSE+return"
    tag = run.replace("core7_examm_ret_pareto", "").replace("_lssharpe", "").strip("_")
    return base + (f" ({tag})" if tag else "")


def core7_networks():
    """core7-ret: every seed, retrain every year. One dict per network."""
    out = []
    for y in YEARS:
        for s in SETS:
            for r in REPEATS:
                d = EXAMM / "test_output" / f"core7_examm_ret_{y}" / s / r
                out.append({"design": CORE7, "y": y, "s": s, "r": r, "gid": -1, "tag": f"paper{y}_{s}",
                            "val": d / "evaluation_val", "test": d / "evaluation_test", "key": f"{CORE7}|{y}|{s}|{r}"})
    return out


def pareto_networks(run, npz):
    """The protocol's Pareto choice and 2b of every run of one Pareto search. One dict per (design, network)."""
    out_name = run.replace("core7_examm_ret_pareto", "core7_pareto_search")
    path = RESULTS / f"{out_name}_genomes.csv"
    if not path.exists():
        sys.exit(f"missing {path} -- run: python3 core7_pareto_search_results.py --run {run}")
    G = pd.read_csv(path)
    G["chosen_as"] = G["chosen_as"].fillna("")
    have = set(npz.files) if npz is not None else set()
    frac = []
    for y, s, r, gid in zip(G["test_year"], G["set"], G["repeat"], G["genome_id"]):
        key = f"{run}|{int(y)}|{s}|{int(r)}|{int(gid)}|val|trades"
        frac.append(npz[key][0] / npz[key][1] if key in have and npz[key][1] else np.nan)
    G["val_trade_frac"] = frac
    label, tag = run_label(run), run.replace("core7_examm_ret_pareto", "")
    out, n_missing = [], int(G["val_trade_frac"].isna().sum())
    if n_missing:
        print(f"!! {run}: {n_missing} network(s) without cached validation trades (left out of 2b) -- rerun "
              f"core7_pareto_search_results.py --run {run}")

    def net(design, g):
        y, s, r, gid = int(g["test_year"]), g["set"], str(int(g["repeat"])), int(g["genome_id"])
        d = EXAMM / "test_output" / f"{run}_{y}" / s / r
        return {"design": design, "y": y, "s": s, "r": r, "gid": gid, "tag": f"pareto{tag}_{s}_g{gid}",
                "val": d / f"evaluation_g{gid}_val", "test": d / f"evaluation_g{gid}_test",
                "key": f"{run}|{y}|{s}|{r}|{gid}"}

    for (y, s), cell in G.groupby(["test_year", "set"]):
        for _, g in cell[cell["chosen_as"].str.contains("Pareto choice", regex=False)].iterrows():
            out.append(net(f"{label}: Pareto choice", g))
        ok = cell.dropna(subset=["val_trade_frac"])
        ok = ok[ok["val_mse_examm"] <= cell["val_mse_examm"].min() * (1 + CAP)]
        for _, grp in ok.groupby("repeat"):
            tied = grp[grp["val_trade_frac"] == grp["val_trade_frac"].min()]
            out.append(net(f"{label}: 2b fewest val days traded", tied.loc[tied["val_mse_examm"].idxmin()]))
    return out


def wilcoxon_p(a, b):
    d = (a - b).dropna()
    return wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    cache_path = WORK / "rebalance_test_trades.npz"
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    vname = {s: f"V{i + 1}" for i, s in enumerate(SETS)}
    runs = runs_from_args()
    npz_path = WORK / "pareto_search_trades.npz"
    npz = np.load(npz_path) if runs and npz_path.exists() else None
    if runs and npz is None:
        sys.exit(f"missing {npz_path} -- run core7_pareto_search_results.py --run <RUN> first")
    nets = core7_networks() + [n for run in runs for n in pareto_networks(run, npz)]
    designs = list(dict.fromkeys(n["design"] for n in nets))

    def cache_key(net, split, rule):
        if net["design"] == CORE7 and split == "test":
            return f"{rule}|{net['y']}|{net['s']}|{net['r']}"          # the first version's keys, still valid
        return f"{net['key']}|{split}|{rule}"

    checked = False
    test_rows, val_rows, missing = [], [], []
    for i, net in enumerate(nets):
        st = ret_stats(net["s"])
        for split, rules in (("test", list(RULES)), ("val", VAL_RULES)):
            keys = {rule: cache_key(net, split, rule) for rule in rules}
            if any(k not in cache for k in keys.values()):
                P = read_predictions(net[split], split)
                if P is None or not np.isfinite(P.to_numpy()).all():
                    missing.append(f"{net['design']} {net['y']} {net['s']}/{net['r']} {split}")
                    continue
                # the same raw-unit (warm-up dropped on test) forecast files the other scripts trade
                portfolio = build_portfolio(prediction_dir(net["y"], net["tag"], net["r"], net["s"], split,
                                                           P * st["iqr"] + st["median"]),
                                            price_dir(net["y"], net["s"], split))
                if not checked:   # the generalized rule with every change off must be the paper's rule exactly
                    from paper_long_short import paper_long_short_daily_values
                    with contextlib.redirect_stdout(io.StringIO()):
                        v, n = paper_long_short_daily_values(portfolio, K, K, sign_check=True)
                    mine, n2 = slow_long_short(portfolio)
                    if n != n2 or not np.allclose(v[1:] / v[:-1] - 1, mine, rtol=0, atol=1e-12):
                        sys.exit("STOPPED: the daily rule here does not reproduce paper_long_short.py")
                    checked = True
                for rule, key in keys.items():
                    if key not in cache:
                        every, margin, only_changes = RULES[rule]
                        ret, n = slow_long_short(portfolio, every, margin, only_changes)
                        cache[key], cache[f"{key}|trades"] = ret, np.array([n, len(ret)])
            base = {"design": net["design"], "test_year": net["y"], "set": net["s"], "panel": vname[net["s"]],
                    "repeat": net["r"], "genome_id": net["gid"]}
            for rule, key in keys.items():
                ret = cache[key]
                m = metrics(ret)
                row = {**base, "rule": rule, "total_return_%": total_return(ret), "sharpe": m["sharpe"],
                       "max_dd_%": m["max_dd_%"],
                       "days_traded_%": cache[f"{key}|trades"][0] / cache[f"{key}|trades"][1] * 100}
                (test_rows if split == "test" else val_rows).append(row)
        if (i + 1) % 40 == 0:
            np.savez(cache_path, **cache)
            print(f"  {i + 1} of {len(nets)} networks traded", flush=True)
    np.savez(cache_path, **cache)
    if missing:
        print(f"!! {len(missing)} item(s) left out (no complete forecasts): " + "; ".join(missing[:8])
              + (" ..." if len(missing) > 8 else ""))
    if not test_rows:
        sys.exit("nothing to report")
    R, V = pd.DataFrame(test_rows), pd.DataFrame(val_rows)

    # check: core7-ret's daily rule against core7_main_results.py's numbers for the same seeds
    base_path = RESULTS / "core7_main_repeats.csv"
    if base_path.exists():
        b = pd.read_csv(base_path)
        b = b[b["design"] == "retrain every year"].assign(repeat=lambda x: x["repeat"].astype(str))
        m = R[(R["design"] == CORE7) & (R["rule"] == BASE)].merge(b, on=["test_year", "set", "repeat"],
                                                                  suffixes=("", "_main"))
        diff = (m["total_return_%"] - m["total_return_%_main"]).abs()
        print(f"Check: core7-ret daily rule vs core7_main_repeats.csv, {len(m)} seed-runs, largest difference "
              f"{diff.max():.2e} pp" + ("" if diff.max() < 1e-6 else "  <-- NOT the same: check the forecasts"))

    # the holding period chosen on validation, per design and panel-year
    choice = []
    if len(V):
        vmean = V.groupby(["design", "test_year", "set", "rule"])["total_return_%"].mean()
        for (d, y, s), grp in vmean.groupby(level=[0, 1, 2]):
            grp = grp.droplevel([0, 1, 2]).reindex(VAL_RULES).dropna()
            if len(grp):
                best = grp.index[int(np.argmax(grp.to_numpy()))]   # argmax: the first (smallest N) on a tie
                choice.append({"design": d, "test_year": y, "set": s, "panel": vname[s], "chosen rule": best,
                               "N": RULES[best][0], "val return of the chosen N (%)": grp[best],
                               **{f"val return, N={RULES[r][0]} (%)": grp.get(r, np.nan) for r in VAL_RULES}})
    C = pd.DataFrame(choice)
    if len(C):
        pick = R.merge(C[["design", "test_year", "set", "chosen rule"]], left_on=["design", "test_year", "set", "rule"],
                       right_on=["design", "test_year", "set", "chosen rule"]).drop(columns="chosen rule")
        R = pd.concat([R, pick.assign(rule=VAL_CHOSEN)], ignore_index=True)
    rule_order = list(RULES) + [VAL_CHOSEN]
    R["rule"] = pd.Categorical(R["rule"], rule_order)
    R["design"] = pd.Categorical(R["design"], designs)

    pd.set_option("display.width", 240)
    cells = R.groupby(["design", "rule", "test_year", "panel"], observed=True)[
        ["total_return_%", "sharpe", "max_dd_%", "days_traded_%"]].mean()
    ret_cells = cells["total_return_%"]
    summaries = []
    for d in designs:
        w = ret_cells.loc[d].unstack("rule")
        S = cells.loc[d].groupby("rule", observed=True).mean().rename(columns={
            "total_return_%": "test return (%)", "sharpe": "Sharpe (mean of cells)", "max_dd_%": "max DD (%)",
            "days_traded_%": "test days traded (%)"})
        S["better than daily (of 12)"] = [(w[r] > w[BASE]).sum() for r in S.index]
        S["minus daily (pp)"] = [(w[r] - w[BASE]).mean() for r in S.index]
        S["Wilcoxon p vs daily (12 panel-years)"] = [wilcoxon_p(w[r], w[BASE]) for r in S.index]
        n_nets = R[(R["design"] == d) & (R["rule"] == BASE)].groupby(["test_year", "set"]).size()
        print(f"\n=== {d}: every rule (mean over its {n_nets.mean():.1f} networks per panel-year, then over "
              f"{len(w)} panel-years) ===")
        print(S.round(3).to_string())
        summaries.append(S.reset_index().assign(design=d))

    # every Pareto design vs core7-ret, the same rule
    comp = []
    if CORE7 in designs:
        base_w = ret_cells.loc[CORE7].unstack("rule")
        for d in designs:
            if d == CORE7:
                continue
            w = ret_cells.loc[d].unstack("rule")
            for r in rule_order:
                if r in w and r in base_w:
                    a, bb = w[r], base_w[r].reindex(w.index)
                    comp.append({"design": d, "rule": r, "test return (%)": a.mean(), "core7-ret, same rule (%)": bb.mean(),
                                 "minus core7-ret (pp)": (a - bb).mean(), "better (of 12)": int((a > bb).sum()),
                                 "Wilcoxon p (12 panel-years)": wilcoxon_p(a, bb)})
    Q = pd.DataFrame(comp)
    if len(Q):
        print("\n=== Pareto designs vs core7-ret, both traded with the SAME rule ===")
        print(Q[Q["rule"].isin(SHOW)].round(3).to_string(index=False))

    print("\nTest net return % per panel-year, validation-chosen N (only changes), mean over each design's networks:")
    print(ret_cells.xs(VAL_CHOSEN, level="rule").unstack("design").round(2).to_string()
          if VAL_CHOSEN in R["rule"].cat.categories and (R["rule"] == VAL_CHOSEN).any() else "  (no validation forecasts)")
    if len(C):
        print("\nHolding period N chosen on the validation year (per panel-year):")
        print(C.pivot_table(index=["test_year", "panel"], columns="design", values="N").astype("Int64").to_string())
        print("  N counts: " + "; ".join(f"{d}: " + ", ".join(f"N={k} x{v}" for k, v in
                                                                  C[C["design"] == d]["N"].value_counts().sort_index().items())
                                          for d in designs if d in set(C["design"])))
    print("\nReading it: 'daily, only changes' and the validation-chosen N are fixed or chosen without the test year; "
          "'every 5 days' was picked after seeing core7-ret's test results. A Pareto design adds something only if it "
          "beats core7-ret under the same rule.")

    R.to_csv(RESULTS / "core7_rebalance_test.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(RESULTS / "core7_rebalance_test_summary.csv", index=False)
    if len(Q):
        Q.to_csv(RESULTS / "core7_rebalance_test_vs_core7_ret.csv", index=False)
    if len(C):
        C.to_csv(RESULTS / "core7_rebalance_test_valchoice.csv", index=False)
    print(f"\nSaved {RESULTS / 'core7_rebalance_test.csv'}, _summary.csv, _vs_core7_ret.csv, _valchoice.csv")


if __name__ == "__main__":
    main()
