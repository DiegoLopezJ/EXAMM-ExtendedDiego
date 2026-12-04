#!/usr/bin/env python3
"""SLOWER REBALANCING TEST: does core7-ret (the MSE-only baseline) gain from trading less often?

Why: in both Pareto searches, choosing the front network that re-formed its book on the fewest validation days
(core7_pareto_search_variants.py, 2a / 2b) beat core7-ret in 9 of 12 panel-years with about 3x the Sharpe, at no
better rank IC. If the gain is from trading less often in general (fewer transaction costs, longer holding), the
same forecasts traded with a slower rule should gain too -- then the fix is the trading rule, not a new search.

core7-ret's own forecasts (every seed 15..24, retrain every year: evaluation_test/ of
EXAMM-Extended/test_output/core7_examm_ret_<Y>/<set>/<repeat>/), K = 10 long / 10 short, costs on, capital 1000,
traded with:
  daily (paper rule)        the paper's Algorithm 1 exactly (paper_long_short.py): every day, if the 10th-highest
                            forecast > 0 and the 10th-lowest < 0, close everything and re-open the book at C / K
                            per name; otherwise keep yesterday's positions. The reference; it must reproduce
                            results/core7_main_repeats.csv (checked below).
  every N days              the same, but the book may be re-formed only every N-th day (t = 0, N, 2N, ...);
                            on the other days the positions are kept (N = 5, 10, 20)
  margin M bp               the same daily rule, but the sign check needs the 10th-highest forecast > +M and the
                            10th-lowest < -M (raw daily-return units; M = 10, 25, 50 basis points)
  daily, only changes       the daily rule, but re-forming moves each name only to its new size (Stock.rebalance_to:
                            costs on the change only) instead of closing everything and buying it all back: a name
                            that stays in the book pays (almost) no cost
  every 5 days, only changes   both
Nothing is chosen on the test year: every rule trades every seed, and the rules were fixed before seeing these
results (the margins are round numbers, not tuned).

Reported per rule (mean over the 10 seeds per panel-year, then over the 12 panel-years): test net return, Sharpe,
max drawdown, share of test days traded; against the daily rule: in how many of the 12 panel-years it is better, the
mean difference, the paired Wilcoxon test over the 12 panel-years and over the 120 seed-runs.

Run on the Mac (after core7_main_results.py; same forecasts and price files):
    cd ~/Financial_toolbox && python3 core7_rebalance_test.py
Writes results/core7_rebalance_test.csv (every rule x seed x panel-year) and _summary.csv. Trades are cached in
results/genome_frontier/rebalance_test_trades.npz (delete it if forecasts or stock.py change).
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
}
BASE = "daily (paper rule)"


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


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    cache_path = WORK / "rebalance_test_trades.npz"
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    vname = {s: f"V{i + 1}" for i, s in enumerate(SETS)}
    rows, missing, checked = [], [], False
    for y in YEARS:
        for s in SETS:
            st = ret_stats(s)
            for r in REPEATS:
                d = EXAMM / "test_output" / f"core7_examm_ret_{y}" / s / r / "evaluation_test"
                todo = [n for n in RULES if f"{n}|{y}|{s}|{r}" not in cache]
                portfolio = None
                if todo:
                    P = read_predictions(d, "test")
                    if P is None or not np.isfinite(P.to_numpy()).all():
                        missing.append(f"{y} {s}/{r}")
                        continue
                    # the same raw-unit, warm-up-dropped forecast files core7_main_results.py trades
                    portfolio = build_portfolio(prediction_dir(y, f"paper{y}_{s}", r, s, "test",
                                                               P * st["iqr"] + st["median"]), price_dir(y, s, "test"))
                    if not checked:   # the generalized rule with every change off must be the paper's rule exactly
                        from paper_long_short import paper_long_short_daily_values
                        with contextlib.redirect_stdout(io.StringIO()):
                            v, n = paper_long_short_daily_values(portfolio, K, K, sign_check=True)
                        mine, n2 = slow_long_short(portfolio)
                        if n != n2 or not np.allclose(v[1:] / v[:-1] - 1, mine, rtol=0, atol=1e-12):
                            sys.exit("STOPPED: the daily rule here does not reproduce paper_long_short.py")
                        checked = True
                for name, (every, margin, only_changes) in RULES.items():
                    key = f"{name}|{y}|{s}|{r}"
                    if key not in cache:
                        ret, n = slow_long_short(portfolio, every, margin, only_changes)
                        cache[key], cache[f"{key}|trades"] = ret, np.array([n, len(ret)])
                    ret = cache[key]
                    m = metrics(ret)
                    rows.append({"rule": name, "test_year": y, "set": s, "panel": vname[s], "repeat": r,
                                 "total_return_%": total_return(ret), "sharpe": m["sharpe"], "max_dd_%": m["max_dd_%"],
                                 "days_traded_%": cache[f"{key}|trades"][0] / cache[f"{key}|trades"][1] * 100})
            np.savez(cache_path, **cache)
    if missing:
        print(f"!! {len(missing)} seed(s) left out (no complete evaluation_test forecasts): " + "; ".join(missing[:10]))
    if not rows:
        sys.exit("nothing to report")
    R = pd.DataFrame(rows)
    R["rule"] = pd.Categorical(R["rule"], list(RULES))

    # check: the daily rule against core7_main_results.py's numbers for the same seeds
    base_path = RESULTS / "core7_main_repeats.csv"
    if base_path.exists():
        b = pd.read_csv(base_path)
        b = b[b["design"] == "retrain every year"].assign(repeat=lambda x: x["repeat"].astype(str))
        m = R[R["rule"] == BASE].merge(b, on=["test_year", "set", "repeat"], suffixes=("", "_main"))
        diff = (m["total_return_%"] - m["total_return_%_main"]).abs()
        print(f"Check: daily rule vs core7_main_repeats.csv, {len(m)} seed-runs, largest difference "
              f"{diff.max():.2e} pp" + ("" if diff.max() < 1e-6 else "  <-- NOT the same: check the forecasts"))

    cells = R.groupby(["rule", "test_year", "panel"], observed=True)[
        ["total_return_%", "sharpe", "max_dd_%", "days_traded_%"]].mean()
    wide = cells["total_return_%"].unstack("rule")
    base_cells = wide[BASE]
    runs = R.pivot_table(index=["test_year", "set", "repeat"], columns="rule", values="total_return_%", observed=True)
    S = cells.groupby("rule", observed=True).mean().rename(columns={
        "total_return_%": "test return (%)", "sharpe": "Sharpe (mean of cells)", "max_dd_%": "max DD (%)",
        "days_traded_%": "test days traded (%)"})
    S["better than daily (of 12)"] = [(wide[r] > base_cells).sum() for r in S.index]
    S["minus daily (pp)"] = [(wide[r] - base_cells).mean() for r in S.index]

    def wp(a, b):
        d = (a - b).dropna()
        return wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    S["Wilcoxon p (12 panel-years)"] = [wp(wide[r], base_cells) for r in S.index]
    S["Wilcoxon p (120 seed-runs)"] = [wp(runs[r], runs[BASE]) for r in S.index]

    pd.set_option("display.width", 220)
    print(f"\nSLOWER REBALANCING, core7-ret forecasts (retrain every year, every seed, L/S {K}/{K}, costs on); "
          f"mean over the seeds per panel-year, then over the {len(wide)} panel-years")
    print(S.round(3).to_string())
    print("\nTest net return % per panel-year (mean over the seeds):\n" + wide.round(2).to_string())
    print("\nFor reference (Pareto searches, post hoc choice 2b, fewest validation days traded within 5% of the best "
          "val MSE): MSE+LS Sharpe 4.48 %, MSE+return 5.72 %; core7-ret daily = the first row.")
    print("Reading it: if a slower rule lifts core7-ret to about the 2b level (better in most panel-years, small p), "
          "the gain is from trading less often, not from the networks; if not, it is the networks.")
    R.to_csv(RESULTS / "core7_rebalance_test.csv", index=False)
    S.reset_index().to_csv(RESULTS / "core7_rebalance_test_summary.csv", index=False)
    print(f"\nSaved {RESULTS / 'core7_rebalance_test.csv'} and core7_rebalance_test_summary.csv")


if __name__ == "__main__":
    main()
