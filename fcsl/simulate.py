"""Backtest one of the app's indices with its own AI analyst: `python -m fcsl simulate <id>`.

The last MONTHS stored FinCatch signal months are replayed exactly as a live rebalance would run them on that
date: the index's universe, FinCatch evidence as of the rebalance day, an analyst memo per candidate (with the
owner's instructions), the same ranking, optimizer, limits, cadence and trading cost (analyst.run). Holdings are
then carried to the next rebalance. Not simulated: the news-driven exits between rebalances (past daily pulls
weren't captured, see backtest.py). The model may also know how some of these months turned out, so this is a
simulation, not a track record; the app labels it that way.

Each month's memos and decision are kept under portfolio/<id>/backtest/<month>/, so a stopped backtest resumes
without paying for them again. The result goes to portfolio/<id>/backtest.json.
"""
from __future__ import annotations

import json
import math
import shutil

import pandas as pd

from . import HOME, PORTFOLIO, signals, universe, write_atomic
from .analyst import run as analyst_run
from .books import BACKTEST_MONTHS as MONTHS, backtest_inputs as inputs
from .backtest import _hold, schedule, stats
from .llm import LLM, LLMError
from .progress import report, stop_requested

BENCH = ["SPY", "QQQ"]


def _book(bid: str) -> dict:
    spec = json.loads((HOME / "books.json").read_text())
    b = next((x for x in spec.get("books", []) if x["id"] == bid), None)
    if b is None:
        raise SystemExit(f"no index {bid!r} in books.json")
    return b


def _num(v, nd=4):
    return None if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else round(float(v), nd)


def _schedule(rebalance: str, months: int = MONTHS) -> list[tuple]:
    spy = universe._prices(["SPY"], pd.Timestamp.today())[0]["SPY"].dropna()
    sched = schedule(signals.months(), spy.index)[-months:]
    if rebalance == "quarterly":                    # hold each pick for three signal months
        picks = sched[::3]
        sched = [(m, e, picks[j + 1][1] if j + 1 < len(picks) else sched[-1][2]) for j, (m, e, _) in enumerate(picks)]
    return sched


def run(cfg: dict, bid: str) -> dict:
    from . import daily
    try:
        LLM()
    except LLMError as e:
        raise SystemExit(f"a backtest needs the AI analyst: add an LLM key in Settings ({e})")
    b = _book(bid)
    s = daily.user_books({"books": [{**b, "enabled": True}]})[bid]      # paused indices can be backtested too
    cost, start_nav = float(b.get("cost_bps", 0) or 0) / 1e4, float(b.get("start_nav", 1_000_000))
    sched = _schedule(s.rebalance)
    if not sched:
        raise SystemExit("no FinCatch signal months stored yet to backtest on")

    root = PORTFOLIO / bid / "backtest"
    if root.exists() and json.loads((root / "inputs.json").read_text() if (root / "inputs.json").exists() else "{}") != inputs(b):
        shutil.rmtree(root)                         # settings changed: months decided under the old ones don't count
    root.mkdir(parents=True, exist_ok=True)
    (root / "inputs.json").write_text(json.dumps(inputs(b)))
    prev: pd.Series | None = None
    parts, done, calls = [], 0, 0
    for k, (m, entry, exit_) in enumerate(sched, 1):
        if stop_requested():
            break
        report(f"Backtest {entry:%b %Y}", k, len(sched), level="session")
        out = root / m
        if (out / "decision.json").exists():        # resume: this month was already decided and paid for
            r = json.loads((out / "decision.json").read_text())
        else:
            r = analyst_run(m, cfg, s, incumbents=list(prev.index) if prev is not None else [], asof=entry, out=out,
                            prev_weights=prev)
            calls += r.get("fincatch_calls") or 0
        w = pd.Series(r["weights"], dtype=float)
        w = w[w > 0]
        if w.empty:
            continue
        px = universe._prices(list(w.index), exit_)[0].ffill()
        turnover = w.subtract(prev if prev is not None else pd.Series(dtype=float), fill_value=0).abs().sum()
        ret, drift = _hold(px.pct_change(), w, entry, exit_)
        if ret.empty:
            continue
        ret.iloc[0] -= turnover * cost
        parts.append(ret)
        prev, done = drift, done + 1
    if not parts:
        raise SystemExit("stopped before the first backtest month finished" if stop_requested()
                         else "the backtest produced no holdings")

    r = pd.concat(parts)
    r = r[~r.index.duplicated()]
    bpx = universe._prices(BENCH, pd.Timestamp.today())[0][BENCH].ffill()
    df = pd.DataFrame({"nav": r, **{x: bpx[x].pct_change().reindex(r.index) for x in BENCH}}).fillna(0)
    levels = pd.concat([pd.DataFrame({c: [1.0] for c in df}, index=[sched[0][1]]), (1 + df).cumprod()]) * start_nav
    st = stats(df["nav"], df["SPY"])
    result = {
        "inputs": inputs(b), "ran": str(pd.Timestamp.today().date()), "rebalances": done, "planned": len(sched),
        "complete": done == len(sched), "from": str(levels.index[0].date()), "to": str(levels.index[-1].date()),
        "rows": [{"date": str(d.date()), **{c: _num(v, 2) for c, v in row.items()}} for d, row in levels.iterrows()],
        "stats": {k: _num(st.get(k)) for k in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown", "beta")},
        "bench": {x: {"total_return": _num(stats(df[x], None)["total_return"])} for x in BENCH},
        "weekly_as_monthly": s.rebalance == "weekly",       # signals are monthly, so weekly is simulated monthly
        "fincatch_calls": calls,
    }
    write_atomic(PORTFOLIO / bid / "backtest.json", json.dumps(result))
    report("Backtest saved", done, len(sched), level="session")
    return result
