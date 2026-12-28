"""CLI for the FCI workflows.

  python -m fcsl status                       # which signal months exist, capture metadata
  python -m fcsl usage                        # FinCatch quota (needs FINCATCH_API_KEY)
  python -m fcsl capture  2026-11             # W1: pull monthly signal snapshot from FinCatch API
  python -m fcsl select   2026-10             # W2: selection for signal month (incumbents from portfolio/current.json)
  python -m fcsl rebalance 2026-10 [--nav N]  # W3a: orders to move portfolio/current.json to the new target
  python -m fcsl review [--file F]            # W3b: weekly FinCatch risk review -> exits + replacements
  python -m fcsl backtest [--refresh]         # W4: backtest + ablations vs benchmarks
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import OUTPUT, PORTFOLIO, load_config, market, signals
from .portfolio import load_holdings, orders, replacements, review_exits, target_weights
from .selection import select

CURRENT = PORTFOLIO / "current.json"


def _market_for(tickers):
    end = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    start = (pd.Timestamp.today() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    px, vol = market.prices_volumes(tickers, start, end, refresh=True)
    return px.ffill(), vol


def _selection(month, cfg):
    snap = signals.load(month, cfg)
    held = list(load_holdings(CURRENT)["positions"])
    px, vol = _market_for(sorted(set(snap.ticker) | set(held)))
    asof = px.index[-1]
    sector_of = market.sectors([t for t in snap.ticker if t in px.columns])
    return select(month, snap, px, vol, asof, held, sector_of, cfg), px


def cmd_status(_, cfg):
    for m in signals.months():
        s = signals.load(m, cfg)
        meta = signals.meta(m)
        warn = " (THIN)" if len(s) < cfg["signal"]["min_eligible_warn"] else ""
        print(f"{m}: {len(s):3d} scored names{warn}  {meta.get('note', '')}")


def cmd_select(a, cfg):
    sel, _ = _selection(a.month, cfg)
    cols = ["ticker", "signal_rank", "rank", "score", "events", "sector", "adv_usd", "reason", "decision"]
    t = sel.table[[c for c in cols if c in sel.table]]
    print(t.to_string(index=False, float_format=lambda x: f"{x:,.3f}" if abs(x) < 100 else f"{x:,.0f}"))
    print(f"\nSelected {len(sel.tickers)}: {' '.join(sel.tickers)}")
    for w in sel.warnings:
        print("WARNING:", w)
    out = OUTPUT / f"selection-{a.month}.csv"
    t.to_csv(out, index=False)
    print(f"saved {out}")


def cmd_rebalance(a, cfg):
    sel, px = _selection(a.month, cfg)
    holdings = load_holdings(CURRENT)
    target = target_weights(sel.tickers, cfg)
    last = px.iloc[-1]
    if not holdings["positions"] and not a.nav:
        sys.exit("portfolio/current.json is empty — pass --nav for an initial build")
    o = orders(holdings, target, last, cfg, nav_override=a.nav)
    print(o.to_string(index=False))
    turnover = o.trade_w.abs().sum()
    print(f"\nturnover {turnover:.1%}  est. cost {turnover * cfg['portfolio']['cost_bps']:.1f} bps"
          f"  cash after {max(0.0, 1 - target.sum()):.1%}")
    out = PORTFOLIO / f"orders-{pd.Timestamp.today().date()}.csv"
    o.to_csv(out, index=False)
    print(f"saved {out} — review, execute, then update {CURRENT.name}")


def cmd_usage(_, cfg):
    from .fincatch import Client
    print(Client().usage())


def cmd_capture(a, cfg):
    from .capture import capture
    df = capture(a.month, cfg, overwrite=a.overwrite)
    print(df.to_string(index=False))
    print(f"\ncaptured {len(df)} public names -> data/signals/{a.month}.csv")


def cmd_llm_select(a, cfg):
    from .analyst import VERSIONS, run, run_history
    s = VERSIONS[a.version]
    if a.month == "all":
        return run_history(cfg, s)
    held = list(load_holdings(CURRENT)["positions"])
    r = run(a.month, cfg, s, incumbents=held)
    w = pd.Series(r["weights"]).sort_values(ascending=False)
    print(f"as of {r['as_of']} via {r['llm']}  (PM: {r['pm_provider']})")
    print((w * 100).round(1).to_string())
    print(f"names {len(w)}  cash {r['cash']:.1%}  memo failures {r['memo_failures'] or 'none'}")
    for f in r["guardrail_fixes"]:
        print("guardrail:", f)
    if r["decision"]:
        print("\nPM notes:", r["decision"]["notes"])
    print(f"\nFinCatch calls {r['fincatch_calls']}  LLM usage {r['llm_usage']}")
    print(f"saved output/llm/{r['version']}/{a.month}/decision.json")


def cmd_daily(a, cfg):
    from .daily import APP_MODE, DEFAULT_BOOKS, fast_forward, pending_sessions, run
    if not (a.book or DEFAULT_BOOKS):
        from .progress import report
        report("No active indices", 1, 1, level="session")
        return print("nothing to run: every index is paused")
    force = set(a.book or []) if a.rebalance else set()
    if a.rebalance and not a.book:
        raise SystemExit("--rebalance needs --book: which index to rebalance now")
    if not a.catch_up:
        return print(run(cfg, pd.Timestamp(a.date) if a.date else None, a.book, force))
    # the app fast-forwards a gap (P&L first, then one review); the house worker replays each day so its
    # record keeps every exit on the day it happened
    days = pending_sessions(a.book, max_sessions=10_000 if APP_MODE else 30)
    if not days:
        from .daily import changed_books, last_session
        from .progress import report
        todo = changed_books(a.book)
        if force:                                   # Rebalance now on an up-to-date index: rebuild on its last close
            todo |= {b: last_session(b) for b in force}
        if todo:                                    # settings changed: rebuild now on the last close
            day = max(todo.values())
            report(f"Trading day {day.date()}", 1, 1, level="session")
            return print(run(cfg, day, list(todo), force), flush=True)
        report("Already up to date", 1, 1, level="session")
        return print("up to date: no completed US session since the last run")
    from .progress import report
    from .progress import stop_requested
    if APP_MODE and len(days) > 1:
        return print(fast_forward(cfg, days, a.book, force), flush=True)
    for k, d in enumerate(days, 1):     # every missed session in order, so exits and rebalances land on their day
        if stop_requested():
            report("Stopped", k - 1, len(days), level="session")
            return print(f"stopped on request after {k - 1} of {len(days)} trading days", flush=True)
        report(f"Trading day {d.date()}", k, len(days), level="session")
        print(run(cfg, d, a.book, force if d == days[-1] else set()), flush=True)
    report("Up to date", len(days), len(days), level="session")


def cmd_export(a, cfg):
    from .export import write
    print("wrote", write())


def cmd_strategy(a, cfg):
    from . import strategy
    if a.action == "new":
        print("created", strategy.new(a.target), "- edit it, then: python -m fcsl strategy run", f"strategies/{a.target}.json")
    else:
        import json
        if json.loads(open(a.target).read()).get("engine") == "builtin:fcsl":
            raise SystemExit("fcsl runs on its dedicated pipeline: python -m fcsl backtest / daily / export")
        strategy.run(a.target)


def cmd_review(a, cfg):
    if a.file:
        raw = pd.read_csv(a.file, keep_default_na=False, na_values=[""])
    else:
        from .review import run
        held = list(load_holdings(CURRENT)["positions"])
        if not held:
            sys.exit("portfolio/current.json has no positions to review")
        raw = run(held, cfg)
    rev = review_exits(raw, cfg)
    print(rev.to_string(index=False))
    exits = rev[rev.action != "KEEP"].ticker.tolist()
    if not exits:
        print("\nno exits triggered")
        return
    latest = signals.months()[-1]
    sel, _ = _selection(latest, cfg)
    held = [t for t in load_holdings(CURRENT)["positions"] if t not in exits]
    repl = replacements(sel.table, held, exits, len(exits), cfg)
    print(f"\nexit: {' '.join(exits)}\nreplace with (from {latest} ranking): {' '.join(repl) or '— hold cash'}")


def main():
    p = argparse.ArgumentParser(prog="fcsl")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("usage")
    c = sub.add_parser("capture"); c.add_argument("month"); c.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("select"); s.add_argument("month")
    r = sub.add_parser("rebalance"); r.add_argument("month"); r.add_argument("--nav", type=float)
    v = sub.add_parser("review"); v.add_argument("--file", help="re-apply rules to an edited review CSV")
    ls = sub.add_parser("llm-select"); ls.add_argument("month")
    ls.add_argument("--version", default="v2", choices=["v1", "v2", "v3", "v4-bigcap"])
    d = sub.add_parser("daily"); d.add_argument("--date")
    d.add_argument("--catch-up", action="store_true",
                   help="run every completed US session since the last run (for schedulers; safe to run any time)")
    d.add_argument("--rebalance", action="store_true",
                   help="rebuild the --book index(es) now, on the latest close, whatever their schedule")
    d.add_argument("--book", action="append",
                   help="run only these live books (bigcap, lenses, news, or the app's own; default: all)")
    sub.add_parser("export")
    br = sub.add_parser("broker", help="Interactive Brokers for the app: check | account | place (prints one JSON line)")
    br.add_argument("args", nargs=argparse.REMAINDER)
    st = sub.add_parser("strategy"); st.add_argument("action", choices=["run", "new"]); st.add_argument("target")
    b = sub.add_parser("backtest"); b.add_argument("--refresh", action="store_true")
    sm = sub.add_parser("simulate", help="backtest one of the app's indices with its AI analyst"); sm.add_argument("book")
    a = p.parse_args()
    if a.cmd == "broker":                       # needs no config or market data: answer fast
        from .broker import main as broker_main
        raise SystemExit(broker_main(a.args))
    cfg = load_config()
    if a.cmd == "simulate":
        from .simulate import run as simulate
        r = simulate(cfg, a.book)
        print(f"backtest {a.book}: {r['from']} -> {r['to']}, {r['rebalances']} rebalances, "
              f"total {r['stats']['total_return']:+.1%} vs SPY {r['bench']['SPY']['total_return']:+.1%}")
    elif a.cmd == "backtest":
        from .backtest import main as bt
        bt(cfg, refresh=a.refresh)
    else:
        {"status": cmd_status, "usage": cmd_usage, "capture": cmd_capture, "select": cmd_select,
         "rebalance": cmd_rebalance, "review": cmd_review, "llm-select": cmd_llm_select, "daily": cmd_daily, "export": cmd_export, "strategy": cmd_strategy}[a.cmd](a, cfg)


if __name__ == "__main__":
    from .quota import QuotaError
    try:
        main()
    except QuotaError as e:                 # out of quota: stop cleanly; nothing for the interrupted day was saved
        print(e.line(), flush=True)
        print(f"stopped: {e}", file=sys.stderr)
        sys.exit(3)
