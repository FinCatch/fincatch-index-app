"""Export everything the frontend needs into one JSON file (web/data/fcsl.json).

  python -m fcsl export          # also run automatically at the end of `fcsl daily`
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import DATA, OUTPUT, PORTFOLIO, ROOT

SITE_DATA = ROOT / "web" / "data" / "fcsl.json"
LABELS = {"FCI + LLM v1 opt": "FCI · LLM + optimizer", "FCI + LLM v2 opt": "FCI · LLM v2 + optimizer",
          "FCI + LLM v2": "FCI · LLM v2", "FCI + LLM v3": "FCI · LLM v3 multi-lens",
          "FCI + LLM v4-bigcap": "FCI · LLM v4 big-cap", "FCI + LLM v3 pool": "News-lens candidates · equal wt",
          "FCI + LLM v4-bigcap pool": "Top-40 big caps · equal wt", "FCI + LLM v1": "FCI · LLM v1", "FCI (full rules)": "FCI · Quant",
          **{t: t for t in ("SPY", "QQQ", "RSP", "IWM", "DIA", "ACWI", "SMH")}}   # benchmarks shown by ETF ticker
SHOWN = list(LABELS)                     # lines on the flagship chart (variants added below, off by default)
METHODS = {
    "market_hedged": "Market-hedged: at every monthly rebalance, estimate the portfolio's beta to the S&P 500 from "
                     "its holdings' last 120 trading days, then short that much SPY for the month. The market's moves "
                     "cancel out and what remains is stock picking. Borrow costs and cash interest are ignored.",
    "risk_controlled": "Risk-controlled: the same LLM views and candidates, re-sized by the optimizer with two extra "
                       "limits: portfolio beta to the S&P 500 between 0.9 and 1.1, and beta to semiconductors (SMH's "
                       "move beyond the market) at most 0.3. Betas come from a 120-day regression on SPY and SMH. "
                       "No new LLM calls; realised beta can still drift above the band in a selloff.",
}
for _k in [k for k in LABELS if k.startswith("FCI")]:
    LABELS[f"{_k} hedged"] = f"{LABELS[_k]} · market-hedged"
for _k, _v in {"FCI + LLM v1 opt risk-ctl": "FCI · LLM + optimizer · risk-controlled",
               "FCI + LLM v3 risk-ctl": "FinCatch News Lenses Index",
               "FCI + LLM v4-bigcap risk-ctl": "FinCatch Big-Cap Index"}.items():
    LABELS[_k], LABELS[f"{_k} hedged"] = _v, f"{_v} · market-hedged"
SHOWN += ["FCI + LLM v1 opt hedged", "FCI + LLM v1 opt risk-ctl", "FCI + LLM v3 hedged", "FCI + LLM v3 risk-ctl",
          "FCI + LLM v4-bigcap hedged", "FCI + LLM v4-bigcap risk-ctl", "FCI + LLM v4-bigcap pool hedged",
          "FCI + LLM v1 opt risk-ctl hedged", "FCI + LLM v3 risk-ctl hedged", "FCI + LLM v4-bigcap risk-ctl hedged"]
VARIANT = (" hedged", " risk-ctl")


def _num(v, nd=4):
    return None if v is None or pd.isna(v) else round(float(v), nd)


def _events_by_id(asof: str, ticker: str) -> dict[str, dict]:
    f = DATA / "evidence" / asof / f"{ticker}.json"
    if not f.exists():
        return {}
    return {e["id"]: {"date": e["date"], "certainty": e["certainty"], "summary": e["summary"], "source": e["source"]}
            for e in json.loads(f.read_text()).get("events", [])}


def _positions(decision: dict, memos: dict, sectors: dict) -> list[dict]:
    rows = []
    for t, w in sorted(decision["weights"].items(), key=lambda x: -x[1]):
        if w <= 0:
            continue
        m = memos.get(t, {})
        events = _events_by_id(decision["as_of"], t)
        rows.append({"ticker": t, "weight": _num(w), "sector": sectors.get(t, "Unknown"),
                     "stance": m.get("stance"), "conviction": m.get("conviction"),
                     "expected_excess_pct": m.get("expected_excess_return_pct"),
                     "cycle_exposure": m.get("cycle_exposure"), "evidence_quality": m.get("evidence_quality"),
                     "thesis": m.get("thesis"), "drivers": m.get("drivers", [])[:4], "risks": m.get("risks", [])[:4],
                     "red_flags": m.get("red_flags", []),
                     "evidence": [{"id": i, **events[i]} for i in m.get("cited_event_ids", []) if i in events][:5]})
    return rows


def _history() -> dict:
    out = {}
    for vdir in sorted(p for p in (OUTPUT / "llm").glob("v*") if p.is_dir()):
        months = []
        for f in sorted(vdir.glob("2026-*/decision.json")):
            d = json.loads(f.read_text())
            months.append({"signal_month": d["signal_month"], "as_of": d["as_of"], "cash": d["cash"],
                           "weights": {t: _num(w) for t, w in d["weights"].items() if w > 0}})
        out[vdir.name] = months
    return out


# live paper books (fcsl/daily.py): id, backtest series of the same configuration, label, version page
LIVE_BOOKS = [("bigcap", "FCI + LLM v4-bigcap risk-ctl", "FinCatch Big-Cap Index", "v4-bigcap"),
              ("lenses", "FCI + LLM v3 risk-ctl", "FinCatch News Lenses Index", "v3")]
DISCLOSURE = ("Backtested results are hypothetical: decisions replayed month by month on point-in-time FinCatch "
              "data, after 10 bps costs, with configurations chosen after seeing that history. The live record "
              "starts at the 2026-11-19 close and is a paper portfolio; no money is managed. Not investment advice.")


def _live(sectors: dict, book: str) -> dict | None:
    d = PORTFOLIO / book
    if not (d / "paper.json").exists() or not list((d / "decisions").glob("*/decision.json")):
        return None
    state = json.loads((d / "paper.json").read_text())
    dec_f = sorted((d / "decisions").glob("*/decision.json"))[-1]
    decision, memos = json.loads(dec_f.read_text()), json.loads((dec_f.parent / "memos.json").read_text())
    nav = pd.read_csv(d / "nav.csv") if (d / "nav.csv").exists() else pd.DataFrame()
    full = [json.loads(l) for l in (d / "journal.jsonl").read_text().splitlines() if l.strip()] \
        if (d / "journal.jsonl").exists() else []
    # daily adjustments since this month's rebalance: exits with their replacements, and re-sizes
    adjustments = [{"date": j["date"], "kind": j["kind"], "trades": j.get("trades", []), "exits": j.get("exits", []),
                    "replacements": j.get("replacements", []), "turnover": j.get("turnover")}
                   for j in full if j.get("kind") in ("exit", "resize") and j["date"] >= decision["as_of"]][::-1]
    journal = full[-40:]
    for j in journal:                               # keep the feed light
        j.pop("weights", None)
    # holdings as they stand after any daily exits, weighted at the last marked close
    from . import market
    px = pd.read_parquet(market.PRICE_CACHE).loc[:state["last_run"]].ffill().iloc[-1]
    value = {t: sh * px[t] for t, sh in state["positions"].items()}
    total = sum(value.values()) + state.get("cash", 0.0)
    missing = [t for t in value if t not in sectors]
    positions = _positions({**decision, "weights": {t: v / total for t, v in value.items()}}, memos,
                           {**sectors, **(market.sectors(missing) if missing else {})})
    for p in positions:
        p["source"] = (decision.get("sources") or {}).get(p["ticker"])
    return {"as_of": state["last_run"], "signal_month": state.get("signal_month"),
            "checks": _checks(nav, journal),
            "nav": _num(nav.nav.iloc[-1], 2) if len(nav) else None,
            "rebalanced_on": decision["as_of"], "llm": decision.get("llm"), "positions": positions,
            "pm_notes": (decision.get("decision") or {}).get("notes"),
            "guardrail_fixes": decision.get("guardrail_fixes", []),
            "sizing": decision.get("sizing", "pm"), "trades": decision.get("trades", []),
            "nav_history": nav.round(2).to_dict("records"), "journal": journal[::-1], "adjustments": adjustments}


def _checks(nav: pd.DataFrame, journal: list[dict]) -> dict | None:
    """The live record against the tests that matter: did the LLM beat its own candidates with no LLM
    (pool), the same sector bets with no stock picking (twin), and the market (hedged)?"""
    if len(nav) < 1 or "pool_nav" not in nav:
        return None
    first, last = nav.iloc[0], nav.iloc[-1]
    ret = lambda c: _num(last[c] / first[c] - 1, 5)
    r, spy = nav.nav.pct_change().fillna(0), nav.SPY.pct_change().fillna(0)
    hedged = (1 + r - nav.beta.shift().fillna(nav.beta.iloc[0]) * spy).prod() - 1
    ics = [j["live_ic"] for j in journal if j.get("live_ic")]
    return {"since": str(first.date), "days": len(nav) - 1, "index": ret("nav"), "spy": ret("SPY"), "qqq": ret("QQQ"),
            "pool": ret("pool_nav"), "twin": ret("twin_nav"), "hedged": _num(hedged, 5), "beta": _num(last.beta, 3),
            "ics": ics, "mean_ic": _num(sum(i["ic"] for i in ics) / len(ics), 3) if ics else None}


def _book(version: str, key: str, sectors: dict) -> dict | None:
    """Latest monthly holdings of one backtest series, with the version's memos for the reasoning."""
    logs_f = OUTPUT / "holdings.json"
    logs = json.loads(logs_f.read_text()).get(key) if logs_f.exists() else None
    if not logs:
        return None
    month = sorted(logs)[-1]
    d = OUTPUT / "llm" / version / month
    memos = json.loads((d / "memos.json").read_text())
    dec = json.loads((d / "decision.json").read_text())
    pos = _positions({"weights": logs[month]["weights"], "as_of": dec["as_of"]}, memos, sectors)
    for p in pos:
        p["source"] = (dec.get("sources") or {}).get(p["ticker"])
    return {"id": key, "key": key, "label": LABELS.get(key, key), "kind": "risk-ctl" if key.endswith("risk-ctl") else "backtest",
            "as_of": dec["as_of"], "signal_month": month, "llm": dec.get("llm"), "positions": pos}


def _books(sectors: dict, versions: list[str], live_only: bool = False) -> list[dict]:
    """Holdings to show side by side: live paper books first (headlines lead), then (unless `live_only`) each
    version's latest backtest rebalance and its risk-controlled re-size, if no live book tracks that configuration."""
    out = []
    for book, key, label, version in LIVE_BOOKS:
        if version in versions and (live := _live(sectors, book)):
            out.append({"id": book, "key": key, "label": label, "kind": "live", **live})
    tracked = {b["key"] for b in out}
    for v in [] if live_only else versions:
        base = "FCI + LLM v1 opt" if v == "v1" else f"FCI + LLM {v}"
        for key in ([] if v == "v1" else [base]) + [f"{base} risk-ctl"]:
            if key not in tracked and (b := _book(v, key, sectors)):
                out.append(b)
    return out


def _attribution(keys: list[str]) -> dict | None:
    """Sector-neutral residual for each config in `keys`: the portfolio, its sector twin (sector ETFs at
    the same sector weights), the S&P 500, the monthly residual and the sectors it came from."""
    f, tw, rs = OUTPUT / "attribution.csv", OUTPUT / "sector_matched_levels.csv", OUTPUT / "sector_residuals.json"
    if not (f.exists() and tw.exists() and rs.exists()):
        return None
    a = pd.read_csv(f, index_col=0)
    twin = pd.read_csv(tw, index_col=0, parse_dates=True)
    levels = pd.read_csv(OUTPUT / "index_levels.csv", index_col=0, parse_dates=True)
    resid = json.loads(rs.read_text())
    out = {"dates": [d.strftime("%Y-%m-%d") for d in levels.index], "spy": [round(v, 3) for v in levels["SPY"]], "configs": {}}
    for k in [k for k in keys if k in a.index and k in twin and k in resid]:
        tl = twin[k].reindex(levels.index).ffill().fillna(100.0)
        mon = (levels[k].resample("ME").last() / levels[k].resample("ME").last().shift().fillna(100.0)
               - tl.resample("ME").last() / tl.resample("ME").last().shift().fillna(100.0))
        by_sector: dict[str, dict] = {}
        for month in resid[k]:
            for r in month["sectors"]:
                x = by_sector.setdefault(r["sector"], {"sector": r["sector"], "etf": r["etf"], "contribution": 0.0, "months": 0})
                x["contribution"] += r["contribution"]
                x["months"] += 1
        out["configs"][k] = {
            "label": LABELS.get(k, k), **{c: _num(a.at[k, c], 6) for c in a.columns},
            "portfolio": [round(v, 3) for v in levels[k]], "twin": [round(v, 3) for v in tl],
            "monthly_residual": [{"month": d.strftime("%Y-%m"), "residual": _num(v, 5)} for d, v in mon.items()],
            "sectors": sorted(({**x, "contribution": _num(x["contribution"], 5)} for x in by_sector.values()),
                              key=lambda x: -x["contribution"]),
            "latest": resid[k][-1]}
    return out


def _ranking_ic() -> list[dict] | None:
    f = OUTPUT / "ranking_ic.csv"
    if not f.exists():
        return None
    ic = pd.read_csv(f, index_col=0)
    mf = OUTPUT / "ranking_ic_monthly.csv"
    m = pd.read_csv(mf).groupby("method").agg(names=("n", "mean"), sd=("ic", "std")) if mf.exists() else pd.DataFrame()
    # a ranking with no skill still scores about +-1/sqrt(n-1) in any month, by chance
    return [{"method": k, **{c: (r[c] if c == "months_positive" else _num(r[c], 3)) for c in ic.columns},
             **({"names": int(round(m.at[k, "names"])), "chance_per_month": _num(1 / (m.at[k, "names"] - 1) ** 0.5, 3),
                 "sd_per_month": _num(m.at[k, "sd"], 3)} if k in m.index else {})} for k, r in ic.iterrows()]


def build() -> dict:
    levels = pd.read_csv(OUTPUT / "index_levels.csv", index_col=0, parse_dates=True)
    monthly = pd.read_csv(OUTPUT / "monthly_returns.csv", index_col=0, parse_dates=True)
    perf = pd.read_csv(OUTPUT / "performance.csv", index_col=0)
    sectors = json.loads((DATA / "sectors.json").read_text())
    cols = [c for c in SHOWN if c in levels.columns]
    books = _books(sectors, ["v1", "v3", "v4-bigcap"], live_only=True)   # the three live configurations
    probe_f = OUTPUT / "leakage_probe.json"
    probe = {}
    if probe_f.exists():
        p = pd.DataFrame(json.loads(probe_f.read_text())).dropna(subset=["forced"])
        probe = {m: {"forced_accuracy": _num(g.forced_correct.mean(), 3), "n": len(g),
                     "majority_baseline": _num(max((g.actual_pct > 0).mean(), (g.actual_pct <= 0).mean()), 3),
                     "said_unknown_when_allowed": _num((g.answer == "unknown").mean(), 3)}
                 for m, g in p.groupby("model")}
    return {
        "meta": {"name": "FCI", "full_name": "FinCatch Catalyst Index",
                 "description": "Two LLM-reasoned US equity indices built on the FinCatch event graph: Big-Cap "
                                "(the 40 largest US companies, ranked) and News Lenses (names surfaced by FinCatch news)",
                 "disclosure": DISCLOSURE,
                 "primary": "FCI + LLM v4-bigcap risk-ctl",
                 "headlines": [k for _, k, _, _ in LIVE_BOOKS[:2]],
                 "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "backtest": {"start": str(levels.index[0].date()), "end": str(levels.index[-1].date()),
                              "trading_days": len(levels) - 1},
                 "rebalance": "monthly, close of first trading day after the signal month; 10 bps costs"},
        "series": {"dates": [d.strftime("%Y-%m-%d") for d in levels.index],
                   "labels": {c: LABELS[c] for c in cols},
                   "levels": {c: [round(v, 3) for v in levels[c]] for c in cols}},
        "performance": [{"key": k, "label": LABELS.get(k, k), "kind": "fcsl" if k.startswith("FCI") and not k.endswith(" pool") else "benchmark",
                         **{c: _num(perf.at[k, c]) for c in perf.columns if c in perf}}
                        for k in perf.index if k in LABELS],
        "monthly": {"months": [d.strftime("%Y-%m") for d in monthly.index],
                    "returns": {c: [_num(v) for v in monthly[c]] for c in cols if c in monthly and not c.endswith(VARIANT)}},
        "attribution": _attribution([b["key"] for b in books]),
        "history": _history(),
        "rebalances": json.loads(f.read_text()) if (f := OUTPUT / "trades_v1_opt.json").exists() else [],
        "rebalances_label": "News Screen backtest",
        "live": next((b for b in books if b["kind"] == "live"), None),
        "books": books,
        "methods": METHODS,
        "diagnostics": {"leakage_probe": probe, "ranking_ic": _ranking_ic(),
                        "lead_lag": json.loads(f.read_text()) if (f := OUTPUT / "leadlag.json").exists() else None},
        "pipeline": [
            {"step": "Signal", "source": "graph · event_screen", "detail": "polarity × impact per company, monthly"},
            {"step": "Shortlist", "source": "quant screen", "detail": "price ≥ $5, ADV ≥ $20M, top 40 + holdings"},
            {"step": "Evidence", "source": "events · transcripts · filings · guidance · catalysts · flows · supply chain",
             "detail": "point-in-time pack per stock"},
            {"step": "Agent analyst", "source": "Gemini (MiniMax fallback)", "detail": "stance, conviction, thesis, cited events"},
            {"step": "Sizing", "source": "mean-variance optimizer", "detail": "views × risk: IC·σ·z alpha, shrunk covariance, turnover cost"},
            {"step": "Guardrails", "source": "deterministic", "detail": "2–10% per name, ≤35% sector, ≤40% AI-cycle"},
        ],
    }


# ------------------------------------------------------------------ one dashboard page per live index (picker order)
VERSION_PAGES = {
    "v3": {"name": "FinCatch News Lenses Index", "description":
           "Candidates from three FinCatch lenses (tone leaders, tone improvers, most-covered names); "
           "an LLM committee ranks every memo against the others and an optimizer sizes the top 30 "
           "ranked names within market and semis risk limits",
           "pipeline": [
               {"step": "Lenses", "source": "graph · event_screen (200 deep, this and last month)",
                "detail": "top 20 tone × impact · top 15 tone rise · top 10 by coverage"},
               {"step": "Evidence", "source": "events · transcripts · operating KPIs · prices", "detail": "point-in-time pack per stock"},
               {"step": "Agent analyst", "source": "Gemini (MiniMax fallback)", "detail": "memo told why each name is on the list"},
               {"step": "Agent committee", "source": "Gemini, 2 passes", "detail": "ranks all memos against each other; ranks averaged"},
               {"step": "Sizing", "source": "mean-variance optimizer", "detail": "rank z-scores as views; top 30 non-avoid names"},
               {"step": "Guardrails", "source": "deterministic",
                "detail": "≤10% per name, ≤35% per sector, beta to S&P 0.9–1.1, semis beta ≤ 0.3, set at every trade; weights drift with prices in between"}]},
    "v4-bigcap": {"name": "FinCatch Big-Cap Index", "description":
                  "Only the 40 largest US companies by market cap, whatever their news tone; an LLM committee "
                  "ranks the memos and an optimizer sizes the top 15 within market and semis risk limits",
                  "pipeline": [
                      {"step": "Universe", "source": "FinCatch coverage + Yahoo market cap & share history",
                       "detail": "40 largest by point-in-time market cap"},
                      {"step": "Evidence", "source": "events · transcripts · operating KPIs · prices", "detail": "point-in-time pack per stock"},
                      {"step": "Agent analyst", "source": "Gemini (MiniMax fallback)", "detail": "judges company-specific, forward-looking evidence, not news volume"},
                      {"step": "Agent committee", "source": "Gemini, 2 passes", "detail": "ranks all 40 against each other; ranks averaged"},
                      {"step": "Sizing", "source": "mean-variance optimizer", "detail": "rank z-scores as views; top 15 non-avoid names"},
                      {"step": "Guardrails", "source": "deterministic",
                       "detail": "≤10% per name, ≤35% per sector, beta to S&P 0.9–1.1, semis beta ≤ 0.3, set at every trade; weights drift with prices in between"}]},
}
PAGE_ORDER = ["v4-bigcap", "v3"]          # first is the default page
PAGE_BENCHMARKS = ["SPY", "QQQ", "RSP", "SMH", "IWM", "DIA", "ACWI"]


def version_page(version: str, full: dict, sectors: dict) -> dict | None:
    key, spec = f"FCI + LLM {version}", VERSION_PAGES[version]
    levels = pd.read_csv(OUTPUT / "index_levels.csv", index_col=0, parse_dates=True)
    monthly = pd.read_csv(OUTPUT / "monthly_returns.csv", index_col=0, parse_dates=True)
    if key not in levels:
        return None
    index = f"{key} risk-ctl"           # the index is the risk-controlled configuration (what the live book tracks)
    keys = [k for k in [index, f"{key} pool", *PAGE_BENCHMARKS]
            if k in levels]
    decs = sorted((OUTPUT / "llm" / version).glob("2026-*/decision.json"))
    last = json.loads(decs[-1].read_text())
    memos = json.loads((decs[-1].parent / "memos.json").read_text())
    trades_f = OUTPUT / f"trades_{version}.json"
    sources = last.get("sources", {})
    positions = _positions(last, memos, sectors)
    for p in positions:
        p["source"] = sources.get(p["ticker"])
    lv = levels
    def split(k):          # return in the leakage-exposed months vs after
        a, b = lv[k].loc[:"2026-07-31"], lv[k].loc["2026-07-31":]
        return f"{a.iloc[-1] / a.iloc[0] - 1:+.1%} Feb–Jul, {b.iloc[-1] / b.iloc[0] - 1:+.1%} Aug–Nov"
    pool = f"{key} pool"
    books = _books(sectors, [version], live_only=True) or [b for b in _books(sectors, [version]) if b["key"] == index]
    live = next((b for b in books if b["kind"] == "live"), None)
    return {
        "meta": {**full["meta"], "name": "FCI", "full_name": spec["name"], "primary": index,
                 "headlines": [index],
                 "description": spec["description"], "author": "FinCatch", "disclosure": DISCLOSURE,
                 "notes": [
                     f"Live paper book since {live['nav_history'][0]['date'] if live and live['nav_history'] else 'today'}, "
                     f"tracking the risk-controlled configuration; earlier history is a backtest replayed month by month "
                     f"with point-in-time FinCatch data." if live else
                     "Backtest only: decisions replayed month by month with point-in-time FinCatch data; no paper portfolio yet.",
                     f"The '{LABELS.get(key + ' pool')}' line holds every candidate equally with no LLM: the gap to it is what the LLM added.",
                     "The analyst models may know how some 2026 events turned out (Feb–Jul especially, and more so for "
                     "well-known big caps). The leakage probe found no sign of it, but treat early months with care.",
                     f"By period: {spec['name']} {split(index)}; its no-LLM pool {split(pool)}."
                     if pool in lv else "",
                     "Ten months of history: nothing here is statistically significant."]},
        "series": {"dates": [d.strftime("%Y-%m-%d") for d in levels.index], "labels": {k: LABELS.get(k, k) for k in keys},
                   "levels": {k: [round(v, 3) for v in levels[k]] for k in keys}},
        "performance": [p for p in full["performance"] if p["key"] in keys],
        "monthly": {"months": [d.strftime("%Y-%m") for d in monthly.index],
                    "returns": {k: [_num(v) for v in monthly[k]] for k in keys if k in monthly}},
        "attribution": _attribution([b["key"] for b in books]),
        "history": {version: full["history"].get(version, [])},
        "rebalances": json.loads(trades_f.read_text()) if trades_f.exists() else [],
        "rebalances_label": "backtest",
        "live": live or {"as_of": last["as_of"], "signal_month": last["signal_month"], "rebalanced_on": last["as_of"],
                 "nav": None, "llm": last.get("llm"), "sizing": "committee rank + optimizer",
                 "positions": positions, "journal": [],
                 "trades": json.loads(trades_f.read_text())[-1]["trades"] if trades_f.exists() else last.get("trades", []),
                 "pm_notes": " ".join((last.get("committee") or {}).get("passes", [{}])[0].get("top_reasons", [])[:3]),
                 "guardrail_fixes": last.get("guardrail_fixes", []), "nav_history": []},
        "diagnostics": full["diagnostics"],
        "books": books,
        "methods": METHODS,
        "pipeline": spec["pipeline"],
    }


SITE_HIDDEN = {"FCI + LLM v3 pool", "RSP", "SMH"}   # lines left off the dashboard
SHOW_LIVE = True             # the chart continues past the backtest with the live paper record; stats stay backtest
START_VALUE = 1_000_000        # the chart shows a hypothetical $1M put into each line on the first backtest day


def _extend_live(levels: pd.DataFrame, books: dict[str, dict]) -> pd.DataFrame:
    """Continue every line past the backtest with the live paper books: each index from its book's NAV,
    its no-LLM pool from the book's pool NAV, benchmarks from the closing prices the daily job records."""
    rows: dict[pd.Timestamp, dict] = {}
    for key, b in books.items():
        h = pd.DataFrame(b.get("nav_history") or [])
        if h.empty:
            continue
        h["date"] = pd.to_datetime(h["date"])
        h = h.set_index("date").sort_index()
        base = levels.index[-1]
        if base not in h.index:
            continue
        for d in h.index[h.index > base]:
            r = rows.setdefault(d, {})
            r[key] = levels.at[base, key] * h.at[d, "nav"] / h.at[base, "nav"]
            if f"{_pool_of(key)}" in levels and "pool_nav" in h:
                r[_pool_of(key)] = levels.at[base, _pool_of(key)] * h.at[d, "pool_nav"] / h.at[base, "pool_nav"]
            for bm in PAGE_BENCHMARKS:
                if bm in h and bm in levels:
                    r[bm] = levels.at[base, bm] * h.at[d, bm] / h.at[base, bm]
    if not rows:
        return levels
    return pd.concat([levels, pd.DataFrame.from_dict(rows, orient="index").sort_index()])


def _pool_of(key: str) -> str:
    return key.removesuffix(" risk-ctl") + " pool"


def site(full: dict, sectors: dict) -> dict:
    """One page: both live indices on one growth chart, then a tab per index with its own details."""
    pages = [(v, page) for v in PAGE_ORDER if (page := version_page(v, full, sectors))]
    indices = []
    for v, page in pages:
        book = page["books"][0] if page["books"] else page["live"]
        pool = _pool_of(page["meta"]["primary"])
        shown = pool not in SITE_HIDDEN
        indices.append({"id": v, "key": page["meta"]["primary"], "pool": pool if shown else None,
                        "name": VERSION_PAGES[v]["name"], "description": page["meta"]["description"],
                        "summary": ONE_LINERS.get(v),
                        "notes": [n for n in page["meta"]["notes"] if shown or LABELS.get(pool, pool) not in n], "pipeline": page["pipeline"], "book": book,
                        "rebalances": page["rebalances"], "rebalances_label": "Backtest",
                        "network": _network(book, _why_not_held(v)), "live": _live_record(book)})
    keys = [k for k in [i["key"] for i in indices] + [i["pool"] for i in indices if i["pool"]] + PAGE_BENCHMARKS
            if k not in SITE_HIDDEN]
    levels = pd.read_csv(OUTPUT / "index_levels.csv", index_col=0, parse_dates=True)
    monthly = pd.read_csv(OUTPUT / "monthly_returns.csv", index_col=0, parse_dates=True)
    keys = [k for k in keys if k in levels]
    backtest_end = levels.index[-1]
    levels = levels[keys] / levels[keys].iloc[0] * START_VALUE
    if SHOW_LIVE:
        levels = _extend_live(levels, {i["key"]: i["book"] for i in indices if i["book"].get("nav_history")})
    return {
        "pipeline": _shared_pipeline(indices),
        "meta": {**{k: full["meta"][k] for k in ("name", "full_name", "description", "disclosure", "rebalance", "generated_at")},
                 "start_value": START_VALUE,
                 "backtest": {"start": str(levels.index[0].date()), "end": str(backtest_end.date()),
                              "trading_days": int((levels.index <= backtest_end).sum()) - 1},
                 "live_start": str(backtest_end.date()), "end": str(levels.index[-1].date())},
        "series": {"dates": [d.strftime("%Y-%m-%d") for d in levels.index],
                   "labels": {k: LABELS.get(k, k) for k in keys},
                   "levels": {k: [round(float(x), 0) for x in levels[k]] for k in keys}},
        "indices": indices,
        "performance": sorted((p for p in full["performance"] if p["key"] in keys), key=lambda p: keys.index(p["key"])),
        "monthly": {"months": [d.strftime("%Y-%m") for d in monthly.index],
                    "returns": {k: [_num(x) for x in monthly[k]] for k in keys if k in monthly}},
        "attribution": _attribution([i["key"] for i in indices]),
        "coverage": _coverage(),
        "diagnostics": {"leakage_probe": full["diagnostics"].get("leakage_probe"),
                        "ranking_ic": _index_ic(full["diagnostics"].get("ranking_ic") or [], indices)},
        "methods": METHODS,
    }


def _index_ic(rows: list[dict], indices: list[dict]) -> list[dict]:
    """Ranking IC of each index's own committee ranking (the views both its sizings use), labelled by index."""
    by = {r["method"]: r for r in rows}
    return [{**by[m], "method": ix["name"], "key": ix["key"]} for ix in indices if (m := f"LLM {ix['id']} committee rank") in by]


NETWORK_HUBS = 8      # unheld neighbours shown: those linked to >= 2 holdings, by exposure
SATELLITES = 2        # plus, for holdings not linked to the rest, their own strongest links


def _network(book: dict, why: dict | None = None) -> dict:
    """The index's holdings and the customers/suppliers they share, from the relationship cache the daily
    review keeps (data/relationships; no API calls). Same link rules as fcsl.graph: public, >= MIN_LINKS
    stored mentions, funds excluded, first seen by the book date, top TOP_LINKS per role; dependence floored
    at MASS_FLOOR. Indirect exposure = what rides on a company through the other holdings' links."""
    from . import graph
    held = {p["ticker"]: p["weight"] for p in book.get("positions", [])}
    day = str(book.get("as_of") or "9999")[:10]
    links, names = [], {}
    for t in held:
        for role in ("customer", "supplier"):
            f = DATA / "relationships" / f"{t}.{role}.json"
            rows = json.loads(f.read_text())["rows"] if f.exists() else []
            for r in graph.central(rows, t, day):
                links.append({"source": t, "target": r["ticker"], "role": role, "count": r["relationship_count"],
                              "first_seen": r.get("first_seen")})
                names.setdefault(r["ticker"], r.get("name"))
    mass = {t: sum(l["count"] for l in links if l["source"] == t) for t in held}
    for l in links:
        l["dependence"] = round(l["count"] / max(mass[l["source"]], graph.MASS_FLOOR), 4)
    indirect: dict[str, float] = {}
    linked_by: dict[str, set] = {}
    for l in links:
        indirect[l["target"]] = indirect.get(l["target"], 0.0) + held[l["source"]] * l["dependence"]
        linked_by.setdefault(l["target"], set()).add(l["source"])
    exposure = {h: held.get(h, 0.0) + indirect.get(h, 0.0) for h in set(held) | set(indirect)}
    hubs = sorted((h for h in linked_by if h not in held and len(linked_by[h]) >= 2), key=lambda h: -exposure[h])[:NETWORK_HUBS]
    shown = set(held) | set(hubs)
    satellites = []
    on_map = {t for l in links if l["target"] in shown for t in (l["source"], l["target"])}
    for t in [t for t in held if t not in on_map]:          # only holdings that would otherwise float
        own = sorted((l for l in links if l["source"] == t and l["target"] not in shown), key=lambda l: -l["count"])
        for l in [l for i, l in enumerate(own) if l["target"] not in {x["target"] for x in own[:i]}][:SATELLITES]:
            satellites.append(l["target"])
            shown.add(l["target"])
    edges = {}
    for l in links:                                   # one edge per pair; keep the stronger direction
        if l["target"] not in shown:
            continue
        k = tuple(sorted((l["source"], l["target"])))
        if k not in edges or l["dependence"] > edges[k]["dependence"]:
            edges[k] = l
    label = lambda h: h if any(ch.isalpha() for ch in h) else (names.get(h) or h).split(",")[0].split(" Co")[0]
    nodes = [{"id": t, "label": t, "held": True, "weight": round(w, 4), "exposure": round(exposure[t], 4),
              "indirect": round(indirect.get(t, 0.0), 4),
              "sector": next((p["sector"] for p in book["positions"] if p["ticker"] == t), None)} for t, w in held.items()]
    nodes += [{"id": h, "label": label(h), "held": False, "name": names.get(h), "exposure": round(exposure[h], 4),
               "indirect": round(indirect[h], 4), "linked": sorted(linked_by[h])} for h in hubs]
    nodes += [{"id": h, "label": label(h), "held": False, "satellite": True, "name": names.get(h),
               "exposure": round(exposure[h], 4), "indirect": round(indirect[h], 4), "linked": sorted(linked_by[h])}
              for h in satellites]
    top = sorted(indirect.items(), key=lambda kv: -kv[1])[:6]
    story = None
    if hubs:                          # the largest shared company the index does not hold, and how it is linked
        h = hubs[0]
        mine = sorted((l for l in links if l["target"] == h), key=lambda l: -l["count"])
        story = {"id": h, "name": names.get(h), "indirect": round(indirect[h], 4),
                 "buy_from": [l["source"] for l in mine if l["role"] == "supplier"],     # holding buys from the hub
                 "sell_to": [l["source"] for l in mine if l["role"] == "customer"],      # holding sells to the hub
                 **((why or {}).get(h) or {"candidate": False})}
    return {"as_of": day, "nodes": nodes, "edges": list(edges.values()), "story": story,
            "unlinked": sorted(t for t in held if not mass[t]),
            "shared": [{"id": h, "label": label(h), "name": names.get(h), "indirect": round(x, 4), "held": h in held,
                        "weight": round(held.get(h, 0.0), 4), "via": sorted(linked_by.get(h, set()))} for h, x in top]}


ONE_LINERS = {
    "v4-bigcap": "The 40 largest US companies, ranked against each other by an agent committee reading FinCatch "
                 "evidence; the top 15 are sized within market and semis risk limits.",
    "v3": "Companies surfaced by three FinCatch news lenses (tone leaders, tone improvers, most covered), ranked by "
          "the same agent committee; the top 30 are sized within market and semis risk limits.",
}


def _why_not_held(version: str) -> dict:
    """This month's committee view of every candidate: stance, conviction, rank and red flags, so the page
    can say why a linked company is not in the index."""
    from .analyst import RISK_CTL
    book = next((b for b, _, _, v in LIVE_BOOKS if v == version), None)
    decs = sorted((PORTFOLIO / book / "decisions").glob("*/decision.json")) if book else []
    if not decs:
        return {}
    dec, memos = json.loads(decs[-1].read_text()), json.loads((decs[-1].parent / "memos.json").read_text())
    rank = (dec.get("committee") or {}).get("avg_rank") or {}
    order = {t: i + 1 for i, t in enumerate(sorted(rank, key=rank.get))}
    return {t: {"candidate": True, "stance": m.get("stance"), "conviction": m.get("conviction"), "rank": order.get(t),
                "of": len(order), "target": RISK_CTL[version].target_n, "red_flags": (m.get("red_flags") or [])[:2],
                "as_of": dec.get("as_of")} for t, m in memos.items()}


def _coverage() -> dict | None:
    """Return map from scripts/build_coverage_map.py (stocks placed by residual co-movement; ETF weights)."""
    f = OUTPUT / "coverage_map.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    return {k: m.get(k) for k in ("as_of", "window_days", "variance_explained", "axes", "points", "quadrants")} | {
        "etfs": {k: {"as_of": v["as_of"], "source": v["source"], "weights": v["weights"]} for k, v in m["etfs"].items()}}


def _live_record(book: dict) -> dict | None:
    """Live paper returns since the first NAV: the index and its no-LLM pool and sector twin from the starting
    cash (so opening costs count), and SPY / QQQ over the same days."""
    from .daily import START_NAV
    h = book.get("nav_history") or []
    if len(h) < 2:
        return None
    first, last = h[0], h[-1]
    rows = {"index": last["nav"] / START_NAV - 1,                      # from the starting cash: costs count
            "pool": last.get("pool_nav", float("nan")) / START_NAV - 1,
            "twin": last.get("twin_nav", float("nan")) / START_NAV - 1,
            **{b: last[b] / first[b] - 1 for b in ("SPY", "QQQ") if b in last and b in first}}
    return {"since": first["date"], "to": last["date"], "days": len(h) - 1, **{k: _num(v) for k, v in rows.items()}}


def _short(name: str) -> str:
    return name.removeprefix("FinCatch ").removesuffix(" Index")


def _shared_pipeline(indices: list[dict]) -> list[dict]:
    """One pipeline for the page: a step identical in every index is shown once, otherwise one line per index."""
    out = []
    for steps in zip(*(ix["pipeline"] for ix in indices)):
        same = all((x["detail"], x["source"]) == (steps[0]["detail"], steps[0]["source"]) for x in steps)
        name = steps[0]["step"] if all(x["step"] == steps[0]["step"] for x in steps) else "Candidates"
        out.append({"step": name, "detail": steps[0]["detail"], "source": steps[0]["source"]} if same else
                   {"step": name, "variants": [{"index": ix["name"], "key": ix["key"], "detail": x["detail"], "source": x["source"]}
                                               for ix, x in zip(indices, steps)]})
    return out


def write() -> str:
    SITE_DATA.parent.mkdir(parents=True, exist_ok=True)
    sectors = json.loads((DATA / "sectors.json").read_text())
    SITE_DATA.write_text(json.dumps(site(build(), sectors), separators=(",", ":")))
    return str(SITE_DATA)
