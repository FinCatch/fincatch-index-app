"""Point-in-time evidence packs: everything the LLM may see about one stock as of a date.

Core sources (4 FinCatch calls per stock; `extended=True` adds 9 more — see EXTENDED):
  * GET /v1/events (impacted)              last 30 days, two 15-day windows (400k-char response cap)
  * graph `company_transcripts`            management tone / confidence / themes (published < as-of)
  * GET /v1/companies/{t}/operating-updates last 90 days of KPI disclosures
Plus price context from Yahoo. Packs are cached in data/evidence/<as-of>/<ticker>.json so a
decision can always be audited against exactly what the model saw.
"""
from __future__ import annotations

import json
import urllib.parse
from collections import Counter

import numpy as np
import pandas as pd

from . import DATA, write_atomic
from .fincatch import Client, FinCatchError

EVIDENCE = DATA / "evidence"
EVENT_DAYS, KPI_DAYS, MAX_EVENTS = 30, 90, 30


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_localize("UTC").isoformat() if ts.tzinfo is None else ts.isoformat()


def _events(c: Client, ticker: str, asof: pd.Timestamp, light: bool = False) -> list[dict]:
    """Two half-windows (more events per name), or one whole window when light (half the calls)."""
    start, mid = asof - pd.Timedelta(days=EVENT_DAYS), asof - pd.Timedelta(days=EVENT_DAYS // 2)
    rows, seen = [], set()
    for a, b in ([(start, asof)] if light else [(start, mid), (mid, asof)]):
        for e in c.events(ticker, _iso(a), _iso(b), limit=200 if light else 150).get("data", []):
            imp = next((x for x in e.get("companies", []) if x.get("ticker") == ticker), {})
            key = e.get("summary", "")[:120]
            if key in seen:
                continue
            seen.add(key)
            rows.append({"id": e["event_id"], "date": e["published_at"][:10], "type": e.get("event_type"),
                         "certainty": e.get("certainty"), "sentiment": (imp.get("sentiment") or {}).get("score"),
                         "relevance": imp.get("relevance"), "summary": e.get("summary", "")[:280],
                         "source": e.get("source_title", "")[:100]})
    return rows


def _summarize_events(rows: list[dict]) -> dict:
    def avg(rs):
        s = [r["sentiment"] for r in rs if r["sentiment"] is not None]
        return round(float(np.mean(s)), 3) if s else None
    core = [r for r in rows if r["certainty"] == "confirmed" and r["type"] not in ("prediction_analysis", "industry_shift")]
    return {"n_events": len(rows), "by_certainty": dict(Counter(r["certainty"] for r in rows)),
            "by_type": dict(Counter(r["type"] for r in rows).most_common(6)),
            "avg_sentiment_all": avg(rows), "avg_sentiment_confirmed_company_specific": avg(core),
            "n_negative_confirmed": sum(1 for r in core if (r["sentiment"] or 0) < -0.3)}


def _top_events(rows: list[dict]) -> list[dict]:
    rank = {"confirmed": 0, "projected": 1, "rumored": 2, "speculated": 3}
    rows = sorted(rows, key=lambda r: (rank.get(r["certainty"], 4), -(r["relevance"] or 0)))
    return rows[:MAX_EVENTS]


def _transcripts(c: Client, ticker: str, asof: pd.Timestamp) -> list[dict]:
    rows = c.graph("company_transcripts", ticker=ticker, limit=6).get("data", [])
    rows = [r for r in rows if r.get("published_at") and pd.Timestamp(r["published_at"][:10]) < asof]
    return [{k: r.get(k) for k in ("transcript_id", "published_at", "overall_tone", "management_confidence",
                                   "forward_looking_intensity", "key_themes")} for r in rows[:2]]


def _kpis(c: Client, ticker: str, asof: pd.Timestamp) -> list[dict]:
    res = c.operating_updates(ticker, _iso(asof - pd.Timedelta(days=KPI_DAYS)), _iso(asof), limit=30)
    return [{"date": u["published_at"][:10], "category": u.get("category"), "kpi": u.get("kpi_name"),
             "direction": u.get("kpi_direction"), "signal": u.get("signal_type"),
             "certainty": u.get("certainty"), "summary": u.get("summary", "")[:220]}
            for u in res.get("data", []) if u.get("entity_key") == ticker][:15]


def _market(px: pd.DataFrame, ticker: str, asof: pd.Timestamp) -> dict:
    p, spy = px[ticker].loc[:asof].dropna(), px["SPY"].loc[:asof].dropna()
    if len(p) < 30:
        return {}
    r, rs = p.pct_change().tail(60), spy.pct_change().tail(60)
    beta = np.cov(r.dropna(), rs.reindex(r.dropna().index))[0, 1] / rs.var()
    return {"price": round(float(p.iloc[-1]), 2), "ret_1m": round(float(p.iloc[-1] / p.iloc[-22] - 1), 3),
            "ret_3m": round(float(p.iloc[-1] / p.iloc[max(-64, -len(p))] - 1), 3),
            "vol_60d_ann": round(float(r.std() * np.sqrt(252)), 3), "beta_60d": round(float(beta), 2)}


# --------------------------------------------------------------------------- extended (v2) sources
def _window(asof: pd.Timestamp, days: int) -> dict:
    return {"from_date": str((asof - pd.Timedelta(days=days)).date()), "to_date": str((asof - pd.Timedelta(days=1)).date())}


def _brief(rows: list[dict], keys: tuple, n: int = 8) -> list[dict]:
    out = []
    for r in rows[:n]:
        d = {k: r.get(k) for k in keys if r.get(k) not in (None, "", [])}
        if "name" in d:
            d["name"] = str(d["name"])[:200]
        out.append(d)
    return out


def _guidance(c: Client, ticker: str, asof: pd.Timestamp) -> list[dict]:
    rows = [g for g in c.graph("guidance_tracking", ticker=ticker).get("data", [])
            if g.get("guided_at") and pd.Timestamp(g["guided_at"][:10]) < asof]
    rows.sort(key=lambda g: g["guided_at"], reverse=True)
    return _brief(rows, ("metric", "period", "fiscal_year", "fiscal_quarter", "low", "high", "point", "unit",
                         "actual", "surprise_pct", "met", "guided_at"), 10)


def _graph_dated(c: Client, template: str, ticker: str, asof: pd.Timestamp, days: int, keys: tuple, n: int = 8):
    rows = c.graph(template, ticker=ticker, limit=n, **_window(asof, days)).get("data", [])
    return _brief(rows, keys, n)


def _doc_events(c: Client, kind: str, ticker: str, asof: pd.Timestamp, days: int) -> list[dict]:
    """Events extracted from earnings calls / filings published before the as-of date."""
    q = urllib.parse.urlencode({"from": _iso(asof - pd.Timedelta(days=days)), "to": _iso(asof), "limit": 2,
                                "events_limit": 12, **({"include_graph": "false"} if kind == "transcripts" else {})})
    data = c._req("GET", f"/companies/{urllib.parse.quote(ticker)}/{kind}?{q}").get("data", {})
    out = []
    for doc in data.get(kind, []):
        title = (doc.get("documents") or [{}])[0].get("title") or doc.get("title")
        for e in doc.get("events", [])[:12]:
            out.append({"doc": title, "type": e.get("event_type"), "catalyst": e.get("catalyst_type"),
                        "certainty": e.get("certainty"), "summary": (e.get("summary") or "")[:200]})
    return out[:16]


def _supply_chain(c: Client, ticker: str) -> list[dict]:
    rows = c.graph("supply_chain", ticker=ticker).get("data", [])
    links = rows[0].get("supply_chain", []) if rows else []
    return [{"ticker": l.get("ticker"), "name": l.get("name"), "direction": l.get("direction")} for l in links[:15]]


EXTENDED = {
    "guidance": _guidance,
    "upcoming_catalysts": lambda c, t, a: _graph_dated(c, "upcoming_catalysts", t, a, 60,
                                                       ("published_at", "name", "certainty", "polarity")),
    "forward_pl": lambda c, t, a: _graph_dated(c, "forward_pl_signals", t, a, 90,
                                               ("published_at", "name", "revenue_or_cost", "certainty", "polarity")),
    "strategic_moves": lambda c, t, a: _graph_dated(c, "strategic_moves", t, a, 180,
                                                    ("published_at", "name", "signal_type", "certainty")),
    "risk_factors": lambda c, t, a: _graph_dated(c, "risks_for_company", t, a, 90,
                                                 ("risk_name", "category", "event_count", "avg_severity"), 10),
    "institutional_flows": lambda c, t, a: _graph_dated(c, "institutional_flows", t, a, 90,
                                                        ("published_at", "name", "direction", "trade_type"), 8),
    "call_events": lambda c, t, a: _doc_events(c, "transcripts", t, a, 120),
    "filing_events": lambda c, t, a: _doc_events(c, "filings", t, a, 120),
    "supply_chain": lambda c, t, a: _supply_chain(c, t),     # structural graph links (not dated)
}


def gather_extended(ticker: str, asof: pd.Timestamp, client: Client, refresh: bool = False) -> dict:
    path = EVIDENCE / str(asof.date()) / f"{ticker}.ext.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    ext, errors = {}, []
    for key, fn in EXTENDED.items():
        try:
            ext[key] = fn(client, ticker, asof)
        except FinCatchError as e:
            ext[key] = []
            errors.append(f"{key}: {e}")
    ext["errors"] = errors
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(ext, indent=1))
    return ext


def gather(ticker: str, asof: pd.Timestamp, px: pd.DataFrame, client: Client, refresh: bool = False,
           extended: bool = False, light: bool = False, reuse_days: int = 0) -> dict:
    """light: news in one window and operating updates, no earnings calls: 2 FinCatch calls a name instead of 4
    (the app's Light research depth, for small API plans)."""
    pack = _gather_core(ticker, asof, px, client, refresh, light and not extended, reuse_days)
    if extended:
        ext = gather_extended(ticker, asof, client, refresh)
        pack = {**pack, **{k: v for k, v in ext.items() if k != "errors"},
                "errors": pack.get("errors", []) + ext.get("errors", [])}
    return pack


def _gather_core(ticker: str, asof: pd.Timestamp, px: pd.DataFrame, client: Client, refresh: bool = False,
                 light: bool = False, reuse_days: int = 0) -> dict:
    full = EVIDENCE / str(asof.date()) / f"{ticker}.json"
    path = EVIDENCE / str(asof.date()) / f"{ticker}.light.json" if light else full
    names = [f"{ticker}.light.json", f"{ticker}.json"] if light else [f"{ticker}.json"]   # light reuses a full pack too
    if not refresh:
        # a live rebuild that ran out of FinCatch quota resumes the next day: packs from the last few days are
        # reused (earlier evidence only, so nothing from after asof). Backtests pass 0: one pack per date.
        for k in range(reuse_days + 1):
            for nm in names:
                p = EVIDENCE / str((asof - pd.Timedelta(days=k)).date()) / nm
                if p.exists():
                    pack = json.loads(p.read_text())
                    return {**pack, "market": _market(px, ticker, asof)} if k else pack
    pack = {"ticker": ticker, "as_of": str(asof.date()), "errors": [], **({"light": True} if light else {})}
    steps = [("events", lambda c, t, a: _events(c, t, a, light)), ("kpis", _kpis)] + ([] if light else [("transcripts", _transcripts)])
    for key, fn in steps:
        try:
            pack[key] = fn(client, ticker, asof)
        except FinCatchError as e:
            pack[key] = []
            pack["errors"].append(f"{key}: {e}")
    pack["event_stats"] = _summarize_events(pack["events"])
    pack["events"] = _top_events(pack["events"])
    pack["market"] = _market(px, ticker, asof)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(pack, indent=1))
    return pack
