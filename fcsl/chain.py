"""Supply-chain watch for the daily review: material news at a holding's customers and suppliers.

The lead-lag test (scripts/leadlag_test.py) found that suppliers of customers whose FinCatch tone
improved beat in the same month (+2.2 pts) but not the next, so chain news matters within days,
not at the monthly rebalance. Each daily run:

  links    each holding's top customers and suppliers by link count (/companies/{t}/relationships),
           cached for a week; only central links (>= 3 stored mentions) FinCatch had seen by the run date
  news     confirmed, company-specific events at those partners since the last run (relevance >= 0.7,
           |sentiment| >= 0.6, no opinion or sector-wide pieces), at least 2 per partner
  effect   customer news flows to the holding with the same sign; supplier news counts only when
           negative (disruption, shortage, price rise); good news at a supplier rarely helps the buyer

Thresholds were set on Nov 16-19 2026 data: the looser own-event filter flagged 24 of 28 holdings
in three days (bank "suppliers", market commentary); these flag 3-4 a day, on central links
(e.g. NVDA -> SNPS, JNJ -> GMAB, DE -> URI).
"""
from __future__ import annotations

import json

import pandas as pd

from . import DATA, write_atomic
from .fincatch import Client, FinCatchError

RELATIONSHIPS = DATA / "relationships"
TOP_LINKS = 5
REFRESH_DAYS = 7
CHAIN = {"min_links": 3, "min_relevance": 0.7, "min_abs_sentiment": 0.6, "certainties": {"confirmed"},
         "min_events": 2, "skip_types": {"prediction_analysis", "industry_shift"}}


def relationships(c: Client, ticker: str, role: str, today: pd.Timestamp | None = None) -> list[dict]:
    """Neighbours of `ticker` with `role` (customer = buys from it, supplier = sells to it), cached."""
    f = RELATIONSHIPS / f"{ticker}.{role}.json"
    today = today or pd.Timestamp.today()
    if f.exists():
        cached = json.loads(f.read_text())
        if today - pd.Timestamp(cached["fetched"]) < pd.Timedelta(days=REFRESH_DAYS):
            return cached["rows"]
    try:
        rows = c.relationships(ticker, role=role, limit=50).get("data", {}).get("relationships", [])
    except FinCatchError as e:
        if e.status not in (400, 404):
            raise
        rows = []
    rows = [{k: r.get(k) for k in ("ticker", "name", "kind", "relationship_count", "first_seen", "last_seen")} for r in rows]
    RELATIONSHIPS.mkdir(parents=True, exist_ok=True)
    write_atomic(f, json.dumps({"fetched": str(today.date()), "rows": rows}, indent=1))
    return rows


def links(c: Client, ticker: str, day: pd.Timestamp) -> list[dict]:
    """Top public customers and suppliers of `ticker` known by `day`."""
    out = []
    for role in ("customer", "supplier"):
        rows = [r for r in relationships(c, ticker, role, day)
                if r.get("kind") == "public" and r.get("ticker") and r["ticker"] != ticker
                and (r.get("relationship_count") or 0) >= CHAIN["min_links"]
                and (r.get("first_seen") or "9999") <= str(day.date())]
        out += [{**r, "role": role} for r in sorted(rows, key=lambda r: -(r.get("relationship_count") or 0))[:TOP_LINKS]]
    return out


def material(events: list[dict], ticker: str) -> list[dict]:
    out = []
    for e in events:
        imp = next((x for x in e.get("companies", []) if x.get("ticker") == ticker), {})
        s, r = (imp.get("sentiment") or {}).get("score"), imp.get("relevance") or 0
        if (e.get("certainty") in CHAIN["certainties"] and e.get("event_type") not in CHAIN["skip_types"]
                and r >= CHAIN["min_relevance"] and s is not None and abs(s) >= CHAIN["min_abs_sentiment"]):
            out.append({"id": e["event_id"], "date": (e.get("published_at") or "")[:10], "type": e.get("event_type"),
                        "sentiment": s, "relevance": r, "summary": (e.get("summary") or "")[:200]})
    return out


def watch(c: Client, holdings: list[str], since: pd.Timestamp,
          day: pd.Timestamp) -> tuple[dict[str, list[dict]], list[str]]:
    """Chain hits per holding (each with `effect` +1 / -1), and any fetch problems to report."""
    graph = {t: links(c, t, day) for t in holdings}
    news, problems = {}, []
    until = (day + pd.Timedelta(days=1)).tz_localize("UTC").isoformat()
    for p in sorted({l["ticker"] for ls in graph.values() for l in ls}):
        try:
            news[p] = material(c.events(p, since.isoformat(), until, limit=100).get("data", []), p)
        except FinCatchError as e:
            problems.append(f"{p}: chain event fetch failed ({e})")
    hits = {}
    for t, ls in graph.items():
        for l in ls:
            evs = news.get(l["ticker"], [])
            for effect in (1, -1):
                same = [e for e in evs if (e["sentiment"] > 0) == (effect > 0)]
                if len(same) < CHAIN["min_events"] or (l["role"] == "supplier" and effect > 0):
                    continue
                for ev in same:
                    hits.setdefault(t, []).append({
                        "partner": l["ticker"], "partner_name": l.get("name"), "role": f"{l['role']} of {t}",
                        "link_count": l.get("relationship_count"), "effect": effect, **ev})
    return hits, problems
