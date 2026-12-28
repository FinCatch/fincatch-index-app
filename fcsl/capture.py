"""Workflow 1: capture a monthly FinCatch signal snapshot via the REST API.

Writes data/signals/YYYY-MM.csv (+ .meta.json); `capture_wide` writes the 200-deep screen
used by the LLM v3 lenses to data/signals/wide/. If the full-month `event_screen` query
fails server-side (as July 2026 does: non-numeric polarity in stored data), falls back to
half-month windows with a proportionally lower event floor and records that in the meta.
"""
from __future__ import annotations

import json

import pandas as pd

from . import SIGNALS, write_atomic
from .fincatch import Client, FinCatchError

WIDE = SIGNALS / "wide"
WIDE_LIMIT = 200                      # event_screen maximum


def _screen(c: Client, start: str, end: str, min_events: int, limit: int) -> pd.DataFrame:
    res = c.graph("event_screen", from_date=start, to_date=end, min_events=min_events, limit=limit)
    rows = [{"ticker": r["ticker"], "name": r.get("name"), "events": r["event_count"],
             "polarity": r["avg_polarity"], "impact": r["avg_impact"]}
            for r in res.get("data", []) if r.get("ticker")]
    return pd.DataFrame(rows, columns=["ticker", "name", "events", "polarity", "impact"])


def snapshot(month: str, min_events: int, limit: int, client: Client) -> tuple[pd.DataFrame, dict]:
    """One month of `event_screen`, with the half-month fallback for server-side failures."""
    p = pd.Period(month, "M")
    start, end = p.start_time.strftime("%Y-%m-%d"), p.end_time.strftime("%Y-%m-%d")
    meta = {"month": month, "template": "event_screen", "pulled_at": pd.Timestamp.utcnow().isoformat(),
            "min_events": min_events, "limit": limit, "windows": []}
    try:
        df = _screen(client, start, end, min_events, limit)
        meta["windows"].append([start, end])
    except FinCatchError as e:
        if e.status != 400:
            raise
        meta["note"] = f"full-month query failed ({e}); half-month fallback"
        mid = (p.start_time + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        mid2 = (p.start_time + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        df = None
        for a, b in [(mid2, end), (start, mid)]:          # prefer the most recent half
            try:
                df = _screen(client, a, b, min_events // 2, limit)
                meta["windows"].append([a, b])
                meta["min_events"] = min_events // 2
                break
            except FinCatchError as e2:
                meta.setdefault("failed_windows", []).append([a, b, str(e2)])
        if df is None:
            raise SystemExit(f"{month}: all windows failed: {meta['failed_windows']}")
    meta["rows"] = len(df)
    return df, meta


def _write(df: pd.DataFrame, meta: dict, folder, month: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_atomic(folder / f"{month}.csv", frame=df.drop(columns=["name"]), fmt="csv")
    write_atomic(folder / f"{month}.meta.json", json.dumps(meta, indent=1))


def capture(month: str, cfg: dict, client: Client | None = None, overwrite: bool = False) -> pd.DataFrame:
    if (SIGNALS / f"{month}.csv").exists() and not overwrite:
        raise SystemExit(f"{SIGNALS / month}.csv exists — snapshots are point-in-time records; pass --overwrite to replace")
    s = cfg["signal"]
    df, meta = snapshot(month, s["min_events"], s["screen_limit"], client or Client())
    if len(df) < s["min_eligible_warn"]:
        meta["warning"] = f"thin coverage: {len(df)} public names"
    _write(df, meta, SIGNALS, month)
    return df


def capture_wide(month: str, cfg: dict, client: Client | None = None) -> pd.DataFrame:
    """The same screen but 200 names deep (data/signals/wide/), for the v3 lenses. Cached: pulled once."""
    f = WIDE / f"{month}.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"ticker": str})
    df, meta = snapshot(month, cfg["signal"]["min_events"], WIDE_LIMIT, client or Client())
    _write(df, meta, WIDE, month)
    return df.drop(columns=["name"])
