"""Workflow 1 output: monthly FinCatch signal snapshots (data/signals/YYYY-MM.csv).

Snapshots are captured via the FinCatch MCP server (see .claude/commands/fcsl-capture.md);
this module only loads, validates and scores them.
"""
from __future__ import annotations

import json

import pandas as pd

from . import SIGNALS

REQUIRED = ["ticker", "events", "polarity", "impact"]


def months() -> list[str]:
    return sorted(f.stem for f in SIGNALS.glob("????-??.csv"))


def load(month: str, cfg: dict) -> pd.DataFrame:
    """Scored, filtered, ranked snapshot for one signal month."""
    df = prepare(pd.read_csv(SIGNALS / f"{month}.csv", dtype={"ticker": str}), cfg, month)
    df = df[df.polarity > cfg["signal"]["min_polarity"]]
    df = df.sort_values("score", ascending=False).drop_duplicates("ticker").reset_index(drop=True)
    df["signal_rank"] = df.index + 1
    return df


def prepare(df: pd.DataFrame, cfg: dict, label: str = "") -> pd.DataFrame:
    """Validate a screen, drop non-US / excluded tickers and add score = polarity x impact."""
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")
    excl = set(cfg["universe"]["exclude"])
    df = df[df.ticker.notna()
            & ~df.ticker.str.fullmatch(r"\d+")       # KRX / HKEX / TWSE numeric codes
            & ~df.ticker.str.contains(r"\.(?!A$|B$)")  # foreign suffixes (.HK, .T); keep share classes
            & ~df.ticker.isin(excl)].copy()
    df["score"] = df.polarity * df.impact
    return df


def meta(month: str) -> dict:
    """Capture metadata written by the capture workflow (window, params, warnings)."""
    f = SIGNALS / f"{month}.meta.json"
    return json.loads(f.read_text()) if f.exists() else {}
