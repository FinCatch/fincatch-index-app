"""Book helpers with no heavy imports (no pandas, yfinance or LLM clients), shared by the daily engine
and the app, so the app window opens fast and loads the engine only when a run starts."""
from __future__ import annotations

import re
from pathlib import Path

from . import PORTFOLIO

UNIVERSES = ("bigcap", "lenses", "screen", "watchlist")
CADENCES = ("weekly", "monthly", "quarterly")
# what a backtest depends on (fcsl.simulate); the app marks a backtest out of date when any of these changes
BACKTEST_INPUTS = ("universe", "tickers", "target_n", "max_weight", "max_sector_weight", "risk_controlled",
                   "hold_buffer", "instructions", "rebalance", "cost_bps", "start_nav")
BACKTEST_MONTHS = 6
SHORTLIST = {"bigcap": 40, "lenses": 45, "screen": 40}      # candidates the analyst reads per month (fcsl.universe)


def backtest_inputs(b: dict) -> dict:
    return {k: (sorted(b[k]) if isinstance(b.get(k), list) else b.get(k)) for k in BACKTEST_INPUTS}


def backtest_estimate(b: dict) -> dict:
    """Roughly what a backtest costs: one analyst memo (and one FinCatch evidence pack) per candidate per rebalance."""
    rebalances = 2 if b.get("rebalance") == "quarterly" else BACKTEST_MONTHS
    per = len(b.get("tickers") or []) if b.get("universe") == "watchlist" else SHORTLIST.get(b.get("universe"), 40)
    return {"months": BACKTEST_MONTHS, "rebalances": rebalances, "memos": per * rebalances}
TUNABLE = ("target_n", "shortlist_n", "max_weight", "min_weight", "max_sector_weight", "risk_controlled",
           "hold_buffer", "instructions", "tickers", "rebalance")   # plus start_nav and cost_bps, read by fcsl.daily
_TICKER = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def validate(books: list[dict]) -> None:
    """Raise ValueError on anything the engine would reject or silently misread."""
    seen, names = set(), set()
    for b in books:
        nm = " ".join(str(b.get("name") or "").split()).casefold()
        if not nm:
            raise ValueError("every index needs a name")
        if nm in names:
            raise ValueError(f"two indices are named \"{b.get('name')}\"; names must be unique")
        names.add(nm)
        bid = str(b.get("id", ""))
        if not _ID.match(bid):
            raise ValueError(f"index id {bid!r}: use 1-32 lowercase letters, digits, - or _")
        if bid in seen:
            raise ValueError("index ids must be unique")
        seen.add(bid)
        if b.get("universe", "bigcap") not in UNIVERSES:
            raise ValueError(f"{bid}: universe must be one of {', '.join(UNIVERSES)}")
        n, w, sec = b.get("target_n", 15), b.get("max_weight", 0.1), b.get("max_sector_weight", 0.35)
        if b.get("universe") == "watchlist":
            tk = [str(t).strip().upper() for t in b.get("tickers") or [] if str(t).strip()]
            bad = [t for t in tk if not _TICKER.match(t)]
            if bad:
                raise ValueError(f"{bid}: not a ticker: {', '.join(bad[:5])}")
            if not 2 <= len(set(tk)) <= 100:
                raise ValueError(f"{bid}: a watchlist needs 2 to 100 tickers")
            if n > len(set(tk)):
                raise ValueError(f"{bid}: holdings ({n}) can't exceed the watchlist ({len(set(tk))} tickers)")
        if b.get("rebalance", "monthly") not in CADENCES:
            raise ValueError(f"{bid}: rebalance must be one of {', '.join(CADENCES)}")
        if not 0 <= float(b.get("cost_bps", 0) or 0) <= 200:
            raise ValueError(f"{bid}: trading cost must be between 0% and 2% per trade")
        if not 1 <= n <= 60:
            raise ValueError(f"{bid}: holdings must be between 1 and 60")
        if not 0.01 <= w <= 1 or not 0.05 <= sec <= 1:
            raise ValueError(f"{bid}: caps must be fractions: per name 0.01-1, per sector 0.05-1")
        if n * w < 1:
            raise ValueError(f"{bid}: {n} names at most {w:.0%} each can't be fully invested")


def memos_path(state: dict, portfolio: Path = PORTFOLIO) -> Path | None:
    """The memos behind the current holdings. Older books stored an absolute path from the machine that
    ran them; it is re-rooted at this portfolio folder."""
    if not state.get("memos"):
        return None
    p = Path(state["memos"])
    if not p.is_absolute():
        return portfolio / p
    if p.exists():
        return p
    parts = p.parts
    if "portfolio" not in parts:
        return p
    i = len(parts) - 1 - parts[::-1].index("portfolio")
    return portfolio.joinpath(*parts[i + 1:])
