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
                   "hold_buffer", "instructions", "rebalance", "cost_bps", "start_nav", "research")
BACKTEST_MONTHS = 6
SHORTLIST = {"bigcap": 40, "lenses": 45, "screen": 40}      # candidates the analyst reads per month (fcsl.universe;
                                                              # lenses: up to 45, fewer when the lenses overlap)
LIGHT_SHORTLIST = 20                                          # ... at Light research depth (fcsl.daily)
CALLS_PER_NAME = {"full": 4, "light": 2}                      # FinCatch calls per candidate's evidence (fcsl.evidence)
RESEARCH = ("full", "light")


def backtest_inputs(b: dict) -> dict:
    return {k: (sorted(b[k]) if isinstance(b.get(k), list) else b.get(k)) for k in BACKTEST_INPUTS}


def backtest_estimate(b: dict) -> dict:
    """Roughly what a backtest costs: one analyst memo (and one FinCatch evidence pack) per candidate per rebalance."""
    rebalances = 2 if b.get("rebalance") == "quarterly" else BACKTEST_MONTHS
    depth = b.get("research") if b.get("research") in RESEARCH else "full"
    per = len(b.get("tickers") or []) if b.get("universe") == "watchlist" else SHORTLIST.get(b.get("universe"), 40)
    if depth == "light" and b.get("universe") != "watchlist":
        per = min(per, LIGHT_SHORTLIST)
    return {"months": BACKTEST_MONTHS, "rebalances": rebalances, "memos": per * rebalances,
            "calls_per_name": CALLS_PER_NAME[depth], "per_rebuild": per}
TUNABLE = ("target_n", "shortlist_n", "max_weight", "min_weight", "max_sector_weight", "risk_controlled",
           "hold_buffer", "instructions", "tickers", "rebalance")   # plus start_nav and cost_bps, read by fcsl.daily
_TICKER = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def validate(books: list[dict]) -> None:
    """Raise ValueError on anything the engine would reject or silently misread. The message is shown as is in
    the app's save bar: one plain sentence that names the index (never its internal id) and says what to change."""
    seen, names = set(), set()
    for b in books:
        nm = " ".join(str(b.get("name") or "").split())
        who = f'"{nm}"' if nm else "This index"
        if not nm:
            raise ValueError("Every index needs a name.")
        if nm.casefold() in names:
            raise ValueError(f"Two indices are named {who}. Give each one a different name.")
        names.add(nm.casefold())
        bid = str(b.get("id", ""))
        if not _ID.match(bid) or bid in seen:           # ids are made by the app, never typed
            raise ValueError(f"{who} has a damaged internal id. Delete it and create it again.")
        seen.add(bid)
        if b.get("universe", "bigcap") not in UNIVERSES:
            raise ValueError(f"Choose where {who} gets its candidates.")
        n, w, sec = b.get("target_n", 15), b.get("max_weight", 0.1), b.get("max_sector_weight", 0.35)
        if b.get("universe") == "watchlist":
            tk = sorted({str(t).strip().upper() for t in b.get("tickers") or [] if str(t).strip()})
            bad = [t for t in tk if not _TICKER.match(t)]
            if bad:
                raise ValueError(f"{who}: {', '.join(bad[:5])} {'is not a valid ticker' if len(bad) == 1 else 'are not valid tickers'}. "
                                 "Use symbols like AAPL or BRK-B.")
            if len(tk) < 2:
                raise ValueError(f"{who} needs at least 2 tickers in its watchlist"
                                 + (f"; it has {len(tk)}." if tk else "."))
            if len(tk) > 100:
                raise ValueError(f"{who} has {len(tk)} tickers in its watchlist. The most it can take is 100.")
            if n > len(tk):
                raise ValueError(f"{who} can't hold more names than its watchlist has ({len(tk)}). Lower Max holdings.")
        if b.get("research", "full") not in RESEARCH:
            raise ValueError(f"Choose Full or Light research for {who}.")
        if b.get("rebalance", "monthly") not in CADENCES:
            raise ValueError(f"Choose weekly, monthly or quarterly rebalancing for {who}.")
        if not 0 <= float(b.get("cost_bps", 0) or 0) <= 200:
            raise ValueError(f"{who}: trading cost must be between 0% and 2% a trade.")
        if not 1 <= n <= 60:
            raise ValueError(f"{who}: Max holdings must be between 1 and 60.")
        if not 0.01 <= w <= 1:
            raise ValueError(f"{who}: Max per name must be between 1% and 100%.")
        if not 0.05 <= sec <= 1:
            raise ValueError(f"{who}: Max per sector must be between 5% and 100%.")
        # caps that can't add up to 100% are allowed: the rest stays in cash, and Config says so before saving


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
