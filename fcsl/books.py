"""Book helpers with no heavy imports (no pandas, yfinance or LLM clients), shared by the daily engine
and the app, so the app window opens fast and loads the engine only when a run starts."""
from __future__ import annotations

import re
from pathlib import Path

from . import PORTFOLIO

UNIVERSES = ("bigcap", "lenses", "screen")
TUNABLE = ("target_n", "shortlist_n", "max_weight", "min_weight", "max_sector_weight", "risk_controlled",
           "hold_buffer", "instructions")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def validate(books: list[dict]) -> None:
    """Raise ValueError on anything the engine would reject or silently misread."""
    seen = set()
    for b in books:
        bid = str(b.get("id", ""))
        if not _ID.match(bid):
            raise ValueError(f"index id {bid!r}: use 1-32 lowercase letters, digits, - or _")
        if bid in seen:
            raise ValueError("index ids must be unique")
        seen.add(bid)
        if b.get("universe", "bigcap") not in UNIVERSES:
            raise ValueError(f"{bid}: universe must be one of {', '.join(UNIVERSES)}")
        n, w, sec = b.get("target_n", 15), b.get("max_weight", 0.1), b.get("max_sector_weight", 0.35)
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
