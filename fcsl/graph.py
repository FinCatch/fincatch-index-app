"""Graph exposure: how much of a portfolio rides on the same customers and suppliers.

Links come from FinCatch's relationship graph (/companies/{t}/relationships, cached by chain.relationships):
each candidate's top public customers and suppliers, keeping only central links (>= MIN_LINKS stored
mentions, funds excluded) that FinCatch had first seen by the decision date. A name's dependence on a neighbour is that
neighbour's share of the name's link mentions, with the denominator floored at MASS_FLOOR so thinly
covered names (one or two known links) are not treated as wholly dependent on them; holding the
neighbour itself is full exposure to it.

    exposure(hub) = sum_i  w_i * dependence(i, hub)

A cap on every hub's exposure (optimize.OptSettings.max_hub) stops the optimizer from stacking names
that sell to, or buy from, the same few companies (e.g. MU, AMD and AMAT all tied to NVDA, TSM and MSFT),
a concentration that price betas only reveal after it has moved together.

Point-in-time caveat: link existence is filtered by first_seen, but stored mention counts are cumulative
to the fetch date, so the relative strength of a link uses some later mentions.
"""
from __future__ import annotations

import pandas as pd

from . import chain
from .fincatch import Client
from .links import FUND, MASS_FLOOR, MIN_LINKS, TOP_LINKS, central, is_fund  # noqa: F401


def neighbours(c: Client, ticker: str, asof: pd.Timestamp) -> dict[str, int]:
    """Top public customers and suppliers of `ticker` known by `asof` -> stored mention count."""
    out: dict[str, int] = {}
    for role in ("customer", "supplier"):
        for r in central(chain.relationships(c, ticker, role), ticker, str(asof.date())):
            out[r["ticker"]] = out.get(r["ticker"], 0) + r["relationship_count"]
    return out


def dependence(c: Client, names: list[str], asof: pd.Timestamp) -> pd.DataFrame:
    """Rows = names, columns = hubs; each row is the name's link mass by neighbour, plus 1.0 on itself."""
    rows = {}
    for t in names:
        nb = neighbours(c, t, asof)
        total = sum(nb.values())
        d = {h: v / max(total, MASS_FLOOR) for h, v in nb.items()}
        d[t] = d.get(t, 0.0) + 1.0
        rows[t] = d
    return pd.DataFrame(rows).T.fillna(0.0) if rows else pd.DataFrame()


def exposure(weights: pd.Series, dep: pd.DataFrame) -> pd.Series:
    """Portfolio exposure to every hub, largest first."""
    w = weights[weights > 0]
    d = dep.reindex(w.index).fillna(0.0)
    return (d.T @ w).sort_values(ascending=False)
