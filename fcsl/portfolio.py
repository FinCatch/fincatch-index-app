"""Workflow 3: holdings adjustment — target weights, orders, interim exits."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def target_weights(tickers: list[str], cfg: dict) -> pd.Series:
    """Equal weight, capped at max_weight; any residual is held as cash."""
    if not tickers:
        return pd.Series(dtype=float)
    w = min(1.0 / len(tickers), cfg["portfolio"]["max_weight"])
    return pd.Series(w, index=tickers)


def load_holdings(path: Path) -> dict:
    """{"as_of": "YYYY-MM-DD", "cash": float, "positions": {"TICKER": shares}}"""
    if not path.exists():
        return {"as_of": None, "cash": 0.0, "positions": {}}
    return json.loads(path.read_text())


def current_weights(holdings: dict, prices: pd.Series) -> tuple[pd.Series, float]:
    pos = pd.Series(holdings.get("positions", {}), dtype=float)
    mv = pos * prices.reindex(pos.index)
    if mv.isna().any():
        raise ValueError(f"missing prices for {list(mv[mv.isna()].index)}")
    nav = mv.sum() + holdings.get("cash", 0.0)
    return (mv / nav if nav else mv), nav


def orders(holdings: dict, target: pd.Series, prices: pd.Series, cfg: dict,
           nav_override: float | None = None) -> pd.DataFrame:
    """Trade list moving current holdings to target, skipping drifts inside the no-trade band.

    Names leaving the index are always sold in full regardless of the band.
    """
    cur_w, nav = current_weights(holdings, prices)
    nav = nav_override or nav
    band = cfg["portfolio"]["no_trade_band"]
    names = sorted(set(cur_w.index) | set(target.index))
    rows = []
    for t in names:
        cw, tw = float(cur_w.get(t, 0.0)), float(target.get(t, 0.0))
        diff = tw - cw
        if tw == 0 and cw > 0:
            action = "SELL_ALL"
        elif cw == 0 and tw > 0:
            action = "BUY_NEW"
        elif abs(diff) < band:
            action = "HOLD"
        else:
            action = "BUY" if diff > 0 else "TRIM"
        trade_w = 0.0 if action == "HOLD" else diff
        px = float(prices[t])
        rows.append({"ticker": t, "action": action, "current_w": round(cw, 4), "target_w": round(tw, 4),
                     "trade_w": round(trade_w, 4), "price": round(px, 2),
                     "shares": int(round(trade_w * nav / px)), "notional": round(trade_w * nav, 2)})
    df = pd.DataFrame(rows)
    order = {"SELL_ALL": 0, "TRIM": 1, "BUY": 2, "BUY_NEW": 3, "HOLD": 4}
    return df.sort_values(["action"], key=lambda s: s.map(order)).reset_index(drop=True)


def review_exits(review: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Workflow 3b: decide interim exits from a weekly FinCatch risk review.

    `review` columns: ticker, events, avg_polarity, hard_flags (';'-joined event types / notes).
    """
    r = cfg["review"]
    hard = set(r["hard_exit_event_types"])
    out = review.copy()
    out["hard_flags"] = out.get("hard_flags", "").fillna("")
    hard_hit = out.hard_flags.map(lambda s: bool(hard & {x.strip() for x in s.split(";") if x.strip()}))
    soft_hit = (out.events >= r["min_events"]) & (out.avg_polarity <= r["exit_polarity"])
    out["action"] = "KEEP"
    out.loc[soft_hit, "action"] = "EXIT_SENTIMENT"
    out.loc[hard_hit, "action"] = "EXIT_HARD_EVENT"
    return out


def replacements(sel_table: pd.DataFrame, keep: list[str], exclude: list[str], n_needed: int,
                 cfg: dict) -> list[str]:
    """Next-best eligible names from the latest ranking, respecting the sector cap
    given the positions being kept (`keep`); `exclude` = names being exited."""
    import math
    s = cfg["selection"]
    cap = max(1, math.floor(s["max_sector_weight"] * s["top_n"] + 1e-9))
    sector = dict(zip(sel_table.ticker, sel_table.sector))
    counts: dict[str, int] = {}
    for t in keep:
        counts[sector.get(t, "Unknown")] = counts.get(sector.get(t, "Unknown"), 0) + 1
    pool = sel_table[sel_table.eligible.fillna(False).astype(bool)
                     & ~sel_table.ticker.isin(keep + exclude)].sort_values("rank")
    picks = []
    for row in pool.itertuples():
        if len(picks) >= n_needed:
            break
        sec = row.sector
        if sec != "Unknown" and counts.get(sec, 0) >= cap:
            continue
        picks.append(row.ticker)
        counts[sec] = counts.get(sec, 0) + 1
    return picks
