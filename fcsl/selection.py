"""Workflow 2: stock selection.

  snapshot -> eligibility (tradable, price, liquidity) -> rank by score
           -> hysteresis buffer (incumbents kept while rank <= exit_rank)
           -> sector cap -> final list of up to top_n names
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Selection:
    month: str
    asof: pd.Timestamp
    tickers: list[str]
    table: pd.DataFrame                     # full eligibility/decision table
    warnings: list[str] = field(default_factory=list)


def eligibility(snap: pd.DataFrame, px: pd.DataFrame, vol: pd.DataFrame,
                asof: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    u = cfg["universe"]
    hist_px = px.loc[:asof].tail(u["adv_lookback_days"])
    hist_vol = vol.loc[:asof].tail(u["adv_lookback_days"])
    df = snap.copy()
    df["price"] = [hist_px[t].iloc[-1] if t in hist_px and len(hist_px) else float("nan") for t in df.ticker]
    df["adv_usd"] = [(hist_px[t] * hist_vol[t]).mean() if t in hist_px else float("nan") for t in df.ticker]
    df["reason"] = ""
    df.loc[df.price.isna(), "reason"] = "no_price"
    df.loc[(df.reason == "") & (df.price < u["min_price"]), "reason"] = "price<min"
    df.loc[(df.reason == "") & (df.adv_usd < u["min_adv_usd"]), "reason"] = "illiquid"
    df["eligible"] = df.reason == ""
    elig = df[df.eligible]
    df["rank"] = pd.Series(range(1, len(elig) + 1), index=elig.index)
    return df


def select(month: str, snap: pd.DataFrame, px: pd.DataFrame, vol: pd.DataFrame,
           asof: pd.Timestamp, incumbents: list[str], sector_of: dict[str, str], cfg: dict) -> Selection:
    s = cfg["selection"]
    n, exit_rank = s["top_n"], s["exit_rank"]
    max_per_sector = max(1, math.floor(s["max_sector_weight"] * n + 1e-9))
    df = eligibility(snap, px, vol, asof, cfg)
    df["sector"] = df.ticker.map(lambda t: sector_of.get(t, "Unknown"))
    df["decision"] = ""
    elig = df[df.eligible].sort_values("rank")

    chosen: list[str] = []
    per_sector: dict[str, int] = {}

    def take(row, label):
        sec = row.sector
        if sec != "Unknown" and per_sector.get(sec, 0) >= max_per_sector:
            df.loc[row.Index, "decision"] = "skip_sector_cap"
            return
        chosen.append(row.ticker)
        per_sector[sec] = per_sector.get(sec, 0) + 1
        df.loc[row.Index, "decision"] = label

    # 1) incumbents still inside the exit band are retained (lowers turnover)
    for row in elig.itertuples():
        if row.ticker in incumbents and row.rank <= exit_rank and len(chosen) < n:
            take(row, "hold")
    # 2) fill remaining slots with best-ranked new names
    for row in elig.itertuples():
        if len(chosen) >= n:
            break
        if row.ticker not in chosen and df.at[row.Index, "decision"] == "":
            take(row, "buy" if row.ticker not in incumbents else "hold")
    for t in incumbents:
        if t not in chosen:
            m = df.ticker == t
            if m.any():
                df.loc[m & (df.decision == ""), "decision"] = "sell_rank"
            else:
                df = pd.concat([df, pd.DataFrame([{"ticker": t, "decision": "sell_dropped",
                                                   "eligible": False, "reason": "not_in_snapshot"}])],
                               ignore_index=True)
    warns = []
    if len(chosen) < n:
        warns.append(f"only {len(chosen)} names selected (target {n}) — thin FinCatch coverage")
    return Selection(month, asof, chosen, df, warns)
