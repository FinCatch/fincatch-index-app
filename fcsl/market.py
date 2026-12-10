"""Market data (Yahoo Finance): prices, volumes, sectors — cached under output/ and data/."""
from __future__ import annotations

import json
import sys

import pandas as pd
import yfinance as yf

from . import DATA, OUTPUT

PRICE_CACHE = OUTPUT / "prices.parquet"
VOLUME_CACHE = OUTPUT / "volumes.parquet"
SECTOR_CACHE = DATA / "sectors.json"
SHARES_CACHE = DATA / "shares.json"
SHARES_HISTORY = DATA / "shares_history.json"
COMPANY_INFO = DATA / "company_info.json"
# One start date for every price request, early enough that the optimizer's 120-trading-day risk
# window is complete at the first rebalance (Feb 2026); mixed start dates in the cache made
# short-history names look untradeable to it.
HISTORY_START = "2025-06-01"
# SPDR sector ETFs: the "sector twin" of a portfolio holds these at its sector weights (unknown -> SPY)
SECTOR_ETF = {"Technology": "XLK", "Industrials": "XLI", "Healthcare": "XLV", "Energy": "XLE",
              "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Communication Services": "XLC",
              "Financial Services": "XLF", "Basic Materials": "XLB", "Utilities": "XLU", "Real Estate": "XLRE"}


def prices_volumes(tickers: list[str], start: str, end: str, refresh: bool = False):
    """Adjusted closes and volumes for `tickers`. The cache only ever grows: new downloads are
    merged into it, so one caller's request never evicts another's tickers."""
    OUTPUT.mkdir(exist_ok=True)
    tickers = sorted(set(tickers))
    px = pd.read_parquet(PRICE_CACHE) if PRICE_CACHE.exists() else pd.DataFrame()
    vol = pd.read_parquet(VOLUME_CACHE) if VOLUME_CACHE.exists() else pd.DataFrame()
    stale = px.empty or px.index.max() < pd.Timestamp(end) - pd.Timedelta(days=4)
    need = tickers if (refresh or stale) else [t for t in tickers if t not in px.columns]
    if need:
        raw = yf.download(need, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        new_px = raw["Close"].dropna(how="all", axis=1)
        new_vol = raw["Volume"][new_px.columns]
        missing = sorted(set(need) - set(new_px.columns))
        if missing:
            print(f"[market] no price data: {missing}", file=sys.stderr)
        px = new_px.combine_first(px) if not px.empty else new_px
        vol = new_vol.combine_first(vol) if not vol.empty else new_vol
        px.to_parquet(PRICE_CACHE)
        vol.to_parquet(VOLUME_CACHE)
    cols = [t for t in tickers if t in px.columns]
    return px[cols], vol[cols]


def sectors(tickers: list[str]) -> dict[str, str]:
    cache = json.loads(SECTOR_CACHE.read_text()) if SECTOR_CACHE.exists() else {}
    todo = [t for t in tickers if t not in cache]
    for t in todo:
        try:
            info = yf.Ticker(t).info
            cache[t] = info.get("sector") or info.get("quoteType") or "Unknown"
        except Exception:
            cache[t] = "Unknown"
    if todo:
        SECTOR_CACHE.write_text(json.dumps(dict(sorted(cache.items())), indent=1))
    return {t: cache.get(t, "Unknown") for t in tickers}


def shares(tickers: list[str]) -> dict[str, float]:
    """Shares outstanding (Yahoo, cached in data/shares.json). Current counts: combined with a past
    price they approximate past market cap (buybacks/issuance over a year are a few percent)."""
    cache = json.loads(SHARES_CACHE.read_text()) if SHARES_CACHE.exists() else {}
    todo = [t for t in tickers if t not in cache]
    for t in todo:
        try:
            cache[t] = float(yf.Ticker(t).fast_info["shares"])
        except Exception:
            cache[t] = None
    if todo:
        SHARES_CACHE.write_text(json.dumps(dict(sorted(cache.items())), indent=1))
    return {t: cache[t] for t in tickers if cache.get(t)}


def shares_history(tickers: list[str]) -> dict[str, pd.Series]:
    """Shares outstanding over time (Yahoo `get_shares_full` since HISTORY_START, cached in
    data/shares_history.json; refreshed when the cache is over a month old for that name)."""
    cache = json.loads(SHARES_HISTORY.read_text()) if SHARES_HISTORY.exists() else {}
    today = pd.Timestamp.today().normalize()
    todo = [t for t in tickers if t not in cache or today - pd.Timestamp(cache[t]["fetched"]) > pd.Timedelta(days=31)]
    for t in todo:
        try:
            s = yf.Ticker(t).get_shares_full(start=HISTORY_START)
            s = s.groupby(s.index.tz_localize(None).normalize()).last() if s is not None and len(s) else pd.Series(dtype=float)
        except Exception as e:                       # one bad ticker never stops the screen
            print(f"[market] shares history {t}: {e}", file=sys.stderr)
            s = pd.Series(dtype=float)
        cache[t] = {"fetched": str(today.date()), "shares": {str(d.date()): float(v) for d, v in s.items()}}
    if todo:
        SHARES_HISTORY.write_text(json.dumps(dict(sorted(cache.items()))))
    return {t: pd.Series(cache[t]["shares"], dtype=float).rename(index=pd.Timestamp).sort_index()
            for t in tickers if cache.get(t, {}).get("shares")}


def shares_asof(history: pd.Series, day: pd.Timestamp) -> float | None:
    """Latest reported count on or before `day` (else the earliest one: listed after the history starts)."""
    past = history.loc[:day]
    return float(past.iloc[-1]) if len(past) else (float(history.iloc[0]) if len(history) else None)


def company_info(tickers: list[str]) -> dict[str, dict]:
    """Country, company name and total market cap (all share classes) on the fetch date, cached in
    data/company_info.json and refreshed monthly."""
    cache = json.loads(COMPANY_INFO.read_text()) if COMPANY_INFO.exists() else {}
    today = pd.Timestamp.today().normalize()
    todo = [t for t in tickers if t not in cache or today - pd.Timestamp(cache[t]["fetched"]) > pd.Timedelta(days=31)]
    for t in todo:
        try:
            i = yf.Ticker(t).info
            cache[t] = {"fetched": str(today.date()), "country": i.get("country"), "name": i.get("longName"),
                        "market_cap": i.get("marketCap"), "type": i.get("quoteType")}
        except Exception as e:
            print(f"[market] info {t}: {e}", file=sys.stderr)
            cache[t] = {"fetched": str(today.date())}
    if todo:
        COMPANY_INFO.write_text(json.dumps(dict(sorted(cache.items())), indent=1))
    return {t: cache[t] for t in tickers if t in cache}


def sector_twin(weights: pd.Series, sector_of: dict[str, str]) -> pd.Series:
    """The same sector bets with no stock picking: weights summed into each holding's sector ETF."""
    return weights.groupby(weights.index.map(lambda t: SECTOR_ETF.get(sector_of.get(t, ""), "SPY"))).sum()
