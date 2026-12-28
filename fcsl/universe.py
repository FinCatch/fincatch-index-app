"""Where the analyst's shortlist comes from: one builder per LLM version family.

  screen   v1/v2      top names by average tone x impact in the monthly snapshot (+ hysteresis buffer)
  lenses   v3         three lenses on the 200-deep screen, so mixed-news and improving names get a look:
                        leader    highest tone x impact (the v1/v2 signal)
                        improver  biggest rise in average tone vs the previous month
                        covered   most events: heavily followed names whose average tone is diluted
  bigcap   v4-bigcap  the largest US companies by point-in-time market cap (reported shares x price),
                      drawn from every name FinCatch covered by then, whatever their news tone

Each builder returns a table indexed by ticker with `rank`, `score` and a plain-language `source`
line that the analyst sees, so it knows why a name is on the list.
"""
from __future__ import annotations

import json

import pandas as pd

from . import DATA, market, signals
from .capture import capture_wide
from .fincatch import Client
from .selection import eligibility, select

LENS_N = {"leader": 20, "improver": 15, "covered": 10}
MIN_TONE_RISE = 0.05
BIGCAP_SEED = DATA / "bigcap_seed.json"
BIGCAP_MIN_ADV = 2.5e8                 # $250M a day: every top-40 US company trades far more


def _prices(tickers, asof: pd.Timestamp):
    end = (max(asof, pd.Timestamp.today()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return market.prices_volumes(sorted(set(tickers)), market.HISTORY_START, end)


def screen(month: str, cfg: dict, asof: pd.Timestamp, incumbents: list[str], n: int) -> pd.DataFrame:
    snap = signals.load(month, cfg)
    px, vol = _prices(list(snap.ticker) + incumbents, asof)
    wide = {**cfg, "selection": {**cfg["selection"], "top_n": n, "max_sector_weight": 1.0}}
    sel = select(month, snap, px.ffill(), vol, asof, incumbents, {}, wide)
    t = sel.table.set_index("ticker").loc[sel.tickers, ["rank", "score"]]
    return t.assign(source=[f"{int(r)} of shortlist (score {s:.3f})" for r, s in zip(t["rank"], t["score"])])


def _eligible_wide(month: str, cfg: dict, asof: pd.Timestamp, client: Client) -> pd.DataFrame:
    df = signals.prepare(capture_wide(month, cfg, client), cfg, month).drop_duplicates("ticker")
    px, vol = _prices(df.ticker, asof)
    return eligibility(df.reset_index(drop=True), px.ffill(), vol, asof, cfg).query("eligible")


def lenses(month: str, cfg: dict, asof: pd.Timestamp, client: Client, n: int | None = None) -> pd.DataFrame:
    """Up to 45 names from three lenses (20 leaders, 15 improvers, 10 most covered); n scales each lens down
    proportionally (the app's Light research depth) so all three stay represented."""
    k = {lens: max(1, round(m * n / sum(LENS_N.values()))) for lens, m in LENS_N.items()} if n else LENS_N
    cur = _eligible_wide(month, cfg, asof, client).set_index("ticker")
    prev = signals.prepare(capture_wide(str(pd.Period(month, "M") - 1), cfg, client), cfg)
    prev_tone = prev.drop_duplicates("ticker").set_index("ticker").polarity.astype(float)
    rise = (cur.polarity.astype(float) - prev_tone).dropna()     # empty when last month has no screen
    picks = {
        "leader": cur[cur.polarity > 0].score.nlargest(k["leader"]).index,
        "improver": rise[rise >= MIN_TONE_RISE].nlargest(k["improver"]).index,
        "covered": cur.events.nlargest(k["covered"]).index,
    }
    notes: dict[str, list[str]] = {}
    for lens, names in picks.items():
        for i, t in enumerate(names, 1):
            c = cur.loc[t]
            if lens == "leader":
                detail = f"#{i} by tone x impact ({c.score:.2f})"
            elif lens == "improver":
                detail = f"#{i} by tone change (+{rise[t]:.2f} vs last month, now {c.polarity:.2f})"
            else:
                detail = f"#{i} by coverage ({int(c.events)} events, tone {c.polarity:.2f})"
            notes.setdefault(t, []).append(f"{lens} lens {detail}")
    t = cur.loc[list(notes), ["score"]].assign(source=["; ".join(v) for v in notes.values()])
    return t.sort_values("score", ascending=False).assign(rank=range(1, len(t) + 1))


def _covered(month: str) -> set[str]:
    """Every ticker FinCatch's screens had surfaced by `month` (monthly and 200-deep snapshots)."""
    out = set()
    for f in sorted((DATA / "signals").glob("*.csv")) + sorted((DATA / "signals" / "wide").glob("*.csv")):
        if f.stem <= month:
            out |= set(pd.read_csv(f, usecols=["ticker"]).ticker.dropna().astype(str))
    return {t for t in out if t.replace("-", "").replace(".", "").isalpha()}


def bigcap(month: str, asof: pd.Timestamp, n: int) -> pd.DataFrame:
    """The n largest US companies by point-in-time market cap.

    Candidates are chosen without hindsight: every name FinCatch had covered by the signal month,
    plus the fixed seed list; US-domiciled common stock only (ADR share counts are unreliable).
    Cap on `asof` = Yahoo's current total market cap (all share classes) x (shares then / shares now)
    x (price then / price now); one share class per company. Only liquid names (60-day median traded
    value >= BIGCAP_MIN_ADV) are looked up, which keeps the Yahoo calls to a couple of hundred."""
    seed = json.loads(BIGCAP_SEED.read_text())["tickers"]
    pool = sorted(set(seed) | _covered(month))
    px, vol = _prices(pool, asof)
    px, vol = px.ffill().loc[:asof], vol.loc[:asof]
    adv = (px * vol).tail(60).median()
    liquid = [t for t in adv.index if adv[t] >= BIGCAP_MIN_ADV and px[t].iloc[-1] >= 5]
    info = market.company_info(liquid)
    us = [t for t in liquid if info.get(t, {}).get("country") == "United States" and info[t].get("market_cap")
          and info[t].get("type") == "EQUITY"]
    hist = market.shares_history(us)
    # each cap was fetched on its own date: one download to the latest of them (not one per name, which re-read
    # and rewrote the whole price cache ~300 times and took minutes)
    fetched = {t: pd.Timestamp(info[t]["fetched"]) for t in us}
    ref = _prices(us, max(fetched.values()))[0].ffill() if us else pd.DataFrame()
    caps = {}
    for t in us:   # today's total cap (all share classes) scaled back by the change in shares and price
        then = fetched[t]
        if t not in ref.columns or ref.loc[:then, t].dropna().empty:
            continue                               # no price on its fetch date: can't scale its cap
        ref_px = ref.loc[:then, t].dropna().iloc[-1]
        ratio = (market.shares_asof(hist[t], asof) / market.shares_asof(hist[t], then)) if t in hist else 1.0
        caps[t] = info[t]["market_cap"] * ratio * px[t].iloc[-1] / ref_px
    # one share class per company: the seed's class if listed there (GOOGL, BRK-B), else the most traded
    keep = {}
    for t in sorted(caps, key=lambda t: (t in seed, adv[t]), reverse=True):
        keep.setdefault(info[t].get("name") or t, t)
    cap = pd.Series({t: caps[t] for t in keep.values()}, dtype=float).dropna().nlargest(n)
    return pd.DataFrame({"rank": range(1, len(cap) + 1), "score": cap / 1e9,
                         "source": [f"big-cap universe: #{i} by market cap (~${c / 1e9:,.0f}B)"
                                    for i, c in enumerate(cap, 1)]}, index=cap.index)


def watchlist(tickers: list[str]) -> pd.DataFrame:
    """The owner's own list (fci app). Its order is the fallback ranking when no LLM is configured."""
    t = list(dict.fromkeys(x.strip().upper() for x in tickers if x.strip()))
    return pd.DataFrame({"rank": range(1, len(t) + 1), "score": [float(len(t) - i) for i in range(len(t))],
                         "source": "on your watchlist"}, index=pd.Index(t, name="ticker"))


def build(kind: str, month: str, cfg: dict, asof: pd.Timestamp, incumbents: list[str], n: int,
          client: Client, tickers: list[str] | tuple = (), lens_n: int | None = None) -> pd.DataFrame:
    """lens_n: shrink the news lenses to about this many names (Light depth; the house lenses index keeps 45)."""
    if kind == "watchlist":
        return watchlist(list(tickers))
    if kind == "screen":
        return screen(month, cfg, asof, incumbents, n)
    if kind == "lenses":
        return lenses(month, cfg, asof, client, lens_n)
    if kind == "bigcap":
        return bigcap(month, asof, n)
    raise ValueError(f"unknown universe {kind!r}")
