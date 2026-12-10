"""Workflow 4: backtest the monthly selection + rebalance workflow against benchmarks.

Interim (weekly) review exits are a live-only workflow and are NOT simulated here,
because point-in-time weekly FinCatch pulls for past holdings were not captured.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from . import OUTPUT, market, optimize, signals
from .market import SECTOR_ETF
from .analyst import RISK_CTL
from .portfolio import target_weights
from .selection import select


def first_trading_day(idx: pd.DatetimeIndex, month: str):
    p = pd.Period(month, "M")
    d = idx[(idx >= p.start_time) & (idx <= p.end_time)]
    return d[0] if len(d) else None


def schedule(months: list[str], idx: pd.DatetimeIndex):
    out = []
    for m in months:
        entry = first_trading_day(idx, (pd.Period(m, "M") + 1).strftime("%Y-%m"))
        if entry is None:
            continue
        exit_ = first_trading_day(idx, (pd.Period(m, "M") + 2).strftime("%Y-%m")) or idx[-1]
        out.append((m, entry, exit_))
    return out


def llm_weights(months: list[str]) -> dict[str, dict[str, pd.Series]]:
    """Saved LLM decisions per version (output/llm/<version>/<month>/decision.json), complete versions only."""
    out = {}
    for vdir in sorted(p for p in (OUTPUT / "llm").glob("v*") if p.is_dir()):
        files = {m: vdir / m / "decision.json" for m in months}
        if all(f.exists() for f in files.values()):
            out[vdir.name] = {m: pd.Series(json.loads(f.read_text())["weights"], dtype=float) for m, f in files.items()}
    return out


def _decisions(version: str) -> dict[str, dict]:
    return {f.parent.name: json.loads(f.read_text()) for f in sorted((OUTPUT / "llm" / version).glob("2026-*/decision.json"))}


def pool_weights(version: str, months: list[str], have) -> dict[str, pd.Series]:
    """Equal weight across the version's whole candidate pool: the no-LLM baseline for v3 / v4."""
    out = {}
    for m, d in _decisions(version).items():
        if m in months:
            names = [t for t in (d.get("sources") or d["shortlist"]) if t in have]
            out[m] = pd.Series(1.0 / len(names), index=names)
    return out


def ranked_trades(version: str, decs: dict[str, dict], px: pd.DataFrame, sector_of: dict) -> list[dict]:
    """Trade reasons for committee-ranked versions, rebuilt from the saved rankings (no LLM calls)."""
    from .explain import explain
    out, prev = [], None
    for m, d in decs.items():
        memos = json.loads((OUTPUT / "llm" / version / m / "memos.json").read_text())
        w = pd.Series(d["weights"], dtype=float)
        views = pd.Series((d.get("committee") or {}).get("views", {}), dtype=float)
        out.append({"signal_month": m, "as_of": d["as_of"],
                    "trades": explain(prev, w, memos, px.ffill(), pd.Timestamp(d["as_of"]), sector_of, views=views)})
        prev = w
    return out


def rank_history(version: str, px: pd.DataFrame, sector_of: dict, s) -> dict[str, pd.Series]:
    """Re-size a committee-ranked version's saved rankings under other sizing settings `s` (no LLM calls)."""
    from .analyst import rank_weights
    out, prev = {}, None
    for m, d in _decisions(version).items():
        memos = json.loads((OUTPUT / "llm" / version / m / "memos.json").read_text())
        w, _ = rank_weights(pd.Series(d["committee"]["avg_rank"], dtype=float), memos, px.ffill(),
                            pd.Timestamp(d["as_of"]), sector_of, prev, s)
        out[m], prev = w, w
    return out


def hedged(r: pd.Series, log: dict, rets: pd.DataFrame, lookback: int = 120) -> tuple[pd.Series, list[float]]:
    """Short SPY against the portfolio's beta, re-estimated at each rebalance from the holdings' trailing
    returns (point-in-time). What is left is stock picking; borrow costs and cash interest are ignored."""
    out, betas = [], []
    for h in log.values():
        w = pd.Series(h["weights"], dtype=float)
        entry, exit_ = pd.Timestamp(h["entry"]), pd.Timestamp(h["exit"])
        hist = rets.loc[:entry].tail(lookback)
        beta = float((hist[w.index].fillna(0) @ w).cov(hist["SPY"]) / hist["SPY"].var())
        win = r.loc[(r.index > entry) & (r.index <= exit_)]
        out.append(win - beta * rets["SPY"].reindex(win.index).fillna(0))
        betas.append(beta)
    return pd.concat(out), betas


def ranking_ic(px: pd.DataFrame, sched, snaps: dict, lookback: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does each method's ordering predict next-month stock-specific return (return minus beta x SPY)?
    Monthly Spearman rank correlation (IC) over the names each method scored.
    Returns the summary and the monthly ICs with the number of names scored (noise ~ 1 / sqrt(n - 1))."""
    rets = px.pct_change()
    windows = {m: (a, b) for m, a, b in sched}

    def residual(names, a, b):
        hist = rets.loc[:a].tail(lookback)
        spy = px.at[b, "SPY"] / px.at[a, "SPY"] - 1
        out = {}
        for t in names:
            if t in px and pd.notna(px.at[a, t]) and pd.notna(px.at[b, t]):
                beta = hist[t].cov(hist["SPY"]) / hist["SPY"].var()
                out[t] = (px.at[b, t] / px.at[a, t] - 1) - beta * spy
        return pd.Series(out, dtype=float)

    scores: dict[str, dict[str, pd.Series]] = {"Quant score (tone x impact)": {m: snaps[m].set_index("ticker").score for m in windows}}
    for vdir in sorted(p for p in (OUTPUT / "llm").glob("v*") if p.is_dir()):
        for m, d in _decisions(vdir.name).items():
            if m not in windows:
                continue
            memos = json.loads((vdir / m / "memos.json").read_text())
            com = (d.get("committee") or {}).get("avg_rank")
            label = f"LLM {vdir.name} " + ("committee rank" if com else "memo view")
            scores.setdefault(label, {})[m] = -pd.Series(com, dtype=float) if com else optimize.memo_scores(memos)
    rows, monthly = {}, []
    for label, by_m in scores.items():
        ic = {}
        for m, sc in by_m.items():
            res = residual(sc.index, *windows[m])
            both = pd.concat([sc, res], axis=1, keys=["s", "r"]).dropna()
            if len(both) >= 8:
                ic[m] = both.s.corr(both.r, method="spearman")
                monthly.append({"method": label, "signal_month": m, "ic": ic[m], "n": len(both)})
        ic = pd.Series(ic, dtype=float)
        rows[label] = {"mean_ic": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic)) if len(ic) > 2 else np.nan,
                       "months_positive": f"{int((ic > 0).sum())}/{len(ic)}",
                       "ic_feb_jul": ic.loc[:"2026-06"].mean(), "ic_aug_nov": ic.loc["2026-07":].mean()}
    return pd.DataFrame(rows).T, pd.DataFrame(monthly)


def _hold(rets: pd.DataFrame, w: pd.Series, entry, exit_) -> tuple[pd.Series, pd.Series]:
    """Buy-and-hold weights `w` (rest in cash) from entry close to exit close.
    Returns daily portfolio returns and the drifted weights at exit."""
    period = rets.loc[(rets.index > entry) & (rets.index <= exit_), w.index].fillna(0)
    growth = (1 + period).cumprod()
    val = growth.mul(w, axis=1).sum(axis=1) + (1 - w.sum())
    r = val.pct_change()
    r.iloc[0] = val.iloc[0] - 1
    return r, growth.iloc[-1].mul(w) / val.iloc[-1]


def run(cfg: dict, px, vol, sector_of, sched, snaps, fixed: dict[str, pd.Series] | None = None):
    """Replay the monthly workflow; `fixed` supplies externally decided weights (LLM) per month."""
    rets = px.pct_change()
    cost = cfg["portfolio"]["cost_bps"] / 1e4
    daily, log = [], {}
    prev_w = pd.Series(dtype=float)
    incumbents: list[str] = []
    for m, entry, exit_ in sched:
        sel = select(m, snaps[m], px, vol, entry, incumbents, sector_of, cfg)
        if fixed:
            w = fixed[m][fixed[m] > 0]
            sel.tickers = list(w.index)
        else:
            w = target_weights(sel.tickers, cfg)
        turnover = w.subtract(prev_w, fill_value=0).abs().sum()
        r, prev_w = _hold(rets, w, entry, exit_)
        r.iloc[0] -= turnover * cost
        daily.append(r)
        incumbents = sel.tickers
        dec = sel.table.decision.value_counts().to_dict()
        log[m] = {"entry": str(entry.date()), "exit": str(exit_.date()), "tickers": sel.tickers,
                  "weights": {t: round(float(x), 4) for t, x in w.items()},
                  "turnover": round(float(turnover), 3), "cash": round(float(1 - w.sum()), 3),
                  "decisions": dec, "warnings": sel.warnings}
    return pd.concat(daily), log


# Yahoo sector -> SPDR sector ETF (the sector-matched benchmark holds these)


def sector_matched(log: dict, rets: pd.DataFrame, sector_of: dict[str, str]) -> pd.Series:
    """Each month, hold sector ETFs at the index's own sector weights (unknown sector -> SPY).

    FCI - matched = stock selection within sectors (the sector-neutral gain);
    matched - SPY  = sector allocation. The two sum exactly to FCI - SPY.
    """
    out = []
    for m, h in log.items():
        w = pd.Series(h["weights"], dtype=float)
        r, _ = _hold(rets, market.sector_twin(w, sector_of), pd.Timestamp(h["entry"]), pd.Timestamp(h["exit"]))
        out.append(r)
    return pd.concat(out)


def sector_residuals(log: dict, rets: pd.DataFrame, sector_of: dict[str, str]) -> list[dict]:
    """Where the stock-picking residual comes from: per month and sector, the holdings' buy-and-hold
    return against their sector ETF's. contribution = sector weight x (holdings - ETF); summed over
    sectors it is that month's selection effect (up to intra-month drift)."""
    out = []
    for m, h in log.items():
        w = pd.Series(h["weights"], dtype=float)
        entry, exit_ = pd.Timestamp(h["entry"]), pd.Timestamp(h["exit"])
        period = (1 + rets.loc[(rets.index > entry) & (rets.index <= exit_)].fillna(0)).prod() - 1
        rows = []
        for etf, g in w.groupby(w.index.map(lambda t: SECTOR_ETF.get(sector_of.get(t, ""), "SPY"))):
            stock = float((g * period.reindex(g.index).fillna(0)).sum() / g.sum())
            rows.append({"etf": etf, "sector": next((k for k, v in SECTOR_ETF.items() if v == etf), "Other"),
                         "weight": round(float(g.sum()), 4), "names": list(g.index),
                         "holdings_ret": round(stock, 5), "etf_ret": round(float(period.get(etf, 0.0)), 5),
                         "contribution": round(float(g.sum()) * (stock - float(period.get(etf, 0.0))), 5)})
        out.append({"signal_month": m, "entry": h["entry"], "exit": h["exit"], "sectors": rows})
    return out


def attribution(series: dict[str, pd.Series], matched: dict[str, pd.Series], spy: pd.Series) -> pd.DataFrame:
    rows = {}
    for name, r in series.items():
        mt = matched[name].reindex(r.index).fillna(0)
        sel, alloc = r - mt, mt - spy.reindex(r.index).fillna(0)
        cum = lambda x: float((1 + x).prod() - 1)
        rows[name] = {"total_excess_vs_spy": cum(r) - cum(spy.reindex(r.index).fillna(0)),
                      "sector_matched_return": cum(mt), "allocation_effect": cum(mt) - cum(spy.reindex(r.index).fillna(0)),
                      "selection_effect": cum(r) - cum(mt),
                      "selection_ann": sel.mean() * 252, "selection_t": sel.mean() / sel.std() * np.sqrt(len(sel)),
                      "selection_hit_rate_monthly": float(((1 + sel).resample("ME").prod() - 1 > 0).mean()),
                      "allocation_ann": alloc.mean() * 252}
    return pd.DataFrame(rows).T


def explained_history(version: str, opt: dict[str, pd.Series], px: pd.DataFrame, sector_of: dict) -> list[dict]:
    from .explain import explain
    out, prev = [], None
    for m, w in opt.items():
        d = OUTPUT / "llm" / version / m
        dec, memos = json.loads((d / "decision.json").read_text()), json.loads((d / "memos.json").read_text())
        out.append({"signal_month": m, "as_of": dec["as_of"],
                    "trades": explain(prev, w, memos, px.ffill(), pd.Timestamp(dec["as_of"]), sector_of)})
        prev = w
    return out


def stats(r: pd.Series, b: pd.Series | None, semis: pd.Series | None = None) -> dict:
    r = r.dropna()
    tot = (1 + r).prod() - 1
    vol = r.std() * np.sqrt(252)
    curve = (1 + r).cumprod()
    out = {"total_return": tot, "cagr": (1 + tot) ** (252 / len(r)) - 1, "volatility": vol,
           "sharpe": r.mean() * 252 / vol, "max_drawdown": (curve / curve.cummax() - 1).min()}
    if b is not None:
        b = b.reindex(r.index).fillna(0)
        beta = np.cov(r, b)[0, 1] / b.var()
        a = r - b
        out.update(beta=beta, alpha_ann=(r.mean() - beta * b.mean()) * 252,
                   tracking_error=a.std() * np.sqrt(252),
                   info_ratio=a.mean() * 252 / (a.std() * np.sqrt(252)))
    if semis is not None:
        out.update(two_factor(r, b, semis.reindex(r.index).fillna(0)))
    return out


def two_factor(r: pd.Series, spy: pd.Series, smh: pd.Series) -> dict:
    """Alpha after controlling for the market AND the semiconductor tilt (OLS on daily returns).

    SMH is regressed on SPY first, so its beta measures the pure semis tilt beyond the market.
    """
    semi_excess = smh - np.polyval(np.polyfit(spy, smh, 1), spy)
    X = np.column_stack([np.ones(len(r)), spy, semi_excess])
    coef, *_ = np.linalg.lstsq(X, r.values, rcond=None)
    resid = r.values - X @ coef
    se = np.sqrt(resid.var(ddof=3) * np.linalg.inv(X.T @ X)[0, 0])
    return {"corr_smh": r.corr(smh), "beta_mkt_2f": coef[1], "beta_semis_2f": coef[2],
            "alpha_2f_ann": coef[0] * 252, "alpha_2f_t": coef[0] / se}


def variants(cfg: dict) -> dict[str, dict]:
    """Full rule set plus ablations so the effect of each workflow rule is visible."""
    base = copy.deepcopy(cfg)
    raw = copy.deepcopy(cfg)
    raw["selection"].update(exit_rank=raw["selection"]["top_n"], max_sector_weight=1.0)
    raw["universe"].update(min_price=0, min_adv_usd=0)
    raw["portfolio"]["max_weight"] = 1.0
    no_buf = copy.deepcopy(cfg)
    no_buf["selection"]["exit_rank"] = no_buf["selection"]["top_n"]
    no_cap = copy.deepcopy(cfg)
    no_cap["selection"]["max_sector_weight"] = 1.0
    return {"FCI (full rules)": base, "FCI raw top-20": raw,
            "FCI no buffer": no_buf, "FCI no sector cap": no_cap}


def main(cfg: dict, refresh: bool = False):
    months = signals.months()
    snaps = {m: signals.load(m, cfg) for m in months}
    llm_names = {t for f in (OUTPUT / "llm").glob("v*/2026-*/decision.json") for t in json.loads(f.read_text())["shortlist"]}
    names = sorted({t for s in snaps.values() for t in s.ticker} | llm_names)
    bench = list(cfg["benchmarks"])
    px, vol = market.prices_volumes(names + bench + sorted(set(SECTOR_ETF.values())), market.HISTORY_START,
                                    pd.Timestamp.today().strftime("%Y-%m-%d"), refresh=refresh)
    idx = px["SPY"].dropna().index
    px, vol = px.loc[idx], vol.loc[idx]
    sector_of = market.sectors([t for t in names if t in px.columns])
    sched = schedule(months, idx)
    start, end = sched[0][1], sched[-1][2]

    series, logs = {}, {}
    for name, vcfg in variants(cfg).items():
        series[name], logs[name] = run(vcfg, px, vol, sector_of, sched, snaps)
    months_run = [m for m, _, _ in sched]
    for version, weights in llm_weights(months_run).items():
        name = f"FCI + LLM {version}"
        series[name], logs[name] = run(cfg, px, vol, sector_of, sched, snaps, fixed=weights)
        decs = _decisions(version)
        if next(iter(decs.values())).get("sizing") == "rank":     # v3 / v4: already optimizer-sized
            series[f"{name} pool"], logs[f"{name} pool"] = run(cfg, px, vol, sector_of, sched, snaps,
                                                               fixed=pool_weights(version, months_run, px.columns))
            (OUTPUT / f"trades_{version}.json").write_text(json.dumps(ranked_trades(version, decs, px, sector_of), indent=1))
            ctl = rank_history(version, px, sector_of, RISK_CTL[version])   # the live headline settings
            series[f"{name} risk-ctl"], logs[f"{name} risk-ctl"] = run(cfg, px, vol, sector_of, sched, snaps, fixed=ctl)
            continue
        opt = optimize.history(version, px, sector_of)            # same memos, optimizer sizing
        series[f"{name} opt"], logs[f"{name} opt"] = run(cfg, px, vol, sector_of, sched, snaps, fixed=opt)
        (OUTPUT / f"trades_{version}_opt.json").write_text(json.dumps(explained_history(version, opt, px, sector_of), indent=1))
        if version == "v1":
            ctl = optimize.history(version, px, sector_of, optimize.RISK_CONTROLLED)
            series[f"{name} opt risk-ctl"], logs[f"{name} opt risk-ctl"] = run(cfg, px, vol, sector_of, sched, snaps, fixed=ctl)
    rets_all = px.pct_change()
    hedge_betas = {}
    for k in [k for k in logs if k == "FCI (full rules)" or k.startswith("FCI + LLM")]:
        series[f"{k} hedged"], hedge_betas[k] = hedged(series[k], logs[k], rets_all)
    br = px[bench].pct_change().loc[(idx > start) & (idx <= end)]
    for b in bench:
        series[b] = br[b]
    df = pd.DataFrame(series).fillna(0)
    table = pd.DataFrame({k: stats(df[k], df["SPY"] if k != "SPY" else None,
                                   df["SMH"] if k not in ("SPY", "SMH") else None) for k in df}).T
    turn = {k: np.mean([v["turnover"] for v in logs[k].values()]) for k in logs}
    table["avg_monthly_turnover"] = pd.Series(turn)

    rets = px.pct_change()
    fcsl = [k for k in logs if k == "FCI (full rules)" or k.startswith("FCI + LLM")]
    matched = {k: sector_matched(logs[k], rets, sector_of) for k in fcsl}
    attr = attribution({k: df[k] for k in fcsl}, matched, df["SPY"])
    # running selection gap in percentage points: cumulative FCI return minus cumulative sector-matched return
    sector_neutral = pd.DataFrame({k: ((1 + df[k]).cumprod() - (1 + matched[k].reindex(df.index).fillna(0)).cumprod()) * 100
                                   for k in fcsl})
    sector_neutral.loc[start] = 0.0

    OUTPUT.mkdir(exist_ok=True)
    levels = (1 + df).cumprod() * 100
    levels.loc[start] = 100.0
    levels.sort_index().round(3).to_csv(OUTPUT / "index_levels.csv")
    ((1 + df).resample("ME").prod() - 1).round(5).to_csv(OUTPUT / "monthly_returns.csv")
    table.round(4).to_csv(OUTPUT / "performance.csv")
    (OUTPUT / "holdings.json").write_text(json.dumps(logs, indent=1))
    attr.round(6).to_csv(OUTPUT / "attribution.csv")
    ic, ic_monthly = ranking_ic(px, sched, snaps)
    ic.to_csv(OUTPUT / "ranking_ic.csv")
    ic_monthly.round(4).to_csv(OUTPUT / "ranking_ic_monthly.csv", index=False)
    (OUTPUT / "sector_residuals.json").write_text(json.dumps(
        {k: sector_residuals(logs[k], rets, sector_of) for k in fcsl}, indent=1))
    (OUTPUT / "hedge_betas.json").write_text(json.dumps({k: [round(b, 3) for b in v] for k, v in hedge_betas.items()}, indent=1))
    sector_neutral.sort_index().round(3).to_csv(OUTPUT / "sector_neutral_gap_pts.csv")
    pd.DataFrame({k: (1 + matched[k].reindex(df.index).fillna(0)).cumprod() * 100 for k in fcsl}).round(3) \
        .to_csv(OUTPUT / "sector_matched_levels.csv")

    pd.set_option("display.width", 200)
    print(f"Backtest {start.date()} -> {end.date()} ({len(df)} trading days)\n")
    cols = ["total_return", "volatility", "sharpe", "max_drawdown", "beta", "corr_smh", "beta_semis_2f",
            "alpha_2f_ann", "alpha_2f_t", "avg_monthly_turnover"]
    print(table[cols].round(3).to_string())
    print("\nDoes the ordering predict next-month stock-specific return? (monthly rank IC)")
    print(ic.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nSector attribution vs SPY (cumulative; allocation + selection = total excess):")
    print(attr[["total_excess_vs_spy", "allocation_effect", "selection_effect", "selection_t",
                "selection_hit_rate_monthly"]].round(3).to_string())
    for m, v in logs["FCI (full rules)"].items():
        if v["warnings"]:
            print(f"  {m}: {'; '.join(v['warnings'])}")
