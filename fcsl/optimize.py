"""Risk-aware position sizing: LLM memos give the views, a mean-variance optimizer sizes them.

    alpha_i = IC * sigma_i * z_i          (Grinold: expected 1-month excess return)
    max  alpha'w - (lambda/2) w' Sigma w - kappa * |w - w_prev|
    s.t. sum w = 1, 0 <= w_i <= max_weight, sector <= cap, AI-cycle <= cap, 'avoid' names = 0
         optional: market beta within a band, semis beta <= cap (betas from a SPY + SMH regression),
                   exposure to any one customer/supplier hub <= cap (fcsl.graph)

z_i is a cross-sectional z-score of the memo (stance, conviction, expected excess return), so it
only ranks names against each other; IC = 0.05 keeps the views modest. Sigma is a 120-day daily
covariance shrunk halfway toward constant correlation, which stops the optimizer from stacking
names that move together (e.g. several chip stocks). Parameters are fixed in advance, not tuned
on the backtest; `scripts`/backtest report a lambda sensitivity table for transparency.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import OUTPUT

STANCE = {"overweight": 1.0, "neutral": 0.0, "avoid": -1.0}


@dataclass(frozen=True)
class OptSettings:
    ic: float = 0.05
    risk_aversion: float = 2.0       # lambda, on monthly variance
    turnover_cost: float = 0.002     # kappa: ~2x the 10 bps trading cost, discourages churn
    max_weight: float = 0.10
    max_sector: float = 0.35
    max_cycle: float = 0.40
    lookback_days: int = 120
    shrink: float = 0.5
    min_position: float = 0.005      # drop dust positions below 0.5%
    beta_band: tuple[float, float] | None = None   # e.g. (0.9, 1.1): portfolio beta to SPY
    max_semis_beta: float | None = None            # e.g. 0.3: beta to SMH's move beyond the market
    max_hub: float | None = None                   # max exposure to one graph hub (needs `hubs` in optimize)


RISK_CONTROLLED = OptSettings(beta_band=(0.9, 1.1), max_semis_beta=0.3)


def factor_betas(hist: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Per-name betas to the market (SPY) and to semis beyond the market (SMH residual on SPY)."""
    mkt = hist["SPY"]
    semis = hist["SMH"] - hist["SMH"].cov(mkt) / mkt.var() * mkt
    x = pd.concat([mkt, semis], axis=1).dropna()
    out = {}
    for t in names:
        y = hist[t].reindex(x.index)
        ok = y.notna()
        b = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), x[ok].values]), y[ok].values, rcond=None)[0]
        out[t] = {"market": b[1], "semis": b[2]}
    return pd.DataFrame(out).T


def memo_scores(memos: dict[str, dict]) -> pd.Series:
    """Cross-sectional z-score of each memo's view."""
    raw = {}
    for t, m in memos.items():
        s = STANCE.get(m.get("stance"), 0.0) + (m.get("conviction", 3) - 3) / 2
        raw[t] = (s, m.get("expected_excess_return_pct") or 0.0)
    df = pd.DataFrame(raw, index=["view", "excess"]).T
    z = sum(((df[c] - df[c].mean()) / df[c].std()).fillna(0) for c in df if df[c].std() > 1e-9)
    z = z if isinstance(z, pd.Series) else pd.Series(0.0, index=df.index)
    return (z / (z.std() if z.std() > 1e-9 else 1)).clip(-3, 3)


def shrunk_cov(rets: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Daily covariance shrunk toward a constant-correlation target."""
    rets = rets.dropna(how="all")          # days before any of these names has a cached price
    r = rets.dropna(axis=1, thresh=int(len(rets) * 0.8)).fillna(0)
    sd = r.std()
    corr = r.corr().values
    n = len(sd)
    avg = (corr.sum() - n) / (n * (n - 1)) if n > 1 else 0.0
    target = np.full((n, n), avg)
    np.fill_diagonal(target, 1.0)
    c = delta * target + (1 - delta) * corr
    return pd.DataFrame(np.outer(sd, sd) * c, index=sd.index, columns=sd.index)


def optimize(memos: dict[str, dict], px: pd.DataFrame, asof: pd.Timestamp, sector_of: dict[str, str],
             prev: pd.Series | None = None, s: OptSettings = OptSettings(), views: pd.Series | None = None,
             hubs: pd.DataFrame | None = None) -> pd.Series:
    """`views` (ticker -> z-score) overrides the memo-derived scores, so any signal can drive sizing.
    `hubs` (names x hubs, fcsl.graph.dependence) with `s.max_hub` caps exposure to every shared neighbour."""
    hist = px.loc[:asof].pct_change().tail(s.lookback_days)
    names = [t for t in memos if t in hist.columns and memos[t].get("stance") != "avoid"]
    cov_d = shrunk_cov(hist[names], s.shrink)
    names = list(cov_d.index)
    if not names:
        return pd.Series(dtype=float)
    cov = cov_d.values * 21                                     # monthly
    sigma = np.sqrt(np.diag(cov))
    z = (views if views is not None else memo_scores({t: memos[t] for t in names})).reindex(names).fillna(0).values
    alpha = s.ic * sigma * z
    w_prev = (prev.reindex(names).fillna(0).values if prev is not None else np.zeros(len(names)))
    eps = 1e-6

    def objective(w):
        dw = w - w_prev
        return -(alpha @ w) + 0.5 * s.risk_aversion * (w @ cov @ w) + s.turnover_cost * np.sqrt(dw * dw + eps).sum()

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    for sec in {sector_of.get(t, "Unknown") for t in names} - {"Unknown"}:
        idx = np.array([sector_of.get(t) == sec for t in names])
        cons.append({"type": "ineq", "fun": lambda w, i=idx: s.max_sector - w[i].sum()})
    cyc = np.array([memos[t].get("cycle_exposure") == "high" for t in names])
    if cyc.any() and s.max_cycle < 1:
        cons.append({"type": "ineq", "fun": lambda w, i=cyc: s.max_cycle - w[i].sum()})
    if s.beta_band or s.max_semis_beta is not None:
        if not {"SPY", "SMH"} <= set(hist.columns):
            raise ValueError("exposure limits need SPY and SMH prices in px")
        betas = factor_betas(hist, names)
        if s.beta_band:
            lo, hi = s.beta_band
            cons += [{"type": "ineq", "fun": lambda w, b=betas.market.values: b @ w - lo},
                     {"type": "ineq", "fun": lambda w, b=betas.market.values: hi - b @ w}]
        if s.max_semis_beta is not None:
            cons.append({"type": "ineq", "fun": lambda w, b=betas.semis.values: s.max_semis_beta - b @ w})
    cap = max(s.max_weight, 1.0 / len(names))
    if s.max_hub is not None and hubs is not None:
        dep = hubs.reindex(index=names).fillna(0.0)
        dep = dep.loc[:, dep.clip(upper=1.0).mul(cap).sum() > s.max_hub]     # only hubs that could breach
        hub_cap = max(s.max_hub, cap)                                     # never below holding one name in full
        for h in dep.columns:
            cons.append({"type": "ineq", "fun": lambda w, d=dep[h].values: hub_cap - d @ w})
    x0 = np.full(len(names), 1.0 / len(names))
    res = minimize(objective, x0, method="SLSQP", bounds=[(0, cap)] * len(names), constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    w = pd.Series(np.clip(res.x, 0, None), index=names)
    w = w[w >= s.min_position]
    # dropping dust and renormalising can nudge names over a cap: re-fit with the same guardrail code
    from .analyst import Settings, fit_weights, group_caps
    g = Settings(max_weight=cap, max_sector_weight=s.max_sector)
    cycle = {t: "AI/semis cycle" if memos[t].get("cycle_exposure") == "high" else None for t in w.index}
    return fit_weights(w, g, [], group_caps(sector_of, g) + [(cycle, s.max_cycle)]).round(4)


def history(version: str, px: pd.DataFrame, sector_of: dict[str, str], s: OptSettings = OptSettings()) -> dict[str, pd.Series]:
    """Re-size every saved monthly decision of an LLM version with the optimizer (no API calls)."""
    out, prev = {}, None
    for d in sorted((OUTPUT / "llm" / version).glob("2026-*/decision.json")):
        dec = json.loads(d.read_text())
        memos = json.loads((d.parent / "memos.json").read_text())
        w = optimize(memos, px, pd.Timestamp(dec["as_of"]), sector_of, prev, s)
        out[dec["signal_month"]] = w
        prev = w
    return out
