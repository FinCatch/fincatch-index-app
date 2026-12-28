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
    cash_buffer: float = 0.0         # keep this share in cash (the app's Advanced settings); the rest is invested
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
    wanted = [t for t in memos if memos[t].get("stance") != "avoid"]
    names = list(shrunk_cov(hist[[t for t in wanted if t in hist.columns]], s.shrink).index)
    # names left out for too little price history (shrunk_cov needs 80% of the lookback), for the journal
    short = {t: int(hist[t].notna().sum()) if t in hist.columns else 0 for t in wanted if t not in names}
    w, unmet = pd.Series(dtype=float), []
    prev = prev if prev is not None else pd.Series(dtype=float)
    for _ in range(4):        # dust dropped -> re-solve on the rest, so every limit still holds afterwards
        if not names:
            break
        w, unmet = _solve(memos, hist, names, sector_of, prev, s, views, hubs)
        dust = [t for t in names if w.get(t, 0) < s.min_position]
        if not dust or len(dust) == len(names):
            break
        names = [t for t in names if t not in dust]
    w = w[w >= s.min_position] if len(w) else w
    w.attrs.update(short_history=short, unmet=unmet, lookback=s.lookback_days)
    return w


def _solve(memos, hist, names, sector_of, prev, s: OptSettings, views, hubs) -> tuple[pd.Series, list[str]]:
    """One SLSQP solve over `names`. The per-name cap is never raised: when the name and sector caps can't add
    up to 100%, the rest is cash. Returns weights (rounded down, so no total or cap is exceeded) and the risk
    limits the result still misses (the solver can fail on an impossible set of names)."""
    cov = shrunk_cov(hist[names], s.shrink).reindex(index=names, columns=names).fillna(0).values * 21   # monthly
    sigma = np.sqrt(np.diag(cov))
    z = (views if views is not None else memo_scores({t: memos[t] for t in names})).reindex(names).fillna(0).values
    alpha = s.ic * sigma * z
    w_prev = prev.reindex(names).fillna(0).values
    eps = 1e-6

    cap = s.max_weight
    secs = pd.Series({t: sector_of.get(t, "Unknown") for t in names})
    counts = secs.value_counts()
    budget = min(1.0 - s.cash_buffer,
                 sum(cap * n if sec == "Unknown" else min(s.max_sector, cap * n) for sec, n in counts.items()))

    def objective(w):
        # return and risk of the invested part as if it were the whole portfolio: otherwise a small budget makes
        # risk look negligible and the solver piles into the top name
        dw, x = w - w_prev, w / budget
        return -(alpha @ x) + 0.5 * s.risk_aversion * (x @ cov @ x) + s.turnover_cost * np.sqrt(dw * dw + eps).sum()
    cons = [{"type": "eq", "fun": lambda w: w.sum() - budget}]
    for sec in set(secs) - {"Unknown"}:
        idx = (secs == sec).values
        cons.append({"type": "ineq", "fun": lambda w, i=idx: s.max_sector - w[i].sum()})
    cyc = np.array([memos[t].get("cycle_exposure") == "high" for t in names])
    if cyc.any() and s.max_cycle < 1:
        cons.append({"type": "ineq", "fun": lambda w, i=cyc: s.max_cycle - w[i].sum()})
    betas = None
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
    if s.max_hub is not None and hubs is not None:
        dep = hubs.reindex(index=names).fillna(0.0)
        dep = dep.loc[:, dep.clip(upper=1.0).mul(cap).sum() > s.max_hub]     # only hubs that could breach
        hub_cap = max(s.max_hub, cap)                                     # never below holding one name in full
        for h in dep.columns:
            cons.append({"type": "ineq", "fun": lambda w, d=dep[h].values: hub_cap - d @ w})
    x0 = np.full(len(names), budget / len(names))
    res = minimize(objective, x0, method="SLSQP", bounds=[(0, cap)] * len(names), constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    w = pd.Series(np.clip(res.x, 0, cap), index=names)
    for sec in set(secs) - {"Unknown"}:                # the solver's tolerance can leave a cap a hair over
        tot = w[(secs == sec).values].sum()
        if tot > s.max_sector:
            w[(secs == sec).values] *= s.max_sector / tot
    if w.sum() > 1:
        w /= w.sum()
    w = pd.Series(np.floor(w.values * 1e4 + 1e-9) / 1e4, index=names)   # round down: never over a limit
    unmet = []
    if betas is not None and w.sum() > 0:
        mkt, semi = float(betas.market.values @ w.values), float(betas.semis.values @ w.values)
        if s.beta_band and not (s.beta_band[0] - 2e-3 <= mkt <= s.beta_band[1] + 2e-3):
            unmet.append(f"market beta {mkt:.2f} is outside {s.beta_band[0]:g} to {s.beta_band[1]:g}")
        if s.max_semis_beta is not None and semi > s.max_semis_beta + 2e-3:
            unmet.append(f"semiconductor beta {semi:.2f} is above {s.max_semis_beta:g}")
    return w, unmet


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
