"""Plain-language reasons for every trade: why a name was bought, added to, trimmed or sold.

Each trade combines three things the pipeline already knows:
  * the analyst's view (stance, conviction, thesis, red flags) from the memo,
  * the optimizer's sizing inputs (view z-score, volatility, share of portfolio risk),
  * the constraints that bound (per-name cap, sector cap, AI/semis-cycle cap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .optimize import OptSettings, memo_scores, shrunk_cov

MIN_CHANGE = 0.005          # ignore drifts under 0.5 pts


def _first_sentence(text: str | None) -> str:
    text = (text or "").strip()
    return text.split(". ")[0].rstrip(".") + "." if text else ""


def sizing_inputs(weights: pd.Series, memos: dict[str, dict], px: pd.DataFrame, asof: pd.Timestamp,
                  s: OptSettings = OptSettings(), views: pd.Series | None = None) -> pd.DataFrame:
    """View z-score, annualised vol and share of total portfolio risk for each held name.
    `views` (e.g. committee-rank z-scores) replaces the memo-derived z when given."""
    hist = px.loc[:asof].pct_change().tail(s.lookback_days)
    names = [t for t in weights.index if t in hist.columns]
    cov = shrunk_cov(hist[names], s.shrink)
    names = list(cov.index)
    w = weights.reindex(names).fillna(0).values
    c = cov.values
    port_var = w @ c @ w
    risk_share = w * (c @ w) / port_var if port_var > 0 else np.zeros(len(names))
    z = views if views is not None else memo_scores({t: memos[t] for t in memos if t in hist.columns})
    z = z.reindex(names).fillna(0)
    return pd.DataFrame({"z": z.values, "vol": np.sqrt(np.diag(c) * 252), "risk_share": risk_share}, index=names)


def explain(prev: pd.Series | None, new: pd.Series, memos: dict[str, dict], px: pd.DataFrame,
            asof: pd.Timestamp, sector_of: dict[str, str], s: OptSettings = OptSettings(),
            exit_reasons: dict[str, str] | None = None, views: pd.Series | None = None) -> list[dict]:
    prev = prev if prev is not None else pd.Series(dtype=float)
    inputs = sizing_inputs(new, memos, px, asof, s, views) if len(new) else pd.DataFrame()
    sectors = pd.Series({t: sector_of.get(t, "Unknown") for t in new.index}, dtype=object)
    sector_tot = new.groupby(sectors).sum() if len(new) else pd.Series(dtype=float)
    rows = []
    for t in sorted(set(prev.index) | set(new.index)):
        a, b = float(prev.get(t, 0.0)), float(new.get(t, 0.0))
        if abs(b - a) < MIN_CHANGE and not (a == 0) != (b == 0):
            continue
        action = "BUY" if a == 0 else "SELL" if b == 0 else "ADD" if b > a else "TRIM"
        m = memos.get(t, {})
        why = []
        if action == "SELL":
            if exit_reasons and t in exit_reasons:
                why.append(exit_reasons[t])
            elif m.get("stance") == "avoid":
                why.append("Analyst turned negative (avoid)" + (f": {m['red_flags'][0]}" if m.get("red_flags") else "."))
            elif m and views is not None:
                where = (f"below this month's picks (view z {views[t]:+.1f})" if t in views.index
                         else "outside the names considered")
                why.append(f"Committee ranked it {where}; analyst: {m.get('stance')}, conviction {m.get('conviction')}.")
            elif not m:
                why.append("No longer among this month's candidates: it dropped out of the FinCatch screen.")
            else:
                why.append(f"View ({m.get('stance')}, conviction {m.get('conviction')}) no longer strong enough "
                           f"for its risk relative to other candidates.")
        else:
            if action == "BUY":
                why.append(f"Analyst: {m.get('stance', '?')}, conviction {m.get('conviction', '?')}/5. "
                           f"{_first_sentence(m.get('thesis'))}")
            if t in inputs.index:
                r = inputs.loc[t]
                tilt = "above" if r.z > 0.25 else "below" if r.z < -0.25 else "in line with"
                why.append(f"Sizing: view {tilt} the shortlist average (z {r.z:+.1f}), volatility {r.vol:.0%}, "
                           f"{r.risk_share:.0%} of portfolio risk.")
            sec = sector_of.get(t, "Unknown")
            if s.max_sector < 1 and sec in sector_tot and sector_tot[sec] >= s.max_sector - 1e-3:
                why.append(f"{sec} is at the {s.max_sector:.0%} sector cap, which limits this position.")
            if s.max_weight < 1 and b >= s.max_weight - 1e-3:
                why.append(f"At the {s.max_weight:.0%} single-name cap.")
            if action in ("ADD", "TRIM") and len(why) == 0:
                why.append("Rebalanced back toward its target after price moves.")
        rows.append({"ticker": t, "action": action, "from": round(a, 4), "to": round(b, 4),
                     "sector": sector_of.get(t, "Unknown"), "reason": " ".join(why)})
    order = {"SELL": 0, "TRIM": 1, "ADD": 2, "BUY": 3}
    return sorted(rows, key=lambda r: (order[r["action"]], -abs(r["to"] - r["from"])))
