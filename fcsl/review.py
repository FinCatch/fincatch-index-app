"""Workflow 3b: weekly risk review of current holdings via the REST API.

Soft rule (automated): recent sentiment from the `sentiment_trend` template.
Hard rule (needs judgement): high-impact negative events are listed for a human / Claude
to confirm against evidence before tagging `hard_flags` (see .claude/commands/fcsl-review.md).
"""
from __future__ import annotations

import pandas as pd

from . import PORTFOLIO
from .fincatch import Client, FinCatchError


def run(tickers: list[str], cfg: dict, client: Client | None = None) -> pd.DataFrame:
    c = client or Client()
    r = cfg["review"]
    rows = []
    for t in tickers:
        try:
            weeks = c.graph("sentiment_trend", ticker=t, days=r["lookback_days"]).get("data", [])
        except FinCatchError as e:
            rows.append({"ticker": t, "events": 0, "avg_polarity": None, "error": str(e)})
            continue
        n = sum(w["events"] for w in weeks)
        pol = sum(w["events"] * w["avg_polarity"] for w in weeks) / n if n else None
        rows.append({"ticker": t, "events": n, "avg_polarity": round(pol, 3) if pol is not None else None,
                     "sample_event_ids": ";".join(i for w in weeks for i in w.get("sample_event_ids", [])[:2])})
    df = pd.DataFrame(rows)
    df["hard_flags"] = ""
    out = PORTFOLIO / f"review-{pd.Timestamp.today().date()}.csv"
    PORTFOLIO.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out} ({c.calls} API calls)")
    return df
