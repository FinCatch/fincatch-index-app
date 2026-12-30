"""Each index's second benchmark, next to SPY: the market-cap Nasdaq-100 (QQQ) is a fair yardstick for a large-cap,
tech-heavy index but not for, say, a health-care portfolio. The comparison is picked from a fixed list of ETFs:

- with an AI analyst configured, the LLM picks one with a structured answer (the ticker must be on the list) and says
  why in a sentence;
- otherwise a rule does: a sector making up half the index gets its sector ETF, a tech-led index gets QQQ, and an
  index spread across sectors is compared with the equal-weight S&P 500 (RSP), the average large US company.

The choice is made when an index is built or rebuilt (its holdings can change), and for an index that has none yet.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .market import SECTOR_ETF

# ticker -> what it tracks, in the words the app shows
CHOICES = {
    "QQQ": "Nasdaq-100: the largest US tech and growth companies",
    "RSP": "S&P 500 Equal Weight: the average large US company",
    "IWM": "Russell 2000: US small companies",
    "DIA": "Dow Jones Industrial Average: 30 US blue chips",
    "SMH": "Semiconductors",
    "XLK": "US technology sector",
    "XLV": "US health care sector",
    "XLF": "US financials sector",
    "XLE": "US energy sector",
    "XLY": "US consumer discretionary sector",
    "XLP": "US consumer staples sector",
    "XLI": "US industrials sector",
    "XLU": "US utilities sector",
    "XLB": "US materials sector",
    "XLRE": "US real estate sector",
    "XLC": "US communication services sector",
}
SHORT = {"QQQ": "Nasdaq-100", "RSP": "Equal-weight S&P 500", "IWM": "Russell 2000", "DIA": "Dow Jones", "SMH": "Semiconductors",
         "XLK": "Technology", "XLV": "Health care", "XLF": "Financials", "XLE": "Energy", "XLY": "Consumer discretionary",
         "XLP": "Consumer staples", "XLI": "Industrials", "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real estate",
         "XLC": "Communication services"}
DEFAULT = "QQQ"
SECTOR_SHARE = 0.5          # a sector this large decides the benchmark
TECH_SHARE = 0.4            # technology + communication services this large: the Nasdaq-100

Ticker = Literal["QQQ", "RSP", "IWM", "DIA", "SMH", "XLK", "XLV", "XLF", "XLE", "XLY", "XLP", "XLI", "XLU", "XLB",
                 "XLRE", "XLC"]


class BenchmarkChoice(BaseModel):
    ticker: Ticker = Field(description="the ETF this portfolio should be judged against, from the list")
    reason: str = Field(description="one plain sentence, under 25 words, on why it fits this portfolio")


def sector_mix(weights: dict[str, float], sector_of: dict[str, str]) -> dict[str, float]:
    total = sum(w for w in weights.values() if w > 0) or 1.0
    mix: dict[str, float] = {}
    for t, w in weights.items():
        if w > 0:
            s = sector_of.get(t) or "Unknown"
            mix[s] = mix.get(s, 0.0) + w / total
    return dict(sorted(mix.items(), key=lambda kv: -kv[1]))


def by_rule(weights: dict[str, float], sector_of: dict[str, str]) -> dict:
    mix = sector_mix(weights, sector_of)
    if not mix:
        return {"ticker": DEFAULT, "reason": "No holdings yet; compared with the Nasdaq-100 for now.", "method": "rule"}
    top, share = next(iter(mix.items()))
    if share >= SECTOR_SHARE and SECTOR_ETF.get(top) in CHOICES:
        etf = SECTOR_ETF[top]
        return {"ticker": etf, "reason": f"{share:.0%} of the portfolio is in {top.lower()}, so it is compared with the "
                                         f"{SHORT[etf].lower()} sector.", "method": "rule"}
    tech = mix.get("Technology", 0.0) + mix.get("Communication Services", 0.0)
    if tech >= TECH_SHARE:
        return {"ticker": "QQQ", "reason": f"{tech:.0%} of the portfolio is in technology and communication services, "
                                           "so it is compared with the Nasdaq-100.", "method": "rule"}
    return {"ticker": "RSP", "reason": f"No sector dominates (the largest, {top.lower()}, is {share:.0%}), so it is "
                                       "compared with the average large US company.", "method": "rule"}


def by_llm(llm, weights: dict[str, float], sector_of: dict[str, str], about: str) -> dict:
    mix = sector_mix(weights, sector_of)
    holdings = "\n".join(f"- {t}: {w:.1%} ({sector_of.get(t) or 'Unknown'})"
                         for t, w in sorted(weights.items(), key=lambda kv: -kv[1]) if w > 0)
    prompt = (f"Pick the fairest benchmark ETF to judge this stock portfolio against, alongside the S&P 500 (SPY), which "
              f"is always shown too.\n\nThe portfolio: {about}\n\nSector mix:\n"
              + "\n".join(f"- {s}: {w:.0%}" for s, w in mix.items())
              + f"\n\nHoldings:\n{holdings}\n\nChoose one ticker from this list:\n"
              + "\n".join(f"- {t}: {d}" for t, d in CHOICES.items())
              + "\n\nPrefer the ETF whose holdings look most like the portfolio's: a sector ETF when one sector dominates, "
                "the Nasdaq-100 for large tech and growth, the equal-weight S&P 500 for a portfolio spread across sectors, "
                "the Russell 2000 for small companies.")
    r, _ = llm.generate_json(prompt, BenchmarkChoice, "You choose fair benchmarks for stock portfolios.", max_output_tokens=300)
    return {"ticker": r.ticker, "reason": r.reason.strip(), "method": "llm"}


def choose(weights: dict[str, float], sector_of: dict[str, str], about: str = "", llm=None) -> dict:
    """The LLM's pick when one is configured and answers; the rule otherwise (or if the LLM's answer fails)."""
    if llm is not None and any(w > 0 for w in weights.values()):
        try:
            return by_llm(llm, weights, sector_of, about)
        except Exception:  # noqa: BLE001 — the rule always has an answer
            pass
    return by_rule(weights, sector_of)
