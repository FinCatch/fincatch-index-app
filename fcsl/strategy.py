"""Strategy kit: run any index strategy described by a JSON spec on FinCatch data.

  python -m fcsl strategy new my_idea            # copy strategies/_template.json
  python -m fcsl strategy run strategies/my_idea.json

A spec declares
  universe   FinCatch graph-template calls (point-in-time window per signal month), merged by ticker
  score      a pandas expression over the merged fields, e.g. "es_avg_polarity * es_avg_impact"
  views      "score" (z-score of the score) or "llm" (analyst memos from FinCatch evidence + your instructions)
  sizing     "equal" | "score" | "optimizer"
  constraints, shortlist size, benchmarks
and gets: a backtest vs benchmarks, explained trades, and web/data/strategies/<id>.json for the dashboard
(listed in web/data/strategies.json). FinCatch responses are cached per month under data/strategies/<id>/.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA, ROOT, market
from .backtest import _hold, schedule, stats
from .explain import explain
from .fincatch import Client, FinCatchError
from .optimize import OptSettings, optimize

STRATEGIES = ROOT / "strategies"
SITE = ROOT / "web" / "data"
DEFAULT_BENCHMARKS = ["SPY", "QQQ", "RSP", "IWM", "DIA", "ACWI", "SMH"]


# ------------------------------------------------------------------ universe
def _window(month: str, days: int) -> dict:
    end = pd.Period(month, "M").end_time.normalize()
    return {"from_date": str((end - pd.Timedelta(days=days - 1)).date()), "to_date": str(end.date())}


def universe(spec: dict, month: str, client: Client) -> pd.DataFrame:
    """Merge every declared FinCatch call for one signal month into one row per ticker."""
    cache = DATA / "strategies" / spec["id"] / month
    frames = []
    for call in spec["universe"]["calls"]:
        f = cache / f"{call['as']}.json"
        if f.exists():
            rows = json.loads(f.read_text())
        else:
            params = {**call.get("params", {}), **_window(month, call.get("window_days", 31))}
            try:
                rows = client.graph(call["template"], **params).get("data", [])
            except FinCatchError as e:
                print(f"[{spec['id']}] {month} {call['as']}: {e}")
                rows = []
            cache.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(rows))
        df = pd.DataFrame(rows)
        if df.empty or "ticker" not in df:
            continue
        df = df.dropna(subset=["ticker"])
        num = df.select_dtypes("number").columns
        frames.append(df[["ticker", *num]].groupby("ticker").first().add_prefix(f"{call['as']}_"))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).fillna(0)
    return out[out.index.str.fullmatch(r"[A-Z][A-Z.\-]{0,5}")]


def score(spec: dict, df: pd.DataFrame) -> pd.Series:
    return df.eval(spec["score"], engine="python").astype(float)


# ------------------------------------------------------------------ views
def views(spec: dict, month: str, ranked: pd.DataFrame, px, asof, sector_of) -> tuple[pd.Series, dict[str, dict]]:
    """Returns (z-scores, memo-like dicts used for explanations and the dashboard)."""
    kind = spec.get("views", {}).get("type", "score")
    if kind == "llm":
        from .analyst import ANALYST_SYSTEM, StockMemo, _memo_prompt
        from .evidence import gather
        from .llm import LLM, LLMError
        from .optimize import memo_scores
        fc, llm = Client(), LLM()
        extra = spec["views"].get("instructions", "")
        system = ANALYST_SYSTEM + (f"\nStrategy-specific instructions:\n{extra}" if extra else "")
        packs = [gather(t, asof, px, fc, extended=spec["views"].get("extended_evidence", False)) for t in ranked.index]
        res = llm.map_json([_memo_prompt(p, {"sector": sector_of.get(p["ticker"], "Unknown"), "rank": i + 1,
                                              "score": ranked.score.iloc[i]}) for i, p in enumerate(packs)],
                           StockMemo, system)
        memos = {p["ticker"]: {**r[0].model_dump(), "ticker": p["ticker"]} for p, r in zip(packs, res) if not isinstance(r, LLMError)}
        return memo_scores(memos), memos
    s = ranked.score
    z = ((s - s.mean()) / (s.std() or 1)).clip(-3, 3)
    memos = {t: {"ticker": t, "stance": "overweight", "conviction": int(min(5, max(1, 3 + round(z[t])))),
                 "thesis": f"Ranked #{i + 1} of {len(s)} on {spec['score_label']} (score {s[t]:.3g}).",
                 "drivers": [spec.get("description", "")], "risks": [], "red_flags": [], "evidence_quality": "n/a",
                 "cited_event_ids": []} for i, t in enumerate(s.index)}
    return z, memos


# ------------------------------------------------------------------ sizing
def size(spec: dict, z: pd.Series, memos: dict, px, asof, sector_of, prev) -> pd.Series:
    c = spec.get("constraints", {})
    sizing = spec.get("sizing", {"type": "equal"})
    n = spec.get("holdings", 20)
    if sizing["type"] == "optimizer":
        s = OptSettings(risk_aversion=sizing.get("risk_aversion", 2.0), ic=sizing.get("ic", 0.05),
                        max_weight=c.get("max_weight", 0.10), max_sector=c.get("max_sector", 0.35))
        return optimize(memos, px, asof, sector_of, prev, s, views=z)
    from .analyst import Settings, fit_weights, group_caps
    top = z.sort_values(ascending=False).head(n)
    raw = (top - top.min() + 0.5) if sizing["type"] == "score" else pd.Series(1.0, index=top.index)
    g = Settings(max_weight=c.get("max_weight", 0.10), max_sector_weight=c.get("max_sector", 0.35))
    return fit_weights(raw, g, [], group_caps(sector_of, g)).round(4)


# ------------------------------------------------------------------ run
def run(path: Path) -> dict:
    spec = json.loads(Path(path).read_text())
    spec.setdefault("score_label", spec["score"])
    fc = Client()
    months = [str(m) for m in pd.period_range(spec.get("start", "2026-01"), spec.get("end", str(pd.Period(pd.Timestamp.today(), "M") - 1)), freq="M")]
    unis = {m: universe(spec, m, fc) for m in months}
    tickers = sorted({t for u in unis.values() for t in u.index})
    bench = spec.get("benchmarks", DEFAULT_BENCHMARKS)
    end = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    px, vol = market.prices_volumes(tickers + bench, market.HISTORY_START, end)
    idx = px["SPY"].dropna().index
    px, vol = px.loc[idx].ffill(), vol.loc[idx]
    sector_of = market.sectors([t for t in tickers if t in px.columns])
    c = spec.get("constraints", {})
    rets, cost = px.pct_change(), spec.get("cost_bps", 10) / 1e4

    daily, history, prev, last = [], [], None, None
    for m, entry, exit_ in schedule([m for m in months if not unis[m].empty], idx):
        u = unis[m].copy()
        u["score"] = score(spec, u)
        u = u[[t in px.columns for t in u.index]]
        hist_px, hist_vol = px.loc[:entry].tail(20), vol.loc[:entry].tail(20)
        adv = (hist_px[u.index] * hist_vol[u.index]).mean()
        u = u[(hist_px[u.index].iloc[-1] >= c.get("min_price", 5)) & (adv >= c.get("min_adv_usd", 2e7))
              & (u.score > c.get("min_score", -math.inf))]
        ranked = u.sort_values("score", ascending=False).head(spec.get("shortlist", 40))
        if ranked.empty:
            continue
        z, memos = views(spec, m, ranked, px, entry, sector_of)
        w = size(spec, z, memos, px, entry, sector_of, prev)
        turnover = w.subtract(prev if prev is not None else pd.Series(dtype=float), fill_value=0).abs().sum()
        r, drift = _hold(rets, w, entry, exit_)
        r.iloc[0] -= turnover * cost
        daily.append(r)
        history.append({"signal_month": m, "as_of": str(entry.date()), "cash": round(float(1 - w.sum()), 4),
                        "weights": w.to_dict(), "turnover": round(float(turnover), 3),
                        "trades": explain(prev, w, memos, px, entry, sector_of)})
        last = (m, entry, w, memos)
        prev = w

    name = spec["name"]
    df = pd.DataFrame({name: pd.concat(daily)})
    start = df.index[0] - pd.Timedelta(days=1)
    for b in bench:
        df[b] = rets[b].reindex(df.index)
    df = df.fillna(0)
    perf = {k: stats(df[k], df["SPY"] if k != "SPY" else None) for k in df}
    levels = (1 + df).cumprod() * 100
    out = _export(spec, levels, df, perf, history, last, sector_of)
    print(f"{spec['id']}: {df.index[0].date()} -> {df.index[-1].date()}  total {perf[name]['total_return']:+.1%}  "
          f"sharpe {perf[name]['sharpe']:.2f}  maxDD {perf[name]['max_drawdown']:.0%}  "
          f"(SPY {perf['SPY']['total_return']:+.1%}, sharpe {perf['SPY']['sharpe']:.2f})  · {fc.calls} FinCatch calls")
    return out


def _num(v, nd=4):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


def _export(spec, levels, df, perf, history, last, sector_of) -> dict:
    from .export import LABELS
    name = spec["name"]
    labels = {name: spec.get("short_name", name), **{b: LABELS.get(b, b) for b in df.columns if b != name}}
    monthly = (1 + df).resample("ME").prod() - 1
    m, entry, w, memos = last
    data = {
        "meta": {"name": spec.get("short_name", spec["id"]), "full_name": name, "primary": name,
                 "author": spec.get("author"), "description": spec.get("description"),
                 "generated_at": pd.Timestamp.utcnow().isoformat(timespec="seconds"),
                 "backtest": {"start": str(levels.index[0].date()), "end": str(levels.index[-1].date()), "trading_days": len(levels)},
                 "rebalance": f"monthly · {spec.get('sizing', {}).get('type', 'equal')} sizing · {spec.get('cost_bps', 10)} bps costs"},
        "series": {"dates": [d.strftime("%Y-%m-%d") for d in levels.index], "labels": labels,
                   "levels": {k: [round(v, 3) for v in levels[k]] for k in levels}},
        "performance": [{"key": k, "label": labels[k], "kind": "fcsl" if k == name else "benchmark",
                         **{c: _num(v) for c, v in p.items()}} for k, p in perf.items()],
        "monthly": {"months": [d.strftime("%Y-%m") for d in monthly.index],
                    "returns": {k: [_num(v) for v in monthly[k]] for k in monthly}},
        "live": {"as_of": str(entry.date()), "signal_month": m, "rebalanced_on": str(entry.date()), "nav": None,
                 "llm": spec.get("views", {}).get("type", "score"), "sizing": spec.get("sizing", {}).get("type"),
                 "positions": [{"ticker": t, "weight": _num(x), "sector": sector_of.get(t, "Unknown"),
                                **{k: memos.get(t, {}).get(k) for k in ("stance", "conviction", "thesis", "drivers",
                                                                         "risks", "red_flags", "evidence_quality", "cycle_exposure")},
                                "evidence": []} for t, x in w.sort_values(ascending=False).items()],
                 "trades": history[-1]["trades"], "journal": []},
        "rebalances": [{k: h[k] for k in ("signal_month", "as_of", "trades")} for h in history],
        "pipeline": [{"step": f"FinCatch · {c['template']}", "source": c["as"], "detail": json.dumps(c.get("params", {}))}
                     for c in spec["universe"]["calls"]] + [
            {"step": "Score", "source": "expression", "detail": spec["score"]},
            {"step": "Views", "source": spec.get("views", {}).get("type", "score"), "detail": spec.get("views", {}).get("instructions", "z-score of the score")},
            {"step": "Sizing", "source": spec.get("sizing", {}).get("type", "equal"), "detail": json.dumps(spec.get("constraints", {}))}],
        "diagnostics": {},
    }
    (SITE / "strategies").mkdir(parents=True, exist_ok=True)
    (SITE / "strategies" / f"{spec['id']}.json").write_text(json.dumps(data, separators=(",", ":")))
    _manifest(spec)
    return data


def _manifest(spec: dict | None = None) -> None:
    f = SITE / "strategies.json"
    items = json.loads(f.read_text()) if f.exists() else []
    if spec:
        items = [i for i in items if i["id"] != spec["id"]] + [{"id": spec["id"], "name": spec["name"],
                                                                 "author": spec.get("author"), "src": f"data/strategies/{spec['id']}.json"}]
    f.write_text(json.dumps(items, indent=1))


def new(strategy_id: str) -> Path:
    dst = STRATEGIES / f"{strategy_id}.json"
    if dst.exists():
        raise SystemExit(f"{dst} already exists")
    spec = json.loads((STRATEGIES / "_template.json").read_text())
    spec.update(id=strategy_id, name=strategy_id.replace("_", " ").title())
    dst.write_text(json.dumps(spec, indent=2))
    return dst
