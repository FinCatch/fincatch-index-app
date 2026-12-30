"""Daily operation of the live paper books: mark to market, react to new FinCatch events, rebalance monthly.

  python -m fcsl daily [--date YYYY-MM-DD] [--book bigcap ...]

Books (portfolio/<book>/, git-ignored), each with its own state:
  bigcap   FinCatch Big-Cap Index: v4 big-cap, committee rank, risk-controlled   (headline, default)
  lenses   FinCatch News Lenses Index: v3 multi-lens, committee rank, risk-ctl   (headline, default)
  news     v1 news screen, PM picks + optimizer sizing          (optional: --book news)
The headline records start at the 2026-11-19 close with the settings frozen on 2026-11-20.

  paper.json      positions (shares), cash, last run, current signal month, and the live checks:
                  shadows.pool   the month's whole candidate list, equal weight, no LLM
                  shadows.twin   the book's sector weights held in sector ETFs (no stock picking)
                  beta           the book's beta to SPY at the last rebalance (for the hedged record)
  nav.csv         daily NAV, the two shadow NAVs, beta and benchmark closes
  journal.jsonl   every decision with its reason (rebalance, exit, replacement)
  decisions/      the monthly memos and decision behind the holdings
Reports for all books go to portfolio/reports/<day>.md.

Event fetches, supply-chain checks and re-analysis are shared: a name held by two books is reviewed
once. Trades are simulated at the run day's close. Real execution stays manual (see `fcsl rebalance`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dataclasses import replace

from . import APP_MODE, HOME, PORTFOLIO, chain, market, signals, write_atomic
from .books import LIGHT_SHORTLIST, TUNABLE, memos_path, validate
from .analyst import ANALYST_SYSTEM, LIVE, RISK_CTL, Settings, StockMemo, _memo_prompt, run as llm_select
from .capture import capture
from .evidence import gather
from .fincatch import Client, FinCatchError
from .llm import LLM, LLMError

BOOKS: dict[str, Settings] = {"bigcap": RISK_CTL["v4-bigcap"], "lenses": RISK_CTL["v3"], "news": LIVE}
DEFAULT_BOOKS = ["bigcap", "lenses"]
START_NAV = 100_000.0
START: dict[str, float] = {}
COST: dict[str, float] = {}                  # per-book trading cost in bps (user books; house books use config.json)                 # per-book starting capital (user books)
BASES = {"bigcap": RISK_CTL["v4-bigcap"], "lenses": RISK_CTL["v3"], "screen": LIVE,
         "watchlist": replace(RISK_CTL["v4-bigcap"], universe="watchlist")}


def user_books(spec: dict) -> dict[str, Settings]:
    """Books from FCI_HOME/books.json (the fci app): each starts from one of the three universes and
    overrides the tunable settings. Validation keeps a typo from silently running the defaults."""
    out = {}
    validate(spec.get("books", []))
    for b in spec.get("books", []):
        if not b.get("enabled", True):
            continue
        bid, base = str(b["id"]), BASES.get(b.get("universe", "bigcap"))
        if base is None or not bid.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"book {bid!r}: universe must be one of {', '.join(BASES)} and id alphanumeric")
        over = {k: b[k] for k in TUNABLE if k in b}
        if b.get("research") == "light":            # Light: fewer candidates and half the calls per candidate
            over["light"] = True
            over["shortlist_n"] = min(over.get("shortlist_n", base.shortlist_n), LIGHT_SHORTLIST)
        if "tickers" in over:
            over["tickers"] = tuple(str(t).strip().upper() for t in over["tickers"] if str(t).strip())
        out[bid] = replace(base, version=f"user-{bid}", **over)
        START[bid] = float(b.get("start_nav", START_NAV))
        COST[bid] = float(b.get("cost_bps", 0.0))
    return out


if APP_MODE and (HOME / "books.json").exists():          # the app's books replace the house books
    BOOKS = user_books(json.loads((HOME / "books.json").read_text()))
    DEFAULT_BOOKS = list(BOOKS)
REPORTS = PORTFOLIO / "reports"
# no-LLM exit rule: two or more confirmed, highly relevant, strongly negative company events since the last review
RULE_EXIT = {"type": "company_catalyst", "certainty": "confirmed", "max_sentiment": -0.7, "min_relevance": 0.8, "min_hits": 2,
             # and those must be at least this share of the name's material news: a mega cap has several strongly
             # negative items among dozens of others on most days, which on their own are noise, not a reason to sell
             "min_share": 0.3}
# how readily bad news sells a holding, per index (Config > Advanced): the no-LLM rule's thresholds (RULE_EXIT's
# min_hits / min_share), the AI analyst's conviction needed for an "avoid" to sell, and whether a "neutral" read with
# this many red flags sells too. "normal" is RULE_EXIT and the house behaviour.
EXIT_LEVELS = {
    "cautious": {"min_hits": 1, "min_share": 0.2, "avoid_conviction": 1, "neutral_red_flags": 2},
    "normal": {"min_hits": RULE_EXIT["min_hits"], "min_share": RULE_EXIT["min_share"], "avoid_conviction": 1, "neutral_red_flags": None},
    "patient": {"min_hits": 3, "min_share": 0.45, "avoid_conviction": 4, "neutral_red_flags": None},
}
MATERIAL = {"min_relevance": 0.5, "min_abs_sentiment": 0.5, "certainties": {"confirmed", "projected"}}
# catching up after a gap (the app's fast-forward, see fast_forward): up to FULL_WEIGHT_SESSIONS missed sessions every
# event counts fully; beyond that an event's weight halves every HALF_LIFE sessions of age, and one weighing less
# than MIN_WEIGHT only counts when it is severe (the price has most likely absorbed older news already)
FULL_WEIGHT_SESSIONS, HALF_LIFE, MIN_WEIGHT = 5, 5, 0.25
SEVERE = {"certainty": "confirmed", "max_sentiment": -0.7, "min_relevance": 0.8}
CHAIN_NOTE = """
- supply_chain_news (when present): material events at this company's customers and suppliers since
  the last review. Customer demand changes flow to the company; supplier disruptions, shortages or
  price rises hurt it. Weigh each by how central the link is (link_count) and whether the event is
  specific enough to affect this company's next month."""


def _load(book: Path) -> dict:
    f = book / "paper.json"
    return json.loads(f.read_text()) if f.exists() else {"cash": START.get(book.name, START_NAV), "positions": {},
                                                         "last_run": None}


_PENDING: dict[str, list[str]] = {}     # journal lines per index, written with its state in _save


def _save(book: Path, state: dict) -> None:
    book.mkdir(parents=True, exist_ok=True)
    tmp = book / "paper.json.tmp"                 # write then rename: an interrupted save never leaves a torn file
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(book / "paper.json")
    if lines := _PENDING.pop(str(book), []):
        with (book / "journal.jsonl").open("a") as f:
            f.writelines(lines)


def _journal(book: Path, day, kind: str, **data) -> None:
    """Queued until _save: an index's activity and its state land together or not at all."""
    _PENDING.setdefault(str(book), []).append(json.dumps({"date": str(day.date()), "kind": kind, **data}) + "\n")


def _nav(state: dict, prices: pd.Series) -> float:
    return state["cash"] + sum(sh * prices[t] for t, sh in state["positions"].items())


def _cost(book: Path, cfg: dict) -> float:
    """Trading cost in bps for this book: the owner's setting for app books, config.json for the house books."""
    return COST.get(book.name, cfg["portfolio"]["cost_bps"])


def _trade_to(state: dict, weights: pd.Series, prices: pd.Series, cost_bps: float) -> float:
    """Rebalance paper positions to target weights at `prices`; returns turnover."""
    nav = _nav(state, prices)
    if weights.sum() > 1:                        # never borrow: a rounding overshoot is scaled back
        weights = weights / weights.sum()
    cur = pd.Series({t: sh * prices[t] / nav for t, sh in state["positions"].items()}, dtype=float)
    turnover = weights.subtract(cur, fill_value=0).abs().sum()
    nav_after = nav * (1 - turnover * cost_bps / 1e4)
    state["positions"] = {t: nav_after * w / prices[t] for t, w in weights.items() if w > 0}
    state["cash"] = nav_after * (1 - weights.sum())
    return float(turnover)


def _material(events: list[dict], ticker: str) -> list[dict]:
    out = []
    for e in events:
        imp = next((x for x in e.get("companies", []) if x.get("ticker") == ticker), {})
        s, r = (imp.get("sentiment") or {}).get("score"), imp.get("relevance") or 0
        if (e.get("certainty") in MATERIAL["certainties"] and r >= MATERIAL["min_relevance"]
                and s is not None and abs(s) >= MATERIAL["min_abs_sentiment"]):
            out.append({"id": e["event_id"], "date": (e.get("published_at") or "")[:10], "certainty": e.get("certainty"),
                        "type": e.get("event_type"),
                        "sentiment": s, "relevance": r, "summary": e.get("summary", "")[:200]})
    return out


def _prices(tickers, day: pd.Timestamp, refresh: bool = False) -> pd.DataFrame:
    """Closes up to `day`. Any ticker whose cached history stops before the latest cached session is
    re-downloaded first: the cache only fetches tickers it lacks, so names that were not refreshed by the
    run's first call (shadow books, sector ETFs, replacement candidates) would otherwise be forward-filled
    from a stale close and traded or marked at the wrong price."""
    end = (max(day, pd.Timestamp.today()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = sorted(set(tickers))
    px = market.prices_volumes(tickers, market.HISTORY_START, end, refresh=refresh)[0]
    upto = px.loc[:day]
    lagging = [t for t in px.columns if upto[t].last_valid_index() is None or upto[t].last_valid_index() < upto.index[-1]]
    if lagging:
        market.prices_volumes(lagging, market.HISTORY_START, end, refresh=True)
        px = market.prices_volumes(tickers, market.HISTORY_START, end)[0]
    return px.ffill()


class Reviewer:
    """New FinCatch events and supply-chain news per holding since `since`, re-analysed once per name per day."""

    def __init__(self, fc: Client, held: list[str], since: pd.Timestamp, day: pd.Timestamp, px: pd.DataFrame,
                 chain_held: list[str] | None = None):
        """chain_held: the holdings whose customers' and suppliers' news is watched (Full research depth only)."""
        self.fc, self.since, self.day, self.px = fc, since, day, px
        try:
            self.llm = LLM()
        except LLMError:                  # no LLM: hard-exit event types decide alone (see _review)
            self.llm = None
        self.until = (day + pd.Timedelta(days=1)).tz_localize("UTC").isoformat()
        self.sessions = px.index[(px.index > since.tz_localize(None)) & (px.index <= day)]
        self.decay = len(self.sessions) > FULL_WEIGHT_SESSIONS      # a long gap: older news counts for less
        self.full = set(held if chain_held is None else chain_held)
        self.chain, self.problems = chain.watch(fc, sorted(self.full), since, day) if self.full else ({}, [])
        self.chain = {t: self._weigh(hs) for t, hs in self.chain.items()}
        self.cache: dict[str, dict | None] = {}

    def _weigh(self, hits: list[dict]) -> list[dict]:
        """Tag each hit with its weight (1 inside a short window; halving every HALF_LIFE sessions of age in a long
        one) and drop light ones unless severe."""
        out = []
        for h in hits:
            age = int((self.sessions > pd.Timestamp(h["date"])).sum()) if h.get("date") and self.decay else 0
            w = 0.5 ** (age / HALF_LIFE)
            severe = (h.get("certainty", SEVERE["certainty"]) == SEVERE["certainty"] and h["sentiment"] <= SEVERE["max_sentiment"]
                      and h["relevance"] >= SEVERE["min_relevance"])
            if w >= MIN_WEIGHT or severe:
                out.append({**h, "weight": round(w, 2)})
        return out

    def review(self, t: str) -> dict | None:
        """None when nothing material happened (or the fetch failed); else hits, chain news and the new memo."""
        if t not in self.cache:
            self.cache[t] = self._review(t)
        return self.cache[t]

    def _review(self, t: str) -> dict | None:
        try:
            ev = self.fc.events(t, self.since.isoformat(), self.until, limit=100)
        except FinCatchError as e:
            self.problems.append(f"{t}: event fetch failed ({e})")
            return None
        hits, ch = self._weigh(_material(ev.get("data", []), t)), self.chain.get(t, [])
        bad_chain = [h for h in ch if h["effect"] < 0]
        out = {"hits": hits, "chain": ch, "bad_chain": bad_chain, "memo": None}
        if not any(h["sentiment"] < 0 for h in hits) and not bad_chain:
            return out if ch else None          # good news at customers: worth logging, not a reason to trade
        if self.llm is None:              # rule-based (no LLM configured), see RULE_EXIT
            r = RULE_EXIT
            bad = [h for h in hits if h.get("type") == r["type"] and h["certainty"] == r["certainty"]
                   and h["sentiment"] <= r["max_sentiment"] and h["relevance"] >= r["min_relevance"]]
            bad_w, all_w = sum(h["weight"] for h in bad), sum(h["weight"] for h in hits) or 1
            low = EXIT_LEVELS["cautious"]          # each index applies its own bar in _review_book
            if bad_w >= low["min_hits"] and bad_w / all_w >= low["min_share"]:   # weights are 1 unless the gap is long
                out["memo"] = StockMemo(ticker=t, stance="avoid", conviction=4, evidence_quality="medium",
                                        thesis=f"{len(bad)} confirmed, strongly negative company events since the last review.",
                                        drivers=[], risks=[], red_flags=[h["summary"] for h in bad[:2]],
                                        cited_event_ids=[str(h["id"]) for h in bad[:3]])
                out["rule"] = {"bad_w": bad_w, "share": bad_w / all_w}
                return out
            return out if ch else None
        pack = gather(t, self.day, self.px, self.fc, refresh=True, light=t not in self.full)
        if ch:
            pack = {**pack, "supply_chain_news": ch[:8]}
        try:
            out["memo"], _ = self.llm.generate_json(_memo_prompt(pack, {"sector": "", "rank": 0, "score": 0.0}),
                                                    StockMemo, ANALYST_SYSTEM + (CHAIN_NOTE if ch else ""))
        except LLMError as e:
            self.problems.append(f"{t}: re-analysis failed ({e}); holding")
            return None
        return out


# FinCatch budget (the app): rebuilds that don't fit today's remaining allowance wait for the next update, so a small
# plan (Starter: 100 calls a day) rebuilds one index a day instead of running out halfway through two
REUSE_DAYS = 3            # a rebuild resumed on a later day reuses research packs up to this many days old
REVIEW_CALLS = {False: 8, True: 1}        # calls a holding's daily review takes: Full (with partner news) / Light
MAX_DEFERRALS = 3         # after this many waits a rebuild runs anyway (and resumes on later days if it runs out)


def _rebuild_calls(s: Settings, state: dict, llm: bool) -> int:
    """FinCatch calls a rebuild needs: research for each candidate (only with an AI analyst) plus the screen."""
    per = len(s.tickers) if s.universe == "watchlist" else s.shortlist_n + len(state.get("positions", {})) // 2
    return (per * (2 if s.light else 4) if llm else 0) + 15


def _allowance(fc: Client) -> tuple[int, int] | None:
    """(calls left today, the plan's daily allowance), from the free usage check; None when unknown."""
    try:
        u = fc.usage().get("data") or {}
        return int(u["today"]["remaining"]), int(u["limits"]["per_day"])
    except Exception:  # noqa: BLE001 — no usage figures: run as before
        return None


def _fit_budget(fc: Client, rebuild: dict, books: list[str], states: dict) -> dict[str, dict]:
    """The rebuilds to put off until the next update, with why: today's remaining FinCatch calls, after the daily
    reviews, can't cover them. Manual rebuilds go first, then settings changes, then scheduled ones."""
    a = _allowance(fc)
    if a is None:
        return {}
    left, per_day = a
    try:
        LLM()
        llm = True
    except LLMError:
        llm = False
    left -= sum(len(states[b]["positions"]) * REVIEW_CALLS[BOOKS[b].light] for b in books if b not in rebuild)
    order = sorted(rebuild, key=lambda b: {"manual": 0, "settings": 1}.get(rebuild[b], 2))
    out = {}
    for b in order:
        need = _rebuild_calls(BOOKS[b], states[b], llm)
        # one that can never fit a day (or has waited enough) runs anyway and resumes on later days
        if need <= left or need > per_day * 0.9 or states[b].get("deferred", 0) >= MAX_DEFERRALS:
            left -= need
            states[b].pop("deferred", None)
        else:
            out[b] = {"reason": rebuild[b], "need": need, "left": max(0, left)}
            states[b]["deferred"] = states[b].get("deferred", 0) + 1
            left -= len(states[b]["positions"]) * REVIEW_CALLS[BOOKS[b].light]    # reviewed instead
    return out


def run(cfg: dict, day: pd.Timestamp | None = None, books: list[str] | None = None, force: set[str] = frozenset()) -> str:
    """force: indices to rebuild on this day whatever their schedule (the app's Rebalance now)."""
    from .progress import report
    fc = Client()
    report("Checking FinCatch")
    health = fc._req("GET", "/health")
    lines = [f"FinCatch events fresh as of {health.get('events_fresh_as_of')}"]
    books = books or DEFAULT_BOOKS
    if unknown := [b for b in books if b not in BOOKS]:
        raise SystemExit(f"unknown book(s) {', '.join(unknown)}; available: {', '.join(BOOKS)}")
    states = {b: _load(PORTFOLIO / b) for b in books}
    held_all = sorted({t for s in states.values() for t in s["positions"]})
    report("Updating prices")
    px = _prices(held_all + list(cfg["benchmarks"]) + ["SPY"], day or pd.Timestamp.today(), refresh=True)
    day = day or px.index[-1]
    prices = px.loc[:day].iloc[-1]
    # an index already updated for this day is left alone (a run stopped partway through a day resumes cleanly),
    # unless its settings changed since it was built: then it is rebuilt on this day's close
    books = [b for b in books if not (states[b].get("last_run") and pd.Timestamp(states[b]["last_run"]) >= day)
             or _spec_changed(states[b], BOOKS[b]) or b in force]
    if not books:
        return f"# FinCatch index daily — {day.date()}\n\n- already up to date\n"
    signal_month = (pd.Period(day, "M") - 1).strftime("%Y-%m")
    # rebuild on a new month, or as soon as the owner changed what the index picks or how it sizes
    rebuild = {b: BOOKS[b].rebalance for b in books if _due(states[b], BOOKS[b], day, signal_month)}
    rebuild |= {b: "settings" for b in books if b not in rebuild and _spec_changed(states[b], BOOKS[b])}
    rebuild |= {b: "manual" for b in books if b not in rebuild and b in force}
    deferred = _fit_budget(fc, rebuild, books, states) if APP_MODE and rebuild else {}
    for b in deferred:
        rebuild.pop(b)

    reviewing = [b for b in books if b not in rebuild]
    reviewer = None
    if reviewing:
        last = min(states[b].get("last_review") or states[b]["last_run"] for b in reviewing)
        since = pd.Timestamp(last).tz_localize("UTC")
        held = sorted({t for b in reviewing for t in states[b]["positions"]})
        chain_held = sorted({t for b in reviewing if not BOOKS[b].light for t in states[b]["positions"]})
        if APP_MODE and chain_held and (a := _allowance(fc)) is not None:
            # customer and supplier news costs ~8 calls a holding; when today's allowance can't cover it, check only
            # the holdings' own news (1 call each) rather than run out halfway through the review
            if a[0] < len(held) * REVIEW_CALLS[True] + len(chain_held) * (REVIEW_CALLS[False] - 1):
                lines.append(f"customer and supplier news skipped today: {a[0]} FinCatch calls left, not enough for it")
                chain_held = []
        reviewer = Reviewer(fc, held, since, day, px, chain_held=chain_held)

    from .progress import stop_requested
    for b in books:
        if stop_requested():                    # between indices only: each one is saved whole or not at all
            lines.append("stopped on request before the remaining indices")
            break
        book, state, s = PORTFOLIO / b, states[b], BOOKS[b]
        lines.append(f"**{b}** ({s.version})")
        if b in rebuild:
            report(f"Building {b}: " + {"settings": "rebalancing for new settings", "manual": "rebalancing now"}.get(
                rebuild[b], f"{rebuild[b]} rebalance"))
            lines += _rebalance(book, state, s, signal_month, day, cfg, fc, reason=rebuild[b])
        else:
            lines += _review_book(book, state, reviewer, day, cfg, s)
            if b in deferred:                   # its rebuild waits for the next update (see _fit_budget)
                d = deferred[b]
                _journal(book, day, "deferred", reason=d["reason"], need=d["need"], left=d["left"])
                lines.append(f"{d['reason']} rebalance moved to the next update: it needs about {d['need']} FinCatch "
                             f"calls and {d['left']} are left today")
        shadows = state.get("shadows", {})
        p = _prices(list(state["positions"]) + [t for sh in shadows.values() for t in sh["positions"]]
                    + list(cfg["benchmarks"]), day).loc[:day].iloc[-1]
        if APP_MODE and (b in rebuild or not state.get("benchmark")):    # the index's own second benchmark
            state["benchmark"] = _pick_benchmark(state, s, p, day)
            lines.append(f"compared with {state['benchmark']['ticker']} ({state['benchmark']['method']}): "
                         f"{state['benchmark']['reason']}")
        if (bm := (state.get("benchmark") or {}).get("ticker")) and bm not in p.index:
            p = pd.concat([p, _prices([bm], day).loc[:day].iloc[-1][[bm]]])   # full history, cached for the chart
        nav = _nav(state, p)
        _append_nav(book, _nav_row(state, p, day, cfg))
        state["marks"] = {t: round(float(p[t]), 4) for t in state["positions"] if pd.notna(p.get(t))}   # for the app
        try:                                    # company names for the app's holdings list (cached monthly)
            market.company_info(list(state["positions"]))
        except Exception as e:  # noqa: BLE001 — names are cosmetic; never fail a run over them
            lines.append(f"company names not refreshed ({e})")
        state["last_run"] = state["last_review"] = str(day.date())
        _save(book, state)
        lines.append(f"NAV {nav:,.0f} · {len(state['positions'])} names · cash {state['cash'] / nav:.1%}")
    if reviewer and reviewer.problems:
        lines += ["**problems**", *reviewer.problems]

    report = f"# FinCatch index daily — {day.date()}\n\n" + "\n".join(l if l.startswith("**") else f"- {l}" for l in lines) + "\n"
    REPORTS.mkdir(parents=True, exist_ok=True)
    name = str(day.date()) + ("" if set(books) == set(BOOKS) else "-" + "-".join(books))   # a subset never overwrites
    (REPORTS / f"{name}.md").write_text(report)
    if not APP_MODE:                          # the app reads the books directly; the site export needs the backtest
        from .export import write
        write()                               # refresh the frontend's data files
    return report


def pending_sessions(books: list[str] | None = None, max_sessions: int = 30) -> list[pd.Timestamp]:
    """Completed US sessions not yet run by every book, oldest first. A session counts as complete 20 minutes
    after the 4pm New York close, so a run during market hours never marks or trades on intraday prices.
    A book that has never run starts at the latest completed session."""
    now = pd.Timestamp.now(tz="America/New_York")
    cutoff = now.normalize() if now.time() >= pd.Timestamp("16:20").time() else now.normalize() - pd.Timedelta(days=1)
    cutoff = cutoff.tz_localize(None)
    spy = _prices(["SPY"], cutoff, refresh=True)["SPY"].dropna()
    sessions = [d for d in spy.index if d <= cutoff]
    runs = [_load(PORTFOLIO / b).get("last_run") for b in (books or DEFAULT_BOOKS)]
    if not sessions or not runs:                     # no completed session, or no active book to run
        return []
    if any(r is None for r in runs):
        last = min((pd.Timestamp(r) for r in runs if r), default=sessions[-1] - pd.Timedelta(days=1))
        last = min(last, sessions[-1] - pd.Timedelta(days=1))
    else:
        last = min(pd.Timestamp(r) for r in runs)
    return [d for d in sessions if d > last][-max_sessions:]


# the settings that decide what an index holds and how much; changing any of them rebuilds it at the next update
SPEC = ("universe", "target_n", "shortlist_n", "max_weight", "min_weight", "max_sector_weight", "risk_controlled",
        "instructions", "tickers", "hold_buffer", "beta_low", "beta_high", "semis_cap", "min_position", "cash_buffer",
        "turnover_cost")


def _due(state: dict, s: Settings, day, signal_month: str) -> bool:
    """A scheduled rebuild: monthly on each new FinCatch signal month (the house books' rule); weekly or quarterly
    on the first session of a new week or quarter since the last build."""
    built = state.get("built_on") or (state.get("ranking") or {}).get("as_of")
    if s.rebalance == "monthly" or not state.get("positions") or not built:
        return state.get("signal_month") != signal_month
    f = {"weekly": "W", "quarterly": "Q"}[s.rebalance]
    return pd.Period(day, f) != pd.Period(pd.Timestamp(built), f)


def _spec(s: Settings) -> dict:
    """Tickers keep the owner's order: with no LLM that order is the ranking."""
    return {k: (list(v) if isinstance(v, (tuple, list)) else v) for k in SPEC if (v := getattr(s, k, None)) is not None}


def _llm_ranks() -> bool:
    try:
        LLM()
        return True
    except LLMError:
        return False


def _same_spec(old: dict, new: dict) -> bool:
    """Settings added to SPEC later are adopted, not treated as a change (that would rebuild every index).
    Watchlist order only matters when there is no LLM to rank the names."""
    ordered = not _llm_ranks()
    for k, v in new.items():
        if k not in old:
            continue
        a = old[k]
        if k == "tickers" and not ordered:
            a, v = sorted(a), sorted(v)
        if a != v:
            return False
    return True


def _spec_changed(state: dict, s: Settings) -> bool:
    """True when the index was built under different settings. Books built before this was recorded adopt the
    current settings, except a watchlist index holding names outside the list (its universe was changed)."""
    if not state.get("positions"):
        return False
    if "spec" not in state:
        off_list = s.universe == "watchlist" and not set(state["positions"]) <= set(s.tickers)
        if not off_list:
            state["spec"] = _spec(s)
        return off_list
    return not _same_spec(state["spec"], _spec(s))


def _rebalance(book: Path, state: dict, s: Settings, signal_month: str, day, cfg, fc, reason: str = "monthly") -> list[str]:
    lines = []
    if signal_month not in signals.months():
        capture(signal_month, cfg, client=fc)
        lines.append(f"captured FinCatch signal for {signal_month}")
    held = list(state["positions"])
    prices = _prices(held + ["SPY"], day).loc[:day].iloc[-1]
    nav0 = _nav(state, prices) if held else 0
    prev = pd.Series({k: sh * prices[k] / nav0 for k, sh in state["positions"].items()}) if held else None
    live_ic = _live_ic(state, day)               # how last month's ranking did, before it is replaced
    out = book / "decisions" / str(day.date())
    r = llm_select(signal_month, cfg, s, incumbents=held, asof=day, out=out, prev_weights=prev, reuse_days=REUSE_DAYS)
    state["memos"] = str((out / "memos.json").relative_to(PORTFOLIO))   # relative: the books move (CI, app folder)
    w = pd.Series(r["weights"], dtype=float)
    pool = list(r["sources"] or r["shortlist"])
    sector_of = market.sectors(sorted(set(w.index) | set(pool)))
    shadow_held = [t for sh in state.get("shadows", {}).values() for t in sh["positions"]]
    px = _prices(list(w.index) + held + pool + shadow_held + list(market.SECTOR_ETF.values()) + ["SPY"], day)
    prices = px.loc[:day].iloc[-1]
    turnover = _trade_to(state, w, prices, _cost(book, cfg))
    # live checks: the same month's candidates with no LLM, and the same sector bets with no stock picking
    pool = [t for t in pool if pd.notna(prices.get(t))]
    shadows = state.setdefault("shadows", {k: {"cash": START.get(book.name, START_NAV), "positions": {}}
                                          for k in ("pool", "twin")})
    _trade_to(shadows["pool"], pd.Series(1 / len(pool), index=pool), prices, _cost(book, cfg))
    _trade_to(shadows["twin"], market.sector_twin(w, sector_of), prices, _cost(book, cfg))
    hist = px.loc[:day].pct_change().tail(120)
    state["beta"] = round(float((hist[w.index].fillna(0) @ w).cov(hist["SPY"]) / hist["SPY"].var()), 3)
    state["signal_month"], state["spec"], state["built_on"] = signal_month, _spec(s), str(day.date())
    state["ranking"] = {"as_of": str(day.date()), "avg_rank": (r.get("committee") or {}).get("avg_rank")}
    _journal(book, day, "rebalance", reason=reason, signal_month=signal_month, weights=r["weights"], turnover=round(turnover, 3),
             fixes=r["guardrail_fixes"], trades=r.get("trades", []), beta=state["beta"],
             **({"live_ic": live_ic} if live_ic else {}))
    return lines + [f"{'rebalance for new settings' if reason == 'settings' else f'{reason} rebalance'} on {signal_month} signal: {len(w)} names, turnover {turnover:.0%}, "
                    f"beta {state['beta']:.2f}"] + ([f"previous ranking's IC {live_ic['ic']:+.2f} over "
                                                     f"{live_ic['n']} names"] if live_ic else []) \
        + [f for f in r["guardrail_fixes"] if f.startswith("WARNING")]


def _live_ic(state: dict, day) -> dict | None:
    """Spearman correlation between last rebalance's committee ranking and each name's return since,
    minus beta x SPY (the same test as the backtest's ranking IC, on live data)."""
    rk = state.get("ranking") or {}
    if not rk.get("avg_rank"):
        return None
    a = pd.Timestamp(rk["as_of"])
    if (day - a).days < 7:                       # no meaningful return window yet (e.g. rebuilt the same day)
        return None
    names = list(rk["avg_rank"])
    px = _prices(names + ["SPY"], day).loc[:day]
    hist = px.loc[:a].pct_change().tail(120)
    spy = px["SPY"].iloc[-1] / px.loc[:a, "SPY"].iloc[-1] - 1
    res = {t: px[t].iloc[-1] / px.loc[:a, t].iloc[-1] - 1 - hist[t].cov(hist["SPY"]) / hist["SPY"].var() * spy
           for t in names if t in px and pd.notna(px.loc[:a, t].iloc[-1]) and pd.notna(px[t].iloc[-1])}
    both = pd.concat([-pd.Series(rk["avg_rank"], dtype=float), pd.Series(res, dtype=float)], axis=1).dropna()
    if len(both) < 8:
        return None
    ic = both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman")
    if pd.isna(ic):
        return None
    return {"from": rk["as_of"], "to": str(day.date()), "n": len(both),
            "ic": round(float(ic), 3)}


def _nav_row(state: dict, p: pd.Series, day, cfg: dict) -> dict:
    bm = (state.get("benchmark") or {}).get("ticker")
    marks = list(cfg["benchmarks"]) + ([bm] if bm and bm not in cfg["benchmarks"] else [])
    return {"date": str(day.date()), "nav": round(_nav(state, p), 2),
            **{f"{k}_nav": round(_nav(sh, p), 2) for k, sh in state.get("shadows", {}).items()},
            "beta": state.get("beta"), **{x: round(float(p[x]), 2) for x in marks if pd.notna(p.get(x))}}


def _pick_benchmark(state: dict, s: Settings, p: pd.Series, day) -> dict:
    """The second benchmark for this index (fcsl.benchmarks): the AI analyst picks from a fixed list when one is
    configured, a sector rule otherwise."""
    from . import benchmarks
    w = {t: q * float(p[t]) for t, q in state.get("positions", {}).items() if pd.notna(p.get(t))}
    sector_of = market.sectors(list(w))
    try:
        llm = LLM()
    except LLMError:
        llm = None
    about = {"bigcap": "the largest US companies", "lenses": "companies in focus in FinCatch's news lenses",
             "screen": "companies with the strongest FinCatch event sentiment", "watchlist": "the owner's own watchlist"}
    desc = f"{about.get(s.universe, s.universe)}; holds up to {s.target_n} names" + (
        f"; the owner's instructions: {s.instructions}" if s.instructions else "")
    return {**benchmarks.choose(w, sector_of, desc, llm), "as_of": str(day.date())}


def changed_books(books: list[str] | None = None) -> dict[str, pd.Timestamp]:
    """Up-to-date indices whose settings changed since they were built, with the session to rebuild them on."""
    out = {}
    for b in books or DEFAULT_BOOKS:
        st = _load(PORTFOLIO / b)
        if st.get("last_run") and _spec_changed(st, BOOKS[b]):
            out[b] = pd.Timestamp(st["last_run"])
    return out


def last_session(book: str) -> pd.Timestamp:
    """The session an up-to-date index was last run on (where Rebalance now rebuilds it)."""
    return pd.Timestamp(_load(PORTFOLIO / book)["last_run"])


def fast_forward(cfg: dict, days: list[pd.Timestamp], books: list[str] | None = None, force: set[str] = frozenset()) -> str:
    """The app's catch-up after a gap: mark every missed session to market with the holdings unchanged (prices only,
    seconds), then one ordinary run on the latest session whose review covers all news since the last review, with
    older news weighed down when the gap is long (see Reviewer._weigh). Exits and any monthly rebalance land on that
    day, which is when the index actually acts; the alternative, replaying each day, re-checks every holding per day."""
    from .progress import report, stop_requested
    books = books or DEFAULT_BOOKS
    *mark, today = days
    report(f"Catching up {len(days)} trading days", 1, 2, level="session")
    states = {b: _load(PORTFOLIO / b) for b in books}
    tickers = {t for s in states.values() for t in s["positions"]}
    tickers |= {t for s in states.values() for sh in s.get("shadows", {}).values() for t in sh["positions"]}
    tickers |= {s["benchmark"]["ticker"] for s in states.values() if (s.get("benchmark") or {}).get("ticker")}
    report("Updating prices")
    px = _prices(sorted(tickers) + list(cfg["benchmarks"]) + ["SPY"], today, refresh=True)
    for k, b in enumerate(books, 1):
        report("Marking to market", k, len(books))
        book, state = PORTFOLIO / b, states[b]
        if not state.get("last_run"):                  # never run: the run below builds it
            continue
        since = state.get("last_review") or state["last_run"]
        todo = [d for d in mark if d > pd.Timestamp(state["last_run"])]
        for d in todo:
            _append_nav(book, _nav_row(state, px.loc[:d].iloc[-1], d, cfg))
        if todo:
            state["last_review"], state["last_run"] = since, str(todo[-1].date())
            _journal(book, today, "catch_up", sessions=len(todo) + 1, since=since, through=str(today.date()),
                     weighted=len(todo) + 1 > FULL_WEIGHT_SESSIONS)
            _save(book, state)
    if stop_requested():
        report("Stopped", 1, 2, level="session")
        return f"stopped on request: marked to market through {mark[-1].date() if mark else today.date()}, not reviewed"
    report(f"Trading day {today.date()}", 2, 2, level="session")
    return run(cfg, today, books, force)


def _append_nav(book: Path, row: dict) -> None:
    """Append one day; the file is rewritten when the columns change (e.g. live checks added)."""
    f = book / "nav.csv"
    df = pd.read_csv(f) if f.exists() else pd.DataFrame()
    df = pd.concat([df[df.date.astype(str) != row["date"]] if len(df) else df, pd.DataFrame([row])], ignore_index=True)
    write_atomic(f, frame=df, fmt="csv")


def _sells(memo, rule: dict | None, level: str) -> bool:
    """Whether a review sells this holding for an index with this selling bar (EXIT_LEVELS)."""
    lv = EXIT_LEVELS.get(level, EXIT_LEVELS["normal"])
    if rule is not None:                        # no LLM: the rule's figures against this index's thresholds
        return rule["bad_w"] >= lv["min_hits"] and rule["share"] >= lv["min_share"]
    if memo.stance == "avoid":
        return memo.conviction >= lv["avoid_conviction"]
    return lv["neutral_red_flags"] is not None and memo.stance == "neutral" and len(memo.red_flags or []) >= lv["neutral_red_flags"]


def _review_book(book: Path, state: dict, reviewer: Reviewer, day, cfg, s: Settings = Settings()) -> list[str]:
    from .progress import report
    lines, exits = [], {}
    held = list(state["positions"])
    for k, t in enumerate(held, 1):
        report(f"Reviewing {book.name}: new events", k, len(held))
        r = reviewer.review(t)
        if r is None:
            continue
        hits, ch, bad_chain, memo = r["hits"], r["chain"], r["bad_chain"], r["memo"]
        if memo is not None and not _sells(memo, r.get("rule"), s.exit_sensitivity):
            if memo.stance == "avoid":          # below this index's selling bar: held, and recorded as such
                memo = memo.model_copy(update={"stance": "neutral", "thesis": memo.thesis + " Below this portfolio's "
                                              "selling bar (Advanced: selling on bad news), so it is held."})
        elif memo is not None and memo.stance != "avoid":   # a cautious index also sells a neutral read with red flags
            memo = memo.model_copy(update={"stance": "avoid", "thesis": memo.thesis + " This portfolio sells on red flags "
                                          "alone (Advanced: selling on bad news is Cautious)."})
        if memo is None:
            _journal(book, day, "chain_watch", ticker=t, chain=ch[:5])
            lines.append(f"{t}: positive news at {', '.join(sorted({h['partner'] for h in ch}))} (logged)")
            continue
        _journal(book, day, "review", ticker=t, stance=memo.stance, conviction=memo.conviction,
                 triggers=hits[:5], chain=ch[:5], thesis=memo.thesis)
        why = " + ".join(x for x in [f"{len(hits)} own" if hits else "",
                                      f"{len(bad_chain)} at {', '.join(sorted({h['partner'] for h in bad_chain}))}"
                                      if bad_chain else ""] if x)
        lines.append(f"{t}: material events ({why}) -> stance {memo.stance} ({memo.conviction})")
        if memo.stance == "avoid":
            flag = memo.red_flags[0] if memo.red_flags else memo.thesis
            src = (f"New FinCatch events ({len(hits)} material)" if any(h["sentiment"] < 0 for h in hits) else
                   f"Supply-chain news at {bad_chain[0]['partner']} ({bad_chain[0]['role']}): "
                   f"{bad_chain[0]['summary'][:120]}")
            exits[t] = f"{src}; the analyst turned negative: {flag}"
    if exits:
        lines += _replace(book, state, exits, day, cfg, s)
    return lines


def _replace(book: Path, state: dict, exits: dict[str, str], day, cfg, s: Settings = Settings()) -> list[str]:
    """Sell exits; fund the best unheld names from this month's decision (committee rank when there is one,
    else 'overweight' memos by conviction), under the index's own name and sector caps. With no LLM every memo
    is neutral and the rank is the universe's own order, so the next-ranked candidate replaces."""
    from .analyst import fit_weights, group_caps
    memos_f = memos_path(state)
    memos = json.loads(memos_f.read_text())
    dec_f = memos_f.parent / "decision.json"
    dec = json.loads(dec_f.read_text()) if dec_f.exists() else {}
    avg_rank = (dec.get("committee") or {}).get("avg_rank") or {}
    ranked_only = dec_f.exists() and dec.get("llm") is None and bool(avg_rank)    # no-LLM build
    px = _prices(list(memos) + list(state["positions"]) + ["SPY"], day)
    prices = px.loc[:day].iloc[-1]
    nav = _nav(state, prices)
    w = pd.Series({t: sh * prices[t] / nav for t, sh in state["positions"].items()}, dtype=float)
    freed = w[list(exits)].sum()
    w = w.drop(list(exits))
    # a name sold on a daily review stays out until the next monthly rebalance: its memo in this month's
    # decision predates the re-analysis that turned it negative
    since = memos_f.parent.name                     # decisions/<rebalance date>/
    jf = book / "journal.jsonl"
    sold = {t for l in (jf.read_text().splitlines() if jf.exists() else []) if l.strip()
            for j in [json.loads(l)] if j.get("kind") == "exit" and j.get("date", "") >= since for t in j.get("exits", [])}
    if s.universe == "watchlist":
        memos = {t: m for t, m in memos.items() if t in set(s.tickers) or t in w.index or t in exits}
    pool = [m for t, m in memos.items() if (m["stance"] == "overweight" or ranked_only and m["stance"] != "avoid")
            and t not in w.index
            and t not in exits and t not in sold and t in px.columns]
    pool.sort(key=lambda m: avg_rank.get(m["ticker"], 1e9) if avg_rank else -m["conviction"])
    picks = [m["ticker"] for m in pool[:len(exits)]]
    for t in picks:
        w[t] = freed / len(picks)
    w = fit_weights(w, s, [], group_caps(market.sectors(list(w.index)), s)).clip(lower=0)
    if w.sum() > 1:
        w = w / w.sum()
    _trade_to(state, w, prices, _cost(book, cfg))
    if "twin" in state.get("shadows", {}):
        etf_px = _prices(list(market.SECTOR_ETF.values()) + ["SPY"], day).loc[:day].iloc[-1]
        twin = market.sector_twin(w, market.sectors(list(w.index)))
        _trade_to(state["shadows"]["twin"], twin, etf_px, _cost(book, cfg))
    how = ("rank {r:.0f} in the universe's order" if ranked_only else
           "committee rank {r:.1f}" if avg_rank else "conviction {c}/5")
    trades = [{"ticker": t, "action": "SELL", "reason": r} for t, r in exits.items()] + \
             [{"ticker": t, "action": "BUY", "reason": f"Replacement from this month's candidates ({'' if ranked_only else 'overweight, '}"
               f"{how.format(r=avg_rank.get(t, 0), c=memos[t]['conviction'])}): {memos[t]['thesis'].split('. ')[0]}."}
              for t in picks]
    _journal(book, day, "exit", exits=list(exits), replacements=picks, trades=trades)
    return [f"exited {', '.join(exits)}; replaced with {', '.join(picks) or 'cash'}"]  # reasons in the journal
