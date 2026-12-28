"""Local web app for `fci ui`: settings, index builder, runs, and each index's holdings and reasoning.

Binds to 127.0.0.1 only. Requests must name this server as Host (blocks DNS rebinding) and POSTs must be
JSON from this origin (blocks other web pages from driving it). Keys are written to FCI_HOME/.env and
never sent back to the browser: the page only learns whether each one is set.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import csv
from datetime import date
import re

from .. import DATA, HOME, OUTPUT, PORTFOLIO, SEED, links
from ..books import backtest_estimate, backtest_inputs, memos_path, validate
from .cli import KEYS, _child_env, engine_cmd, read_env, write_env

STATIC = Path(__file__).resolve().parent / "static"
LOGO = SEED / "web" / "logo.png"
# read once at start: `brew upgrade` deletes the old version's files under a running app
PAGE = (STATIC / "index.html").read_bytes()
LOGO_BYTES = LOGO.read_bytes() if LOGO.exists() else None


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("fincatch-index")
    except Exception:  # noqa: BLE001
        return "dev"


VERSION = _version()
JOB_LOG = HOME / "logs" / "app-job.log"
STOP_FILE = HOME / "logs" / "stop-request"        # see fcsl/progress.stop_requested
TIMINGS = HOME / "logs" / "run-times.jsonl"       # how long finished runs took, for the app's time estimates


def _run_kind(action: str, text: str) -> str:
    """build (an index rebuilt), backtest, or review (updates that only checked holdings)."""
    if action == "simulate":
        return "backtest"
    return "build" if action == "rebalance" or "\"label\": \"Building " in text else "review"


def timings() -> dict:
    """Median seconds of the last 5 finished runs of each kind, per index and overall."""
    rows = []
    if TIMINGS.exists():
        for line in TIMINGS.read_text().splitlines()[-300:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None         # noqa: E731
    out = {}
    for kind in ("build", "backtest", "review"):
        mine = [r for r in rows if r.get("kind") == kind]
        out[kind] = {"all": med([r["seconds"] for r in mine[-5:]]),
                     "by_book": {b: med([r["seconds"] for r in mine if r.get("book") == b][-5:])
                                 for b in {r.get("book") for r in mine if r.get("book")}}}
    return out
ACTIONS = {"daily": ["daily", "--catch-up"], "usage": ["usage"], "simulate": ["simulate"],
           "rebalance": ["daily", "--catch-up", "--rebalance"]}      # Rebalance now: catch up, then rebuild one index


def _signame(code: int) -> str:
    try:
        return signal.Signals(-code).name
    except ValueError:
        return f"signal {-code}"


class Job:
    """One background run at a time (a daily run trades the books; two at once would race)."""
    lock = threading.Lock()
    proc: subprocess.Popen | None = None
    action: str | None = None
    started: float | None = None
    code: int | None = None
    stopping = False
    book: str | None = None                       # the one index this run is for (None: every active index)
    killed = False                                # ended by Stop now, not by a failure
    timed = False                                 # this run's duration already recorded

    @classmethod
    def stop(cls) -> None:
        """Ask the run to stop at its next safe point (after the index it is on)."""
        if cls.proc and cls.proc.poll() is None:
            STOP_FILE.touch()
            cls.stopping = True

    @classmethod
    def stop_now(cls) -> None:
        """End the run at once. Each index's state is saved whole or not at all and caches are written by rename
        (see fcsl.write_atomic), so the index it was on stays as of its last update and the next update redoes it."""
        with cls.lock:
            if cls.proc and cls.proc.poll() is None:
                cls.stopping = cls.killed = True
                cls.proc.terminate()

    @classmethod
    def start(cls, action: str, book: str | None = None) -> str | None:
        args = ACTIONS[action] + ([book] if action == "simulate" else ["--book", book] if book else [])
        with cls.lock:
            if cls.proc and cls.proc.poll() is None:
                return "Another run is in progress. Wait for it to finish, or stop it first."
            JOB_LOG.parent.mkdir(parents=True, exist_ok=True)
            log = JOB_LOG.open("w")
            STOP_FILE.unlink(missing_ok=True)
            cls.proc = subprocess.Popen(engine_cmd(*args), stdout=log,
                                        stderr=subprocess.STDOUT, env={**_child_env(), "FCI_STOP_FILE": str(STOP_FILE)},
                                        cwd=HOME, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            cls.action, cls.started, cls.code, cls.stopping, cls.book, cls.killed = action, time.time(), None, False, book, False
            cls.timed = False
        return None

    @classmethod
    def status(cls) -> dict:
        running = bool(cls.proc and cls.proc.poll() is None)
        if cls.proc and not running:
            cls.code = cls.proc.returncode
        text = JOB_LOG.read_text() if JOB_LOG.exists() else ""
        if cls.proc and not running and cls.code == 0 and not cls.stopping and not cls.timed and cls.started:
            cls.timed = True                          # a whole run, start to finish: worth learning from
            books = [cls.book] if cls.book else re.findall(r'"label": "Building ([\w-]+):', text)
            with TIMINGS.open("a") as f:
                f.write(json.dumps({"kind": _run_kind(cls.action, text), "action": cls.action, "book": cls.book,
                                    "built": books, "seconds": round(JOB_LOG.stat().st_mtime - cls.started),   # last log write = the end
                                    "date": time.strftime("%Y-%m-%d")}) + "\n")
        names = {b["id"]: b.get("name") or b["id"] for b in _books_spec()["books"]}
        label = lambda t: re.sub(r"^(Reviewing|Building) ([\w-]+):",                     # noqa: E731
                                 lambda m: f"{m.group(1)} {names.get(m.group(2), m.group(2))}:", t)
        session, steps, sessions_done = None, [], 0
        for line in text.splitlines():                  # see fcsl/progress.py
            if not line.startswith("@@progress "):
                continue
            try:
                pr = json.loads(line[11:])
            except ValueError:
                continue
            pr["label"] = label(pr.get("label") or "")
            if pr.get("level") == "session":
                session, steps = pr, []
            else:                                       # one row per stage; counters update that row
                key = re.sub(r"\s+\d+/\d+$", "", pr["label"])
                if steps and steps[-1]["key"] == key:
                    steps[-1].update(pr)
                else:
                    steps.append({**pr, "key": key})
        failed = not running and cls.code not in (None, 0) and not cls.killed
        for k, st in enumerate(steps):
            st["state"] = "done" if (k < len(steps) - 1 or not running) and not (failed and k == len(steps) - 1) else \
                ("failed" if failed else "active")
        frac = None
        if session and session.get("n"):
            last = steps[-1] if steps else None
            within = (last["i"] / last["n"]) if last and last.get("n") else (0.5 if steps else 0.0)
            frac = min(1.0, ((session["i"] or 1) - 1 + within * .95) / session["n"]) if running else 1.0
        error, quota = None, None
        for line in text.splitlines():                  # see fcsl/quota.py
            if line.startswith("@@quota "):
                try:
                    quota = json.loads(line[8:])
                except ValueError:
                    pass
        if failed and quota:
            what = ("simulated months already finished are kept, and Run backtest continues from here"
                    if cls.action == "simulate" else "nothing was traded, and the next update picks up from here")
            error = (f"your {quota['service']} quota is used up; {what} once it resets" if quota.get("used_up") else
                     f"{quota['service']} is rate-limiting this key; {what}. Try again in a few minutes")
        elif failed and cls.code < 0:                   # killed by a signal: the engine had no chance to print why
            error = (f"the run was stopped from outside the app ({_signame(cls.code)}) before it finished; "
                     "days already finished are kept, and the next update picks up from there")
        elif failed:
            error = _run_error(text)
        log = "\n".join(l for l in text.splitlines() if not l.startswith(("@@progress ", "@@quota "))
                        and "possibly delisted" not in l and not l.startswith("$"))[-6000:]
        if failed:                                      # never an empty log: say how the run ended and where
            last = next((f"{p.get('label')}" for p in reversed([session, *steps]) if p), None)
            log += ("\n\n" if log else "") + (f"The run ended with exit code {cls.code}"
                    + (f" ({_signame(cls.code)})" if cls.code < 0 else "")
                    + (f" during: {last}" if last else "") + ".")
        return {"running": running, "action": cls.action, "book": cls.book, "started": cls.started, "exit_code": cls.code, "log": log,
                "stopping": running and cls.stopping, "stopped": not running and cls.stopping and not failed, "stopped_now": not running and cls.killed,
                "quota": quota,
                "progress": {"session": session, "steps": [{k: v for k, v in st.items() if k != "key"} for st in steps],
                             "fraction": frac}, "error": error}


# ------------------------------------------------------------------ data for the page
def _books_spec() -> dict:
    f = HOME / "books.json"
    return json.loads(f.read_text()) if f.exists() else {"books": []}


def state() -> dict:
    env = read_env()
    return {"home": str(HOME), "version": VERSION,
            "keys": {k: bool(env.get(k)) for k, (_, secret) in KEYS.items() if secret},
            "settings": {k: env.get(k, "") for k, (_, secret) in KEYS.items() if not secret},
            "books": _books_spec()["books"],
            "summaries": {b["id"]: _summary(b["id"]) for b in _books_spec()["books"]},
            "estimates": {b["id"]: backtest_estimate(b) for b in _books_spec()["books"]},
            "timings": timings(),
            "job": Job.status()}


def _nav(bid: str) -> list[dict] | None:
    f = PORTFOLIO / bid / "nav.csv"
    if not f.exists():
        return None
    with f.open() as fh:
        rows = list(csv.DictReader(fh))
    num = lambda v: float(v) if v not in (None, "") else None  # noqa: E731
    return [{k: (v if k == "date" else num(v)) for k, v in r.items()} for r in rows]


def _benchmark(bid: str) -> dict:
    """This index's second benchmark (fcsl.benchmarks, chosen by the engine); QQQ until it has been chosen."""
    from ..benchmarks import CHOICES, DEFAULT, SHORT
    f = PORTFOLIO / bid / "paper.json"
    bm = (json.loads(f.read_text()).get("benchmark") if f.exists() else None) or {}
    t = bm.get("ticker") if bm.get("ticker") in CHOICES else DEFAULT
    return {"ticker": t, "name": SHORT.get(t, t), "about": CHOICES.get(t, ""), "reason": bm.get("reason"),
            "method": bm.get("method")}


def _fill_bench(rows: list[dict], t: str) -> list[dict]:
    """Rows from before the benchmark was chosen have no price for it: take those from the engine's price cache."""
    if not rows or all(r.get(t) for r in rows):
        return rows
    f = OUTPUT / "prices.parquet"
    try:
        import pandas as pd
        s = pd.read_parquet(f, columns=[t])[t].dropna()
        s.index = s.index.strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001 — no cached prices: the line starts where the daily rows start
        return rows
    out, last = [], None
    for r in rows:
        if not r.get(t):
            v = s.get(r["date"])
            if v is None:                                 # weekend / holiday rows: the latest close before
                prior = s.loc[:r["date"]]
                v = float(prior.iloc[-1]) if len(prior) else None
            r = {**r, t: v} if v else r
        out.append(r)
    return out


def _summary(bid: str) -> dict | None:
    nav = _nav(bid)
    if not nav:
        return None
    bm = _benchmark(bid)["ticker"]
    nav = _fill_bench(nav, bm)
    first, last = nav[0], nav[-1]
    out = {"as_of": last["date"], "nav": round(last["nav"], 2), "since": first["date"], "ret": last["nav"] / first["nav"] - 1}
    for b in ("SPY", bm):
        if first.get(b) and last.get(b):
            out[b] = last[b] / first[b] - 1
    return out


def pd_month(m: str | None) -> str:
    """'2026-11' -> 'November'."""
    import calendar
    try:
        return calendar.month_name[int(str(m).split("-")[1])]
    except (IndexError, ValueError, TypeError):
        return str(m or "")


def _journal(bid: str) -> list[dict]:
    f = PORTFOLIO / bid / "journal.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    out = []
    month = lambda m: pd_month(m)  # noqa: E731
    for j in rows:
        k = j["kind"]
        if k == "rebalance":
            title = (f"Rebalanced for new settings · {len(j.get('weights', {}))} holdings" if j.get("reason") == "settings"
                     else f"{str(j.get('reason') or 'monthly').capitalize()} rebalance · {len(j.get('weights', {}))} holdings")
            detail = f"{month(j.get('signal_month'))} FinCatch signal · {j.get('turnover', 0):.0%} turnover"
        elif k == "exit":
            title = f"Sold {', '.join(j.get('exits', []))}" + (f" · bought {', '.join(j['replacements'])}" if j.get("replacements") else " · held as cash")
            first = next((t.get("reason") for t in j.get("trades") or [] if isinstance(t, dict) and t.get("reason")), "")
            detail = first
        elif k == "review":
            conv = f" · conviction {j.get('conviction')}/5" if j.get("conviction") else ""
            title = f"{j.get('ticker')} · {j.get('stance')}{conv}"
            detail = j.get("thesis", "")
        elif k == "catch_up":
            n = j.get("sessions", 0)
            title = f"Caught up {n} trading days"
            d = date.fromisoformat(j["since"]) if j.get("since") else None
            since = f"{d:%b} {d.day}" if d else "the last update"     # (%-d is not portable to Windows)
            detail = (f"Prices marked to market from {since} with no trades, then one review of all news since then"
                      + ("; older news counted for less" if j.get("weighted") else ""))
        elif k == "deferred":
            what = {"manual": "Rebalance now", "settings": "Rebalance for new settings"}.get(j.get("reason"), "Rebalance")
            title = f"{what} moved to the next update"
            detail = (f"It needs about {j.get('need')} FinCatch calls and {j.get('left')} were left today. "
                      "It runs at the next update, after your daily allowance resets (00:00 UTC).")
        elif k == "chain_watch":
            title = f"{j.get('ticker')} · news at customers or suppliers"
            detail = "Logged; no change needed"
        else:
            title, detail = k.replace("_", " ").capitalize(), ""
        trades = [{"ticker": t.get("ticker"), "action": t.get("action"), "reason": t.get("reason")}
                  for t in j.get("trades") or [] if isinstance(t, dict)]
        # what the sizing had to work around (short price history, names added, limits it couldn't meet)
        notes = [f for f in j.get("fixes") or [] if not f.startswith(("committee ranked", "no LLM (", "sized by"))]
        out.append({"date": j["date"], "kind": k, "title": title, "detail": detail, "text": f"{title}. {detail}",
                    "notes": [n for n in notes if not n.startswith("WARNING")],
                    "warnings": [n.removeprefix("WARNING: ") for n in notes if n.startswith("WARNING")],
                    "trades": trades[:30], "ticker": j.get("ticker"), "stance": j.get("stance"),
                    "conviction": j.get("conviction")})
    return out[::-1][:500]


def _backtest(bid: str, live: list[dict]) -> dict | None:
    """The saved backtest, joined onto the live line: rows before the live start, scaled so each series meets
    the live line where it begins. `stale` when the index's settings changed since it ran."""
    f = PORTFOLIO / bid / "backtest.json"
    if not f.exists():
        return None
    bt = json.loads(f.read_text())
    spec = next((b for b in _books_spec()["books"] if b["id"] == bid), None)
    rows = bt.pop("rows")
    if live:
        start, first = live[0]["date"], live[0]
        before = [r for r in rows if r["date"] <= start]
        if before:
            j = before[-1]
            bm = _benchmark(bid)["ticker"]
            before = _fill_bench(before, bm)
            j = before[-1]
            scale = {k: first[k] / j[k] for k in ("nav", "SPY", bm) if first.get(k) and j.get(k)}
            rows = [{"date": r["date"], **{k: r[k] * scale[k] for k in scale if r.get(k) is not None}}
                    for r in before if r["date"] < start]
        else:
            rows = []
    return {**bt, "rows": rows, "stale": bool(spec) and backtest_inputs(spec) != bt.get("inputs")}


def book(bid: str) -> dict | None:
    d = PORTFOLIO / bid
    if not (d / "paper.json").exists():
        bt = _backtest(bid, [])
        return {"id": bid, "preview": True, "backtest": bt} if bt else None
    st = json.loads((d / "paper.json").read_text())
    nav = _nav(bid)
    marks = st.get("marks") or {}
    if st["positions"] and not set(st["positions"]) <= set(marks):   # books from before marks were saved
        marks = {**_cached_closes(sorted(st["positions"]), st.get("last_run")), **marks}
    vals = {t: sh * marks[t] for t, sh in st["positions"].items() if t in marks}
    total = sum(vals.values()) + st["cash"]
    memos = {}
    mf = memos_path(st)
    if mf and mf.exists():
        memos = json.loads(mf.read_text())
    sectors = json.loads((DATA / "sectors.json").read_text()) if (DATA / "sectors.json").exists() else {}
    names = json.loads((DATA / "company_info.json").read_text()) if (DATA / "company_info.json").exists() else {}
    pos = []
    for t, v in sorted(vals.items(), key=lambda x: -x[1]):
        m = memos.get(t) or {}
        info = names.get(t) or {}
        pos.append({"ticker": t, "name": info.get("name") if isinstance(info, dict) else None,
                    "sector": sectors.get(t, "Unknown"), "weight": v / total if total else 0,
                    "stance": m.get("stance"), "conviction": m.get("conviction"), "thesis": m.get("thesis"),
                    "drivers": (m.get("drivers") or [])[:3], "risks": (m.get("risks") or [])[:3],
                    "red_flags": (m.get("red_flags") or [])[:2]})
    series, bm = [], _benchmark(bid)
    if nav:
        nav = _fill_bench(nav, bm["ticker"])
        base = nav[0]
        for r in nav:
            series.append({"date": r["date"], "nav": r["nav"],
                           **{b: r[b] / base[b] * base["nav"] for b in ("SPY", bm["ticker"]) if r.get(b) and base.get(b)}})
    out = {"id": bid, "as_of": st.get("last_run"), "cash": st["cash"] / total if total else 1,
           "signal_month": st.get("signal_month"), "positions": pos, "nav": series, "journal": _journal(bid),
           "summary": _summary(bid), "backtest": _backtest(bid, series), "benchmark": bm}
    try:
        out["network"] = links.network(out, data=DATA)
    except Exception:  # noqa: BLE001 — the network is optional; the rest of the page still works
        out["network"] = None
    return out



def _cached_closes(tickers: list[str], day: str | None) -> dict[str, float]:
    """Last close on or before `day` from the engine's price cache, without loading the engine."""
    f = OUTPUT / "prices.parquet"
    if not f.exists():
        return {}
    try:
        import pandas as pd                          # only for books from before marks were saved
        px = pd.read_parquet(f)
        px = px[[t for t in tickers if t in px.columns]]
        px = px.loc[:day] if day else px
        return {t: float(px[t].dropna().iloc[-1]) for t in px.columns if px[t].notna().any()}
    except Exception:  # noqa: BLE001 — show what we can
        return {}


def save_books(books: list[dict]) -> None:
    # starting capital is locked once an index has run: its NAV history is measured from it
    before = {b.get("id"): b.get("start_nav") for b in _books_spec()["books"]}
    for b in books:
        b["id"] = str(b.get("id", "")).strip().lower()
        for k in ("target_n", "hold_buffer"):
            if k in b:
                b[k] = int(b[k])
        for k in ("max_weight", "max_sector_weight", "start_nav", "cost_bps"):
            if k in b:
                b[k] = float(b[k])
        if before.get(b["id"]) is not None and _nav(b["id"]):
            b["start_nav"] = float(before[b["id"]])
    validate(books)
    (HOME / "books.json").write_text(json.dumps({"books": books}, indent=1))


def _plain(detail: str, service: str) -> str:
    """API errors as one plain sentence for the Settings page."""
    d = detail.lower()
    if "must be set" in d or "not found" in d and "key" in d:
        return "Add an API key and model, then save"
    if "location is not supported" in d:
        return "Gemini isn't available from your network location"
    if any(x in d for x in ("401", "403", "invalid_api_key", "api key not valid", "invalid x-api-key", "authentication", "permission")):
        return f"Key not accepted by {service}"
    if any(x in d for x in ("connecterror", "connection refused", "network", "timed out", "nodename")):
        return f"Can't reach {service}"
    if "404" in d or "model" in d and "not" in d:
        return "Model not found; check the model name"
    if "429" in d or "quota" in d or "rate" in d:
        return f"{service} is rate-limiting this key; try again shortly"
    return detail.split(";")[0][:140]


# why a run failed, in the app's words: (pattern in the engine's last error line, sentence). The technical line
# stays in the log behind View log. Each sentence follows "Couldn't finish:" in the sidebar.
_RUN_ERRORS = [
    (r"FINCATCH_API_KEY not found", "add your FinCatch API key in Settings"),
    (r"FinCatchError.*\b(401|403)\b|\b(401|403)\b.*fincatch", "FinCatch didn't accept your API key; check it in Settings"),
    (r"FinCatchError.*network|fincatch.*(timed out|connection)", "couldn't reach FinCatch; check your internet connection and try again"),
    (r"FinCatchError.*\b429\b", "FinCatch is rate-limiting this key; try again in a few minutes"),
    (r"FinCatchError", "FinCatch returned an error; try again in a few minutes"),
    (r"analyst memos failed", "the AI analyst couldn't write enough memos, so the index was left as it was; "
                              "check the LLM in Settings and try again"),
    (r"a backtest needs the AI analyst", "a backtest needs an AI analyst; add an LLM key in Settings"),
    (r"no LLM configured|must be set|LLM_PROVIDER=", "the AI analyst isn't set up; add or fix its key and model in Settings"),
    (r"finish_reason|refused|returned no (text|parsed output)", "the AI analyst declined or returned nothing for some companies; "
                                                             "try again, or pick another model in Settings"),
    (r"no FinCatch signal months", "there's no FinCatch history to backtest on yet"),
    (r"stopped before the first backtest month", "stopped before the first backtest month finished"),
    (r"all windows failed", "FinCatch's monthly signal couldn't be fetched; try again later"),
    (r"missing prices for|no price data|exposure limits need SPY", "Yahoo Finance didn't return the prices needed; try again later"),
    (r"YFRateLimit|Too Many Requests", "Yahoo Finance is rate-limiting requests; try again in a few minutes"),
    (r"unknown book|no index .* in books\.json|universe must be one of", "this index's settings couldn't be read; open its Config, save it and try again"),
    (r"(ConnectionError|NameResolution|timed out|Max retries)", "lost the internet connection; check it and try again"),
    (r"No space left|Permission denied|Errno 28|Errno 13", "the app couldn't write to its folder; check free disk space"),
]


def _run_error(text: str) -> str:
    """The failed run's reason in plain words, from the last error line it printed: a traceback's last line, or a
    bare SystemExit message (Python prints those without a prefix)."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith(("@@", "$", "["))
             and "possibly delisted" not in l and "Failed download" not in l]
    tb = [l for l in lines if re.match(r"^[A-Za-z_.]*(Error|Exception|Exit)\b.*:", l)]
    last = tb[-1] if tb else (lines[-1] if lines else "")
    for pat, msg in _RUN_ERRORS:
        if re.search(pat, last, re.I):
            return msg
    return "something went wrong during the run"


# ------------------------------------------------------------------ Interactive Brokers (fcsl.broker)
# Each call runs the engine's `broker` command (its own process: the IBKR library runs its own event loop) and reads
# the one JSON line it prints. Orders reach IBKR only from /api/broker/send, with the exact list the page showed.
def _broker(*args: str, timeout: int = 45) -> dict:
    try:
        r = subprocess.run(engine_cmd("broker", *args), capture_output=True, text=True, timeout=timeout,
                           env=_child_env(), cwd=HOME, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return {"error": "TWS or IB Gateway didn't answer in time. Check that it is running and logged in."}
    line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("@@json ")), None)
    return json.loads(line[7:]) if line else {"error": "The IBKR connection stopped unexpectedly."}


def _index_weights(bid: str) -> tuple[dict, dict]:
    """The index's current weights (holdings at their latest marks, cash included in the total) and those marks."""
    st = json.loads((PORTFOLIO / bid / "paper.json").read_text())
    marks = st.get("marks") or {}
    val = {t: q * marks[t] for t, q in st.get("positions", {}).items() if marks.get(t)}
    nav = float(st.get("cash", 0)) + sum(val.values())
    return ({t: v / nav for t, v in val.items()} if nav > 0 else {}), marks


def broker_state() -> dict:
    from .. import broker
    s = broker.load_settings()
    return {"settings": {k: s.get(k) for k in ("enabled", "host", "port", "client_id", "found_port")}, "links": s.get("links", {}),
            "ports": broker.PORTS, "moc_cutoff": broker.MOC_CUTOFF_ET}


def broker_book(bid: str) -> dict:
    """This index next to its linked IBKR account: the account's cash and positions, and the orders that would move
    the index's part of the account to its weights."""
    from .. import broker
    link = broker.load_settings().get("links", {}).get(bid)
    if not link or not link.get("account"):
        return {"link": None}
    if not (PORTFOLIO / bid / "paper.json").exists():
        return {"link": link, "error": "Start this index live first: there are no holdings to compare yet."}
    acct = _broker("account", "--account", link["account"])
    if acct.get("error"):
        return {"link": link, "error": acct["error"]}
    held = {t: p["qty"] for t, p in acct["positions"].items()}
    led = broker.sync(bid, held)
    weights, marks = _index_weights(bid)
    plan = broker.plan(weights, marks, float(link.get("allocation") or 0), led["managed"], held)
    return {"link": link, "account": acct, "managed": led["managed"], "plan": plan,
            "last_sent": (led.get("orders") or [None])[-1]}


_USAGE: dict = {"at": 0.0, "data": None}
OPEN_OK = ("https://www.fincatch.io/", "https://console.fincatch.io/", "https://github.com/FinCatch/",
           "https://www.interactivebrokers.com/")   # /api/open


def usage() -> dict:
    """FinCatch plan, limits and calls (today, by route, last 30 days), cached for a minute."""
    if time.time() - _USAGE["at"] < 60 and _USAGE["data"]:
        return _USAGE["data"]
    try:
        from .. import env as fenv
        from ..fincatch import Client
        fenv._dotenv.cache_clear()
        if not fenv.get("FINCATCH_API_KEY"):
            return {"error": "Add your FinCatch API key to see usage."}
        data = Client().usage().get("data") or {}
    except Exception as e:  # noqa: BLE001 — shown on the page
        return {"error": _plain(str(e), "FinCatch")}
    _USAGE.update(at=time.time(), data=data)
    return data


def check_keys(form: dict | None = None) -> dict:
    """Cheap live checks: FinCatch health + quota, and one tiny structured call to the chosen LLM."""
    import os
    from pydantic import BaseModel
    out = {}
    env = _child_env()
    old = dict(os.environ)
    os.environ.update({k: v for k, v in env.items() if k in ("FCI_HOME", "LLM_PROVIDER")})
    # unsaved values from the Settings form win for this check only; nothing is written
    os.environ.update({k: str(v) for k, v in (form or {}).items() if k in KEYS and str(v).strip()})
    if (form or {}).get("LLM_PROVIDER") == "none":
        os.environ["LLM_PROVIDER"] = "none"
    try:
        from .. import env as fenv
        fenv._dotenv.cache_clear()
        try:
            from ..fincatch import Client
            c = Client()
            c.usage()                                  # needs a valid key (/health does not)
            out["fincatch"] = {"ok": True, "detail": f"key accepted; events fresh as of {c._req('GET', '/health').get('events_fresh_as_of')}"}
        except Exception as e:  # noqa: BLE001 — reported to the page
            out["fincatch"] = {"ok": False, "detail": _plain(str(e), "FinCatch")}
        try:
            from ..llm import LLM

            class Ping(BaseModel):
                ok: bool

            llm = LLM()
            _, label = llm.generate_json('Reply with {"ok": true}.', Ping, max_output_tokens=200)
            out["llm"] = {"ok": True, "detail": label}
        except Exception as e:  # noqa: BLE001
            out["llm"] = {"ok": False, "detail": _plain(str(e), "the LLM provider")}
    finally:
        os.environ.clear()
        os.environ.update(old)
    return out


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "fci"

    def log_message(self, *a):  # quiet
        pass

    def _allowed_host(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def do_GET(self):
        if not self._allowed_host():
            return self._send(403, b"forbidden", "text/plain")
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if p == "/logo.png" and LOGO_BYTES:
            return self._send(200, LOGO_BYTES, "image/png")
        if p == "/api/state":
            return self._json(state())
        if p == "/api/job":
            return self._json(Job.status())
        if p == "/api/usage":
            return self._json(usage())
        if p == "/api/update":                         # is a newer release out? (GitHub, cached 3 hours)
            from . import updater
            return self._json(updater.status(VERSION, force="force=1" in self.path))
        if p == "/api/broker":
            return self._json(broker_state())
        if p.startswith("/api/broker/book/"):
            return self._json(broker_book(p.rsplit("/", 1)[1]))
        if p.startswith("/api/broker/account/"):     # positions, for importing them as a watchlist
            return self._json(_broker("account", "--account", p.rsplit("/", 1)[1]))
        if p.startswith("/api/book/"):
            b = book(p.rsplit("/", 1)[1])
            return self._json(b) if b else self._json({"error": "this index has not run yet"}, 404)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        port = self.server.server_address[1]
        origin = self.headers.get("Origin")
        if (not self._allowed_host() or self.headers.get("Content-Type", "").split(";")[0] != "application/json"
                or (origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"))):
            return self._send(403, b"forbidden", "text/plain")
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1_000_000)) or b"{}")
            p = self.path
            if p == "/api/settings":
                write_env({k: v for k, v in body.items() if k in KEYS})
                return self._json(state())
            if p == "/api/books":
                save_books(body["books"])
                return self._json(state())
            if p == "/api/run":
                if body.get("action") not in ACTIONS:
                    return self._json({"error": "The app doesn't know that action. Reopen the app and try again."}, 400)
                bid, books = body.get("book"), {b["id"]: b for b in _books_spec()["books"]}
                if bid is not None and bid not in books:
                    return self._json({"error": "This index no longer exists. Reopen the app to refresh the list."}, 400)
                if body["action"] in ("simulate", "rebalance") and not bid:
                    return self._json({"error": f"Choose an index to {'backtest' if body['action'] == 'simulate' else 'rebalance'} first."}, 400)
                if body["action"] in ("daily", "rebalance") and bid and books[bid].get("enabled") is False:
                    return self._json({"error": "This index is paused. Turn on Active to update it."}, 400)
                err = Job.start(body["action"], bid)
                return self._json({"error": err} if err else Job.status(), 409 if err else 200)
            if p == "/api/stop":
                Job.stop_now() if body.get("now") else Job.stop()
                return self._json(Job.status())
            if p == "/api/broker/check":               # try these settings (on screen, saved or not); nothing is saved
                try:
                    host, cid = str(body.get("host") or "127.0.0.1").strip(), int(body.get("client_id", 17))
                    port = "auto" if body.get("port") in (None, "", "auto") else str(int(body.get("port")))
                except (TypeError, ValueError):
                    return self._json({"error": "Check the port and client ID under Advanced."}, 400)
                r = _broker("check", "--host", host, "--port", port, "--client-id", str(cid))
                return self._json(r, 400 if r.get("error") else 200)
            if p == "/api/broker/settings":            # Settings > Interactive Brokers: Save
                from .. import broker
                try:
                    broker.save_settings(body.get("host"), body.get("port"), body.get("client_id"), enabled=bool(body.get("enabled")))
                except (broker.BrokerError, TypeError, ValueError) as e:
                    return self._json({"error": str(e) if isinstance(e, broker.BrokerError) else "Check the port and client ID under Advanced."}, 400)
                return self._json(broker_state())
            if p == "/api/broker/link":                # this index <-> an IBKR account and the amount it manages
                from .. import broker
                bid, acct = str(body.get("book") or ""), str(body.get("account") or "")
                if bid not in {b["id"] for b in _books_spec()["books"]}:
                    return self._json({"error": "This index no longer exists."}, 400)
                s = broker.load_settings()
                links = dict(s.get("links", {}))
                if not acct:
                    links.pop(bid, None)
                else:
                    try:
                        alloc = float(body.get("allocation") or 0)
                    except (TypeError, ValueError):
                        alloc = -1
                    if not alloc > 0:
                        return self._json({"error": "Enter the amount this index should manage, in USD."}, 400)
                    links[bid] = {"account": acct, "allocation": round(alloc, 2)}
                broker.save_settings(s["host"], s["port"], s["client_id"], links)    # keeps enabled as it is
                return self._json(broker_state())
            if p == "/api/broker/send":                # the reviewed orders, to the linked PAPER account (MOC)
                from .. import broker
                bid = str(body.get("book") or "")
                link = broker.load_settings().get("links", {}).get(bid)
                if not link:
                    return self._json({"error": "Link this index to an IBKR account first."}, 400)
                if not broker.is_paper(link["account"]):
                    return self._json({"error": "Orders can only go to a paper account. Live accounts are read-only."}, 400)
                orders = body.get("orders") or []
                if not orders:
                    return self._json({"error": "There are no orders to send."}, 400)
                f = broker.BROKER / f"{bid}.pending.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(orders))
                r = _broker("place", "--book", bid, "--account", link["account"], "--orders", str(f))
                f.unlink(missing_ok=True)
                return self._json(r, 400 if r.get("error") else 200)
            if p == "/api/update/apply":               # install the newest release (never during a run)
                from . import updater
                if Job.proc and Job.proc.poll() is None:
                    return self._json({"error": "Wait for the current run to finish, then update."}, 409)
                r = updater.apply(VERSION, lambda: os._exit(0))
                return self._json(r, 400 if r.get("error") and r.get("state") != "working" else 200)
            if p == "/api/update/auto":                # Settings: update automatically
                from . import updater
                return self._json(updater.set_auto(bool(body.get("on"))))
            if p == "/api/update/restart":             # after a Homebrew update: open the new version, close this one
                from . import updater
                updater.restart()
                threading.Timer(0.6, lambda: os._exit(0)).start()
                return self._json({"ok": True})
            if p == "/api/open":                       # a link out of the app, in the default browser
                url = str(body.get("url") or "")
                if not url.startswith(OPEN_OK):
                    return self._json({"error": "That link can't be opened from the app."}, 400)
                webbrowser.open(url)
                return self._json({"ok": True})
            if p == "/api/check":
                return self._json(check_keys(body))
        except (ValueError, KeyError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        self._send(404, b"not found", "text/plain")


def _running(port: int) -> tuple[str, str] | None:
    """(app folder, version) of an fci server already on this port, or None if the port holds something else."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
            st = json.loads(r.read())
            return st.get("home"), st.get("version")
    except Exception:  # noqa: BLE001 — anything else on the port
        return None


class _Server(ThreadingHTTPServer):
    # Windows lets SO_REUSEADDR bind a port another process is listening on, so two app windows could share
    # one: there, ask for the port exclusively instead
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        if sys.platform == "win32":
            import socket
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def bind(port: int = 8765) -> tuple[ThreadingHTTPServer | None, str]:
    """A server on the first free port from `port`, or (None, url) when this app folder is already open
    on one of them (then show that one instead of starting a second)."""
    import errno
    for p in range(port, port + 20):
        try:
            return _Server(("127.0.0.1", p), Handler), f"http://127.0.0.1:{p}/"
        except OSError as e:
            # (an exclusive bind on Windows refuses a port in use with an access error instead)
            if e.errno not in (errno.EADDRINUSE, errno.EACCES, getattr(errno, "WSAEACCES", -1)):
                raise
            if _running(p) == (str(HOME), VERSION):    # same folder and version: show that one
                return None, f"http://127.0.0.1:{p}/"
    raise SystemExit(f"ports {port}-{port + 19} are all in use; pass --port")


def serve(port: int = 8765, open_browser: bool = True) -> None:
    srv, url = bind(port)
    if srv is None:
        print(f"FinCatch Index app is already running on {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        return
    print(f"FinCatch Index app on {url}  (data: {HOME})  Ctrl+C to stop", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
