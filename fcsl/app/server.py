"""Local web app for `fci ui`: settings, index builder, runs, and each index's holdings and reasoning.

Binds to 127.0.0.1 only. Requests must name this server as Host (blocks DNS rebinding) and POSTs must be
JSON from this origin (blocks other web pages from driving it). Keys are written to FCI_HOME/.env and
never sent back to the browser: the page only learns whether each one is set.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from .. import DATA, HOME, PORTFOLIO, SEED
from .cli import KEYS, _child_env, read_env, write_env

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
ACTIONS = {"daily": ["daily", "--catch-up"], "usage": ["usage"]}


class Job:
    """One background run at a time (a daily run trades the books; two at once would race)."""
    lock = threading.Lock()
    proc: subprocess.Popen | None = None
    action: str | None = None
    started: float | None = None
    code: int | None = None

    @classmethod
    def start(cls, action: str) -> str | None:
        with cls.lock:
            if cls.proc and cls.proc.poll() is None:
                return f"{cls.action} is already running"
            JOB_LOG.parent.mkdir(parents=True, exist_ok=True)
            log = JOB_LOG.open("w")
            cls.proc = subprocess.Popen([sys.executable, "-u", "-m", "fcsl", *ACTIONS[action]], stdout=log,
                                        stderr=subprocess.STDOUT, env=_child_env(), cwd=HOME)
            cls.action, cls.started, cls.code = action, time.time(), None
        return None

    @classmethod
    def status(cls) -> dict:
        running = bool(cls.proc and cls.proc.poll() is None)
        if cls.proc and not running:
            cls.code = cls.proc.returncode
        tail = JOB_LOG.read_text()[-6000:] if JOB_LOG.exists() else ""
        return {"running": running, "action": cls.action, "started": cls.started, "exit_code": cls.code, "log": tail}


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
            "job": Job.status()}


def _nav(bid: str) -> pd.DataFrame | None:
    f = PORTFOLIO / bid / "nav.csv"
    return pd.read_csv(f) if f.exists() else None


def _summary(bid: str) -> dict | None:
    nav = _nav(bid)
    if nav is None or nav.empty:
        return None
    first, last = nav.iloc[0], nav.iloc[-1]
    out = {"as_of": last["date"], "nav": round(float(last["nav"]), 2), "since": first["date"],
           "ret": float(last["nav"] / first["nav"] - 1)}
    for b in ("SPY", "QQQ"):
        if b in nav:
            out[b] = float(last[b] / first[b] - 1)
    return out


def _journal(bid: str) -> list[dict]:
    f = PORTFOLIO / bid / "journal.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    out = []
    for j in rows:
        k = j["kind"]
        if k == "rebalance":
            text = (f"Monthly rebalance on the {j.get('signal_month')} FinCatch signal: {len(j.get('weights', {}))} names, "
                    f"turnover {j.get('turnover', 0):.0%}")
        elif k == "exit":
            text = f"Sold {', '.join(j.get('exits', []))}; bought {', '.join(j.get('replacements', [])) or 'nothing (cash)'}"
        elif k == "review":
            text = f"{j.get('ticker')}: new events reviewed, stance {j.get('stance')} ({j.get('conviction')}/5). {j.get('thesis', '')}"
        elif k == "chain_watch":
            text = f"{j.get('ticker')}: news at customers or suppliers logged"
        else:
            text = k
        trades = [{"ticker": t.get("ticker"), "action": t.get("action"), "reason": t.get("reason")}
                  for t in j.get("trades") or [] if isinstance(t, dict)]
        out.append({"date": j["date"], "kind": k, "text": text, "trades": trades[:30]})
    return out[::-1][:80]


def book(bid: str) -> dict | None:
    d = PORTFOLIO / bid
    if not (d / "paper.json").exists():
        return None
    st = json.loads((d / "paper.json").read_text())
    nav = _nav(bid)
    marks = st.get("marks") or {}
    if st["positions"] and not set(st["positions"]) <= set(marks):   # books from before marks were saved
        try:
            from .. import market
            day = pd.Timestamp(st.get("last_run") or pd.Timestamp.today().date())
            px = market.prices_volumes(sorted(st["positions"]), market.HISTORY_START,
                                       (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))[0].ffill().loc[:day]
            marks = {**{t: float(px[t].iloc[-1]) for t in px.columns if pd.notna(px[t].iloc[-1])}, **marks}
        except Exception:  # noqa: BLE001 — show what we can
            pass
    vals = {t: sh * marks[t] for t, sh in st["positions"].items() if t in marks}
    total = sum(vals.values()) + st["cash"]
    memos = {}
    from ..daily import memos_path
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
    series = []
    if nav is not None and not nav.empty:
        base = nav.iloc[0]
        for _, r in nav.iterrows():
            series.append({"date": r["date"], "nav": float(r["nav"]),
                           **{b: float(r[b] / base[b] * base["nav"]) for b in ("SPY", "QQQ") if b in nav}})
    return {"id": bid, "as_of": st.get("last_run"), "cash": st["cash"] / total if total else 1,
            "signal_month": st.get("signal_month"), "positions": pos, "nav": series, "journal": _journal(bid),
            "summary": _summary(bid)}


def save_books(books: list[dict]) -> None:
    from ..daily import user_books
    for b in books:
        b["id"] = str(b.get("id", "")).strip().lower()
        for k in ("target_n", "hold_buffer"):
            if k in b:
                b[k] = int(b[k])
        for k in ("max_weight", "max_sector_weight", "start_nav"):
            if k in b:
                b[k] = float(b[k])
        if not 1 <= b.get("target_n", 15) <= 60:
            raise ValueError("holdings must be between 1 and 60")
        if not 0.01 <= b.get("max_weight", 0.1) <= 1 or not 0.05 <= b.get("max_sector_weight", 0.35) <= 1:
            raise ValueError("caps must be fractions: per name 0.01-1, per sector 0.05-1")
        if b.get("target_n", 15) * b.get("max_weight", 0.1) < 1:
            raise ValueError(f"{b['id']}: {b.get('target_n')} names at most {b.get('max_weight'):.0%} each can't be fully invested")
    if len({b["id"] for b in books}) != len(books):
        raise ValueError("index ids must be unique")
    user_books({"books": books})                     # raises on an unknown universe or a bad id
    (HOME / "books.json").write_text(json.dumps({"books": books}, indent=1))


def check_keys() -> dict:
    """Cheap live checks: FinCatch health + quota, and one tiny structured call to the chosen LLM."""
    import os
    from pydantic import BaseModel
    out = {}
    env = _child_env()
    old = dict(os.environ)
    os.environ.update({k: v for k, v in env.items() if k in ("FCI_HOME", "LLM_PROVIDER")})
    try:
        from .. import env as fenv
        fenv._dotenv.cache_clear()
        try:
            from ..fincatch import Client
            c = Client()
            c.usage()                                  # needs a valid key (/health does not)
            out["fincatch"] = {"ok": True, "detail": f"key accepted; events fresh as of {c._req('GET', '/health').get('events_fresh_as_of')}"}
        except Exception as e:  # noqa: BLE001 — reported to the page
            out["fincatch"] = {"ok": False, "detail": str(e)[:300]}
        try:
            from ..llm import LLM

            class Ping(BaseModel):
                ok: bool

            llm = LLM()
            _, label = llm.generate_json('Reply with {"ok": true}.', Ping, max_output_tokens=200)
            out["llm"] = {"ok": True, "detail": label}
        except Exception as e:  # noqa: BLE001
            out["llm"] = {"ok": False, "detail": str(e)[:300]}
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
                    return self._json({"error": "unknown action"}, 400)
                err = Job.start(body["action"])
                return self._json({"error": err} if err else Job.status(), 409 if err else 200)
            if p == "/api/check":
                return self._json(check_keys())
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


def bind(port: int = 8765) -> tuple[ThreadingHTTPServer | None, str]:
    """A server on the first free port from `port`, or (None, url) when this app folder is already open
    on one of them (then show that one instead of starting a second)."""
    import errno
    for p in range(port, port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), Handler), f"http://127.0.0.1:{p}/"
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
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
