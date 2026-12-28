"""Direct FinCatch REST client (https://api.fincatch.io/v1, X-API-Key header).

The key is read from the FINCATCH_API_KEY environment variable — never pass it on the
command line or commit it. Plans differ (Free 12/min, Starter 20, Builder 60, Pro 300): the client reads the key's
own per-minute limit from /usage (a free call) and paces itself under it. A per-minute throttle (429) is waited out and
retried; a used-up daily allowance stops the run (QuotaError), and the next update carries on after the reset.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import env

BASE = os.environ.get("FINCATCH_BASE_URL", "https://api.fincatch.io/v1")
MIN_INTERVAL = 60 / 250          # until the key's plan is known: Pro's pace, safely below 300/min
HEADROOM = 0.85                  # use 85% of the plan's per-minute limit
THROTTLE_WAITS = (10, 20, 40, 60, 60)   # seconds before retrying a per-minute 429 (or the server's Retry-After)


from .quota import QuotaError, looks_like_quota, used_up

class FinCatchError(RuntimeError):
    def __init__(self, status: int, body: dict):
        err = body.get("error", body) if isinstance(body, dict) else {"message": str(body)}
        self.status, self.code, self.body = status, err.get("code"), body
        super().__init__(f"HTTP {status} {err.get('code')}: {err.get('message')}")


class Client:
    def __init__(self, api_key: str | None = None):
        self.key = api_key or env.get("FINCATCH_API_KEY")
        if not self.key:
            raise SystemExit("FINCATCH_API_KEY not found (set it in your shell profile or the repo .env file)")
        self._last = 0.0
        self.calls = 0
        self._lock = threading.Lock()          # pacing is shared across threads
        self.limits: dict | None = None        # the key's plan limits, read once from /usage
        self.interval = MIN_INTERVAL

    def _pace(self) -> None:
        """Learn the key's per-minute limit once (free /usage call) and space calls under it."""
        if self.limits is not None:
            return
        self.limits = {}
        try:
            d = self._req("GET", "/usage", _paced=False).get("data") or {}
            self.limits = {**(d.get("limits") or {}), "tier": d.get("tier")}
            per_min = int(self.limits.get("per_minute") or 0)
            if per_min > 0:
                self.interval = 60 / max(1.0, per_min * HEADROOM)
        except Exception:  # noqa: BLE001 — unknown plan: keep the default pace
            pass

    def _req(self, method: str, path: str, body: dict | None = None, _paced: bool = True):
        if _paced:
            self._pace()
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{BASE}{path}", data=data, method=method, headers={
            "X-API-Key": self.key, "Content-Type": "application/json", "User-Agent": "fcsl-index/0.1"})
        waits = (5, 15, 45, 90)            # retry dropped connections; per-minute 429s have their own waits below
        throttled = 0
        attempt = 0
        while True:
            with self._lock:                  # reserve the next send slot under the per-minute limit
                slot = max(time.monotonic(), self._last + (self.interval if _paced else 0))
                self._last = slot
                self.calls += 1
            time.sleep(max(0.0, slot - time.monotonic()))
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                try:
                    payload = json.loads(e.read())
                except Exception:
                    payload = {"message": e.reason}
                err = FinCatchError(e.code, payload)
                gone = e.code != 429 or used_up(str(err))
                if e.code == 429 and not gone and throttled < len(THROTTLE_WAITS):
                    # a per-minute throttle: it doesn't use the allowance, so wait it out, slow down, and retry
                    try:
                        wait = float(e.headers.get("Retry-After") or THROTTLE_WAITS[throttled])
                    except (TypeError, ValueError):
                        wait = THROTTLE_WAITS[throttled]
                    with self._lock:
                        self.interval *= 1.5
                        self._last = max(self._last, time.monotonic() + wait)
                    throttled += 1
                    continue
                if e.code == 429 or (e.code in (402, 403) and looks_like_quota(str(err))):
                    raise QuotaError("FinCatch", str(err), gone) from None
                raise err from None
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt == len(waits):   # surfaced as an API error so callers skip the name, not the run
                    raise FinCatchError(0, {"message": f"network: {getattr(e, 'reason', e)}"}) from None
                time.sleep(waits[attempt])
                attempt += 1

    # --- endpoints -------------------------------------------------------------
    def usage(self):
        return self._req("GET", "/usage", _paced=False)      # free, and how the client learns its pace

    def graph(self, template: str, **params):
        return self._req("POST", "/graph/query", {"template": template, "params": params})

    def screen_events(self, include_graph: bool = False, **body):
        return self._req("POST", f"/events/screen?include_graph={str(include_graph).lower()}", body)

    def events(self, ticker: str, frm: str, to: str, limit: int = 200, impacted: bool = True):
        """GET /v1/events — frm/to are ISO timestamps with timezone (to is exclusive)."""
        q = urllib.parse.urlencode({"ticker": ticker, "ticker_match": "impacted" if impacted else "primary",
                                    "from": frm, "to": to, "limit": limit, "include_graph": "false"})
        return self._req("GET", f"/events?{q}")

    def operating_updates(self, ticker: str, frm: str, to: str, limit: int = 50):
        q = urllib.parse.urlencode({"from": frm, "to": to, "limit": limit, "include_graph": "false"})
        return self._req("GET", f"/companies/{urllib.parse.quote(ticker)}/operating-updates?{q}")

    def relationships(self, ticker: str, role: str | None = None, limit: int = 50, evidence_limit: int = 1):
        """GET /v1/companies/{ticker}/relationships — role is the neighbour's role (supplier = supplies `ticker`)."""
        q = urllib.parse.urlencode({k: v for k, v in {"role": role, "limit": limit, "evidence_limit": evidence_limit}.items() if v})
        return self._req("GET", f"/companies/{urllib.parse.quote(ticker)}/relationships?{q}")

    def signals(self, ticker: str | None = None, **q):
        """GET /v1/signals/{ticker} or /v1/signals/screen — 503 signals_unavailable as of 2026-11-20."""
        path = f"/signals/{urllib.parse.quote(ticker)}" if ticker else "/signals/screen"
        return self._req("GET", f"{path}?{urllib.parse.urlencode(q)}" if q else path)
