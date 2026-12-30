"""Interactive Brokers connector for the app: read an account through the user's own IB Gateway (or TWS), compare it with
an index, and send the index's rebalance to a PAPER account as market-on-close orders after the user reviews them.

Safety rules, enforced here and not only in the page:
- orders go to paper accounts only (IBKR paper account ids start with "DU"); live accounts are read-only;
- every order is market-on-close (MOC), the price the index itself is marked at, tagged `fci-<index>` in IBKR;
- an index only sells what the app bought for it (its ledger, broker/<index>.json), never more than the account
  holds, so other positions in the account are never touched;
- nothing is sent without the user's confirmation in the app (the page posts the exact orders it showed).

The user logs in to TWS / IB Gateway themselves; the app never sees IBKR credentials. Set FCI_IBKR_MOCK to a JSON file
to use a simulated gateway (tests, and trying the flow without an IBKR account).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from . import HOME, write_atomic

BROKER = HOME / "broker"
SETTINGS = BROKER / "settings.json"
DEFAULTS = {"enabled": False, "host": "127.0.0.1", "port": "auto", "client_id": 17}
PORTS = {4002: "IB Gateway (paper)", 4001: "IB Gateway (live)", 7497: "TWS (paper)", 7496: "TWS (live)"}
AUTO_PORTS = (4002, 4001, 7497, 7496)    # "auto": IB Gateway first (the app's recommended program), then TWS
CASH_BUFFER = 0.01           # keep 1% of the allocation in cash for fees and price moves before the close
MOC_CUTOFF_ET = "15:50"      # IBKR accepts MOC orders for US stocks until about 15:50 New York time


class BrokerError(RuntimeError):
    """Shown in the app as is: one plain sentence."""


class NotListening(BrokerError):
    """Nothing answered on this port (the next one is tried when the port is automatic)."""

    def __init__(self, port):
        self.port = port
        super().__init__(f"Nothing answered on port {port}.")


NOT_FOUND = ("Can't find IB Gateway or TWS on this computer. Start IB Gateway, log in, and turn on API access "
             "(Configure > Settings > API > Settings > Enable ActiveX and Socket Clients).")


def is_paper(account: str) -> bool:
    return str(account).upper().startswith("DU")


def ib_symbol(ticker: str) -> str:
    return ticker.replace("-", " ").replace(".", " ")        # BRK-B (Yahoo) -> BRK B (IBKR)


def app_symbol(symbol: str) -> str:
    return symbol.replace(" ", "-")


# ------------------------------------------------------------------ settings and the per-index ledger
def load_settings() -> dict:
    s = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
    return {**DEFAULTS, **{k: v for k, v in s.items() if k in ("enabled", "host", "port", "client_id", "links", "found_port")}}


def _port(port) -> int | str:
    if port in (None, "", "auto"):
        return "auto"
    port = int(port)
    if not 1 <= port <= 65535:
        raise BrokerError("Port must be between 1 and 65535, or left on automatic.")
    return port


def save_settings(host: str, port, client_id: int, links: dict | None = None, enabled: bool | None = None) -> dict:
    host = str(host or "").strip() or DEFAULTS["host"]
    if host not in ("127.0.0.1", "localhost", "::1") and not host.replace(".", "").isdigit():
        raise BrokerError("Use the address of the computer running IB Gateway or TWS, e.g. 127.0.0.1.")
    port, client_id = _port(port), int(client_id)
    if not 0 <= client_id <= 999:
        raise BrokerError("Client ID must be between 0 and 999.")
    cur = load_settings()
    s = {"enabled": bool(cur.get("enabled") if enabled is None else enabled), "host": host, "port": port,
         "client_id": client_id, "links": links if links is not None else cur.get("links", {})}
    if cur.get("found_port") and port == "auto" and host == cur.get("host"):
        s["found_port"] = cur["found_port"]           # keep the port auto-detection found last time
    BROKER.mkdir(parents=True, exist_ok=True)
    write_atomic(SETTINGS, json.dumps(s, indent=1))
    return s


def ledger(book: str) -> dict:
    f = BROKER / f"{book}.json"
    return json.loads(f.read_text()) if f.exists() else {"managed": {}, "orders": []}


def _save_ledger(book: str, led: dict) -> None:
    BROKER.mkdir(parents=True, exist_ok=True)
    write_atomic(BROKER / f"{book}.json", json.dumps(led, indent=1))


# ------------------------------------------------------------------ the gateway (real or simulated)
class Gateway:
    """One short connection to TWS / IB Gateway per action (the app is not a trading terminal)."""

    def __init__(self, host: str, port: int, client_id: int, timeout: float = 8):
        self.host, self.port, self.client_id, self.timeout = host, int(port), int(client_id), timeout
        self.ib = None

    def __enter__(self):
        try:
            from ib_async import IB
        except ImportError as e:  # pragma: no cover — a dependency of the app
            raise BrokerError("The IBKR library is missing; reinstall the app.") from e
        self.ib = IB()
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=self.timeout)
        except Exception as e:  # noqa: BLE001 — connection refused, timeout, API disabled, client id taken
            msg = str(e).lower()
            if "client id" in msg or "already in use" in msg:
                raise BrokerError(f"Client ID {self.client_id} is already connected; pick another number under Advanced.") from None
            raise NotListening(self.port) from None
        return self

    def __exit__(self, *exc):
        if self.ib is not None and self.ib.isConnected():
            self.ib.disconnect()

    def accounts(self) -> list[str]:
        return list(self.ib.managedAccounts())

    def positions(self, account: str) -> dict[str, dict]:
        out = {}
        for p in self.ib.positions(account):
            if p.contract.secType == "STK" and (p.contract.currency or "USD") == "USD" and p.position:
                out[app_symbol(p.contract.symbol)] = {"qty": float(p.position), "avg_cost": float(p.avgCost)}
        return out

    def summary(self, account: str) -> dict:
        want = {"NetLiquidation", "TotalCashValue", "AvailableFunds", "BuyingPower"}
        vals = {v.tag: float(v.value) for v in self.ib.accountSummary(account)
                if v.tag in want and v.currency in ("USD", "BASE") and _num(v.value)}
        return {"net_liquidation": vals.get("NetLiquidation"), "cash": vals.get("TotalCashValue"),
                "available": vals.get("AvailableFunds")}

    def orders(self, account: str, ref: str) -> list[dict]:
        """This portfolio's orders IBKR still knows about (open, and completed today), by their fci-<portfolio> tag."""
        seen, out = set(), []
        for t in list(self.ib.reqAllOpenOrders()) + list(self.ib.reqCompletedOrders(True)):
            o, st = t.order, t.orderStatus
            key = o.permId or (o.orderId, o.clientId)
            if o.orderRef != ref or (o.account and o.account != account) or key in seen:
                continue
            seen.add(key)
            out.append({"ticker": app_symbol(t.contract.symbol), "action": o.action, "qty": int(o.totalQuantity),
                        "status": st.status, "filled": float(st.filled or 0), "avg_price": float(st.avgFillPrice or 0)})
        return out

    def place_moc(self, account: str, orders: list[dict], ref: str) -> list[dict]:
        from ib_async import Order, Stock
        out = []
        for o in orders:
            contract = Stock(ib_symbol(o["ticker"]), "SMART", "USD")
            if not self.ib.qualifyContracts(contract) or not contract.conId:
                out.append({**o, "status": "rejected", "detail": "IBKR doesn't recognise this ticker"})
                continue
            order = Order(action=o["action"], totalQuantity=int(o["qty"]), orderType="MOC", tif="DAY",
                          account=account, orderRef=ref, transmit=True)
            t = self.ib.placeOrder(contract, order)
            self.ib.sleep(0.2)
            out.append({**o, "status": t.orderStatus.status or "Submitted", "order_id": t.order.orderId})
        return out


class MockGateway(Gateway):
    """A simulated gateway backed by a JSON file: {"accounts": [...], "positions": {acct: {ticker: qty}},
    "summary": {acct: {...}}, "orders": [...]}; placed orders are appended to the file."""

    def __init__(self, path: str, *a, **k):
        super().__init__("mock", 0, 0)
        self.path = Path(path)

    def __enter__(self):
        if not self.path.exists():
            raise BrokerError("Can't reach TWS or IB Gateway (the simulated gateway file is missing).")
        self.state = json.loads(self.path.read_text())
        return self

    def __exit__(self, *exc):
        self.path.write_text(json.dumps(self.state, indent=1))

    def accounts(self):
        return list(self.state.get("accounts", []))

    def positions(self, account):
        return {t: {"qty": float(q), "avg_cost": 0.0} for t, q in self.state.get("positions", {}).get(account, {}).items() if q}

    def summary(self, account):
        s = self.state.get("summary", {}).get(account, {})
        return {"net_liquidation": s.get("net_liquidation"), "cash": s.get("cash"), "available": s.get("cash")}

    def orders(self, account, ref):
        return [{"ticker": o["ticker"], "action": o["action"], "qty": o["qty"], "status": o.get("status", "Filled"),
                 "filled": o["qty"] if o.get("status", "Filled") == "Filled" else 0, "avg_price": o.get("price", 0)}
                for o in self.state.get("orders", []) if o.get("account") == account and o.get("ref") == ref]

    def place_moc(self, account, orders, ref):
        out, pos = [], self.state.setdefault("positions", {}).setdefault(account, {})
        for o in orders:
            oid = len(self.state.setdefault("orders", [])) + 1
            self.state["orders"].append({**o, "account": account, "ref": ref, "type": "MOC", "order_id": oid})
            pos[o["ticker"]] = pos.get(o["ticker"], 0) + (o["qty"] if o["action"] == "BUY" else -o["qty"])   # filled at the close
            if pos[o["ticker"]] <= 0:
                pos.pop(o["ticker"])
            out.append({**o, "status": "PreSubmitted", "order_id": oid})
        return out


class _Auto:
    """A connected gateway on the first port that answers: the one found last time, then IB Gateway, then TWS. The
    port that answered is remembered (found_port), so later calls connect at once."""

    def __init__(self, s: dict):
        self.s, self.g = s, None

    def __enter__(self) -> Gateway:
        s, auto = self.s, self.s.get("port") in (None, "", "auto")
        ports = list(dict.fromkeys([p for p in [s.get("found_port")] if p] + list(AUTO_PORTS))) if auto else [int(s["port"])]
        for port in ports:
            g = Gateway(s["host"], port, s["client_id"], timeout=3 if auto else 8)
            try:
                self.g = g.__enter__()
            except NotListening:
                continue
            self.g.port_found = port
            if auto and s.get("found_port") != port and SETTINGS.exists():
                cur = json.loads(SETTINGS.read_text())
                if cur.get("host", DEFAULTS["host"]) == s["host"]:
                    write_atomic(SETTINGS, json.dumps({**cur, "found_port": port}, indent=1))
            return self.g
        raise BrokerError(NOT_FOUND if auto else
                          f"Nothing answered at {s['host']}:{ports[0]}. Start IB Gateway or TWS, log in, and turn on "
                          "API access, or set the port back to automatic under Advanced.")

    def __exit__(self, *exc):
        if self.g is not None:
            self.g.__exit__(*exc)


def gateway(s: dict | None = None):
    s = s or load_settings()
    if os.environ.get("FCI_IBKR_MOCK"):
        return MockGateway(os.environ["FCI_IBKR_MOCK"])
    return _Auto(s)


def _num(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ actions (the app calls these through the engine)
def check(s: dict | None = None) -> dict:
    s = s or load_settings()
    with gateway(s) as g:
        accts = g.accounts()
        port = getattr(g, "port_found", 4002)
    if not accts:
        raise BrokerError("Connected, but IBKR returned no accounts for this login.")
    return {"accounts": [{"id": a, "paper": is_paper(a)} for a in accts], "port": port,
            "program": PORTS.get(port, f"port {port}").split(" (")[0]}


def account(acct: str, s: dict | None = None, book: str | None = None) -> dict:
    with gateway(s) as g:
        if acct not in g.accounts():
            raise BrokerError(f"Account {acct} isn't available on this IBKR login.")
        out = {"account": acct, "paper": is_paper(acct), "positions": g.positions(acct), "summary": g.summary(acct)}
        if book:                                        # what happened to this portfolio's orders
            try:
                out["orders"] = g.orders(acct, f"fci-{book}")
            except Exception:  # noqa: BLE001 — order status is extra; the account view stands without it
                out["orders"] = None
        return out


def plan(weights: dict[str, float], prices: dict[str, float], allocation: float, managed: dict[str, float],
         held: dict[str, float], buffer: float = CASH_BUFFER) -> dict:
    """Whole-share orders that move this index's part of the account to its weights. Sells come first. An index only
    sells shares it bought (managed), capped at what the account holds; a name it no longer holds is sold out."""
    budget = max(0.0, float(allocation)) * (1 - buffer)
    rows, skipped = [], []
    for t in sorted(set(weights) | set(managed)):
        w, px = float(weights.get(t, 0.0)), prices.get(t)
        mine = min(float(managed.get(t, 0.0)), float(held.get(t, 0.0)))     # never more than the account holds
        if not px or not _num(px) or px <= 0:
            if w > 0 or mine > 0:
                skipped.append(t)
            continue
        target = math.floor(w * budget / px) if w > 0 else 0
        delta = target - mine
        if delta:
            rows.append({"ticker": t, "action": "BUY" if delta > 0 else "SELL", "qty": int(abs(delta)),
                         "price": round(float(px), 4), "value": round(abs(delta) * float(px), 2),
                         "target_qty": int(target), "index_qty": int(mine), "weight": round(w, 4)})
    rows.sort(key=lambda r: (r["action"] != "SELL", r["ticker"]))
    buys = sum(r["value"] for r in rows if r["action"] == "BUY")
    sells = sum(r["value"] for r in rows if r["action"] == "SELL")
    return {"orders": rows, "buy_value": round(buys, 2), "sell_value": round(sells, 2),
            "net_cash": round(sells - buys, 2), "skipped": skipped, "allocation": allocation}


def place(book: str, acct: str, orders: list[dict], s: dict | None = None) -> dict:
    """Send reviewed orders to a paper account as MOC orders and record them in the index's ledger."""
    if not is_paper(acct):
        raise BrokerError("Orders can only go to a paper account (its ID starts with DU). Live accounts are read-only.")
    clean = []
    for o in orders:
        if o.get("action") not in ("BUY", "SELL") or not str(o.get("ticker", "")).strip() or int(o.get("qty", 0)) <= 0:
            raise BrokerError("An order in the list is incomplete; review the orders again.")
        clean.append({"ticker": str(o["ticker"]).upper(), "action": o["action"], "qty": int(o["qty"]),
                      "price": float(o.get("price") or 0), "value": float(o.get("value") or 0)})
    led = ledger(book)
    with gateway(s) as g:
        if acct not in g.accounts():
            raise BrokerError(f"Account {acct} isn't available on this IBKR login.")
        held = {t: p["qty"] for t, p in g.positions(acct).items()}
        for o in clean:                            # re-check sells against the account right before sending
            if o["action"] == "SELL" and o["qty"] > min(led["managed"].get(o["ticker"], 0), held.get(o["ticker"], 0)):
                raise BrokerError(f"{o['ticker']}: the account no longer holds the {o['qty']} shares this portfolio "
                                  "would sell. Review the orders again.")
        sent = g.place_moc(acct, clean, f"fci-{book}")
    for o in sent:                                  # MOC orders fill at the close; the ledger assumes they do and is
        if o.get("status") == "rejected":           # trimmed to the account's real holdings at the next sync
            continue
        cur = led["managed"].get(o["ticker"], 0) + (o["qty"] if o["action"] == "BUY" else -o["qty"])
        led["managed"][o["ticker"]] = cur
        if cur <= 0:
            led["managed"].pop(o["ticker"], None)
    led["account"] = acct
    led["orders"] = (led.get("orders", []) + [{"at": time.strftime("%Y-%m-%d %H:%M"), "account": acct, "orders": sent}])[-50:]
    _save_ledger(book, led)
    return {"sent": sent, "account": acct}


def sync(book: str, held: dict[str, float]) -> dict:
    """Trim the ledger to what the account really holds (an order that didn't fill, or shares sold by hand)."""
    led = ledger(book)
    trimmed = {t: min(q, held.get(t, 0)) for t, q in led["managed"].items()}
    trimmed = {t: q for t, q in trimmed.items() if q > 0}
    if trimmed != led["managed"]:
        led["managed"] = trimmed
        _save_ledger(book, led)
    return led


# ------------------------------------------------------------------ engine command: one JSON line on stdout
def main(argv: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="fci-engine broker")
    p.add_argument("action", choices=["check", "account", "place"])
    p.add_argument("--account"); p.add_argument("--book"); p.add_argument("--orders")
    p.add_argument("--host"); p.add_argument("--port"); p.add_argument("--client-id", type=int)
    a = p.parse_args(argv)
    s = load_settings()
    s = {**s, **{k: v for k, v in {"host": a.host, "port": a.port, "client_id": a.client_id}.items() if v is not None}}
    try:
        if a.action == "check":
            out = check(s)
        elif a.action == "account":
            out = account(a.account, s, a.book)
        else:
            out = place(a.book, a.account, json.loads(Path(a.orders).read_text()), s)
        print("@@json " + json.dumps(out), flush=True)
        return 0
    except BrokerError as e:
        print("@@json " + json.dumps({"error": str(e)}), flush=True)
        return 0
