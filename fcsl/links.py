"""Supply-chain link rules and the holdings network, with no heavy imports (no pandas or API client),
so the app can draw a book's network from the relationship cache without loading the engine."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import DATA

MIN_LINKS = 3        # same centrality threshold as the daily supply-chain watch
TOP_LINKS = 10       # per role (customers, suppliers)
MASS_FLOOR = 50      # ~median link mentions per candidate (Big-Cap 86, News Lenses 46, Feb-Oct 2026)
# ETFs and funds appear as "customers"/"partners" because they hold the stock: not a business relationship
FUND = re.compile(r"\bETF\b|\bFund\b|SPDR|iShares|Trust Series|\bETN\b")


def is_fund(name: str | None) -> bool:
    return bool(FUND.search(name or ""))



def central(rows: list[dict], ticker: str, day: str) -> list[dict]:
    """Links that count: public companies (not funds), >= MIN_LINKS stored mentions, first seen by `day`,
    strongest TOP_LINKS first."""
    rows = [r for r in rows if r.get("kind") == "public" and r.get("ticker") and r["ticker"] != ticker
            and not is_fund(r.get("name")) and (r.get("relationship_count") or 0) >= MIN_LINKS
            and (r.get("first_seen") or "9999") <= day]
    return sorted(rows, key=lambda r: -(r["relationship_count"] or 0))[:TOP_LINKS]



NETWORK_HUBS = 8      # unheld neighbours shown: those linked to >= 2 holdings, by exposure
SATELLITES = 2        # plus, for holdings not linked to the rest, their own strongest links


def network(book: dict, why: dict | None = None, data: Path = DATA) -> dict:
    """The index's holdings and the customers/suppliers they share, from the relationship cache the daily
    review keeps (data/relationships; no API calls). Same link rules as fcsl.graph: public, >= MIN_LINKS
    stored mentions, funds excluded, first seen by the book date, top TOP_LINKS per role; dependence floored
    at MASS_FLOOR. Indirect exposure = what rides on a company through the other holdings' links."""
    held = {p["ticker"]: p["weight"] for p in book.get("positions", [])}
    day = str(book.get("as_of") or "9999")[:10]
    links, names = [], {}
    for t in held:
        for role in ("customer", "supplier"):
            f = data / "relationships" / f"{t}.{role}.json"
            rows = json.loads(f.read_text())["rows"] if f.exists() else []
            for r in central(rows, t, day):
                links.append({"source": t, "target": r["ticker"], "role": role, "count": r["relationship_count"],
                              "first_seen": r.get("first_seen")})
                names.setdefault(r["ticker"], r.get("name"))
    mass = {t: sum(l["count"] for l in links if l["source"] == t) for t in held}
    for l in links:
        l["dependence"] = round(l["count"] / max(mass[l["source"]], MASS_FLOOR), 4)
    indirect: dict[str, float] = {}
    linked_by: dict[str, set] = {}
    for l in links:
        indirect[l["target"]] = indirect.get(l["target"], 0.0) + held[l["source"]] * l["dependence"]
        linked_by.setdefault(l["target"], set()).add(l["source"])
    exposure = {h: held.get(h, 0.0) + indirect.get(h, 0.0) for h in set(held) | set(indirect)}
    hubs = sorted((h for h in linked_by if h not in held and len(linked_by[h]) >= 2), key=lambda h: -exposure[h])[:NETWORK_HUBS]
    shown = set(held) | set(hubs)
    satellites = []
    on_map = {t for l in links if l["target"] in shown for t in (l["source"], l["target"])}
    for t in [t for t in held if t not in on_map]:          # only holdings that would otherwise float
        own = sorted((l for l in links if l["source"] == t and l["target"] not in shown), key=lambda l: -l["count"])
        for l in [l for i, l in enumerate(own) if l["target"] not in {x["target"] for x in own[:i]}][:SATELLITES]:
            satellites.append(l["target"])
            shown.add(l["target"])
    edges = {}
    for l in links:                                   # one edge per pair; keep the stronger direction
        if l["target"] not in shown:
            continue
        k = tuple(sorted((l["source"], l["target"])))
        if k not in edges or l["dependence"] > edges[k]["dependence"]:
            edges[k] = l
    label = lambda h: h if any(ch.isalpha() for ch in h) else (names.get(h) or h).split(",")[0].split(" Co")[0]
    nodes = [{"id": t, "label": t, "held": True, "weight": round(w, 4), "exposure": round(exposure[t], 4),
              "indirect": round(indirect.get(t, 0.0), 4),
              "sector": next((p["sector"] for p in book["positions"] if p["ticker"] == t), None)} for t, w in held.items()]
    nodes += [{"id": h, "label": label(h), "held": False, "name": names.get(h), "exposure": round(exposure[h], 4),
               "indirect": round(indirect[h], 4), "linked": sorted(linked_by[h])} for h in hubs]
    nodes += [{"id": h, "label": label(h), "held": False, "satellite": True, "name": names.get(h),
               "exposure": round(exposure[h], 4), "indirect": round(indirect[h], 4), "linked": sorted(linked_by[h])}
              for h in satellites]
    top = sorted(indirect.items(), key=lambda kv: -kv[1])[:6]
    story = None
    if hubs:                          # the largest shared company the index does not hold, and how it is linked
        h = hubs[0]
        mine = sorted((l for l in links if l["target"] == h), key=lambda l: -l["count"])
        story = {"id": h, "name": names.get(h), "indirect": round(indirect[h], 4),
                 "buy_from": [l["source"] for l in mine if l["role"] == "supplier"],     # holding buys from the hub
                 "sell_to": [l["source"] for l in mine if l["role"] == "customer"],      # holding sells to the hub
                 **((why or {}).get(h) or {"candidate": False})}
    return {"as_of": day, "nodes": nodes, "edges": list(edges.values()), "story": story,
            "unlinked": sorted(t for t in held if not mass[t]),
            "shared": [{"id": h, "label": label(h), "name": names.get(h), "indirect": round(x, 4), "held": h in held,
                        "weight": round(held.get(h, 0.0), 4), "via": sorted(linked_by.get(h, set()))} for h, x in top]}

