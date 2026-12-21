"""Out of quota, told apart from ordinary failures.

An ordinary failure (one name's evidence, one memo) is skipped and logged, and the run carries on. Running out
of FinCatch or LLM quota is different: every later call fails too, so carrying on would build memos on empty
evidence, cache that, and trade on a half-built index. A QuotaError therefore deliberately escapes the
per-name `except FinCatchError` / `except LLMError` handlers (it subclasses neither) and stops the run before
anything is saved for the day; the next update picks up from the same place. The CLI prints it as one
`@@quota {...}` line, which the app turns into a plain sentence.
"""
from __future__ import annotations

import json
import re

# words providers use when a key has used up its allowance or is being throttled
_QUOTA = ("quota", "resource_exhausted", "insufficient_quota", "credit balance", "credits", "billing",
          "exceeded your current", "usage limit", "plan limit", "limit exceeded", "rate_limit", "rate limit",
          "too many requests")


class QuotaError(RuntimeError):
    def __init__(self, service: str, detail: str, used_up: bool):
        self.service, self.detail, self.used_up = service, detail, used_up   # used_up: quota gone, not a brief throttle
        super().__init__(f"{service} {'quota used up' if used_up else 'is rate-limiting this key'}: {detail[:200]}")

    def line(self) -> str:
        return "@@quota " + json.dumps({"service": self.service, "used_up": self.used_up, "detail": self.detail[:300]})


def looks_like_quota(text: str, status: int | None = None) -> bool:
    t = text.lower()
    return status == 429 or bool(re.search(r"\b429\b", t)) or any(w in t for w in _QUOTA)


def used_up(text: str) -> bool:
    """Quota gone for the period, as opposed to a per-minute throttle."""
    t = text.lower()
    return any(w in t for w in ("quota", "insufficient", "credit", "billing", "usage limit", "plan limit", "exceeded your current"))
