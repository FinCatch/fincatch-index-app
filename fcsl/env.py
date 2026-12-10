"""Settings from the environment, falling back to the git-ignored repo .env file."""
from __future__ import annotations

import os
from functools import lru_cache

from . import HOME

ENV_FILE = HOME / ".env"


@lru_cache(maxsize=1)
def _dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def get(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or _dotenv().get(name) or default
