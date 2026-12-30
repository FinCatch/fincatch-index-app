"""`fci`: FinCatch Portfolio Builder (formerly the FinCatch Index app).

  fci setup              keys: FinCatch (required), an LLM provider (optional)
  fci app                the app in its own window (macOS): build indices, run them, see holdings and reasoning
  fci install-app        add FinCatch Portfolio Builder.app to ~/Applications (Launchpad, Spotlight, Dock)
  fci ui [--port 8765]   the same app in your browser
  fci daily [--date D]   bring your indices up to date: every completed US session since the last run
                         (what the scheduled service runs; safe at any hour)
  fci status             where your data lives, which keys are set, your indices
  fci fcsl ARGS...       any `python -m fcsl` command against your app folder (capture, usage, ...)

State lives in the app folder (macOS: ~/Library/Application Support/FinCatch Index; FCI_HOME overrides).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
from pathlib import Path

from .. import HOME, SEED

KEYS = {  # name -> (label, secret)
    "FINCATCH_API_KEY": ("FinCatch API key", True),
    "LLM_PROVIDER": ("LLM provider: none | gemini | anthropic | openai", False),
    "GOOGLE_API_KEY": ("Gemini API key", True), "GEMINI_MODEL": ("Gemini model", False),
    "ANTHROPIC_API_KEY": ("Anthropic API key", True), "ANTHROPIC_MODEL": ("Claude model", False),
    "OPENAI_API_KEY": ("API key (OpenAI-compatible)", True), "OPENAI_MODEL": ("Model", False),
    "OPENAI_BASE_URL": ("Base URL (OpenAI-compatible)", False),
}
DEFAULT_MODELS = {"gemini": ("GEMINI_MODEL", "gemini-3.1-flash-lite"), "anthropic": ("ANTHROPIC_MODEL", "claude-opus-5-5"),
                  "openai": ("OPENAI_MODEL", "gpt-5-mini")}
SEED_DATA = ["sectors.json", "shares.json", "shares_history.json", "company_info.json", "bigcap_seed.json",
             "signals", "relationships"]
DEFAULT_BOOKS = {"books": [{"id": "bigcap", "name": "New portfolio", "universe": "bigcap", "target_n": 15,
                            "max_weight": 0.10, "max_sector_weight": 0.35, "risk_controlled": True,
                            "hold_buffer": 10, "start_nav": 1_000_000, "instructions": "", "enabled": True}]}


def ensure_home() -> None:
    """First run: copy the reference data and default config into the app folder (never overwrites)."""
    (HOME / "data").mkdir(parents=True, exist_ok=True)
    for sub in ("portfolio", "output", "logs"):
        (HOME / sub).mkdir(exist_ok=True)
    if not (HOME / "config.json").exists():
        shutil.copy(SEED / "config.json", HOME / "config.json")
    for name in SEED_DATA:
        src, dst = SEED / "data" / name, HOME / "data" / name
        if src.exists() and not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy)(src, dst)
    if not (HOME / "books.json").exists():
        (HOME / "books.json").write_text(json.dumps(DEFAULT_BOOKS, indent=1))


def read_env() -> dict[str, str]:
    f, out = HOME / ".env", {}
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def write_env(values: dict[str, str | None]) -> None:
    """Merge into FCI_HOME/.env (owner-only permissions). None or "" removes a key."""
    env = read_env()
    for k, v in values.items():
        if k not in KEYS:
            raise ValueError(f"unknown setting {k}")
        if v is None or str(v).strip() == "":
            env.pop(k, None)
        else:
            if any(c in str(v) for c in "\r\n"):
                raise ValueError(f"{k}: newlines are not allowed")
            env[k] = str(v).strip()
    f = HOME / ".env"
    f.touch(mode=0o600, exist_ok=True)
    os.chmod(f, 0o600)
    f.write_text("".join(f"{k}={v}\n" for k, v in env.items()))


def cmd_setup(_):
    ensure_home()
    env = read_env()
    print(f"FinCatch Portfolio Builder app folder: {HOME}\nPress Enter to keep a current value.\n")
    vals: dict[str, str | None] = {}
    k = getpass.getpass(f"FinCatch API key{' [set]' if env.get('FINCATCH_API_KEY') else ''}: ").strip()
    if k:
        vals["FINCATCH_API_KEY"] = k
    cur = env.get("LLM_PROVIDER", "none")
    p = (input(f"LLM provider for the agent analyst (none, gemini, anthropic, openai) [{cur}]: ").strip().lower() or cur)
    if p not in ("none", "gemini", "anthropic", "openai"):
        sys.exit(f"unknown provider {p}")
    vals["LLM_PROVIDER"] = p
    if p != "none":
        key = {"gemini": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[p]
        v = getpass.getpass(f"{KEYS[key][0]}{' [set]' if env.get(key) else ''}: ").strip()
        if v:
            vals[key] = v
        mk, default = DEFAULT_MODELS[p]
        vals[mk] = input(f"{KEYS[mk][0]} [{env.get(mk, default)}]: ").strip() or env.get(mk, default)
        if p == "openai":
            cur_url = env.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            vals["OPENAI_BASE_URL"] = input(f"Base URL [{cur_url}]: ").strip() or cur_url
    write_env(vals)
    print(f"\nSaved to {HOME / '.env'} (readable only by you). Next: fci ui")


def cmd_status(_):
    ensure_home()
    env = read_env()
    print(f"app folder  {HOME}")
    for k, (label, secret) in KEYS.items():
        if k in env:
            print(f"  {label:<40} {'set' if secret else env[k]}")
    books = json.loads((HOME / "books.json").read_text())["books"]
    print("portfolios ", ", ".join(f"{b['id']} ({b.get('universe')}{'' if b.get('enabled', True) else ', off'})" for b in books))


def _child_env() -> dict:
    """The app's settings for a child process; LLM_PROVIDER=none means no LLM (FinCatch data only)."""
    env = {**os.environ, "FCI_HOME": str(HOME)}
    # the folder holding fcsl and its dependencies: the Mac app runs an interpreter copy inside its bundle
    # that only finds them through this (fcsl/app/desktop.py), and children must find them too
    site = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([site, *filter(None, [os.environ.get("PYTHONPATH")])])
    if read_env().get("LLM_PROVIDER", "none") == "none":
        env["LLM_PROVIDER"] = "none"
    env["PYTHONUTF8"] = "1"            # Windows defaults to a legacy code page; the books and notes are UTF-8
    env["PYTHONUNBUFFERED"] = "1"      # progress lines reach the app as they happen
    return env


def engine_cmd(*args: str) -> list[str]:
    """How to run `python -m fcsl ARGS` from this app. The Windows build has no separate Python: it ships a
    second executable, fci-engine.exe, for these jobs (fcsl/app/winmain.py, packaging/windows/fci.spec)."""
    if getattr(sys, "frozen", False):                   # the Windows build's console-less engine, beside the app
        return [str(Path(sys.executable).with_name("fci-engine" + (".exe" if sys.platform == "win32" else ""))), *args]
    return [sys.executable, "-u", "-m", "fcsl", *args]


def cmd_daily(a):
    ensure_home()
    os.execve(sys.executable, [sys.executable, "-m", "fcsl", "daily", *(["--date", a.date] if a.date else ["--catch-up"])],
              _child_env())


def cmd_fcsl(a):
    ensure_home()
    os.execve(sys.executable, [sys.executable, "-m", "fcsl", *a.args], _child_env())


def cmd_ui(a):
    ensure_home()
    from .server import serve
    serve(a.port, open_browser=not a.no_open)


def cmd_app(a):
    ensure_home()
    from .desktop import run
    run(a.port)


def cmd_install_app(_):
    from .desktop import install_app
    print(f"installed {install_app()}  (open it from Launchpad or Spotlight: FinCatch Portfolio Builder)")


def main():
    p = argparse.ArgumentParser(prog="fci", description="FinCatch Portfolio Builder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("status")
    ap = sub.add_parser("app"); ap.add_argument("--port", type=int, default=8765)
    sub.add_parser("install-app")
    u = sub.add_parser("ui"); u.add_argument("--port", type=int, default=8765); u.add_argument("--no-open", action="store_true")
    d = sub.add_parser("daily"); d.add_argument("--date")
    f = sub.add_parser("fcsl"); f.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    {"setup": cmd_setup, "status": cmd_status, "ui": cmd_ui, "app": cmd_app, "install-app": cmd_install_app,
     "daily": cmd_daily, "fcsl": cmd_fcsl}[a.cmd](a)


if __name__ == "__main__":
    main()
