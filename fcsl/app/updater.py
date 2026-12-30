"""Keeping the app up to date: check GitHub for a newer release, and install it in one step.

- macOS (Homebrew): `brew upgrade fincatch-index`, then the app restarts itself.
- Windows: download FinCatch-Index-Setup.exe, check its SHA-256 against the digest GitHub publishes for the asset,
  run it silently with /RELAUNCH (the installer reopens the app), and close the app so its files can be replaced.
- Anything else (a source checkout, `pip install`): the app only says a new version exists.

Never during a run (the caller checks), and a failed update leaves the installed version as it was. "Update
automatically" (update.json) applies a new version when the app starts.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .. import HOME, write_atomic

REPO = "FinCatch/fincatch-portfolio-builder"   # renamed from fincatch-index-app; GitHub redirects the old name
ASSET = "FinCatch-Portfolio-Builder-Setup.exe"
OLD_ASSET = "FinCatch-Index-Setup.exe"         # releases carry both names, so pre-0.16 updaters keep working
PREFS = HOME / "update.json"
LOG = HOME / "logs" / "update.log"
CHECK_EVERY = 3 * 3600


def _ver(v: str) -> tuple:
    try:
        return tuple(int(x) for x in str(v).lstrip("v").split(".")[:3])
    except ValueError:
        return (0,)


def method() -> str:
    """How this copy of the app was installed: 'windows', 'brew' or 'none' (no one-step update)."""
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        return "windows"
    if sys.platform == "darwin" and "/Cellar/fincatch-index/" in str(Path(__file__).resolve()) and _brew():
        return "brew"
    return "none"


def _brew() -> str | None:
    for b in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew", shutil.which("brew")):
        if b and Path(b).exists():
            return b
    return None


def prefs() -> dict:
    try:
        return {"auto": False, **json.loads(PREFS.read_text())}
    except (OSError, ValueError):
        return {"auto": False}


def set_auto(on: bool) -> dict:
    write_atomic(PREFS, json.dumps({**prefs(), "auto": bool(on)}))
    return prefs()


_CACHE: dict = {"at": 0.0, "latest": None}
State = {"state": "idle", "version": None, "error": None}     # idle | working | done (restart) | failed


def latest(force: bool = False) -> dict | None:
    """The newest public release: version, notes link, and the Windows installer's URL and SHA-256."""
    if not force and _CACHE["latest"] and time.time() - _CACHE["at"] < CHECK_EVERY:
        return _CACHE["latest"]
    try:
        req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "fincatch-portfolio-builder"})
        with urllib.request.urlopen(req, timeout=10) as r:
            j = json.loads(r.read())
    except Exception:  # noqa: BLE001 — offline or rate-limited: try again later
        return _CACHE["latest"]
    assets = {a.get("name"): a for a in j.get("assets") or []}
    exe = assets.get(ASSET) or assets.get(OLD_ASSET) or {}
    digest = str(exe.get("digest") or "")
    _CACHE.update(at=time.time(), latest={
        "version": str(j.get("tag_name", "")).lstrip("v"), "notes": j.get("html_url"),
        "exe_url": exe.get("browser_download_url"), "exe_sha256": digest[7:] if digest.startswith("sha256:") else None})
    return _CACHE["latest"]


def status(current: str, force: bool = False) -> dict:
    lt = latest(force) or {}
    newer = bool(lt.get("version")) and current != "dev" and _ver(lt["version"]) > _ver(current)
    return {"current": current, "latest": lt.get("version"), "notes": lt.get("notes"), "available": newer,
            "method": method(), "auto": prefs()["auto"], **State}


KEEP_LINES = 200


def _log(msg: str) -> None:
    """Append to logs/update.log, keeping its last KEEP_LINES lines (each Mac update adds Homebrew's output)."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    old = LOG.read_text(errors="replace").splitlines() if LOG.exists() else []
    new = (time.strftime("%Y-%m-%d %H:%M:%S ") + msg).splitlines()
    LOG.write_text("\n".join((old + new)[-KEEP_LINES:]) + "\n")


def apply(current: str, on_quit) -> dict:
    """Start installing the newest release in the background; on_quit() closes the app (Windows)."""
    if State["state"] == "working":
        return State
    st = status(current, force=True)
    if not st["available"]:
        return {**State, "error": "You already have the newest version."}
    if st["method"] == "none":
        return {**State, "error": "This copy of the app can't update itself. Download the new version from the website."}
    State.update(state="working", version=st["latest"], error=None)
    threading.Thread(target=_brew_upgrade if st["method"] == "brew" else _windows_install,
                     args=(st["latest"], on_quit), daemon=True).start()
    return State


def _fail(msg: str) -> None:
    _log("failed: " + msg)
    State.update(state="failed", error=msg)


def _brew_upgrade(version: str, on_quit) -> None:
    brew = _brew()
    env = {**os.environ, "HOMEBREW_NO_AUTO_UPDATE": "1"}   # brew update runs first, once
    _log(f"brew upgrade to {version}")
    try:
        subprocess.run([brew, "update", "--quiet"], capture_output=True, text=True, timeout=600, env=env)
        r = subprocess.run([brew, "upgrade", "fincatch-index"], capture_output=True, text=True, timeout=1800, env=env)
    except subprocess.TimeoutExpired:
        return _fail("Homebrew took too long; try again later.")
    _log(r.stdout[-2000:] + r.stderr[-2000:])
    if r.returncode != 0:
        return _fail("Homebrew couldn't update the app; run `brew upgrade fincatch-index` in Terminal to see why.")
    State.update(state="done", error=None)


def _windows_install(version: str, on_quit) -> None:
    lt = latest() or {}
    url, want = lt.get("exe_url"), (lt.get("exe_sha256") or "").lower()
    if not url or not want:
        return _fail("The new installer isn't published yet; try again in a few minutes.")
    dst = Path(tempfile.gettempdir()) / f"FinCatch-Portfolio-Builder-Setup-{version}.exe"
    _log(f"download {url}")
    try:
        h = hashlib.sha256()
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fincatch-portfolio-builder"}), timeout=60) as r, \
                dst.open("wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
    except Exception as e:  # noqa: BLE001
        return _fail(f"Couldn't download the new version ({e.__class__.__name__}); check your connection.")
    if h.hexdigest() != want:                       # never run a file that isn't the one GitHub published
        dst.unlink(missing_ok=True)
        return _fail("The download didn't match the published installer, so it wasn't run.")
    _log("installer verified; running it silently and closing the app")
    subprocess.Popen([str(dst), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/RELAUNCH"],
                     creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                     close_fds=True)
    State.update(state="installing")
    time.sleep(1.5)
    on_quit()


def restart() -> None:
    """After a Homebrew update: start the new version, then close this one."""
    apps = Path.home() / "Applications"
    app = next((a for a in (apps / "FinCatch Portfolio Builder.app", apps / "FinCatch Index.app") if a.exists()), apps / "none")
    cmd = f"sleep 2; open {json.dumps(str(app))}" if app.exists() else "sleep 2; /opt/homebrew/bin/fci app || /usr/local/bin/fci app"
    subprocess.Popen(["/bin/sh", "-c", cmd], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
