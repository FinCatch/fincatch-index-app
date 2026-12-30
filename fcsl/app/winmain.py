"""Entry point of the Windows build (packaging/windows/fci.spec), two executables over one set of libraries:

  FinCatch Portfolio Builder.exe  the app window (no console)
  fci-engine.exe ARGS      `python -m fcsl ARGS`: the update jobs the app starts in the background, hidden
                           (cli.engine_cmd); a console program so their progress lines reach the app
  fci-engine.exe --selftest   checks a fresh build (run by the build workflow)
"""
from __future__ import annotations

import sys
from pathlib import Path


def selftest() -> int:
    """Every heavy dependency imports, text is UTF-8, the local server answers, and an engine job starts."""
    import json
    import os
    import subprocess
    import tempfile
    import threading
    import urllib.request

    os.environ["FCI_HOME"] = tempfile.mkdtemp(prefix="fci-selftest-")
    import httpx, ib_async, numpy, pandas, pyarrow, pydantic, scipy.optimize, webview, yfinance  # noqa: F401,E401
    if sys.platform == "win32":
        import webview.platforms.winforms  # noqa: F401  (the Windows window: pythonnet + WebView2)
    assert sys.flags.utf8_mode, "the build must run in UTF-8 mode"
    from fcsl.app.cli import _child_env, engine_cmd, ensure_home
    from fcsl.app.server import bind
    ensure_home()
    assert (Path(os.environ["FCI_HOME"]) / "config.json").exists(), "seed data missing from the build"
    srv, url = bind(8799)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with urllib.request.urlopen(url + "api/state", timeout=30) as r:
        state = json.load(r)
    with urllib.request.urlopen(url, timeout=30) as r:
        assert b"FinCatch" in r.read(), "the app page is missing"
    out = subprocess.run(engine_cmd("--help"), env=_child_env(), capture_output=True, text=True, timeout=180)
    assert out.returncode == 0 and "daily" in out.stdout, out.stdout + out.stderr
    srv.shutdown()
    print(f"selftest ok: version {state.get('version')}, home {os.environ['FCI_HOME']}, engine ok", flush=True)
    return 0


def main() -> None:
    engine = Path(sys.executable).stem.lower() == "fci-engine" or (len(sys.argv) > 1 and sys.argv[1] == "--engine")
    if engine:
        args = sys.argv[1:]
        if args[:1] == ["--engine"]:
            args = args[1:]
        if args[:1] == ["--selftest"]:
            sys.exit(selftest())
        import runpy
        sys.argv = ["fcsl", *args]
        runpy.run_module("fcsl", run_name="__main__", alter_sys=True)
        return
    from fcsl.app.cli import main as cli
    if len(sys.argv) == 1:
        sys.argv.append("app")
    cli()


if __name__ == "__main__":
    main()
