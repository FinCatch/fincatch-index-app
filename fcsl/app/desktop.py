"""The Mac app: the same local server as `fci ui`, shown in a native window (WebKit via pywebview) instead
of a browser tab. `fci install-app` puts a FinCatch Index.app in ~/Applications that launches it.

Without pywebview (e.g. on Linux) `fci app` falls back to the browser.
"""
from __future__ import annotations

import plistlib
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
import webbrowser
from pathlib import Path

from .server import bind

NAME = "FinCatch Portfolio Builder"
OLD_NAME = "FinCatch Index"                # the app's name before 0.16; its bundle is replaced (see _migrate_bundle)
BUNDLE_ID = "io.fincatch.index"            # unchanged, so macOS keeps treating it as the same app
ICON = Path(__file__).resolve().parent / "static" / "AppIcon.icns"


def _brand_process() -> None:
    """The process is Homebrew's Python, so macOS would show 'Python' and its rocket icon in the Dock and
    menu bar. Rename and re-icon it before the window opens."""
    try:
        from Foundation import NSBundle
        info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = NAME
    except Exception:  # noqa: BLE001 — cosmetic only
        pass


def _set_icon() -> None:
    try:
        from AppKit import NSApplication, NSImage
        img = NSImage.alloc().initWithContentsOfFile_(str(ICON))
        if img is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(img)
    except Exception:  # noqa: BLE001
        pass


def run(port: int = 8765) -> None:
    srv, url = bind(port)
    if srv is not None:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        import webview
    except ImportError:
        print(f"{NAME}: native window not available (pip install pywebview); opening {url} in the browser")
        webbrowser.open(url)
        if srv is not None:
            threading.Event().wait()   # keep serving until Ctrl+C
        return
    if sys.platform == "darwin":       # liquid glass under a transparent title bar (macOS only)
        _migrate_bundle()
        _brand_process()
        win = webview.create_window(NAME, url + "?native=1", width=1240, height=880, min_size=(900, 620),
                                    transparent=True, vibrancy=True, background_color="#000000")
        win.events.shown += lambda: _glass(win)
    else:                              # Windows: a normal window (Edge WebView2)
        win = webview.create_window(NAME, url, width=1240, height=880, min_size=(900, 620))
    if srv is not None:
        win.events.closed += srv.shutdown
    webview.start(_set_icon if sys.platform == "darwin" else None)


def _glass(win) -> None:
    """Liquid-glass window: the page sits on the macOS translucent material, under a transparent title bar
    (traffic lights float over the content; the page leaves room for them and makes its top bar a drag
    region). pywebview's own vibrancy view gets the adaptive sidebar material."""
    try:
        import AppKit
        from PyObjCTools import AppHelper
    except ImportError:
        return

    def views(v):
        yield v
        for sub in v.subviews() or []:
            yield from views(sub)

    def apply():
        w = win.native
        if w is None:
            return
        w.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameAqua))   # light, whatever the Mac uses
        w.setStyleMask_(w.styleMask() | AppKit.NSWindowStyleMaskFullSizeContentView)
        w.setTitlebarAppearsTransparent_(True)
        w.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        w.setMovableByWindowBackground_(False)
        w.setHasShadow_(True)
        frame = w.contentView().superview()
        for v in views(frame):
            if isinstance(v, AppKit.NSVisualEffectView):
                v.setMaterial_(AppKit.NSVisualEffectMaterialSidebar)
                v.setState_(AppKit.NSVisualEffectStateActive)
        try:                                          # pywebview paints the title bar opaque; clear it
            frame.subviews().lastObject().setBackgroundColor_(AppKit.NSColor.clearColor())
        except Exception:  # noqa: BLE001
            pass
        w.invalidateShadow()

    AppHelper.callAfter(apply)


def _migrate_bundle(apps: Path | None = None) -> None:
    """The rename to FinCatch Portfolio Builder: write the new ~/Applications bundle next to the old FinCatch Index.app,
    and remove the old one once the app is running from somewhere else (never the bundle this process runs from)."""
    apps = apps or Path.home() / "Applications"
    old, new = apps / f"{OLD_NAME}.app", apps / f"{NAME}.app"
    if not old.exists():
        return
    try:
        if not new.exists():
            install_app(apps)
        elif str(old) not in sys.executable:
            shutil.rmtree(old)
            lsregister = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework"
                          "/Support/lsregister")
            if Path(lsregister).exists():
                subprocess.run([lsregister, "-u", str(old)], capture_output=True)
    except Exception:  # noqa: BLE001 — the app works from either bundle; tidying up can wait for the next launch
        pass


def install_app(dest: Path | None = None) -> Path:
    """Write ~/Applications/FinCatch Portfolio Builder.app: a small bundle whose launcher runs `fci app`. It points at
    the stable `fci` on PATH (e.g. /opt/homebrew/bin/fci), so it keeps working across upgrades."""
    if sys.platform != "darwin":
        raise SystemExit("install-app is for macOS; use `fci ui` here")
    fci = shutil.which("fci") or sys.argv[0]
    if "/Cellar/" in fci:                                  # versioned path: use the prefix symlink instead
        fci = fci.split("/Cellar/")[0] + "/bin/fci"
    app = (dest or Path.home() / "Applications") / f"{NAME}.app"
    if app.exists():
        shutil.rmtree(app)
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Resources").mkdir()
    shutil.copy(ICON, app / "Contents" / "Resources" / "AppIcon.icns")
    launcher = app / "Contents" / "MacOS" / NAME
    launcher.write_text(_launcher(fci))
    launcher.chmod(0o755)
    with (app / "Contents" / "Info.plist").open("wb") as f:
        plistlib.dump({"CFBundleName": NAME, "CFBundleDisplayName": NAME, "CFBundleIdentifier": BUNDLE_ID,
                       "CFBundleExecutable": NAME, "CFBundleIconFile": "AppIcon", "CFBundlePackageType": "APPL",
                       "CFBundleShortVersionString": _version(), "LSMinimumSystemVersion": "11.0",
                       "NSHighResolutionCapable": True, "LSApplicationCategoryType": "public.app-category.finance"}, f)
    _warm(launcher)
    lsregister = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework"
                  "/Support/lsregister")
    if Path(lsregister).exists():                          # refresh Launchpad / Spotlight / icon cache
        subprocess.run([lsregister, "-f", str(app)], capture_output=True)
    return app


def _stable(path: str) -> str:
    """Homebrew's versioned Cellar path -> its stable opt/ path, which survives upgrades."""
    return re.sub(r"/Cellar/([^/]+)/[^/]+/", r"/opt/\1/", path)


def _launcher(fci: str) -> str:
    """The bundle's executable. It runs a copy of the Python interpreter placed inside this .app, so macOS
    attributes the process to FinCatch Index (name and icon in the Dock, app switcher and Stage Manager)
    rather than to Python.app. The copy is refreshed when Homebrew's Python changes; if anything is
    missing it falls back to plain `fci app`."""
    py = _stable(str(Path(sys.base_prefix) / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python"))
    site = _stable(sysconfig.get_paths()["purelib"])
    boot = (f"import site,sys; s={site!r}; site.addsitedir(s); sys.path.remove(s); sys.path.insert(0, s); "
            "sys.argv=['fci','app',*sys.argv[1:]]; from fcsl.app.cli import main; main()")
    return f"""#!/bin/sh
# {NAME}: runs the app from inside this bundle (see fcsl/app/desktop.py)
dir="$(cd "$(dirname "$0")" && pwd)"
py="{py}"
rt="$dir/{NAME} Runtime"
if [ -x "$py" ] && [ -d "{site}" ]; then
  cmp -s "$py" "$rt" || cp -f "$py" "$rt"
  exec "$rt" -s -c "{boot}" "$@"
fi
exec "{fci}" app "$@"
"""


def _warm(launcher: Path) -> None:
    """Place the interpreter copy and run it once now, so macOS's first-run scan of the new binary and the
    cold module loads happen during install, not on the first launch (~10 s otherwise)."""
    m = re.search(r'^py="(.+)"$', launcher.read_text(), re.M)
    rt = launcher.parent / f"{NAME} Runtime"
    if m and Path(m.group(1)).exists():
        shutil.copy2(m.group(1), rt)
        site = _stable(sysconfig.get_paths()["purelib"])
        subprocess.run([str(rt), "-s", "-c", f"import site; site.addsitedir({site!r}); import webview, AppKit, fcsl.app.server"],
                       capture_output=True, timeout=120)


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("fincatch-index")
    except Exception:  # noqa: BLE001
        return "0"
