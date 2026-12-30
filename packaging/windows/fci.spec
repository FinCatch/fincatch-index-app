# PyInstaller spec for the Windows app (run from the repo root: pyinstaller packaging/windows/fci.spec).
# One folder, dist/FinCatch Portfolio Builder/, holding two executables over one set of libraries (fcsl/app/winmain.py):
#   FinCatch Portfolio Builder.exe  the app window, no console
#   fci-engine.exe      the background update jobs, started hidden by the app
# Both run Python in UTF-8 mode (Windows' default code page would garble the books) and unbuffered.
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

root = os.path.abspath(os.path.join(SPECPATH, "..", ".."))
datas, binaries, hidden = collect_data_files("fcsl"), [], collect_submodules("fcsl")
for pkg in ("webview", "clr_loader", "pythonnet", "curl_cffi", "yfinance", "certifi", "ib_async", "eventkit", "nest_asyncio"):
    d, b, h = collect_all(pkg)
    datas, binaries, hidden = datas + d, binaries + b, hidden + h

a = Analysis([os.path.join(root, "fcsl", "app", "winmain.py")], pathex=[root], datas=datas, binaries=binaries,
             hiddenimports=hidden + ["clr"], excludes=["tkinter", "matplotlib", "IPython", "pytest"])
pyz = PYZ(a.pure)
options = [("X utf8", None, "OPTION"), ("u", None, "OPTION")]
icon = os.path.join(root, "fcsl", "app", "static", "AppIcon.ico")
app = EXE(pyz, a.scripts, options, exclude_binaries=True, name="FinCatch Portfolio Builder", console=False, icon=icon)
engine = EXE(pyz, a.scripts, options, exclude_binaries=True, name="fci-engine", console=True, icon=icon)
coll = COLLECT(app, engine, a.binaries, a.datas, name="FinCatch Portfolio Builder")
