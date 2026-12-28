"""FinCatch Catalyst Index (FCI) — stock selection and holdings workflows.

Where state lives:
  repo mode  (a source checkout, the default): everything under the repo root, as before.
  app mode   (FCI_HOME set, e.g. by the `fci` app): data, output, portfolio, config and .env under FCI_HOME.
             Read-only seed files (config.json, reference data, the dashboard) come from the checkout or,
             in an installed package, from fcsl/_seed/; `fci` copies them into FCI_HOME on first run.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT if (ROOT / "config.json").exists() else Path(__file__).resolve().parent / "_seed"


def _app_home() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FinCatch Index"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "FinCatch Index"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "fincatch-index"


# FCI_HOME wins; a source checkout runs in place; an installed package keeps per-user state in the app folder
HOME = (Path(os.environ["FCI_HOME"]).expanduser() if os.environ.get("FCI_HOME")
        else ROOT if SEED == ROOT else _app_home())
APP_MODE = HOME != ROOT
DATA = HOME / "data"
SIGNALS = DATA / "signals"
OUTPUT = HOME / "output"
PORTFOLIO = HOME / "portfolio"


def write_atomic(path: Path, data=None, *, frame=None, fmt: str = "text") -> None:
    """Write via a temp file and rename, so a run stopped mid-write (Stop now, a crash) never leaves a torn file.
    data: text; frame: a DataFrame written as fmt "parquet" or "csv"."""
    tmp = path.with_name(path.name + ".tmp")
    if frame is not None:
        frame.to_parquet(tmp) if fmt == "parquet" else frame.to_csv(tmp, index=False)
    else:
        tmp.write_text(data)
    tmp.replace(path)


def load_config(path: Path | None = None) -> dict:
    f = path or (HOME / "config.json" if (HOME / "config.json").exists() else SEED / "config.json")
    return json.loads(f.read_text())
