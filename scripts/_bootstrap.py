"""Shared script setup: import path, logging, run manifests.

Every script writes a JSON manifest next to its outputs recording the git commit,
package versions, the dataset root, and a timestamp. Reproducibility claims that
cannot say *which* code produced a number are not claims.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RESULTS = REPO / "results"
FIGURES = REPO / "figures"
LOGS = RESULTS / "logs"


def setup_logging(name: str, preserve: bool = False) -> logging.Logger:
    """Console + file logging.

    ``preserve=True`` writes to a timestamped file that no later run can
    overwrite. Confirmatory runs use it: the log *is* part of the result, and a
    sensitivity run must not be able to erase the record of the one-shot run it
    is a sensitivity to.
    """
    LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if preserve:
        # Never clobber a preserved log. Two runs can share a timestamp to the
        # second, so fall through to a counter rather than crashing on collision.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = LOGS / f"{name}_{stamp}.log"
        n = 1
        while path.exists() and path.stat().st_size > 0:
            path = LOGS / f"{name}_{stamp}_{n}.log"
            n += 1
        mode = "w"
    else:
        path, mode = LOGS / f"{name}.log", "w"
    fh = logging.FileHandler(path, mode=mode, encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s"))
    logger.addHandler(fh)
    return logger


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                               capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip() or "unknown"
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def provenance(extra: dict | None = None) -> dict:
    import os

    import mne
    import numpy
    import pandas
    import scipy

    import streef

    prov = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "streef_version": streef.__version__,
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {"mne": mne.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "pandas": pandas.__version__},
        "streef_root": os.environ.get("STREEF_ROOT", ""),
    }
    if extra:
        prov.update(extra)
    return prov


class _Encoder(json.JSONEncoder):
    def default(self, o):
        import numpy as np
        import pandas as pd

        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.DataFrame):
            return f"<DataFrame {o.shape}>"
        if isinstance(o, Path):
            return str(o)
        return str(o)


def write_json(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, cls=_Encoder)
    return path


def write_table(df, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
