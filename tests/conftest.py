"""Shared fixtures.

Tests are split into two kinds:

* **synthetic** -- run anywhere, no dataset needed. These are the trust tests.
* **dataset**   -- need ``$STREEF_ROOT``; skipped with a clear reason when absent,
  so a stranger cloning this repository gets a green suite instead of a wall of
  errors about a 45 GB download.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

requires_dataset = pytest.mark.skipif(
    not os.environ.get("STREEF_ROOT"),
    reason="STREEF_ROOT is not set (OpenNeuro ds005448 required for dataset tests)",
)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    """Generate the synthetic BrainVision trust suite once per session."""
    from synth_brainvision import main

    out = tmp_path_factory.mktemp("synth")
    main(str(out))
    return out


@pytest.fixture(scope="session")
def synth_manifest(synth_dir) -> dict:
    import json

    with open(synth_dir / "MANIFEST.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def dataset_root() -> Path:
    from streef.io import dataset_root as _root

    return _root()


@pytest.fixture(scope="session")
def sub01_run(dataset_root):
    from streef.io import find_runs

    return find_runs("01", dataset_root)[0]


@pytest.fixture(scope="session")
def sub01_cmap(sub01_run, dataset_root):
    from streef.channel_mapping import build_channel_map

    return build_channel_map(sub01_run, dataset_root)
