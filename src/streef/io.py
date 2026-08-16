"""Dataset discovery and the canonical raw reader.

MNE is the canonical reader for all downstream science (D-002 rev.1). The custom
reader in :mod:`streef.raw_reader` exists only to check MNE independently.

Raw data is read-only: nothing in this package opens a dataset file for writing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

_ENV_VAR = "STREEF_ROOT"


class DatasetError(RuntimeError):
    """Raised when the dataset is missing, incomplete, or internally inconsistent.

    Always an error, never a warning: a half-found dataset silently analysed is
    worse than a crash: this package never warns and continues.
    """


def dataset_root() -> Path:
    """Location of the BIDS dataset, from ``$STREEF_ROOT``."""
    raw = os.environ.get(_ENV_VAR)
    if not raw:
        raise DatasetError(
            f"{_ENV_VAR} is not set. Point it at the ds005448 (STReEF) BIDS root, e.g.\n"
            f'  PowerShell:  $env:{_ENV_VAR} = "C:\\path\\to\\07.STReEF"\n'
            f'  bash:        export {_ENV_VAR}="/path/to/07.STReEF"\n'
            "The dataset is not redistributed with this repository "
            "(OpenNeuro ds005448)."
        )
    root = Path(raw)
    if not root.is_dir():
        raise DatasetError(f"{_ENV_VAR}={root} is not a directory.")
    if not (root / "dataset_description.json").is_file():
        raise DatasetError(
            f"{_ENV_VAR}={root} does not look like a BIDS root "
            "(no dataset_description.json)."
        )
    return root


def subject_label(sub: str) -> str:
    return f"sub-STREEF{sub}"


@dataclass(frozen=True)
class RunPaths:
    """Every file belonging to one SPES run. Constructed only via :func:`find_runs`."""

    subject: str          # "01"
    run: str              # "021250"
    vhdr: Path
    eeg: Path
    events: Path
    channels: Path
    ieeg_json: Path
    electrodes: Path

    @property
    def label(self) -> str:
        return f"sub-{self.subject}_run-{self.run}"


def find_runs(sub: str, root: Path | None = None) -> list[RunPaths]:
    """All SPES runs for one subject, ordered by run label."""
    root = root or dataset_root()
    ieeg = root / subject_label(sub) / "ses-1" / "ieeg"
    if not ieeg.is_dir():
        raise DatasetError(f"No ieeg directory for sub-{sub}: {ieeg}")

    electrodes = list(ieeg.glob("*_electrodes.tsv"))
    if len(electrodes) != 1:
        raise DatasetError(
            f"sub-{sub}: expected exactly 1 electrodes.tsv, found {len(electrodes)}"
        )

    runs: list[RunPaths] = []
    for vhdr in sorted(ieeg.glob("*_ieeg.vhdr")):
        stem = vhdr.name[: -len("_ieeg.vhdr")]
        run = stem.split("_run-")[1].split("_")[0]
        paths = RunPaths(
            subject=sub,
            run=run,
            vhdr=vhdr,
            eeg=ieeg / f"{stem}_ieeg.eeg",
            events=ieeg / f"{stem}_events.tsv",
            channels=ieeg / f"{stem}_channels.tsv",
            ieeg_json=ieeg / f"{stem}_ieeg.json",
            electrodes=electrodes[0],
        )
        missing = [p.name for p in (paths.eeg, paths.events, paths.channels,
                                    paths.ieeg_json) if not p.is_file()]
        if missing:
            raise DatasetError(f"{paths.label}: missing companion files {missing}")
        runs.append(paths)

    if not runs:
        raise DatasetError(f"sub-{sub}: no *_ieeg.vhdr found in {ieeg}")
    return runs


def all_runs(subjects=config.ALL_SUBJECTS, root: Path | None = None) -> list[RunPaths]:
    root = root or dataset_root()
    return [r for s in subjects for r in find_runs(s, root)]


# --------------------------------------------------------------- metadata ----

def read_tsv(path: Path) -> pd.DataFrame:
    """BIDS TSV -> DataFrame. 'n/a' becomes NaN; everything else stays a string
    unless pandas can type it. Never silently drops rows."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return df.replace({"n/a": np.nan})


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def parse_vhdr(path: Path) -> dict:
    """Minimal BrainVision header parse: the fields the pipeline actually depends on.

    Deliberately not a general parser -- it reads the Common/Binary Infos and the
    channel names, and nothing else.
    """
    section = None
    common: dict[str, str] = {}
    binary: dict[str, str] = {}
    ch_names: list[tuple[int, str]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("["):
                section = line.strip("[]").strip().lower()
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            if section == "common infos":
                common[key] = value
            elif section == "binary infos":
                binary[key] = value
            elif section == "channel infos" and key.lower().startswith("ch"):
                idx = int(key[2:])
                ch_names.append((idx, value.split(",")[0]))

    ch_names.sort()
    expected = list(range(1, len(ch_names) + 1))
    if [i for i, _ in ch_names] != expected:
        raise DatasetError(f"{path.name}: channel entries are not Ch1..ChN contiguous")

    info = {
        "data_file": common.get("DataFile"),
        "data_format": common.get("DataFormat"),
        "data_orientation": common.get("DataOrientation"),
        "n_channels": int(common["NumberOfChannels"]),
        "sampling_interval_us": float(common["SamplingInterval"]),
        "binary_format": binary.get("BinaryFormat"),
        "ch_names": [n for _, n in ch_names],
    }
    if len(info["ch_names"]) != info["n_channels"]:
        raise DatasetError(
            f"{path.name}: NumberOfChannels={info['n_channels']} but "
            f"{len(info['ch_names'])} channel entries"
        )
    return info


def check_vhdr_assumptions(path: Path) -> dict:
    """The pipeline supports exactly one on-disk layout. Verify, do not assume.

    All 18 runs of ds005448 are BINARY / MULTIPLEXED / IEEE_FLOAT_32 / 2048 Hz.
    """
    info = parse_vhdr(path)
    problems = []
    if info["data_format"] != "BINARY":
        problems.append(f"DataFormat={info['data_format']!r}, expected 'BINARY'")
    if info["data_orientation"] != "MULTIPLEXED":
        problems.append(
            f"DataOrientation={info['data_orientation']!r}, expected 'MULTIPLEXED'"
        )
    if info["binary_format"] != "IEEE_FLOAT_32":
        problems.append(
            f"BinaryFormat={info['binary_format']!r}, expected 'IEEE_FLOAT_32'"
        )
    implied_fs = 1e6 / info["sampling_interval_us"]
    if abs(implied_fs - config.FS) > 0.01:
        problems.append(
            f"SamplingInterval implies {implied_fs:.6f} Hz, expected ~{config.FS}"
        )
    if problems:
        raise DatasetError(f"{path.name}: unsupported header:\n  " + "\n  ".join(problems))
    info["implied_sfreq"] = implied_fs
    return info


def expected_n_samples(paths: RunPaths) -> int:
    """Total samples implied by file size. Errors if the size is not an exact multiple."""
    info = parse_vhdr(paths.vhdr)
    n_bytes = paths.eeg.stat().st_size
    frame = info["n_channels"] * 4
    if n_bytes % frame:
        raise DatasetError(
            f"{paths.eeg.name}: {n_bytes} bytes is not a multiple of "
            f"{info['n_channels']} channels x 4 bytes. File is truncated or the "
            "header is wrong."
        )
    return n_bytes // frame


# ------------------------------------------------------------- MNE reader ----

@lru_cache(maxsize=4)
def _cached_raw(vhdr: str, preload: bool):
    import mne

    with mne.utils.use_log_level("error"):
        return mne.io.read_raw_brainvision(vhdr, preload=preload, verbose="error")


def read_raw(paths: RunPaths, preload: bool = False):
    """Canonical reader. ``preload=False`` by default -- these files are 1.5-3.5 GB.

    Returns an ``mne.io.Raw`` whose data is in **volts** (MNE scales the µV file
    values by 1e-6). Use :func:`read_segment_uv` to get µV back.
    """
    return _cached_raw(str(paths.vhdr), preload)


def read_segment_uv(paths: RunPaths, start: int, stop: int,
                    picks: list[int] | None = None) -> np.ndarray:
    """Samples ``[start, stop)`` as ``(n_picks, n_samples)`` in **microvolts**.

    ``picks`` are indices into the vhdr channel order. Reads only the requested
    span from disk -- the full recording is never materialised.
    """
    if stop <= start:
        raise ValueError(f"empty segment requested: [{start}, {stop})")
    raw = read_raw(paths, preload=False)
    if start < 0 or stop > raw.n_times:
        raise IndexError(
            f"segment [{start}, {stop}) outside recording of {raw.n_times} samples"
        )
    data = raw.get_data(picks=picks, start=start, stop=stop)
    return data * 1e6


def raw_summary(paths: RunPaths) -> dict:
    """Header facts used by validation. Cheap: no sample data is read."""
    info = check_vhdr_assumptions(paths.vhdr)
    sidecar = read_json(paths.ieeg_json)
    n_samples = expected_n_samples(paths)
    raw = read_raw(paths, preload=False)
    return {
        "subject": paths.subject,
        "run": paths.run,
        "n_channels_vhdr": info["n_channels"],
        "n_channels_mne": len(raw.ch_names),
        "n_samples_from_filesize": n_samples,
        "n_times_mne": int(raw.n_times),
        "sfreq_mne": float(raw.info["sfreq"]),
        "sfreq_used": config.FS,
        "duration_s_at_2048": n_samples / config.FS,
        "duration_s_sidecar": sidecar.get("RecordingDuration"),
        "ch_names_match": list(raw.ch_names) == info["ch_names"],
        "eeg_bytes": paths.eeg.stat().st_size,
    }
