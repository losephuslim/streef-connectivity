"""A minimal BrainVision streaming reader, used **only** to check MNE.

Scope, deliberately narrow (D-002 rev.1): this reads BINARY / MULTIPLEXED /
IEEE_FLOAT_32 and nothing else. It is not a BrainVision parser, not a BIDS
reader, and no scientific result depends on it. If a file does not match that
layout it raises rather than adapting.

Why it exists: raw sample access should not be a black box. The whole reader is
one address calculation ::

    byte_offset = (sample_index * n_channels + channel_index) * 4

because MULTIPLEXED means all channels of one sample sit next to each other, and
a BrainVision ``.eeg`` file has **no header** -- byte 0 is sample 0, channel 0.

What this catches that MNE-vs-MNE never would: an independent implementation of
that formula disagreeing with MNE's. What it cannot catch: channel *identity*
errors, because both readers take channel order from the same vhdr. That is
:mod:`streef.channel_mapping`'s job.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import DatasetError, parse_vhdr

DTYPE = np.dtype("<f4")   # BrainVision v1.0 binary is little-endian IEEE float32
ITEMSIZE = DTYPE.itemsize


class BrainVisionStream:
    """Random-access reader over one ``.eeg`` file.

    Values are returned in **microvolts**, exactly as stored: the header's
    per-channel resolution is 1 with the unit field omitted (= µV) for every
    channel in this dataset, so no scaling is applied. That is verified in
    :meth:`_check_resolution` rather than assumed.
    """

    def __init__(self, vhdr: str | Path):
        self.vhdr = Path(vhdr)
        info = parse_vhdr(self.vhdr)

        if info["data_format"] != "BINARY" or info["data_orientation"] != "MULTIPLEXED":
            raise DatasetError(
                f"{self.vhdr.name}: this reader handles BINARY/MULTIPLEXED only, got "
                f"{info['data_format']}/{info['data_orientation']}"
            )
        if info["binary_format"] != "IEEE_FLOAT_32":
            raise DatasetError(
                f"{self.vhdr.name}: this reader handles IEEE_FLOAT_32 only, got "
                f"{info['binary_format']}"
            )

        self.ch_names: list[str] = info["ch_names"]
        self.n_channels: int = info["n_channels"]
        self.eeg_path = self.vhdr.parent / info["data_file"]
        if not self.eeg_path.is_file():
            raise DatasetError(f"{self.vhdr.name}: DataFile {info['data_file']} not found")

        self._check_resolution()

        n_bytes = self.eeg_path.stat().st_size
        self.frame_bytes = self.n_channels * ITEMSIZE
        if n_bytes % self.frame_bytes:
            raise DatasetError(
                f"{self.eeg_path.name}: {n_bytes} bytes is not a whole number of "
                f"{self.n_channels}-channel frames ({self.frame_bytes} bytes each)."
            )
        self.n_samples = n_bytes // self.frame_bytes
        self._mm: np.memmap | None = None

    def _check_resolution(self) -> None:
        """Every channel must declare resolution 1 with no unit override."""
        offenders = []
        section = False
        with open(self.vhdr, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("["):
                    section = s.strip("[]").strip().lower() == "channel infos"
                    continue
                if not section or "=" not in s:
                    continue
                key, _, value = s.partition("=")
                parts = value.split(",")
                res = parts[2].strip() if len(parts) > 2 else ""
                unit = parts[3].strip() if len(parts) > 3 else ""
                if res not in ("", "1") or unit not in ("", "µV", "uV"):
                    offenders.append(f"{key}={value}")
        if offenders:
            raise DatasetError(
                f"{self.vhdr.name}: this reader assumes resolution 1 µV per channel; "
                f"offending entries: {offenders[:5]}"
            )

    # ------------------------------------------------------------------ core --
    @property
    def memmap(self) -> np.memmap:
        """Read-only memory map shaped ``(n_samples, n_channels)``.

        C-order over that shape *is* the multiplexed layout, so no transpose or
        reshape trickery is involved; the array view and the file agree byte for
        byte. ``mode='r'`` enforces the read-only rule on raw data.
        """
        if self._mm is None:
            self._mm = np.memmap(
                self.eeg_path, dtype=DTYPE, mode="r",
                shape=(self.n_samples, self.n_channels),
            )
        return self._mm

    def byte_offset(self, sample: int, channel: int) -> int:
        """Byte address of one value. The entire reader, in one line."""
        if not 0 <= sample < self.n_samples:
            raise IndexError(f"sample {sample} outside [0, {self.n_samples})")
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"channel {channel} outside [0, {self.n_channels})")
        return (sample * self.n_channels + channel) * ITEMSIZE

    def read_value(self, sample: int, channel: int) -> float:
        """One value, read by seeking to its byte address.

        Independent of :meth:`read_segment`: it uses ``seek``/``read`` rather than
        the memmap, so the two paths can disagree if the address maths is wrong.
        """
        with open(self.eeg_path, "rb") as fh:
            fh.seek(self.byte_offset(sample, channel))
            buf = fh.read(ITEMSIZE)
        if len(buf) != ITEMSIZE:
            raise DatasetError(
                f"short read at sample={sample} channel={channel}: got {len(buf)} bytes"
            )
        return float(np.frombuffer(buf, dtype=DTYPE)[0])

    def read_segment(self, start: int, stop: int,
                     channels: list[int] | None = None) -> np.ndarray:
        """Samples ``[start, stop)`` as ``(n_samples, n_channels)`` in µV.

        Out-of-range requests raise. They are never padded and never clipped:
        a silently shortened epoch is a wrong epoch (CLAUDE.md 개정 2).
        """
        if stop <= start:
            raise ValueError(f"empty segment requested: [{start}, {stop})")
        if start < 0 or stop > self.n_samples:
            raise IndexError(
                f"segment [{start}, {stop}) outside recording of "
                f"{self.n_samples} samples -- caller must handle the boundary, "
                "this reader will not pad."
            )
        block = np.asarray(self.memmap[start:stop], dtype=np.float64)
        return block if channels is None else block[:, channels]

    def close(self) -> None:
        self._mm = None

    def __enter__(self) -> "BrainVisionStream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"BrainVisionStream({self.eeg_path.name}, "
                f"{self.n_samples} samples x {self.n_channels} ch)")


def compare_with_mne(paths, n_windows: int = 8, window: int = 512,
                     seed: int = 0, rng: np.random.Generator | None = None) -> dict:
    """Cross-validate the canonical reader against this one on random windows.

    Both readers are asked for the same ``[start, stop)`` span and the same
    channels; MNE's volts are converted back to µV. Returns the worst absolute
    disagreement seen, in µV.
    """
    from .io import read_segment_uv

    rng = rng or np.random.default_rng(seed)
    stream = BrainVisionStream(paths.vhdr)
    worst = 0.0
    checks = []
    for _ in range(n_windows):
        start = int(rng.integers(0, max(1, stream.n_samples - window)))
        stop = start + window
        chans = sorted(rng.choice(stream.n_channels,
                                  size=min(5, stream.n_channels), replace=False).tolist())
        mine = stream.read_segment(start, stop, channels=chans).T   # (ch, time)
        theirs = read_segment_uv(paths, start, stop, picks=chans)
        err = float(np.max(np.abs(mine - theirs)))
        worst = max(worst, err)
        checks.append({"start": start, "stop": stop, "channels": chans, "max_abs_err_uv": err})

    # Independently confirm the seek path agrees with the memmap path.
    seek_err = 0.0
    for _ in range(n_windows):
        s = int(rng.integers(0, stream.n_samples))
        c = int(rng.integers(0, stream.n_channels))
        seek_err = max(seek_err, abs(stream.read_value(s, c)
                                     - float(stream.memmap[s, c])))
    stream.close()
    return {
        "run": paths.label,
        "n_windows": n_windows,
        "window_samples": window,
        "max_abs_err_uv": worst,
        "max_abs_err_seek_vs_memmap_uv": seek_err,
        "checks": checks,
    }
