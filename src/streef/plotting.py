"""QC figures.

These are not decoration. Their job is to let a reader watch an electrical pulse
turn into a measured N1 and then into an EC edge, and to catch the failure modes
that numbers hide -- a stimulus artefact masquerading as a response, a
re-reference that removed the signal, a "reliable" pair that is five different
waveforms.

Every figure is generated from the same pipeline objects the analysis uses; none
re-derives anything from a shortcut.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

STIM_COLOR = "#c0392b"
N1_COLOR = "#2980b9"
GREY = "#7f8c8d"


def _style(ax, xlabel="time from stimulus (ms)", ylabel="µV"):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.5)


def _save(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _epoch_times_ms() -> np.ndarray:
    return (np.arange(config.EPOCH_N_SAMPLES) - config.T0_INDEX) * 1000.0 / config.FS


# ------------------------------------------------------------------- 1 & 2 ----

def plot_raw_segment(data_uv: np.ndarray, ch_names, start_sample: int,
                     outdir: Path, name="01_raw_segment.png",
                     stim_samples=None, title="") -> Path:
    """Continuous raw iEEG. With ``stim_samples``, marks where the pulses land."""
    n_ch, n = data_uv.shape
    t = (start_sample + np.arange(n)) / config.FS
    offset = 3 * np.nanmedian(np.nanstd(data_uv, axis=1)) or 100.0

    fig, ax = plt.subplots(figsize=(11, 0.32 * n_ch + 1.8))
    for k in range(n_ch):
        ax.plot(t, data_uv[k] + k * offset, lw=0.5, color="#2c3e50")
    ax.set_yticks(np.arange(n_ch) * offset)
    ax.set_yticklabels(ch_names, fontsize=6)
    if stim_samples is not None:
        for s in stim_samples:
            ax.axvline(s / config.FS, color=STIM_COLOR, lw=0.8, alpha=0.85)
    _style(ax, "time (s)", "channel")
    ax.set_title(title or f"raw iEEG, samples {start_sample}-{start_sample + n}")
    return _save(fig, outdir, name)


# ----------------------------------------------------------------------- 3 ----

def plot_stim_aligned_epoch(epoch_uv: np.ndarray, ch_names, outdir: Path,
                            name="03_stim_aligned_epoch.png", title="",
                            xlim=(-200, 500)) -> Path:
    """One trial, all channels, aligned to the stimulus."""
    t = _epoch_times_ms()
    offset = 3 * np.nanmedian(np.nanstd(epoch_uv, axis=1)) or 100.0
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(ch_names) + 1.8))
    for k in range(epoch_uv.shape[0]):
        ax.plot(t, epoch_uv[k] + k * offset, lw=0.5, color="#2c3e50")
    ax.axvline(0, color=STIM_COLOR, lw=1.2)
    ax.set_xlim(*xlim)
    ax.set_yticks(np.arange(len(ch_names)) * offset)
    ax.set_yticklabels(ch_names, fontsize=6)
    _style(ax, ylabel="channel")
    ax.set_title(title or "stimulus-aligned epoch")
    return _save(fig, outdir, name)


# ----------------------------------------------------------------------- 4 ----

def plot_reref_before_after(before: np.ndarray, after: np.ndarray, reference: np.ndarray,
                            ch_names, outdir: Path, name="04_adjusted_car.png",
                            n_show: int = 6, title="") -> Path:
    """Adjusted CAR: the same channels before and after, plus the reference itself.

    Showing the reference matters -- if it carries an evoked deflection, the
    re-reference is subtracting signal, not noise.
    """
    t = _epoch_times_ms()
    keep = np.arange(min(n_show, before.shape[0]))
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for k in keep:
        axes[0].plot(t, before[k], lw=0.7, label=ch_names[k])
        axes[1].plot(t, after[k], lw=0.7)
    axes[2].plot(t, reference, lw=1.0, color=STIM_COLOR)
    axes[0].set_title(title or "before adjusted CAR")
    axes[1].set_title("after adjusted CAR")
    axes[2].set_title("reference (median of the low-variance pool)")
    for ax in axes:
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_xlim(-300, 500)
        _style(ax)
    axes[0].legend(fontsize=6, ncol=3, frameon=False)
    fig.tight_layout()
    return _save(fig, outdir, name)


# ----------------------------------------------------------------------- 5 ----

def plot_artifact_window(waveform: np.ndarray, outdir: Path,
                         name="05_stim_artifact.png", title="") -> Path:
    """The 0-9 ms exclusion window, drawn on the waveform it protects.

    The pipeline does not interpolate or subtract the artefact -- it
    refuses to look inside 0-9 ms, and the detector's search window starts at
    sample offset 20 (9.77 ms). Early responses below ~9 ms are given up, and
    that concession is visible here rather than buried in a constant.
    """
    t = _epoch_times_ms()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, xlim in zip(axes, [(-50, 200), (-5, 30)]):
        ax.plot(t, waveform, lw=0.9, color="#2c3e50")
        ax.axvspan(0, config.offset_to_ms(config.N1_WINDOW_OFFSETS[0]),
                   color=STIM_COLOR, alpha=0.15,
                   label=f"excluded 0-{config.offset_to_ms(config.N1_WINDOW_OFFSETS[0]):.1f} ms")
        ax.axvspan(config.offset_to_ms(config.N1_WINDOW_OFFSETS[0]),
                   config.offset_to_ms(config.N1_WINDOW_OFFSETS[1]),
                   color=N1_COLOR, alpha=0.12, label="N1 search window")
        ax.axvline(0, color=STIM_COLOR, lw=1.0)
        ax.set_xlim(*xlim)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title or "stimulation artefact handling: exclusion, not interpolation")
    fig.tight_layout()
    return _save(fig, outdir, name)


# ------------------------------------------------------------------- 6 & 7 ----

def plot_trial_overlay(trials_uv: np.ndarray, outdir: Path,
                       name="06_trials_same_polarity.png", title="",
                       labels=None) -> Path:
    """Individual trials with their average on top.

    The point of not averaging first: five traces that agree and five that do not
    produce the same mean, and only this plot tells them apart.
    """
    t = _epoch_times_ms()
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in range(trials_uv.shape[0]):
        ax.plot(t, trials_uv[k], lw=0.6, alpha=0.55,
                label=(labels[k] if labels else f"trial {k + 1}"))
    with np.errstate(invalid="ignore"):
        ax.plot(t, np.nanmean(trials_uv, axis=0), lw=1.8, color="#111", label="average")
    ax.axvline(0, color=STIM_COLOR, lw=1.0)
    ax.set_xlim(-100, 500)
    _style(ax)
    ax.legend(fontsize=7, ncol=3, frameon=False)
    ax.set_title(title or "same-polarity trials")
    return _save(fig, outdir, name)


def plot_polarity_comparison(avg_a: np.ndarray, avg_b: np.ndarray, outdir: Path,
                             name="07_polarity_comparison.png", title="") -> Path:
    """The two polarities of one electrode pair, averaged within polarity.

    This is the picture behind the between-polarity κ reported as measurement QC:
    the two polarities are averaged separately so their agreement is measurable.
    """
    t = _epoch_times_ms()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, avg_a, lw=1.2, label="polarity A (5 trials)")
    ax.plot(t, avg_b, lw=1.2, label="polarity B (5 trials)")
    ax.axvline(0, color=STIM_COLOR, lw=1.0)
    ax.set_xlim(-100, 500)
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(title or "opposite polarities, same electrode pair")
    return _save(fig, outdir, name)


# ----------------------------------------------------------------------- 8 ----

def plot_n1_detection(waveform: np.ndarray, detection: dict, outdir: Path,
                      name="08_n1_detection.png", title="") -> Path:
    """A final CCEP with the detector's decision drawn on it: threshold band,
    search window, and the peak it chose (or the reason it chose nothing)."""
    t = _epoch_times_ms()
    sd = detection.get("baseline_sd_uv", np.nan)
    thr = detection.get("threshold_uv", np.nan)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t, waveform, lw=1.0, color="#2c3e50")
    lo = config.offset_to_ms(config.N1_WINDOW_OFFSETS[0])
    hi = config.offset_to_ms(config.N1_WINDOW_OFFSETS[1])
    ax.axvspan(lo, hi, color=N1_COLOR, alpha=0.10, label=f"N1 window {lo:.1f}-{hi:.1f} ms")
    ax.axvspan(0, lo, color=STIM_COLOR, alpha=0.15, label="artefact window")
    if np.isfinite(thr):
        ax.axhline(-thr, color="#e67e22", ls="--", lw=0.9,
                   label=f"-{thr:.0f} µV threshold")
    if detection.get("detected"):
        ax.plot(detection["n1_latency_ms"], detection["n1_amplitude_uv"], "v",
                color=N1_COLOR, ms=10,
                label=(f"N1 {detection['n1_latency_ms']:.1f} ms, "
                       f"{detection['n1_amplitude_uv']:.0f} µV"))
    else:
        ax.text(0.98, 0.05, f"no N1: {detection.get('reason', '')}",
                transform=ax.transAxes, ha="right", fontsize=8, color=STIM_COLOR)
    ax.axvline(0, color=STIM_COLOR, lw=1.0)
    ax.set_xlim(-100, 400)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(title or f"N1 detection (baseline SD {sd:.1f} µV)")
    return _save(fig, outdir, name)


# ----------------------------------------------------------------------- 9 ----

def plot_n1_distributions(detections, outdir: Path,
                          name="09_n1_distributions.png") -> Path:
    """Latency and amplitude of everything detected, plus why the rest was not."""
    hits = detections[detections["detected"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].hist(hits["n1_latency_ms"], bins=40, color=N1_COLOR, alpha=0.85)
    axes[0].set_xlabel("N1 latency (ms)")
    axes[0].set_title(f"latency (n={len(hits)})")

    axes[1].hist(hits["n1_amplitude_uv"], bins=40, color="#8e44ad", alpha=0.85)
    axes[1].set_xlabel("N1 amplitude (µV)")
    axes[1].set_title("amplitude")

    reasons = (detections.loc[~detections["detected"], "reason"]
               .replace("", "unknown").value_counts())
    axes[2].barh(reasons.index[::-1], reasons.to_numpy()[::-1], color=GREY)
    axes[2].set_title("why no N1")
    axes[2].tick_params(labelsize=7)

    for ax in axes[:2]:
        ax.set_ylabel("count")
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, outdir, name)


# ---------------------------------------------------------------------- 10 ----

def plot_exclusions(trials, qc, outdir: Path, name="10_excluded_trials.png") -> Path:
    """What was thrown away and why -- the count and the reason, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    counts = (trials.loc[~trials["included"], "exclusion_reason"]
              .replace("", "unknown").value_counts())
    if counts.empty:
        axes[0].text(0.5, 0.5, "no excluded trials", ha="center", va="center")
        axes[0].set_axis_off()
    else:
        axes[0].barh(counts.index[::-1], counts.to_numpy()[::-1], color=STIM_COLOR, alpha=0.85)
        axes[0].tick_params(labelsize=8)
    axes[0].set_title(f"excluded trials ({int((~trials['included']).sum())} "
                      f"of {len(trials)})")

    if qc is not None and len(qc):
        axes[1].hist(qc["max_abs_uv"].dropna(), bins=40, color="#16a085", alpha=0.85)
        axes[1].axvline(config.SATURATION_UV, color=STIM_COLOR, ls="--",
                        label=f"{config.SATURATION_UV:.0f} µV saturation")
        axes[1].legend(fontsize=7, frameon=False)
        axes[1].set_xlabel("max |µV| in epoch")
        axes[1].set_ylabel("trials")
        axes[1].set_title("per-trial peak amplitude (reported, not an exclusion rule)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, outdir, name)


# ------------------------------------------------------------- reliability ----

def plot_stage1_summary(raw_uv, raw_start, stim_samples, epoch_uv, reref_uv,
                        reference, waveform, detection, detections, outdir: Path,
                        name="fig2_raw_to_ccep.png", ch_label="") -> Path:
    """Figure 2 — one electrical pulse becoming one measured N1.

    Five panels in the order the signal actually travels: raw trace with the
    stimulus marked, the epoch it produces, what the adjusted CAR removes, the
    detector's verdict on the resulting CCEP, and the latency distribution the
    whole run yields. If any step were broken this figure would show it.
    """
    t = _epoch_times_ms()
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.6))

    tr = (raw_start + np.arange(raw_uv.shape[0])) / config.FS
    axes[0].plot(tr, raw_uv, lw=0.5, color="#2c3e50")
    for s in stim_samples:
        axes[0].axvline(s / config.FS, color=STIM_COLOR, lw=0.9, alpha=0.9)
    axes[0].set_xlabel("time (s)")
    axes[0].set_title("A · raw iEEG + SPES pulses")

    axes[1].plot(t, epoch_uv, lw=0.8, color="#2c3e50")
    axes[1].axvline(0, color=STIM_COLOR, lw=1.1)
    axes[1].set_xlim(-500, 800)
    axes[1].set_title("B · stimulus-aligned epoch")

    axes[2].plot(t, epoch_uv, lw=0.8, color="#bdc3c7", label="before")
    axes[2].plot(t, reref_uv, lw=0.9, color="#2c3e50", label="after")
    axes[2].plot(t, reference, lw=0.9, color=STIM_COLOR, label="reference")
    axes[2].axvline(0, color=GREY, lw=0.8)
    axes[2].set_xlim(-300, 500)
    axes[2].legend(fontsize=6, frameon=False)
    axes[2].set_title("C · adjusted CAR")

    lo = config.offset_to_ms(config.N1_WINDOW_OFFSETS[0])
    hi = config.offset_to_ms(config.N1_WINDOW_OFFSETS[1])
    axes[3].plot(t, waveform, lw=1.0, color="#2c3e50")
    axes[3].axvspan(0, lo, color=STIM_COLOR, alpha=0.15)
    axes[3].axvspan(lo, hi, color=N1_COLOR, alpha=0.12)
    if detection.get("detected"):
        axes[3].plot(detection["n1_latency_ms"], detection["n1_amplitude_uv"], "v",
                     color=N1_COLOR, ms=11)
        axes[3].set_title(f"D · N1 {detection['n1_latency_ms']:.0f} ms, "
                          f"{detection['n1_amplitude_uv']:.0f} µV")
    else:
        axes[3].set_title("D · no N1 detected")
    axes[3].axvline(0, color=STIM_COLOR, lw=1.0)
    axes[3].set_xlim(-100, 400)

    hits = detections[detections["detected"]]
    axes[4].hist(hits["n1_latency_ms"], bins=35, color=N1_COLOR, alpha=0.85)
    axes[4].set_xlabel("N1 latency (ms)")
    axes[4].set_ylabel("count")
    axes[4].set_title(f"E · all detections (n={len(hits)})")

    for ax in axes[:4]:
        ax.set_ylabel("µV")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15, linewidth=0.4)
    if ch_label:
        fig.suptitle(ch_label, fontsize=9, y=1.03)
    fig.tight_layout()
    return _save(fig, outdir, name)


def plot_reliability(repeat, agreement, outdir: Path,
                     name="11_reliability.png") -> Path:
    """Hypothesis B at a glance: k/5 consistency, amplitude CV, polarity agreement."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].hist(repeat["k_over_n"], bins=np.linspace(0, 1, 12),
                 color=N1_COLOR, alpha=0.85)
    axes[0].set_xlabel("k / n detected within polarity")
    axes[0].set_title("within-polarity repeatability")

    cv = repeat["amplitude_cv"].dropna()
    axes[1].hist(cv[cv < 2], bins=40, color="#8e44ad", alpha=0.85)
    axes[1].set_xlabel("amplitude CV (detected trials)")
    axes[1].set_title("amplitude variability")

    k = agreement.get("kappa", float("nan"))
    axes[2].bar(["both +", "both -", "disagree"],
                [agreement.get("both_positive", 0), agreement.get("both_negative", 0),
                 agreement.get("disagree", 0)], color=[N1_COLOR, GREY, STIM_COLOR])
    axes[2].set_title(f"between-polarity: κ = {k:.3f} "
                      f"(gate {config.POLARITY_GATE_KAPPA})")

    for ax in axes:
        ax.set_ylabel("count")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, outdir, name)
