"""STReEF connectivity: does structural connectivity correspond to
electrophysiological expression?

Evidence chain implemented by this package::

    raw BrainVision  ->  reader validation  ->  channel identity  ->  SPES events
      ->  epoching  ->  signal QC  ->  adjusted CAR  ->  artefact window
      ->  CCEP waveform  ->  baseline/noise  ->  N1 detection
      ->  trials & polarity  ->  EC edge  ->  hypotheses B, A, C

Frozen definitions live in ``docs/analysis-plan-v0.2-FROZEN.md`` and are mirrored
as constants in :mod:`streef.config`. Working rules -- blinding, the confirmatory
STOPs, and the eight human-decision conditions -- are in ``CLAUDE.md`` 개정 2.

**SPES-derived EC is not spontaneous seizure propagation.** Nothing computed here
licenses a claim about ictal spread.
"""

__version__ = "0.1.0"

from . import (  # noqa: F401
    ccep,
    channel_mapping,
    config,
    events,
    io,
    plotting,
    preprocessing,
    raw_reader,
    reliability,
    statistics,
)

__all__ = [
    "config", "io", "raw_reader", "channel_mapping", "events",
    "preprocessing", "ccep", "reliability", "statistics", "plotting",
]
