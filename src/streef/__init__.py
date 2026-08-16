"""STReEF: does a structural connection carry an evoked response?

Pipeline implemented by this package::

    raw BrainVision  ->  reader validation  ->  channel identity  ->  SPES events
      ->  epoching  ->  signal QC  ->  adjusted CAR  ->  artefact window
      ->  CCEP waveform  ->  baseline/noise  ->  N1 detection
      ->  trials & polarity  ->  EC edge  ->  network metrics  ->  SC/EC expression

Module map:

===================  =========================================================
``config``           every frozen constant, each traced to paper, code, or BIDS
``io``               dataset discovery; MNE is the canonical reader
``raw_reader``       minimal independent reader, used only to check MNE
``channel_mapping``  vhdr -> channels.tsv -> ch_select identity chain
``events``           SPES timing, polarity, trial inclusion
``preprocessing``    epoching, QC, adjusted common average reference
``ccep``             peakfinder port, N1 detection, EC matrix construction
``pipeline``         per-run orchestration (raw file in, detections out)
``reliability``      measurement repeatability, reported as QC
``network``          Stage 0: Jaccard, degree, betweenness (Jelsma et al. 2025)
``expression``       Stages 2-3: per-patient P(EC|SC) contrasts
``plotting``         QC and result figures
===================  =========================================================

Signal-processing definitions come from Jelsma et al. 2025 (*NeuroImage:
Reports* 5(3):100274) and the authors' code at
``github.com/UMCU-EpiLAB/umcuEpi_CCEP_DTI``; departures are recorded in
``docs/implementation-notes.md``.

**SPES-derived EC is not spontaneous seizure propagation.** Nothing computed
here licenses a claim about ictal spread.
"""

__version__ = "1.0.0"

from . import (  # noqa: F401
    ccep,
    channel_mapping,
    config,
    events,
    expression,
    io,
    network,
    pipeline,
    plotting,
    preprocessing,
    raw_reader,
    reliability,
)

__all__ = [
    "config", "io", "raw_reader", "channel_mapping", "events", "preprocessing",
    "ccep", "pipeline", "reliability", "network", "expression", "plotting",
]
