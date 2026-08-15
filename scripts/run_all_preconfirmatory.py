#!/usr/bin/env python
"""Everything that can run without authorisation, in order.

    validation -> sub-01 end-to-end -> cohort preprocessing -> Hypothesis B

Deliberately stops there. Hypotheses A and C are **not** invoked: each needs an
explicit GO from the user, and a convenience runner that quietly triggered them
would defeat the point of the confirmatory STOP.

Usage::

    python scripts/run_all_preconfirmatory.py [--reuse] [--quick]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from _bootstrap import RESULTS, provenance, setup_logging, write_json  # noqa: E402

LOG = setup_logging("run_all_preconfirmatory")

STAGES = [
    ("validate data", "01_validate_data.py", []),
    ("sub-01 end-to-end", "02_run_sub01.py", []),
    ("cohort + hypothesis B", "03_hypothesis_B.py", []),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cached per-run detections in stage 3")
    ap.add_argument("--quick", action="store_true",
                    help="fewer reader cross-check windows in stage 1")
    args = ap.parse_args()

    results = []
    for name, script, extra in STAGES:
        cmd = [sys.executable, str(REPO / "scripts" / script), *extra]
        if args.quick and script == "01_validate_data.py":
            cmd.append("--quick")
        if args.reuse and script == "03_hypothesis_B.py":
            cmd.append("--reuse")

        LOG.info("")
        LOG.info("=" * 68)
        LOG.info("STAGE: %s", name)
        LOG.info("=" * 68)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=REPO)
        elapsed = time.time() - t0
        results.append({"stage": name, "script": script,
                        "returncode": proc.returncode,
                        "seconds": round(elapsed, 1)})
        LOG.info("STAGE %s -> %s (%.0f s)", name,
                 "OK" if proc.returncode == 0 else "FAILED", elapsed)
        if proc.returncode != 0:
            LOG.error("stopping: %s failed", script)
            write_json({"provenance": provenance({"script": "run_all_preconfirmatory"}),
                        "stages": results, "completed": False},
                       RESULTS / "run_all_preconfirmatory.json")
            return proc.returncode

    LOG.info("")
    LOG.info("=" * 68)
    LOG.info("PRE-CONFIRMATORY PIPELINE COMPLETE")
    LOG.info("=" * 68)
    LOG.info("Hypotheses A and C were NOT run. They require an explicit GO:")
    LOG.info("    python scripts/04_hypothesis_A.py        # readiness report")
    LOG.info("    python scripts/04_hypothesis_A.py --go   # confirmatory (user only)")
    LOG.info("    python scripts/05_hypothesis_C.py        # readiness report")
    LOG.info("    python scripts/05_hypothesis_C.py --go   # confirmatory (user only)")

    write_json({"provenance": provenance({"script": "run_all_preconfirmatory"}),
                "stages": results, "completed": True,
                "hypotheses_A_C": "NOT RUN -- require explicit user GO"},
               RESULTS / "run_all_preconfirmatory.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
