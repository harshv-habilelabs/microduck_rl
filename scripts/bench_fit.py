#!/usr/bin/env python
"""Process bench recordings and fit a BAM model for an ST3215-HS or SCS0009.

Wraps ``bam.process`` + ``bam.fit``. The wrapper exists because ``bam.fit``
resolves ``--actuator`` against ``bam.actuators.actuators``, which does not know
our servos until ``mjlab_microduck.bench`` is imported -- so plain
``python -m bam.fit --actuator st3215hs`` fails. This imports the registry first,
then hands over.

    uv run scripts/bench_fit.py --servo st3215hs \
        --raw data/st3215hs/raw --logdir data/st3215hs/processed \
        --model m6 --trials 5000

Output defaults to ``bench_params/<servo>/<model>.json``; point the BAM actuator
cfg at it with ``json_path=``. Record at two kp values and pass
``--validation-kp`` to hold one out, otherwise the score is in-sample only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import mjlab_microduck.bench  # noqa: E402,F401  (registers st3215hs / scs0009)
from bam.actuators import actuators  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servo", required=True, choices=["st3215hs", "scs0009"])
    ap.add_argument("--raw", help="raw recordings; runs bam.process first")
    ap.add_argument("--logdir", required=True, help="processed logs (fit input)")
    ap.add_argument("--model", default="m6",
                    help="BAM friction model; the repo's actuator cfg uses m6")
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dt", type=float, default=0.005, help="resample step for bam.process")
    ap.add_argument("--validation-kp", type=int, default=0,
                    help="hold out logs recorded at this kp")
    ap.add_argument("--output", help="default bench_params/<servo>/<model>.json")
    args = ap.parse_args()

    if args.servo not in actuators:
        raise SystemExit(f"{args.servo} not registered -- mjlab_microduck.bench import failed")

    if args.raw:
        print(f"[process] {args.raw} -> {args.logdir} (dt={args.dt})")
        rc = subprocess.run(
            [sys.executable, "-m", "bam.process", "--raw", args.raw,
             "--logdir", args.logdir, "--dt", str(args.dt)],
            cwd=REPO,
        ).returncode
        if rc != 0:
            return rc

    try:
        import optuna  # noqa: F401
    except ModuleNotFoundError:
        raise SystemExit(
            "bam.fit needs optuna, which is a bench-only extra (not in the\n"
            "default install, so HF Jobs stays lean). Re-run with:\n"
            "    uv run --extra bench scripts/bench_fit.py ...")

    logs = sorted(Path(args.logdir).glob("*.json"))
    if not logs:
        raise SystemExit(f"no processed logs in {args.logdir}")
    print(f"[fit] {len(logs)} logs, actuator={args.servo}, model={args.model}")

    out = Path(args.output) if args.output else REPO / "bench_params" / args.servo / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    # bam.fit parses argv AND runs at import time, so set argv then import it.
    sys.argv = [
        "bam.fit",
        "--logdir", args.logdir,
        "--actuator", args.servo,
        "--model", args.model,
        "--output", str(out),
        "--trials", str(args.trials),
        "--workers", str(args.workers),
        "--validation_kp", str(args.validation_kp),
    ]
    import bam.fit  # noqa: F401

    print(f"\n[fit] wrote {out}")
    print("Point the BAM actuator cfg at it:")
    print(f'    _BAM_ACTUATOR_KWARGS = dict(json_path="{out}", ...)')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
