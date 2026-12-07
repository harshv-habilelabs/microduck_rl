"""Test-bench identification for the Waveshare/Feetech servos.

Importing this package registers ``st3215hs`` and ``scs0009`` with BAM, so
``python -m bam.fit --actuator st3215hs`` works.

See ``docs/bam_bench.md`` for the bench build and the recording procedure.
"""

from mjlab_microduck.bench.actuators import (  # noqa: F401
    BENCH_ACTUATORS,
    SCS0009Actuator,
    ST3215HSActuator,
    register,
)

__all__ = ["BENCH_ACTUATORS", "SCS0009Actuator", "ST3215HSActuator", "register"]
