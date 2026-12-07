"""The bench servo models register with BAM and carry sane constants.

CPU-only. The actual identification is exercised by scripts/bench_selftest.py,
which is far too slow for the test suite.
"""

from __future__ import annotations

import math

import pytest

from mjlab_microduck.bench import BENCH_ACTUATORS, register
from mjlab_microduck.robot.servo_specs import SCS0009, ST3215_HS

SPECS = {"st3215hs": ST3215_HS, "scs0009": SCS0009}


def _model(name: str):
    from bam.actuators import actuators
    from bam.model import models

    register()
    m = models["m6"]()
    m.set_actuator(actuators[name]())
    return m


@pytest.mark.parametrize("name", sorted(BENCH_ACTUATORS))
def test_registered_with_bam(name):
    """`python -m bam.fit --actuator <name>` resolves only if this holds."""
    from bam.actuators import actuators

    register()
    assert name in actuators
    assert _model(name).actuator is not None


@pytest.mark.parametrize("name", sorted(BENCH_ACTUATORS))
def test_max_velocity_matches_datasheet(name):
    """The speed ceiling must track the servo's no-load rpm, not the STS3215's."""
    expected = SPECS[name].no_load_rpm * 2 * math.pi / 60.0
    assert _model(name).actuator.default_max_velocity == pytest.approx(expected, rel=1e-6)


def test_scs0009_error_gain_scaled_by_encoder_resolution():
    """SCS0009 firmware errors are in steps, and it has a far coarser encoder.

    Leaving the STS3215's 0.166 in place would overstate its duty cycle by ~3.3x.
    """
    sts_steps_per_rad = 4096 / (2 * math.pi)
    scs_steps_per_rad = SCS0009.encoder_steps / math.radians(SCS0009.travel_deg)
    expected = 0.166 * (scs_steps_per_rad / sts_steps_per_rad)
    assert _model("scs0009").actuator.error_gain == pytest.approx(expected, rel=1e-9)
    # And it must be meaningfully smaller than the STS3215's, not a copy.
    assert _model("scs0009").actuator.error_gain < 0.5 * 0.166


@pytest.mark.parametrize("name", sorted(BENCH_ACTUATORS))
def test_priors_lie_inside_their_bounds(name):
    """A prior outside its own bounds makes CMA-ES start from a clipped value."""
    for pname, p in _model(name).get_parameters().items():
        assert p.min <= p.value <= p.max, f"{name}.{pname}={p.value} outside [{p.min},{p.max}]"


@pytest.mark.parametrize("name", sorted(BENCH_ACTUATORS))
def test_armature_prior_matches_servo_specs(name):
    """servo_specs is the single source of truth; the model must not drift from it."""
    assert _model(name).get_parameters()["armature"].value == pytest.approx(
        SPECS[name].armature, rel=1e-9)


def test_vin_comes_from_the_log_not_the_class():
    """Recording voltage must win, so one model covers 3S legs and the 6V head."""
    model = _model("st3215hs")
    model.actuator.load_log(
        {"mass": 0.2, "arm_mass": 0.0, "length": 0.1, "kp": 16, "vin": 11.1})
    assert model.actuator.vin == pytest.approx(11.1)
    assert model.actuator.kp == 16
