"""BAM actuator models for the Waveshare/Feetech servos.

BAM ships ``sts3215`` (standard STS3215, 7.4 V) and nothing for the ST3215-HS or
the SCS0009. Importing this module registers two more in ``bam.actuators``:

    st3215hs   Waveshare ST3215-HS, high-speed gearing, run on 3S
    scs0009    Feetech SCS0009, run on a 6 V buck

Supply voltage and firmware kp are NOT set here -- ``DCMotorActuator.load_log``
reads both from each recording, so one model covers every voltage you record at.
What these classes do set is the no-load speed ceiling, the error->duty gain, and
the parameter priors CMA-ES starts from.

The priors come from datasheets (see ``robot/servo_specs.py``); the fit replaces
them. The bounds are deliberately wide: a prior that pins a parameter at a wrong
value is worse than no prior.
"""

from __future__ import annotations

import math

from bam.actuators import actuators
from bam.feetech.actuator import STS3215Actuator
from bam.parameter import Parameter
from bam.testbench import Pendulum, Testbench

from mjlab_microduck.robot.servo_specs import SCS0009, ST3215_HS


def _rpm_to_rad_s(rpm: float) -> float:
    return rpm * 2.0 * math.pi / 60.0


# BAM's STS3215Actuator derived this with an oscilloscope: it converts
# (firmware_kp * position_error) into a PWM duty cycle. The firmware computes
# that error in ENCODER STEPS, so the gain scales with steps-per-radian.
_STS3215_ERROR_GAIN = 0.166
_STS3215_STEPS_PER_RAD = 4096 / (2 * math.pi)


class ST3215HSActuator(STS3215Actuator):
    """Waveshare ST3215-HS (20 kg.cm, 106 rpm), typically on 3S.

    Same shell, encoder and firmware family as the standard STS3215 that
    ``STS3215Actuator`` models -- only the gearing differs, so the control law is
    inherited unchanged and only the speed ceiling and priors move.
    """

    def __init__(self, testbench_class: Testbench):
        super().__init__(testbench_class)
        # 106 rpm no-load (DATASHEET 0.094 s/60deg) vs the standard part's ~50.
        self.default_max_velocity = _rpm_to_rad_s(ST3215_HS.no_load_rpm)

    def initialize(self):
        super().initialize()
        # DATASHEET KT = 8.3 kg.cm/A -> 0.814 N.m/A at the output.
        self.model.kt = Parameter(0.814, 0.05, 3.0)
        # ESTIMATE from servo_specs: BAM's standard-STS3215 fit (0.0284) scaled
        # by the HS gear ratio. Bounds span both that and the standard value.
        self.model.armature = Parameter(ST3215_HS.armature, 1e-4, 0.05)
        # DERIVED: stall 1.96 N.m at 2.4 A on 12 V -> R ~ 12/2.4 = 5 ohm, but
        # the measured standard part sits near 2.7, so keep the window wide.
        self.model.R = Parameter(2.7, 0.1, 15.0)
        self.model.max_velocity = Parameter(
            self.default_max_velocity,
            0.5 * self.default_max_velocity,
            2.0 * self.default_max_velocity,
        )


class SCS0009Actuator(STS3215Actuator):
    """Feetech SCS0009 (2.3 kg.cm, 300 deg, 1024 steps), on a 6 V rail.

    Same firmware control law (P on position -> duty cycle), but a much coarser
    encoder, so the error->duty gain is rescaled by steps-per-radian.
    """

    def __init__(self, testbench_class: Testbench):
        super().__init__(testbench_class)
        self.default_max_velocity = _rpm_to_rad_s(SCS0009.no_load_rpm)
        # DERIVED: 1024 steps over 300 deg = 195.6 steps/rad, against the
        # STS3215's 4096 over 360 deg = 651.9. The firmware error is in steps,
        # so the gain scales by the ratio. Any residual is absorbed by the
        # free error_gain_ratio parameter during the fit.
        scs_steps_per_rad = SCS0009.encoder_steps / math.radians(SCS0009.travel_deg)
        self.error_gain = _STS3215_ERROR_GAIN * (scs_steps_per_rad / _STS3215_STEPS_PER_RAD)

    def initialize(self):
        super().initialize()
        # DERIVED: stall 0.2256 N.m at 1.0 A -> KT ~ 0.226 N.m/A.
        self.model.kt = Parameter(0.226, 0.02, 1.0)
        self.model.armature = Parameter(SCS0009.armature, 1e-5, 0.01)
        # DERIVED: 6 V / 1.0 A stall -> ~6 ohm.
        self.model.R = Parameter(6.0, 0.5, 30.0)
        # error_gain is itself derived rather than measured here, so give the
        # ratio a wider leash than the STS3215 default.
        self.model.error_gain_ratio = Parameter(1.0, 0.05, 20.0)
        self.model.max_velocity = Parameter(
            self.default_max_velocity,
            0.5 * self.default_max_velocity,
            2.0 * self.default_max_velocity,
        )


BENCH_ACTUATORS = {
    "st3215hs": lambda: ST3215HSActuator(Pendulum),
    "scs0009": lambda: SCS0009Actuator(Pendulum),
}


def register() -> None:
    """Add the microduck servo models to BAM's actuator registry (idempotent)."""
    actuators.update(BENCH_ACTUATORS)


register()
