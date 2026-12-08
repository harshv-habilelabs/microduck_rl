"""Simulation motor models for the Feetech build (ST3215-HS legs, SCS0009 head).

These are the models training and the viewer run. They are NOT bench fits of the
real parts -- ``mjlab_microduck.bench`` is for that, and its output should replace
the JSON files here.

``st3215hs.json`` (BAM m6)
    Starts from the published 12 V STS3215 bench identification (Rhoban/bam
    pull request 20, T-K-233, 2026-09-29, unmerged), which is the STANDARD gear
    version (45 rpm). The HS has a faster gearbox (106 rpm), so with
    r = 45/106: friction torque scales by r, viscous friction and reflected
    inertia by r**2, the Stribeck speed by 1/r, dimensionless load-friction
    coefficients are kept. kt and R are NOT taken from that fit (its pendulum
    never loaded the servo near stall, and it implies twice the rated stall
    torque); they are set so stall torque and no-load speed match the ST3215-HS
    datasheet at 12 V. The resulting back-EMF damping (0.18 N.m.s/rad) agrees
    with the scaled measurement (0.22).

``scs0009.json`` (BAM m1)
    No published measurement exists. kt and R from the datasheet (2.3 kg.cm and
    100 rpm at 6 V); armature from ``servo_specs``; friction and the firmware
    gain are ESTIMATES.
"""

from __future__ import annotations

import math
from pathlib import Path

from bam.actuator import VoltageControlledActuator
from bam.actuators import actuators
from bam.parameter import Parameter
from bam.testbench import Pendulum

_HERE = Path(__file__).parent
ST3215HS_JSON = str(_HERE / "st3215hs.json")
SCS0009_JSON = str(_HERE / "scs0009.json")

LEG_JOINTS_EXPR = r"(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)|neck_pitch"
HEAD_JOINTS_EXPR = r"head_(pitch|yaw|roll)"

# Firmware P gain. The ST3215 ships with 32 (about 10 N.m/rad here); 16 is used
# because it is closer to the stiffness-for-size the reward setup was tuned
# around. THE ROBOT'S SERVOS MUST BE SET TO THE SAME VALUE.
ST3215_KP_FW = 16.0
SCS0009_KP_FW = 15.0

# Legs and neck_pitch run straight off the 3S pack; the head off a 6 V regulator.
ST3215_VIN_RANGE = (9.9, 12.6)
ST3215_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
ST3215_VIN_MIN = 9.0
SCS0009_VIN_RANGE = (5.8, 6.2)

# Command delay in physics steps (5 ms): 10-30 ms. The user measured the Feetech
# bus response time within 20 ms (2026-12-08); +10 ms covers policy inference
# and scheduling jitter on the robot. Keep the FTDI latency timer at 1 ms (the
# 16 ms Linux default alone would eat most of this).
DELAY_MIN_LAG = 2
DELAY_MAX_LAG = 6

# Firmware position error -> PWM duty, per unit of kp. STS3215 value measured by
# Rhoban with an oscilloscope, times the 12 V fit's correction ratio.
_ST_ERROR_GAIN = 0.166 * 1.0737
# ESTIMATE: SCS0009 saturates at the same position error as an ST3215 at kp 32.
_SC_ERROR_GAIN = _ST_ERROR_GAIN * 32.0 / SCS0009_KP_FW


class FeetechActuator(VoltageControlledActuator):
    """P position loop -> PWM -> DC motor. Stateless, so it runs in warp.

    (BAM's own STS3215Actuator keeps a rate-limited target that is only set up
    when replaying bench logs, so it cannot drive a simulation.)
    """

    def __init__(self, error_gain: float, vin: float, kp: float, max_pwm: float):
        super().__init__(Pendulum, vin=vin, kp=kp, error_gain=error_gain,
                         max_pwm=max_pwm)

    def initialize(self):
        self.model.kt = Parameter(1.0, 0.05, 3.0)
        self.model.R = Parameter(5.0, 0.1, 30.0)
        self.model.armature = Parameter(0.001, 1e-5, 0.05)

    def get_extra_inertia(self) -> float:
        return self.model.armature.value


def register() -> None:
    """Add the two models to BAM's registry (idempotent)."""
    actuators["st3215hs_sim"] = lambda: FeetechActuator(
        _ST_ERROR_GAIN, vin=12.0, kp=ST3215_KP_FW, max_pwm=0.97)
    actuators["scs0009_sim"] = lambda: FeetechActuator(
        _SC_ERROR_GAIN, vin=6.0, kp=SCS0009_KP_FW, max_pwm=1.0)


register()
