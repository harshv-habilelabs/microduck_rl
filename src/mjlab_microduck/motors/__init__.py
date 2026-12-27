"""Simulation motor models for the Feetech build (ST3215-HS legs, SCS0009 head).

These are the models training and the viewer run. They are NOT bench fits of the
real parts -- ``mjlab_microduck.bench`` is for that, and its output should replace
the JSON files here.

``st3215hs.json`` (BAM m6)
    SET FROM MEASUREMENTS (2026-12-22): ``bench_params/st3215hs/m6_robot_set_20261222_torque_scale.json``.
    The 2026-12-20 air fit (``scripts/servo_char_fit.py``) and the 2026-12-21 load-friction refit, with the
    duty->torque scale set to full duty = 12.1 V x kt / R = 2.97 N.m (337 load counts per N.m; measured 321-343
    AT 2-14 % DUTY ONLY; torque per duty at high duty is not known). Armature, base friction and the total
    damping (kt^2/R + viscous) were divided by R/R_old = 2.51 to keep the air fit; load friction x0.6, set from
    the squat ladder (char_20261222_130057). The model clamps current at 1.5 A, i.e. torque at kt x 1.5 = 2.5 N.m.

    KNOWN WRONG (2026-12-27 audit, scale_no_train/AUDIT.md section 4; not yet corrected in the file):
    kt/ke is 1.663 here; two independent fits of the robot logs give ke = 0.95 +- 0.06 V.s/rad. R is 6.78 here;
    the logs give 4.5 +- 0.5 ohm while moving, rising with duty at standstill (3.4 to 7). The armature and the
    friction terms were scaled to compensate for that kt and R. The model's no-load speed (12.1 / kt = 7.28 rad/s)
    is therefore wrong; the servo's top speed is not measured.
    NOT KNOWN: torque per duty above about 30 % duty; what the servo does at its protection current; rotor
    inertia; anything below P16. Other known gaps (facts file, open_items): the gain does not carry to P16, the
    static dead band is under-predicted by 0.3-0.9 deg, the neck's held-out air RMS is 2.6 deg (was 1.8).

``scs0009.json`` (BAM m1)
    No published measurement exists. kt and R from the datasheet (2.3 kg.cm and
    100 rpm at 6 V); armature from ``servo_specs``; friction and the firmware
    gain are ESTIMATES.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from bam.actuator import VoltageControlledActuator
from bam.actuators import actuators
from bam.parameter import Parameter
from bam.testbench import Pendulum

_HERE = Path(__file__).parent
ST3215HS_JSON = str(_HERE / "st3215hs.json")
SCS0009_JSON = str(_HERE / "scs0009.json")

LEG_JOINTS_EXPR = r"(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)|neck_pitch"
HEAD_JOINTS_EXPR = r"head_(pitch|yaw|roll)"

# Firmware P gain = the servo's P register. The ST3215 ships with 32. The sim trains at
# 32 and THE ROBOT'S SERVOS MUST BE SET TO THE SAME VALUE. The refit below holds at P32
# only: the gain is not linear in the register (P16 is an open item in the facts file).
ST3215_KP_FW = 32.0
SCS0009_KP_FW = 15.0

# Servo model = bench_params/st3215hs/m6_robot_fit_20261220_char.json: ONE parameter set
# for the 11 ST3215-HS, fitted by scripts/servo_char_fit.py to the robot hung in the air
# (robot_logs/char_20261220_144029, 2026-12-20). Held-out RMS 8.3 -> 1.07 deg against the
# 2026-12-19 fit. st3215hs.json is that file's "bam" block; the numbers below are the rest.
# tests/test_robot_regression.py replays the held-out blocks against this model.

# Legs and neck_pitch run off the 12.1 V tether (no battery, so no pack range). The servo
# voltage register over the 2026-12-20 logs (air tests and standing tip tests, 54k rows x
# 11 servos): median 12.1 V, 1st-99th percentile 11.8-12.2 V, lowest 11.3 V.
ST3215_VIN = 12.1
ST3215_VIN_RANGE = (11.8, 12.2)
ST3215_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
ST3215_VIN_MIN = 9.0
SCS0009_VIN_RANGE = (5.8, 6.2)

# Register 28 ("protection current") reads 230 = 1.495 A on every servo (stall is 2.4 A). The model treats
# it as an instant clamp (BAM's duty-window limiter). WHETHER THE SERVO CLAMPS AT ONCE IS NOT KNOWN: no log
# goes above 0.66 A, and the maker's memory table describes a protection that acts after a time (registers
# 34-38: overload 50 % for 2 s, then 20 % torque). The timed protection is not modelled.
# PWM slew limit [duty/s] (refit: 7.71 /s; big steps in the logs rise at about 10 /s).
ST3215_CURRENT_LIMIT_A = 1.5
ST3215_DUTY_SLEW = 7.705
# Model P gain = P register x this (refit, at P32).
ST3215_KP_SCALE = 0.8421
# Peak speed of a 30 deg move in the air at goal speed 0 (2026-12-20): 440 deg/s on the robot, at 56-75 %
# duty; this model 385 deg/s. NOT A TOP SPEED: the servo's top speed is not measured.
ST3215_SHORT_MOVE_PEAK_RAD_S = 7.68

# Command delay in physics steps (5 ms), from the policy's observation to the servo's
# PWM reacting. Measured on the robot 2026-12-20:
#   - servo dead time 12.8 ms (refit; was 17.4 ms on 2026-12-19);
#   - harness: joints read -> goals written 12.5 ms (p10 11.8, p90 13.3; the char runs,
#     no policy in the loop). 2026-12-19 logs with a policy: 11-20 ms, worst 29 ms.
# So the robot sits at about 25 ms today, up to ~42 ms on a bad tick, and at ~13-18 ms
# once the harness delay is cut (it is to be cut: nothing may rely on a long delay).
# 15-45 ms brackets all three. Was 20-50 ms. Keep the FTDI latency timer at 1 ms.
DELAY_MIN_LAG = 3
DELAY_MAX_LAG = 9

# Firmware position error -> PWM duty, per unit of kp. MEASURED on this robot's
# ST3215-HS (2026-12-19, in the air at P16, 0.5-1 Hz sines, all leg joints): the
# 'load' register (PWM duty) = 2.15 x (target - position) [rad], R^2 0.99, i.e.
# 0.134 per kp unit. That is 0.755 x the STS3215 value Rhoban measured with an
# oscilloscope (0.166 x 1.0737). The 2026-12-20 refit scales it by ST3215_KP_SCALE.
_STS3215_ERROR_GAIN = 0.166 * 1.0737
_ST_ERROR_GAIN = _STS3215_ERROR_GAIN * 0.755 * ST3215_KP_SCALE
# ESTIMATE: SCS0009 saturates at the same position error as an STS3215 at kp 32.
_SC_ERROR_GAIN = _STS3215_ERROR_GAIN * 32.0 / SCS0009_KP_FW


class FeetechActuator(VoltageControlledActuator):
    """P position loop -> PWM -> DC motor, with the firmware's PWM slew limit.

    ``max_current`` [A]: the firmware current limit (BAM's duty-window limiter).
    ``duty_slew`` [duty/s]: the PWM output can only change this fast. Measured on
    the robot (2026-12-19, deploy/calibrate_20261219_110540.csv, 'load' register =
    PWM duty): after a position step the duty starts moving ~20 ms after the
    command and then ramps at ~5.7 /s; it is what makes the 4 Hz / 8 deg sines lose
    a third of their amplitude. This makes the actuator STATEFUL: the last duty is
    kept per joint (per env in warp). ``reset_slew`` forgets it (all envs or
    ``env_ids``); a call with ``dt <= 0`` (the CPU controller right after
    ``mj_resetData``) also starts from the unlimited duty.

    ``target_speed`` [rad/s] (a rate-limited firmware setpoint, BAM's STS3215 idea)
    and ``duty_tau`` [s] (a first-order lag on the duty) are alternatives the fit
    script can try; they are off in the shipped model (they fit the robot worse).

    (BAM's own STS3215Actuator keeps a rate-limited target that is only set up
    when replaying bench logs, so it cannot drive a simulation.)
    """

    def __init__(self, error_gain: float, vin: float, kp: float, max_pwm: float,
                 max_current: float | None = None, duty_slew: float | None = None,
                 target_speed: float | None = None, duty_tau: float | None = None):
        super().__init__(Pendulum, vin=vin, kp=kp, error_gain=error_gain,
                         max_pwm=max_pwm, max_current=max_current)
        self.duty_slew = duty_slew
        self.target_speed = target_speed
        self.duty_tau = duty_tau
        self.prev_duty = None
        self.prev_target = None

    def initialize(self):
        self.model.kt = Parameter(1.0, 0.05, 3.0)
        self.model.R = Parameter(5.0, 0.1, 30.0)
        self.model.armature = Parameter(0.001, 1e-5, 0.05)

    def get_extra_inertia(self) -> float:
        return self.model.armature.value

    def reset_slew(self, env_ids=None) -> None:
        for name in ("prev_duty", "prev_target"):
            prev = getattr(self, name)
            if prev is None or env_ids is None:
                setattr(self, name, None)
            else:
                prev[env_ids] = float("nan")

    @staticmethod
    def _rate_limit(x, prev, fill, step, dt):
        """clip x to prev +- step (prev rows that are NaN start from ``fill``)."""
        if prev is None or dt is None or dt <= 0 or prev.shape != x.shape:
            return x if fill is None else fill
        if type(x).__module__.startswith("torch"):
            import torch
            prev = torch.where(torch.isnan(prev), x if fill is None else fill, prev)
            return torch.minimum(torch.maximum(x, prev - step), prev + step)
        prev = np.where(np.isnan(prev), x if fill is None else fill, prev)
        return np.clip(x, prev - step, prev + step)

    @staticmethod
    def _keep(x):
        return x.detach().clone() if type(x).__module__.startswith("torch") else np.array(x, dtype=float)

    def compute_control(self, q_target, q, dq, dt):
        if self.target_speed:
            # firmware setpoint moves towards the goal at most target_speed [rad/s]; it
            # starts from the measured position after a reset (torque-on)
            fill = q if not type(q).__module__.startswith("torch") else q.expand_as(q_target)
            q_target = self._rate_limit(q_target, self.prev_target, fill, self.target_speed * (dt or 0.0), dt)
            self.prev_target = self._keep(q_target)
        volts = super().compute_control(q_target, q, dq, dt)
        if not self.duty_slew and not self.duty_tau:
            return volts
        duty = volts / self.vin
        if self.duty_tau:  # first-order lag on the PWM duty
            prev = self.prev_duty
            if prev is not None and dt is not None and dt > 0 and prev.shape == duty.shape:
                a = dt / (self.duty_tau + dt)
                if type(duty).__module__.startswith("torch"):
                    import torch
                    prev = torch.where(torch.isnan(prev), duty, prev)
                else:
                    prev = np.where(np.isnan(prev), duty, prev)
                duty = prev + a * (duty - prev)
        if self.duty_slew:
            duty = self._rate_limit(duty, self.prev_duty, None, self.duty_slew * (dt or 0.0), dt)
        self.prev_duty = self._keep(duty)
        return duty * self.vin


def register() -> None:
    """Add the two models to BAM's registry (idempotent)."""
    actuators["st3215hs_sim"] = lambda: FeetechActuator(
        _ST_ERROR_GAIN, vin=ST3215_VIN, kp=ST3215_KP_FW, max_pwm=0.97,
        max_current=ST3215_CURRENT_LIMIT_A, duty_slew=ST3215_DUTY_SLEW)
    actuators["scs0009_sim"] = lambda: FeetechActuator(
        _SC_ERROR_GAIN, vin=6.0, kp=SCS0009_KP_FW, max_pwm=1.0)


register()
