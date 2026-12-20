"""Simulation motor models for the Feetech build (ST3215-HS legs, SCS0009 head).

These are the models training and the viewer run. They are NOT bench fits of the
real parts -- ``mjlab_microduck.bench`` is for that, and its output should replace
the JSON files here.

``st3215hs.json`` (BAM m6)
    FITTED ON THE ROBOT (2026-12-19) by ``scripts/servo_kpcmp_fit.py``; the full
    result, losses and data split are in
    ``bench_params/st3215hs/m6_robot_fit_20261219.json``. ONE physical parameter set
    for both firmware gains (only the P register differs): trained on the robot
    standing at P32 (deploy/balance_probe_135812.csv) and P16 (140205) plus the left
    leg hung in the air at P16 (calibrate_20261219_110540.csv); validated on the
    P16/P32/P16 squat comparison (134222), the P16 squat sines (131135), the right
    leg in the air and the P32 stand-policy oscillation (servo_stand_osc_check.py).
    Free: kt, R, armature, Coulomb/viscous friction, one scale on all load-friction
    terms, the PWM slew rate and the command dead time. Fixed from measurements:
    the duty per radian of error (the servos' 'load' register = PWM duty: 2.15 /rad
    at P16 in the air, ``_ST_ERROR_GAIN``) and the 1.5 A current limit (register 28
    = 230). kt and R no longer follow the datasheet: the fit gives a stall torque
    of 12 V x kt / R = 4.8 N.m (never reached: the 1.5 A limit caps it at
    kt x 1.5 = 1.6 N.m) and a no-load speed of 12 / kt = 10.9 rad/s (104 rpm,
    datasheet 106). The remaining stand/squat friction terms are the scaled
    STS3215 (standard gear, Rhoban/bam PR 20) m6 terms x the fitted scale.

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

# Firmware P gain = the servo's P register. The ST3215 ships with 32; 16 is what
# every policy so far was trained with. With the 2026-12-19 fit the holding
# stiffness is about kp x 0.64 N.m/rad at 12 V (16: 10.3, 32: 20.6), before the
# current limit and the PWM slew. THE ROBOT'S SERVOS MUST BE SET TO THE SAME VALUE.
ST3215_KP_FW = 32.0
SCS0009_KP_FW = 15.0

# Legs and neck_pitch run off the 12 V tether; the head off a 6 V regulator. The supply
# at the servos has NOT been logged: 12 V +-5 % is a placeholder (robot_facts_nobatt.json
# supply_voltage_v). Was the 3S pack's 9.9-12.6 V until 2026-12-20.
ST3215_VIN_RANGE = (11.4, 12.6)
ST3215_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
ST3215_VIN_MIN = 9.0
SCS0009_VIN_RANGE = (5.8, 6.2)

# Firmware current limit (register 28 = 230, ~1.5 A; stall is 2.4 A), modelled by
# BAM's duty-window limiter, and the PWM slew limit [duty/s] the 'load' register
# shows after every step (measured 5.7 /s, fitted 4.57 /s). See FeetechActuator.
ST3215_CURRENT_LIMIT_A = 1.5
ST3215_DUTY_SLEW = 4.57

# Command delay in physics steps (5 ms): 20-50 ms from the policy's observation
# to the servo's PWM reacting. Measured on the robot (2026-12-19):
#   - servo: the PWM duty starts to change 20 ms after a position command is
#     written (median of 25 steps, p10 17 ms, p90 25 ms; the servo fit puts the
#     dead time at 17.4 ms);
#   - harness: 11-20 ms of work per tick between reading the joints/IMU and
#     writing the targets (loop_ms p10 / p90 of deploy/stand_kp32_*.csv), which
#     training does not otherwise model (its observation has no latency).
# Was 10-30 ms. With 35-40 ms the CPU rehearsal reproduces the stand policy
# (trained at P16, 10-30 ms) going into bursts at P32 and staying calm at P16, as
# on the robot (scripts/servo_stand_osc_check.py). Keep the FTDI latency timer at
# 1 ms (the 16 ms Linux default alone would eat most of this).
# Top widened 40 -> 50 ms (2026-12-20): servo 17-25 ms + harness tick 11-20 ms (worst
# 29 ms) puts the robot at ~30-45 ms, and a 46 ms in-air dead time was logged; the
# real delay must sit inside the trained range, not on its edge (pretrain gate).
DELAY_MIN_LAG = 4
DELAY_MAX_LAG = 10

# Firmware position error -> PWM duty, per unit of kp. MEASURED on this robot's
# ST3215-HS (2026-12-19, in the air at P16, 0.5-1 Hz sines, all leg joints): the
# 'load' register (PWM duty) = 2.15 x (target - position) [rad], R^2 0.99, i.e.
# 0.134 per kp unit. That is 0.755 x the STS3215 value Rhoban measured with an
# oscilloscope (0.166 x 1.0737).
_STS3215_ERROR_GAIN = 0.166 * 1.0737
_ST_ERROR_GAIN = _STS3215_ERROR_GAIN * 0.755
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
        _ST_ERROR_GAIN, vin=12.0, kp=ST3215_KP_FW, max_pwm=0.97,
        max_current=ST3215_CURRENT_LIMIT_A, duty_slew=ST3215_DUTY_SLEW)
    actuators["scs0009_sim"] = lambda: FeetechActuator(
        _SC_ERROR_GAIN, vin=6.0, kp=SCS0009_KP_FW, max_pwm=1.0)


register()
