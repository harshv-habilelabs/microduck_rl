"""MuJoCo RobotIO for testing harness.py on the Mac (never copied to the robot).

The robot is scripts/phase_walk_rehearsal.Rehearsal's deployment sim, i.e. the one
scripts/infer_policy.py uses: Feetech BAM servo models (ST3215-HS legs/neck, SCS0009
head), the 20-50 ms command delay of training, 200 Hz physics, 50 Hz control.

The sim plays a robot with its OWN wiring: every joint has a servo sign and a zero
offset in steps, and the IMU chip is mounted rotated (default: the user's photographed
mount, chip x backward). The harness only gets it right through robot_map (sim_robot_map()).

ideal=True  : exact float steps, true joint velocity, accelerometer = gravity only
              (= the projected gravity infer_policy feeds) -> the equivalence test.
ideal=False : integer steps (quantised like the real encoders), no velocity (the harness
              differentiates), MuJoCo's accelerometer (gravity + linear acceleration)
              and gyro, plus small sensor noise -> closed-loop rehearsal.

use_nobatt() switches the module to the NO-BATTERY robot before any sim is made: the
backlash no-battery scene and the encoder view of ../phase_probe/nobatt_sim/nobatt_sim.py
(training and the real output-shaft encoder see servo + backlash angle; that patch makes
infer_policy and the BAM PD see it, read_steps below adds it for the harness), HOME and
policy_constants_nobatt.json.
"""

from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

import harness  # noqa: E402

# the sim robot's wiring (what check --setup would find on a real robot)
SIM_SIGN = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1], float)
SIM_ZERO_ST = np.array([2048, 2000, 2100, 1990, 2048, 2060, 0, 0, 0, 2048, 2101, 1999, 2095, 2010], float)
SIM_ZERO_SCS = {6: 500.0, 7: 512.0, 8: 530.0}
SIM_SCS_TYPE = {"steps_per_rev": 1024, "range_deg": 300.0}  # assumed for the sim only
SIM_IDS = [3, 5, 9, 2, 8, 11, 21, 22, 23, 4, 1, 7, 6, 10]
# chip axes -> body: the photographed mount, chip +x backward, +y right, +z up
SIM_IMU_UP = [0.0, 0.0, 1.0]
SIM_IMU_FWD = [-1.0, 0.0, 0.0]

# which robot (use_nobatt() changes these)
CONSTANTS = os.path.join(HERE, "policy_constants.json")
HOME_Z = 0.1489
ENCODER_BACKLASH = False
ROBOT = "battery"  # phase_walk_rehearsal.SCENES key
NOBATT_SIM_DIR = os.path.join(os.path.dirname(ROOT), "phase_probe", "nobatt_sim")
NOBATT_ONNX = os.path.join(os.path.dirname(ROOT), "phase_probe", "nobatt_bkknee_1499.onnx")


def use_nobatt(onnx=NOBATT_ONNX):
    """No-battery robot with the backlash encoder view (call once, before make_sim)."""
    global CONSTANTS, HOME_Z, ENCODER_BACKLASH, ROBOT
    if NOBATT_SIM_DIR not in sys.path:
        sys.path.insert(0, NOBATT_SIM_DIR)
    import bk_sim as nb  # backward-knee HOME (get-up session, Dec 19)
    import phase_walk_rehearsal as pwr

    scene, home, z = nb.configure("nobatt", onnx, encoder_backlash=True,
                                  scene=os.path.join(NOBATT_SIM_DIR, "scene_walk_backlash_nobatt.xml"))
    CONSTANTS = os.path.join(HERE, "policy_constants_nobatt.json")
    c = json.load(open(CONSTANTS))
    assert np.allclose(home, c["home_rad"], atol=1e-6), (home, c["home_rad"])
    pwr.SCENES["nobatt_backlash"] = scene  # Rehearsal picks its scene by robot name (get-up session refactor)
    if not getattr(pwr.robot_home, "_bl_alias", False):  # same HOME as the plain no-battery robot
        _rh = pwr.robot_home

        def robot_home(robot, names):
            return _rh("nobatt" if robot == "nobatt_backlash" else robot, names)
        robot_home._bl_alias = True
        pwr.robot_home = robot_home
    HOME_Z, ENCODER_BACKLASH, ROBOT = z, True, "nobatt_backlash"


def sim_robot_map(base_path=os.path.join(HERE, "robot_map.json")):
    """robot_map.json filled with the sim robot's true wiring (all confirmed)."""
    m = json.load(open(base_path))
    m = copy.deepcopy(m)
    m["servo_types"]["scs0009"].update(SIM_SCS_TYPE)
    for i, j in enumerate(m["joints"]):
        j["id"] = SIM_IDS[i]
        j["sign"] = int(SIM_SIGN[i])
        j["zero_steps"] = SIM_ZERO_SCS.get(i, SIM_ZERO_ST[i])
        j["id_confirmed"] = j["sign_zero_confirmed"] = True
    m["imu"].update(up=SIM_IMU_UP, fwd=SIM_IMU_FWD, confirmed=True)
    return m


class SimRobotIO(harness.RobotIO):
    def __init__(self, rehearsal, ideal=False, seed=0, gyro_noise=0.01, accel_noise=0.01, temp=35.0):
        import infer_policy as ip
        from mjlab_microduck import motors

        self.ip, self.motors = ip, motors
        self.sim = rehearsal
        self.m, self.d, self.bam = rehearsal.model, rehearsal.data, rehearsal.bam
        self.ideal = ideal
        self.gyro_noise, self.accel_noise = gyro_noise, accel_noise
        self.temp = temp
        self.rmap = sim_robot_map()
        c = json.load(open(CONSTANTS))
        self.jm_true = harness.JointMap(self.rmap, c)
        f = harness.ImuFrame(SIM_IMU_UP, SIM_IMU_FWD)
        self.R_sb = f.R.T  # body -> chip
        self.gyro_adr = int(self.m.sensor_adr[self.m.sensor("imu_ang_vel").id])
        self.acc_adr = int(self.m.sensor_adr[self.m.sensor("imu_accel").id])
        self.torque_on = np.ones(14, bool)
        self.writes = 0
        self.bl = None
        if ENCODER_BACKLASH:  # encoder = servo + backlash joint (as nobatt_sim's patch)
            import bk_sim as nb  # backward-knee HOME (get-up session, Dec 19)

            servo_names = [self.m.joint(self.m.actuator_trnid[i, 0]).name for i in range(14)]
            self.bl = nb._backlash_adr(self.m, servo_names)
            assert self.bl[2].sum() > 0, "no passive_*_backlash joints in the scene"
        self.reset(seed)

    # ------------------------------------------------------------------ sim control
    def reset(self, seed=0, q0=None, home_noise=0.05):
        ip, motors, m, d, bam, sim = self.ip, self.motors, self.m, self.d, self.bam, self.sim
        self.rng = np.random.default_rng(seed)
        home = ip.DEFAULT_POSE.astype(float)
        mujoco.mj_resetData(m, d)
        d.qpos[sim.free:sim.free + 3] = [0, 0, HOME_Z]
        d.qpos[sim.free + 3:sim.free + 7] = [1, 0, 0, 0]
        q = home + (self.rng.uniform(-home_noise, home_noise, 14) if seed else 0) if q0 is None else np.asarray(q0, float)
        d.qpos[sim.qadr] = q
        bam.reset(d.qpos)
        bam.q_target[:] = q
        for cpart, _ in bam.parts:
            if hasattr(cpart, "last_ts"):
                cpart.last_ts = 0.0
        self.delay = ip.BamCommandDelay(motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG, seed=seed)
        self.delay.reset(q)
        self.target = q.copy()
        mujoco.mj_forward(m, d)
        self.t_steps = 0
        self.pinned = None

    def physics_steps(self, n):
        f = self.sim.free
        for _ in range(n):
            self.delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(self.m, self.d)
            if self.pinned is not None:  # trunk held by a hand (torque-on + ramp to HOME)
                self.d.qpos[f:f + 7] = self.pinned
                self.d.qvel[0:6] = 0.0
            self.t_steps += 1

    def hold_trunk(self, on=True):
        """Pin the trunk where it is (the user holding the robot), or let go."""
        self.pinned = self.d.qpos[self.sim.free:self.sim.free + 7].copy() if on else None
        mujoco.mj_forward(self.m, self.d)

    def trunk_R(self):
        return self.d.xmat[self.sim.trunk].reshape(3, 3)

    def fallen(self):
        R = self.trunk_R()
        return R[2, 2] < np.cos(np.radians(60)) or self.d.xpos[self.sim.trunk, 2] < 0.09

    def fwd_vel(self):
        R = self.trunk_R()
        yaw = np.arctan2(R[1, 0], R[0, 0])
        v = self.d.qvel[0:3]
        return np.cos(yaw) * v[0] + np.sin(yaw) * v[1]

    # ------------------------------------------------------------------ RobotIO
    def now(self):
        return self.t_steps * 0.005

    def sleep(self, dt):
        n = int(round((self.now() + max(dt, 0.0)) / 0.005)) - self.t_steps
        self.physics_steps(max(n, 0))

    def _true_q(self):
        q = self.d.qpos[self.sim.qadr].copy()
        if self.bl is not None:
            q += self.d.qpos[self.bl[0]] * self.bl[2]
        return q

    def read_steps(self, mask):
        s = self.jm_true.rad_to_steps(self._true_q())
        if not self.ideal:
            s = np.round(s)
        return np.where(mask, s, np.nan)

    def read_vel_steps(self, mask):
        if not self.ideal:
            return None
        v = self.d.qvel[[self.m.jnt_dofadr[self.m.actuator_trnid[i, 0]] for i in range(14)]]
        if self.bl is not None:
            v = v + self.d.qvel[self.bl[1]] * self.bl[2]
        return np.where(mask, self.jm_true.sign * v / self.jm_true.rad_per_step, np.nan)

    def write_steps(self, steps, mask, slow=False):
        q = self.jm_true.steps_to_rad(steps)
        self.target = np.where(mask & ~np.isnan(q), q, self.target)
        self.delay.command = self.target.copy()
        self.writes += 1

    def torque(self, on, mask):
        self.torque_on[np.asarray(mask, bool)] = on  # the sim servos stay powered (falls are what we test)

    def read_imu(self):
        if self.ideal or self.pinned is not None:  # held still by hand: gravity only
            quat = self.d.xquat[self.sim.trunk].astype(np.float32)
            pg = self.ip.PolicyInference.quat_rotate_inverse(None, quat, np.array([0, 0, -1.0], np.float32))
            acc_b = -np.asarray(pg, float)
            gyr_b = self.d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        else:
            acc_b = self.d.sensordata[self.acc_adr:self.acc_adr + 3] / 9.81 + self.rng.normal(0, self.accel_noise, 3)
            gyr_b = self.d.sensordata[self.gyro_adr:self.gyro_adr + 3] + self.rng.normal(0, self.gyro_noise, 3)
        return self.R_sb @ acc_b, self.R_sb @ gyr_b

    def read_status(self, j):
        return {"temp": self.temp, "pos": float(self.read_steps(np.ones(14, bool))[j]), "load": 0, "volt": 12.0, "speed": 0}

    def read_register(self, j, addr, n):
        return [int(self.motors.ST3215_KP_FW)] if self.jm_true.servo[j] == "st3215" else [15]

    def scan(self, ids):
        return [i for i in ids if i in SIM_IDS]

    def read_raw(self, servo, sid):
        if sid not in SIM_IDS:
            return None
        j = SIM_IDS.index(sid)
        if self.jm_true.servo[j] != servo:
            return None
        return float(self.read_steps(np.ones(14, bool))[j])


def make_sim(onnx=None):
    """(Rehearsal, quiet) on scene_walk.xml; onnx gives it infer_policy's PolicyInference too."""
    import phase_walk_rehearsal as pwr

    return pwr.Rehearsal(onnx, phase_obs=True, robot=ROBOT)


def make_harness(io: SimRobotIO, onnx, gravity="filter", tau=1.0, cap=0.2, ramp_step=0.05, ramp_ticks=10,
                 log_path=None, verbose=False):
    c = json.load(open(CONSTANTS))
    rmap = sim_robot_map()
    jm = harness.JointMap(rmap, c)
    io.bind(jm)
    pol = harness.Policy(onnx, c) if onnx else None
    ui = harness.ConsoleUI(yes=True)
    ui.say = (lambda msg="": None) if not verbose else ui.say
    return harness.Harness(io, jm, c, rmap, policy=pol, ui=ui, log_path=log_path, gravity_mode=gravity,
                           gravity_tau=tau, ramp=harness.CommandRamp(ramp_step, ramp_ticks, cap),
                           stop_file=None, verbose=verbose)
