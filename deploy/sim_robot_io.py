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
            if self.torque_model:  # torque off really cuts the servo; a hand can hold a joint
                self._apply_torque_model()
            mujoco.mj_step(self.m, self.d)
            if self.pinned is not None:  # trunk held by a hand (torque-on + ramp to HOME)
                self.d.qpos[f:f + 7] = self.pinned
                self.d.qvel[0:6] = 0.0
            elif self.pinned_rot is not None:  # a hand holds the trunk's orientation (and x, y unless free_xy)
                if not self.pin_free_xy:
                    self.d.qpos[f:f + 2] = self.pinned_rot[:2]
                    self.d.qvel[0:2] = 0.0
                self.d.qpos[f + 3:f + 7] = self.pinned_rot[2:]
                self.d.qvel[3:6] = 0.0
            self.t_steps += 1

    # ------------------------------------------------------------------ torque model / hand (selfcal proof)
    # Off by default: torque() then only records the flag (the sim servos stay powered, as before).
    torque_model = False
    pinned_rot = None

    def enable_torque_model(self, on=True):
        self.torque_model = on
        self.hand = {}
        jid = {int(self.m.actuator_trnid[a, 0]): a for a in range(self.m.nu)}
        self._act = np.array([jid[int(self.m.joint(n).id)] for n in self.sim.names])
        self._dof = np.array([int(self.m.jnt_dofadr[self.m.joint(n).id]) for n in self.sim.names])
        return self

    def hand_hold(self, j, q_true=None, seconds=None):
        """A hand holding joint j at q_true (true frame, rad) for `seconds` (None: until torque on); None lets go."""
        if q_true is None:
            self.hand.pop(j, None)
        else:
            self.hand[j] = (float(q_true), np.inf if seconds is None else self.now() + seconds)

    def _apply_torque_model(self):
        off = ~self.torque_on
        if off.any():
            self.d.ctrl[self._act[off]] = 0.0
        for j in [j for j, (_, t) in self.hand.items() if self.now() >= t]:
            self.hand.pop(j)
        for j, (qt, _) in self.hand.items():
            q = self._true_q()[j]
            self.d.ctrl[self._act[j]] = np.clip(3.0 * (qt - q) - 0.05 * self.d.qvel[self._dof[j]], -1.5, 1.5)

    pin_free_xy = False

    def hold_orientation(self, R_world_trunk=None, xy=None, free_xy=False, push_n=0.0):
        """A hand holding the trunk at orientation R (and x, y unless free_xy) but letting it sink onto its
        feet, pressing down with push_n newtons; None lets go."""
        tb = self.sim.trunk
        if R_world_trunk is None:
            self.pinned_rot = None
            self.d.xfrc_applied[tb, :] = 0.0
            return
        self.pin_free_xy = free_xy
        self.d.xfrc_applied[tb, :] = 0.0
        self.d.xfrc_applied[tb, 2] = -float(push_n)
        f = self.sim.free
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R_world_trunk, float).reshape(9))
        xy = self.d.qpos[f:f + 2].copy() if xy is None else np.asarray(xy, float)
        self.pinned = None
        self.pinned_rot = np.r_[xy, q]
        self.d.qpos[f + 3:f + 7] = q
        mujoco.mj_forward(self.m, self.d)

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
        if on and self.torque_model:  # torque on: the hand lets go of those joints
            for j in np.flatnonzero(np.asarray(mask, bool)):
                self.hand.pop(int(j), None)

    def read_imu(self):
        if self.ideal or self.pinned is not None or self.pinned_rot is not None:  # held still by hand: gravity only
            quat = self.d.xquat[self.sim.trunk].astype(np.float32)
            pg = self.ip.PolicyInference.quat_rotate_inverse(None, quat, np.array([0, 0, -1.0], np.float32))
            acc_b = -np.asarray(pg, float)
            gyr_b = self.d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        else:
            acc_b = self.d.sensordata[self.acc_adr:self.acc_adr + 3] / 9.81 + self.rng.normal(0, self.accel_noise, 3)
            gyr_b = self.d.sensordata[self.gyro_adr:self.gyro_adr + 3] + self.rng.normal(0, self.gyro_noise, 3)
        return self.R_sb @ acc_b, self.R_sb @ gyr_b

    def read_status(self, j):
        if self.servo_model:
            return self.servo_readout(j)
        return {"temp": self.temp, "pos": float(self.read_steps(np.ones(14, bool))[j]), "load": 0, "volt": 12.0, "speed": 0}

    # ------------------------------------------------------------------ servo readout (selfcal)
    # Off by default (read_status then reports load 0, volt 12 as before). enable_servo_model() makes
    # read_status report what an ST3215-HS PRESENT block would: 'load' = PWM duty in 0.1 % units, signed
    # in the servo's STEP direction (what robot_io_hw._load10 returns: magnitude bits 0-9, sign bit 10),
    # quantised the way the firmware quantises it: duty = P x error in whole encoder steps, so the
    # register moves in steps of error_gain x kp x 1 step (6.6 counts at P32, 3.3 at P16), then to 1 count;
    # 'volt' = the leg supply after the load sag, 0.1 V; 'current' [A] at 6.5 mA per count; 'speed' steps/s.
    servo_model = False

    def status_snapshot(self):
        """For the full run log: what the hardware's per-tick sync read would report (servo model off:
        position, load 0, 12 V, as read_status)."""
        return {j: self.read_status(j) for j in range(14)}

    def enable_servo_model(self, on=True, step_quantised=True):
        self.servo_model, self.load_step_quantised = on, step_quantised
        return self

    def _leg_ctrl(self):
        ctrl, idx = self.bam.parts[0]
        return ctrl, list(idx)

    def supply_volt(self):
        ctrl, _ = self._leg_ctrl()
        act = ctrl.model.actuator
        v = act.vin
        if ctrl.vin_drop_gain is not None:
            v = v - ctrl.vin_drop_gain * float(np.sum(np.abs(ctrl._prev_motor_torque)))
            if ctrl.vin_min is not None:
                v = max(v, ctrl.vin_min)
        return v

    def servo_readout(self, j):
        pos = float(self.read_steps(np.ones(14, bool))[j])
        out = {"temp": self.temp, "pos": pos, "load": 0, "volt": round(self.supply_volt(), 1), "speed": 0,
               "current": 0.0}
        ctrl, idx = self._leg_ctrl()
        if j not in idx:
            return out
        k = idx.index(j)
        act = ctrl.model.actuator
        duty = act.prev_duty[k] if act.prev_duty is not None else 0.0
        if getattr(self, "load_step_quantised", True):  # firmware: P x (goal - present) in whole steps
            per_step = act.error_gain * act.kp * self.jm_true.rad_per_step[j]
            duty = np.round(duty / per_step) * per_step
        sgn = self.jm_true.sign[j]
        load = int(np.clip(np.round(sgn * duty * 1000.0), -1000, 1000))  # steps-direction duty, 0.1 %
        dof = int(ctrl.dof_indexes[k])
        dq = float(self.d.qvel[dof])
        cur = (act.prev_duty[k] * self.supply_volt() - ctrl.model.kt.value * dq) / ctrl.model.R.value if act.prev_duty is not None else 0.0
        out.update(load=load, speed=int(round(sgn * dq / self.jm_true.rad_per_step[j])),
                   current=round(sgn * cur / 0.0065) * 0.0065)
        return out

    def read_status_many(self, js):
        return {j: self.read_status(j) for j in js}

    # ------------------------------------------------------------------ error injection (selfcal proof)
    def inject_zero_error(self, j, deg):
        """Make the sim's own wiring differ from sim_robot_map(): q_believed - q_true = deg for joint j."""
        self.jm_true.zero[j] += np.radians(deg) / (self.jm_true.sign[j] * self.jm_true.rad_per_step[j])

    def inject_imu_mount(self, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0):
        """Rotate the chip on the trunk: the chip reads R_err @ (nominal reading), R_err = Rz Ry Rx."""
        r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
        Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        f = harness.ImuFrame(SIM_IMU_UP, SIM_IMU_FWD)
        self.R_sb = f.R.T @ (Rz @ Ry @ Rx).T  # body -> (mis-mounted) chip

    def scale_subtree_mass(self, body, k, absorb="trunk_base"):
        """Scale the mass (and inertia) of `body` and its children by k; `absorb` takes the difference so the
        total stays the weighed mass."""
        m = self.m
        b0 = m.body(body).id
        kids = [b for b in range(m.nbody) if b == b0 or self._is_desc(b, b0)]
        dm = sum(m.body_mass[b] for b in kids) * (k - 1.0)
        for b in kids:
            m.body_mass[b] *= k
            m.body_inertia[b] *= k
        a = m.body(absorb).id
        ka = (m.body_mass[a] - dm) / m.body_mass[a]
        m.body_mass[a] *= ka
        m.body_inertia[a] *= ka
        mujoco.mj_setConst(m, self.d)

    def _is_desc(self, b, anc):
        while b > 0:
            b = self.m.body_parentid[b]
            if b == anc:
                return True
        return False

    def place(self, R_world_trunk, z=0.5):
        """Put the trunk at orientation R (3x3, trunk -> world) and hold it there (robot lying / held)."""
        f = self.sim.free
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R_world_trunk, float).reshape(9))
        self.d.qpos[f:f + 3] = [0, 0, z]
        self.d.qpos[f + 3:f + 7] = q
        self.d.qvel[0:6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.hold_orientation(None)
        self.hold_trunk(True)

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
