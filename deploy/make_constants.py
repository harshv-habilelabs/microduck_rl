"""Bake the training constants the robot harness needs into deploy/policy_constants.json.

Runs on the Mac, inside the repo (needs mujoco + the repo's modules):

    uv run python deploy/make_constants.py            # write policy_constants.json
    uv run python deploy/make_constants.py --check    # exit 1 if the JSON is out of date
    uv run python deploy/make_constants.py --images   # also render deploy/pose_zero.png / pose_home.png
    uv run python deploy/make_constants.py --nobatt   # NO-BATTERY policy -> policy_constants_nobatt.json
                                                      #   (--images: deploy/pose_home_nobatt.png)

The robot never runs this: harness.py only reads the JSON (the robot cannot parse
MJCF and has no mujoco). tests/test_deploy_harness.py re-builds the dict and
compares it with the committed JSON, so drift between training and the harness
is caught.

Sources (one per value, so a change in the repo shows up here):
  HOME / action scale      scripts/infer_policy.py DEFAULT_POSE (the deployment
                           reference) cross-checked against microduck_constants.HOME_FRAME
                           and the velocity cfg's JointPositionActionCfg.scale
  joint names / ranges     the MJCF actually trained (robot_walk.xml via scene_walk.xml)
  phase clock              mjlab_microduck/phase_walk/reference.py
  servo P gains, delay     mjlab_microduck/motors/__init__.py
  command range            tasks/microduck_phase_walk_env_cfg.py
  feet kinematics          the same MJCF: trunk -> sole chain of each leg (feet-flat zero check)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MAKE_CONSTANTS_ROOT") or os.path.dirname(HERE)  # another checkout (e.g. one-robot) to read the model from
SCENE = os.path.join(ROOT, "src/mjlab_microduck/robot/microduck/scene_walk.xml")
OUT = os.path.join(HERE, "policy_constants.json")
TASK_ID = "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-LightDR"
ONNX = "lightdr_749.onnx"

# The no-battery robot (robot_walk_nobatt.xml, NOBATT_HOME_HIP_PITCH). The repo has no
# scene for it: scene_walk.xml's text with the no-battery robot included instead.
ROBOT_DIR = os.path.dirname(SCENE)
NOBATT_ROBOT = os.path.join(ROBOT_DIR, "robot_walk_nobatt.xml")
NOBATT_OUT = os.path.join(HERE, "policy_constants_nobatt.json")
# one-robot (refs/heads/one-robot, 519a0d0c): obs without the zero-fed head/body pose slots,
# 51-D, or 53-D with the gait phase; standing pose = the friend's steps (pose_friend_steps.json).
FRIEND_POSE = os.path.join(HERE, "pose_friend_steps.json")
# pose G (user decision 2026-12-21): the crouched standing pose the robot policy trains in
POSE_FILES = {"friend": FRIEND_POSE, "G": os.path.join(HERE, "pose_G.json")}
LAYOUTS = {
    63: [["base_ang_vel", 3], ["projected_gravity", 3], ["joint_pos_rel_home", 14], ["joint_vel", 14],
         ["last_action", 14], ["twist_command", 3], ["head_pose_command", 4], ["body_pose_command", 6],
         ["gait_phase_sin_cos", 2]],
    53: [["base_ang_vel", 3], ["projected_gravity", 3], ["joint_pos_rel_home", 14], ["joint_vel", 14],
         ["last_action", 14], ["twist_command", 3], ["gait_phase_sin_cos", 2]],
    51: [["base_ang_vel", 3], ["projected_gravity", 3], ["joint_pos_rel_home", 14], ["joint_vel", 14],
         ["last_action", 14], ["twist_command", 3]],
}


def friend_home(names, which="friend"):
    """A measured/decided standing pose (radians, in `names` order): the friend's steps or pose G."""
    f = json.load(open(POSE_FILES[which]))
    assert f["joint_names"] == list(names), (f["joint_names"], names)
    return [round(float(x), 6) for x in f["q_rad"]]
NOBATT_TASK_ID = "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR"
NOBATT_ONNX = "nobatt_bkknee_1499.onnx"  # backward (bird-style) knees, Dec 19
PHASE_PROBE = os.path.join(os.path.dirname(ROOT), "phase_probe")

# Probe used to describe each joint's positive direction in words (see _directions):
# (body whose motion we look at, how the probe point is placed)
_PROBES = {
    "hip_yaw": ("toe", "ankle"),
    "hip_roll": ("foot", "ankle"),
    "hip_pitch": ("foot", "ankle"),
    "knee": ("foot", "ankle"),
    "ankle": ("toe", "ankle"),
    "neck_pitch": ("head", None),
    "head_pitch": ("head_front", None),
    "head_yaw": ("head_front", None),
    "head_roll": ("head_left", None),
}


def _sys_path():
    for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _model(nobatt=False):
    import mujoco

    if not nobatt:
        return mujoco.MjModel.from_xml_path(SCENE)
    txt = open(SCENE).read()
    inc = '<include file="robot_walk.xml" />'
    assert txt.count(inc) == 1
    txt = txt.replace(inc, f'<include file="{NOBATT_ROBOT}" />\n    <compiler meshdir="{ROBOT_DIR}/assets" />')
    return mujoco.MjModel.from_xml_string(txt)


def _home(nobatt=False):
    """HOME: infer_policy.DEFAULT_POSE (battery); no battery: the same with the hip pitches and
    ankles at microduck_constants.NOBATT_HOME_HIP_PITCH (only those differ), checked against the
    ONNX metadata default_joint_pos when the ONNX is in ../phase_probe (its metadata has 3 decimals)."""
    _sys_path()
    import infer_policy as ip

    home = ip.DEFAULT_POSE.astype(float).copy()
    if not nobatt:
        return home
    from mjlab_microduck.robot import microduck_constants as mc

    hip, knee, ank = mc.NOBATT_HOME_HIP_PITCH, mc.HOME_KNEE, mc.NOBATT_HOME_ANKLE  # backward knees (Dec 18)
    home[[2, 3, 4, 11, 12, 13]] = [hip, knee, ank, -hip, -knee, -ank]  # left leg, right leg mirrored
    path = os.path.join(PHASE_PROBE, NOBATT_ONNX)
    if os.path.exists(path):
        import onnxruntime as ort

        meta = ort.InferenceSession(path).get_modelmeta().custom_metadata_map
        dj = np.array([float(x) for x in meta["default_joint_pos"].split(",")])
        assert np.abs(dj - home).max() <= 5e-4 + 1e-9, f"ONNX default_joint_pos {dj} != no-battery HOME {home}"
        assert meta["task_id"] == NOBATT_TASK_ID, meta["task_id"]
    return home


def _joint_table(m):
    names, ranges = [], []
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0]
        names.append(m.joint(j).name)
        assert m.jnt_limited[j], f"{m.joint(j).name} has no range"
        ranges.append([round(float(x), 6) for x in m.jnt_range[j]])
    return names, ranges


def _words(d, tol=0.35):
    """Displacement in the trunk frame (x fwd, y left, z up) -> words."""
    labels = (("FORWARD", "BACKWARD"), ("to the robot's LEFT", "to the robot's RIGHT"), ("UP", "DOWN"))
    big = np.max(np.abs(d))
    parts = [labels[i][0 if d[i] > 0 else 1] for i in np.argsort(-np.abs(d)) if abs(d[i]) >= tol * big]
    return " and ".join(parts)


def _directions(m, names, home):
    """For each joint: which way a +angle moves a probe point on the limb, in words.

    Trunk fixed upright at the origin, all joints at HOME, then joint j += 0.15 rad.
    """
    import mujoco

    d = mujoco.MjData(m)
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    d.qpos[:] = 0
    d.qpos[3] = 1.0
    d.qpos[qadr] = home
    mujoco.mj_kinematics(m, d)
    out = {}
    for i, name in enumerate(names):
        jid = m.actuator_trnid[i, 0]
        key = re.sub(r"^(left|right)_", "", name)
        kind, _ = _PROBES[key]
        side = "left" if name.startswith("left") else "right"
        if kind in ("foot", "toe"):
            site = m.site(f"{side}_foot").id
            p = d.site_xpos[site].copy()
            body = int(m.site_bodyid[site])
            if kind == "toe":
                p = p + np.array([0.04, 0.0, 0.0])
        else:
            site = m.site("head_camera").id
            body = int(m.site_bodyid[site])
            p = d.site_xpos[site].copy()
            if kind == "head_front":
                p = p + np.array([0.04, 0.0, 0.0])
            elif kind == "head_left":
                p = p + np.array([0.0, 0.04, 0.0])
        local = d.xmat[body].reshape(3, 3).T @ (p - d.xpos[body])
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        d2.qpos[qadr[i]] += 0.15
        mujoco.mj_kinematics(m, d2)
        p2 = d2.xpos[body] + d2.xmat[body].reshape(3, 3) @ local
        disp = p2 - p
        anchor = d.xanchor[jid]
        axis = d.xaxis[jid]
        words = _words(disp)
        if key == "hip_yaw":
            words = "toes turn to the robot's " + ("LEFT" if axis[2] > 0 else "RIGHT") + " (seen from above)"
        elif key == "knee":
            hip = d.xanchor[m.body_jntadr[m.body_parentid[m.body_parentid[m.jnt_bodyid[jid]]]]]
            shorter = np.linalg.norm(p2 - hip) < np.linalg.norm(p - hip)
            words += " (leg gets " + ("SHORTER, more bent" if shorter else "LONGER, straighter") + ")"
        out[name] = {
            "probe": kind,
            "displacement_mm_per_0.15rad": [round(1000 * float(x), 1) for x in disp],
            "positive_moves": words,
            "axis_in_trunk": [round(float(x), 3) for x in axis],
            "anchor_m": [round(float(x), 4) for x in anchor],
        }
    return out


def _fk(m, d, qadr, q):
    import mujoco

    d.qpos[:] = 0
    d.qpos[3] = 1.0
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)


def _ref_geometry(m, d, names, qadr, q):
    """Residuals of the reference pose (trunk frame = world here, trunk upright at origin):
    per leg the hip-pitch, knee and ankle axes in one vertical line (x offsets, mm), the
    sole's tilt (deg) and the foot's yaw (deg); for the head the neck link vertical (mm)
    and the camera's pitch / roll / yaw (deg)."""
    _fk(m, d, qadr, q)
    jid = {n: m.actuator_trnid[i, 0] for i, n in enumerate(names)}
    out = {}
    for side in ("left", "right"):
        hx = d.xanchor[jid[f"{side}_hip_pitch"]][0]
        R = d.site_xmat[m.site(f"{side}_foot").id].reshape(3, 3)
        out[side] = {
            "knee_x_minus_hip_x_mm": 1000 * (d.xanchor[jid[f"{side}_knee"]][0] - hx),
            "ankle_x_minus_hip_x_mm": 1000 * (d.xanchor[jid[f"{side}_ankle"]][0] - hx),
            "sole_tilt_deg": float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
            "foot_yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
            "foot_y_minus_hip_y_mm": 1000 * (d.site_xpos[m.site(f"{side}_foot").id][1] - d.xanchor[jid[f"{side}_hip_pitch"]][1]),
        }
    R = d.site_xmat[m.site("head_camera").id].reshape(3, 3)
    out["head"] = {
        "head_pitch_axis_x_minus_neck_axis_x_mm": 1000 * (d.xanchor[jid["head_pitch"]][0] - d.xanchor[jid["neck_pitch"]][0]),
        "camera_pitch_deg": float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))),
        "camera_roll_deg": float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))),
        "camera_yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
    }
    return out


def _reference_pose(m, names):
    """The pose used to set every servo's zero by hand (easy to see, unlike the CAD zero):

    legs STRAIGHT and VERTICAL (hip-pitch, knee and ankle axes in one vertical line seen
    from the side), feet FLAT (sole parallel to the trunk's bottom), hips neutral (hip yaw
    and roll 0: legs parallel, toes straight ahead); neck UPRIGHT, head looking straight
    ahead and level. Solved on the model with Newton steps, then checked."""
    import mujoco

    d = mujoco.MjData(m)
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    ix = {n: i for i, n in enumerate(names)}
    q = np.zeros(len(names))

    def solve(var, res_fn):
        for _ in range(30):
            r = res_fn(q)
            if np.max(np.abs(r)) < 1e-10:
                break
            J = np.zeros((len(r), len(var)))
            for k, v in enumerate(var):
                dq = q.copy()
                dq[v] += 1e-6
                J[:, k] = (res_fn(dq) - r) / 1e-6
            q[var] -= np.linalg.lstsq(J, r, rcond=None)[0]

    for side in ("left", "right"):
        hp, kn, an = ix[f"{side}_hip_pitch"], ix[f"{side}_knee"], ix[f"{side}_ankle"]

        def res(qq, side=side):
            g = _ref_geometry(m, d, names, qadr, qq)[side]
            _fk(m, d, qadr, qq)
            R = d.site_xmat[m.site(f"{side}_foot").id].reshape(3, 3)
            return np.array([g["knee_x_minus_hip_x_mm"] / 1000, g["ankle_x_minus_hip_x_mm"] / 1000, R[2, 0]])

        solve([hp, kn, an], res)

    def res_head(qq):
        g = _ref_geometry(m, d, names, qadr, qq)["head"]
        return np.array([g["head_pitch_axis_x_minus_neck_axis_x_mm"] / 1000, np.radians(g["camera_pitch_deg"])])

    solve([ix["neck_pitch"], ix["head_pitch"]], res_head)
    q = np.round(q, 6)
    geo = _ref_geometry(m, d, names, qadr, q)
    geo = {k: {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in geo.items()}
    return q, geo


def _feet_kinematics(m, names):
    """Kinematic chain trunk frame -> each foot's sole frame (site left_foot / right_foot), as
    plain numbers so harness.py can do forward kinematics with numpy only (feet-flat zero check).

    Per body from the trunk's child down to the ankle: its pos/quat (w, x, y, z) in the parent
    body, and its hinge joint (axis + anchor in the body, index in the policy joint order).
    Then the sole site's pos/quat in the last body. Sole frame: z = sole normal (out of the
    sole, i.e. UP when the foot is flat), the frame the reference pose was solved in."""
    trunk = int(m.body_parentid[m.body("yaw2roll").id])
    out = {
        "_doc": "trunk frame (x fwd, y left, z up; = the IMU/policy body frame) -> sole frame per foot. "
                "T = prod over bodies of [Trans(pos) Rot(quat) Rot(axis, q[joint_index]) about joint_pos], then the site. "
                "quat = w, x, y, z.",
        "trunk_body": m.body(trunk).name,
        "legs": {},
    }
    for side in ("left", "right"):
        site = m.site(f"{side}_foot")
        chain = []
        b = int(m.site_bodyid[site.id])
        while b != trunk:
            assert b != 0, f"{side}_foot is not below the trunk"
            chain.append(b)
            b = int(m.body_parentid[b])
        bodies = []
        for b in reversed(chain):
            assert m.body_jntnum[b] == 1, f"{m.body(b).name}: expected one hinge"
            j = int(m.body_jntadr[b])
            assert m.jnt_type[j] == 3, f"{m.joint(j).name} is not a hinge"
            bodies.append({
                "body": m.body(b).name,
                "pos": [round(float(x), 9) for x in m.body_pos[b]],
                "quat": [round(float(x), 9) for x in m.body_quat[b]],
                "joint": m.joint(j).name,
                "joint_index": names.index(m.joint(j).name),
                "axis": [round(float(x), 9) for x in m.jnt_axis[j]],
                "joint_pos": [round(float(x), 9) for x in m.jnt_pos[j]],
            })
        out["legs"][side] = {
            "site": f"{side}_foot",
            "bodies": bodies,
            "site_pos": [round(float(x), 9) for x in m.site_pos[site.id]],
            "site_quat": [round(float(x), 9) for x in m.site_quat[site.id]],
        }
    return out


def build(nobatt: bool = False, layout: int = 63, home: str = "model") -> dict:
    """layout 63 (new-servos policies) or 51 / 53 (one-robot); home "model" (the solved HOME,
    checked against the policy ONNX) or "friend" (pose_friend_steps.json; no ONNX exists yet)."""
    _sys_path()
    from mjlab_microduck import motors
    from mjlab_microduck.phase_walk import reference as ref
    from mjlab_microduck.tasks import microduck_phase_walk_env_cfg as pw

    m = _model(nobatt)
    names, ranges = _joint_table(m)
    assert layout in LAYOUTS and home in ("model", "friend", "G"), (layout, home)
    if home in POSE_FILES:
        home = friend_home(names, home)
    else:
        home = [round(float(x), 6) for x in _home(nobatt)]
    assert len(names) == len(home) == 14

    ref_q, ref_geo = _reference_pose(m, names)
    head_expr = re.compile(motors.HEAD_JOINTS_EXPR)
    leg_expr = re.compile(motors.LEG_JOINTS_EXPR)
    servo = []
    for n in names:
        if head_expr.fullmatch(n):
            servo.append("scs0009")
        elif leg_expr.fullmatch(n):
            servo.append("st3215")
        else:
            raise AssertionError(f"{n}: no servo group")

    return {
        "_doc": "Generated by deploy/make_constants.py from the repo. Do not edit by hand.",
        "task_id": NOBATT_TASK_ID if nobatt else TASK_ID,
        "onnx": (NOBATT_ONNX if nobatt else ONNX) if layout == 63 else None,
        "joint_names": names,
        "servo_model": servo,
        "home_rad": home,
        "joint_range_rad": ranges,
        "action_scale": 1.0,
        "control_dt_s": float(ref.CONTROL_DT),
        "gait_period_s": float(ref.GAIT_PERIOD_S),
        "zero_command_eps": float(ref.ZERO_COMMAND_EPS),
        "obs_layout": LAYOUTS[layout],
        "obs_dim": sum(n for _, n in LAYOUTS[layout]),
        "action_dim": 14,
        "train_cmd_vx_range": list(pw.CMD_VX),
        "servo_kp_fw": {"st3215": float(motors.ST3215_KP_FW), "scs0009": float(motors.SCS0009_KP_FW)},
        "sim_command_delay_ms": [5 * motors.DELAY_MIN_LAG, 5 * motors.DELAY_MAX_LAG],
        "joint_directions": _directions(m, names, np.array(home)),
        "ref_pose": {
            "_doc": "The pose 'check --setup' reads to set every servo's zero (angles in the policy/CAD convention). "
                    "harness.py uses only name, q_rad, instructions and picture: to switch to a calibration jig, "
                    "replace this entry (here in make_constants.py) with the jig's pose; no harness change needed.",
            "name": "straight_legs",
            "q_rad": ref_q.tolist(),
            "instructions": "Stand the robot on the table and hold the trunk upright: legs STRAIGHT and VERTICAL seen "
                            "from the side, feet FLAT on the table, legs parallel, toes straight ahead; neck upright, "
                            "head looking straight ahead and level.",
            "picture": "pose_ref.png",
            "geometry_check": ref_geo,
        },
        "feet_kinematics": _feet_kinematics(m, names),
    }


def render_images(nobatt=False):
    """deploy/pose_zero.png (all joints 0 = the CAD zero the servos are calibrated to)
    and deploy/pose_home.png (HOME, the policy's standing pose), deploy/pose_ref.png (the
    reference pose for setting servo zeros by hand), side + front views.
    nobatt: only deploy/pose_home_nobatt.png (the no-battery robot at its HOME)."""
    import mujoco
    from PIL import Image, ImageDraw

    m = _model(nobatt)
    m.vis.global_.offwidth, m.vis.global_.offheight = 480, 480
    d = mujoco.MjData(m)
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    r = mujoco.Renderer(m, 480, 480)
    ref_q, _ = _reference_pose(m, [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)])
    poses = (("zero", np.zeros(14)), ("home", _home(nobatt)), ("ref", ref_q))
    for tag, q in poses[1:2] if nobatt else poses:
        d.qpos[:] = 0
        d.qpos[2], d.qpos[3] = 0.17, 1.0
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        tiles = []
        for az, lab in ((90, "RIGHT side, robot faces right"), (180, "front, robot's left = image right")):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0, 0, 0.11]
            cam.distance, cam.azimuth, cam.elevation = 0.55, az, -5
            r.update_scene(d, cam)
            im = Image.fromarray(r.render())
            ImageDraw.Draw(im).text((8, 8), f"{tag.upper()} pose - {lab}", fill=(0, 0, 0))
            tiles.append(im)
        out = Image.new("RGB", (960, 480))
        out.paste(tiles[0], (0, 0))
        out.paste(tiles[1], (480, 0))
        out.save(os.path.join(HERE, f"pose_{tag}{'_nobatt' if nobatt else ''}.png"))
    r.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only compare with the existing JSON")
    ap.add_argument("--images", action="store_true", help="also render pose_zero.png / pose_home.png")
    ap.add_argument("--nobatt", action="store_true",
                    help="the NO-BATTERY policy -> policy_constants_nobatt.json (--images: pose_home_nobatt.png)")
    ap.add_argument("--layout", type=int, choices=sorted(LAYOUTS), default=63,
                    help="observation layout: 63 (new-servos policies), 51 / 53 (one-robot; 53 = with gait phase)")
    ap.add_argument("--home", choices=("model", "friend", "G"), default="model",
                    help="standing pose: the model's solved HOME, the friend's steps (pose_friend_steps.json) "
                         "or pose G (pose_G.json, the crouch the robot policy trains in)")
    ap.add_argument("--out", help="output JSON (default: policy_constants[_nobatt].json for 63 / model; "
                                  "required otherwise, so the paired files are never overwritten)")
    args = ap.parse_args()
    c = build(args.nobatt, args.layout, args.home)
    if args.layout != 63 or args.home != "model":
        if not args.out:
            ap.error("--out is required with --layout 51/53 or --home friend/G")
        try:  # which checkout of the repo the model came from (MAKE_CONSTANTS_ROOT)
            c["_source_commit"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                                                 text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            c["_source_commit"] = None
        c["_doc"] += (f" Layout {args.layout}-D, home = {args.home}. No ONNX is paired yet: pair it with a policy "
                      "trained on this layout and standing pose before driving the robot with it.")
    out = args.out or (NOBATT_OUT if args.nobatt else OUT)
    if args.check:
        old = json.load(open(out))
        if old != json.loads(json.dumps(c)):
            print(f"{os.path.basename(out)} is OUT OF DATE: re-run deploy/make_constants.py" + (" --nobatt" if args.nobatt else ""))
            sys.exit(1)
        print(f"{os.path.basename(out)} matches the repo")
        return
    with open(out, "w") as f:
        json.dump(c, f, indent=1)
        f.write("\n")
    print("wrote", out)
    for n, v in c["joint_directions"].items():
        print(f"  {n:16s} +angle moves the {v['probe']:10s} {v['positive_moves']}")
    if args.images:
        render_images(args.nobatt)
        print("wrote pose_home_nobatt.png" if args.nobatt else "wrote pose_zero.png, pose_home.png, pose_ref.png")
    print("reference pose (deg):", {n: round(float(np.degrees(v)), 2) for n, v in zip(c["joint_names"], c["ref_pose"]["q_rad"])})
    print("reference geometry check:", c["ref_pose"]["geometry_check"])


if __name__ == "__main__":
    main()
