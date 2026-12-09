#!/usr/bin/env python
"""Neck + head for the ST3215-HS / SCS0009 Microduck: parametric mesh CAD.

Writes one STL per part into cad/head/stl/, in the same frame as the user's
assembly STLs after `build_mjcf.to_trunk` (trunk frame, mm, every joint at 0),
plus cad/head/stl/head_design.json (joint anchors, sites, part -> body/kind).
`cad/build_mjcf.py` reads both and builds the neck/head bodies from them,
exactly as it builds the legs from the user's CAD.

Design (2026-12-08). Kept from the original Microduck: the joint chain
neck_pitch -> head_pitch -> head_yaw -> head_roll, every axis direction, and
the look of the head (the Pollen shell parts, scaled by SHELL_SCALE). New:

  neck      The neck servo's CASE is the neck link. The trunk shells
            (Body_Left/Right) carry discs that bolt to both of its horns, so the
            horns are fixed to the trunk and the case turns. On top of the case:
            a cap and one arm (+y side) that holds the head_pitch horn.
  pod       (body neck_pitch) the head_pitch SCS0009, its case lying
            horizontally (long side along x, far end to the rear) in a sleeve.
            The sleeve's top plate carries the head_yaw horn.
  yaw stage (body yaw_roll_motion) the head_yaw SCS0009, shaft down into
            that horn, case standing up inside the head; an L bracket on its
            rear face carries the head_roll horn.
  head      (body jaw_soft) the head_roll SCS0009 behind the yaw stage, shaft
            forward into that horn, held by a bulkhead; the jaw SCS0009; Radxa
            Zero 3W, Radxa Camera 8M 219, speaker + I2S amp, I2S mic; the Pollen
            shell scaled to SHELL_SCALE with an opening in its floor that clears
            the pod at every yaw and roll. No ToF (the face window on the +y side
            has no sensor behind it; the `tof` site is kept for sim/tof.py).
            The Pollen M12 lens holder and lens are dropped (2026-12-09): the
            camera module carries its own lens.

The servo bodies are envelopes from the Waveshare SC09 STEP (case, ears,
spline), not the STEP itself. Fit: 0.4 mm pocket gap, as in the user's CAD.

Run with any Python that has numpy, trimesh and manifold3d:

    python -I cad/head/design_head.py
"""
from __future__ import annotations

import json
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
POLLEN = HERE / "pollen"      # original Pollen head parts, trunk frame (CC BY-NC-SA 4.0)
OUT = HERE / "stl"

# ---------------------------------------------------------------------------
# Fixed by the user's CAD
NECK_AXIS = np.array([31.3, 14.5, 36.03])      # neck_pitch axis point (y is free)
ST_TOP_Z = 71.1                                # top of the neck ST3215 case
ST_X = (18.9, 43.7)                            # its x extent
ST_Y = (-19.4, 18.4)
# SCS0009 envelope, servo frame (mm): x +-6.05, y from -24.1 (shaft face) to
# +1.51, z +-11.65; spline axis along -y at (x 0, z -5.7), tip y -27; ears
# z +-16.25 (holes +-14.25, d2.0), plate y -16.95..-15.35.
SC = dict(hx=6.05, y0=-24.1, y1=1.51, hz=11.65, shaft_z=-5.7, tip=-27.0,
          ear_z=16.25, ear_y=(-16.95, -15.35), spline_r=2.0)

# ---------------------------------------------------------------------------
# Design parameters
GAP = 0.4            # pocket clearance (user's CAD median 0.38-0.47 mm)
WALL = 2.0           # printed wall
HORN_R, HORN_T = 10.0, 2.5     # SCS0009 round horn, as fitted
P_Z = 96.0           # head_pitch axis height. Clears the pod's swing over the
                     # neck cap to ~-45 deg (looking up) at this height.
ROLL_ABOVE_YAW = 14.0
SHELL_SCALE = 0.95   # Pollen head scaled: room for the computer, camera, speaker and jaw servo
SHELL_LIFT = 3.0     # mm, shell raised after scaling about its floor point
FLOOR_HOLE_R = 30.0  # head floor opening around the yaw axis
BULKHEAD_ABOVE = 4.0  # bulkhead reaches this far above the roll servo case
# Bought parts: (name, kind, lower corner, size) in mm, and the jaw servo as
# (spline tip, shaft direction, long direction). Placed by the free-space search
# (cad/head/check_head.py checks them); None / empty while searching.
# Jaw servo: shaft forward, case upright, on the -y side behind the camera,
# held by a clamp cradle with its ears clipped (the only slot it fits).
JAW_SERVO = ((70.4, -24.55, 125.3), (1, 0, 0), (0, 0, 1))
JAW_SERVO_EARS = False
# Sizes from the vendors' drawings where they exist (2026-12-09), masses in
# build_mjcf.LUMP_G. Boxes; the camera is its PCB + lens block (CAMERA below).
ELEC = [
    ("radxa_zero_3w", "compute", (-3.0, -15.0, 141.0), (65.0, 30.0, 5.0)),  # flat, under the crown; 65x30 (Radxa drawing), 5 mm with USB-C/HDMI
    ("speaker", "speaker", (-9.0, -20.0, 130.0), (24.0, 40.0, 7.0)),      # 2440 4 ohm 2 W slim, flat over the roll servo; 7 mm ESTIMATE
    ("i2s_amp", "amp", (-8.0, -9.15, 137.5), (18.3, 18.3, 3.0)),          # WeAct I2S Speaker Module (PCM5100A), 18.24 sq (WeAct outline), on the speaker (no room beside it)
    ("i2s_mic", "mic", (68.0, 16.0, 127.0), (2.5, 14.0, 14.0)),           # INMP441 board, upright behind the face, +y of the camera
    ("head_wiring", "wiring", (30.0, 15.0, 124.0), (20.0, 20.0, 10.0)),   # cable slack, lumped
]
# Radxa Camera 8M 219 (IMX219), its own lens (Radxa product brief p.5): PCB
# 32 x 32 x 1.6, lens block 13.2 x 13.2 standing 14.38 proud of it (15.98 total).
# Optical axis +x on the face camera opening's centre line (head_camera site).
CAMERA_LENS_FRONT_X = 80.0
CAMERA_AXIS_YZ = (0.0, 136.06)
SITE_NAMES = ("head_camera", "tof", "head_imu", "mouth_tip")
# Old site positions (trunk frame, joints at 0) in the Pollen head:
OLD_SITES = {"head_camera": (86.7, -0.1, 134.7), "tof": (86.7, 22.4, 132.7),
             "head_imu": (64.5, 0.1, 134.5), "mouth_tip": (91.1, 0.0, 111.1)}
SHELL_PIVOT_OLD = np.array([31.3, 0.0, 101.8])   # old yaw axis at the old floor


# ---------------------------------------------------------------------------
def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def cyl(p0, p1, r, n=48):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0; L = np.linalg.norm(v); z = v / L
    c = mf.Manifold.cylinder(L, r, r, n)
    # rotate +z onto z
    a = np.cross([0, 0, 1], z); s = np.linalg.norm(a); cth = z[2]
    if s < 1e-9:
        R = np.eye(3) if cth > 0 else np.diag([1, -1, -1])
    else:
        a /= s; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + s * K + (1 - cth) * K @ K
    return xform(c, R, p0)


def xform(m, R, t):
    M = np.hstack([R, np.asarray(t, float)[:, None]])
    return m.transform(M.tolist())


def to_tm(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)


def from_tm(t):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                               tri_verts=np.asarray(t.faces, np.uint32)))


class Servo:
    """SCS0009 placed by its spline tip, shaft direction and 'long' direction
    (servo +z: from the shaft toward the far end of the case)."""

    def __init__(self, tip, shaft_dir, long_dir):
        sd, ld = np.asarray(shaft_dir, float), np.asarray(long_dir, float)
        ey = -sd                                  # servo +y is opposite the shaft
        ez = ld
        ex = np.cross(ey, ez)
        self.R = np.column_stack([ex, ey, ez])    # servo -> trunk
        self.t = np.asarray(tip, float) - self.R @ np.array([0, SC["tip"], SC["shaft_z"]])

    def p(self, v):
        return self.R @ np.asarray(v, float) + self.t

    def solid(self, ears=True):
        s = SC
        body = box((-s["hx"], s["y0"], -s["hz"]), (s["hx"], s["y1"], s["hz"]))
        if ears:
            body += box((-s["hx"], s["ear_y"][0], -s["ear_z"]), (s["hx"], s["ear_y"][1], s["ear_z"]))
        spl = cyl((0, s["y0"] + 0.01, s["shaft_z"]), (0, s["tip"], s["shaft_z"]), s["spline_r"], 24)
        boss = cyl((0, s["y0"] + 0.01, s["shaft_z"]), (0, s["y0"] - 0.8, s["shaft_z"]), 3.5, 32)
        return xform(body + spl + boss, self.R, self.t)

    def bbox(self, pad=0.0):
        """Trunk-frame axis-aligned box of the case (no ears/spline) + pad."""
        s = SC
        C = np.array([[x, y, z] for x in (-s["hx"], s["hx"]) for y in (s["y0"], s["y1"])
                      for z in (-s["hz"], s["hz"])])
        W = C @ self.R.T + self.t
        return W.min(0) - pad, W.max(0) + pad

    def ear_box(self, pad=0.0):
        s = SC
        C = np.array([[x, y, z] for x in (-s["hx"], s["hx"]) for y in s["ear_y"]
                      for z in (-s["ear_z"], s["ear_z"])])
        W = C @ self.R.T + self.t
        return W.min(0) - pad, W.max(0) + pad


def shell_xf(p):
    """Old Pollen head point -> new head point (scale about the old floor point
    on the yaw axis, then lift)."""
    p = np.asarray(p, float)
    q = SHELL_PIVOT_OLD + SHELL_SCALE * (p - SHELL_PIVOT_OLD)
    return q + np.array([0, 0, SHELL_LIFT])


def main():
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.stl"):
        f.unlink()
    parts = {}          # name -> (manifold or trimesh, body, kind)
    P = np.array([31.3, 14.5, P_Z])            # head_pitch anchor

    # ---------------- neck (body "neck"): cap + arm + pitch horn ----------
    cap = box((ST_X[0] - 0.5, -15.0, ST_TOP_Z), (ST_X[1] + 0.5, 15.0, ST_TOP_Z + WALL))
    for x0, x1 in ((ST_X[0] - 0.5 - WALL, ST_X[0] - 0.5), (ST_X[1] + 0.5, ST_X[1] + 0.5 + WALL)):
        cap += box((x0, -15.0, ST_TOP_Z - 8.0), (x1, 15.0, ST_TOP_Z + WALL))
    # arm: a plate on the +y side, from the cap up to a disc round the pitch axis
    y_arm0 = P[1]                       # horn's outer face = spline tip plane
    arm = mf.Manifold.batch_hull([
        box((P[0] - 8, y_arm0, ST_TOP_Z), (P[0] + 8, y_arm0 + 3.0, ST_TOP_Z + WALL)),
        cyl((P[0], y_arm0, P[2]), (P[0], y_arm0 + 3.0, P[2]), HORN_R + 1.0)])
    arm += box((P[0] - 8, y_arm0 - 1.0, ST_TOP_Z), (P[0] + 8, y_arm0 + 3.0, ST_TOP_Z + WALL + 6))  # gusset foot
    parts["neck_cap"] = (cap, "neck", "printed")
    parts["neck_arm"] = (arm, "neck", "printed")
    parts["head_pitch_horn"] = (cyl((P[0], y_arm0 - HORN_T, P[2]), (P[0], y_arm0, P[2]), HORN_R), "neck", "horn")

    # ---------------- pod (body "neck_pitch") -----------------------------
    sp = Servo(tip=(P[0], P[1] - 0.0, P[2]), shaft_dir=(0, 1, 0), long_dir=(-1, 0, 0))
    lo, hi = sp.bbox()
    elo, ehi = sp.ear_box()
    inner_lo, inner_hi = lo - GAP, hi + GAP
    y_open = ehi[1] - 1.6               # sleeve stops under the ear plate
    sleeve = box((inner_lo[0] - WALL, inner_lo[1] - WALL, inner_lo[2] - WALL),
                 (inner_hi[0] + WALL, y_open, inner_hi[2] + WALL))
    sleeve -= box((inner_lo[0], inner_lo[1], inner_lo[2]), (inner_hi[0], y_open + 1, inner_hi[2]))
    # ear flanges at both ends of the sleeve's open rim
    for x0, x1 in ((elo[0] - 0.5, inner_lo[0] - WALL), (inner_hi[0] + WALL, ehi[0] + 0.5)):
        sleeve += box((x0, y_open - 3.0, inner_lo[2] - WALL), (x1, y_open, inner_hi[2] + WALL))
    pod_top = inner_hi[2] + WALL
    yaw_axis = np.array([P[0], 0.0])
    # top plate over the sleeve, widened toward +y to carry the yaw horn
    plate = box((yaw_axis[0] - 12.5, inner_lo[1] - WALL, pod_top - WALL),
                (yaw_axis[0] + 12.5, P[1] - HORN_T - 0.6, pod_top))
    parts["pod_sleeve"] = (sleeve + plate, "neck_pitch", "printed")
    parts["head_pitch_servo"] = (sp.solid(), "neck_pitch", "scs0009")
    Y = np.array([yaw_axis[0], yaw_axis[1], pod_top])           # head_yaw anchor
    parts["head_yaw_horn"] = (cyl(Y, Y + (0, 0, HORN_T), HORN_R), "neck_pitch", "horn")

    # ---------------- yaw stage (body "yaw_roll_motion") ------------------
    sy = Servo(tip=Y + (0, 0, HORN_T - 0.5), shaft_dir=(0, 0, -1), long_dir=(1, 0, 0))
    ylo, yhi = sy.bbox()
    R_Z = Y[2] + ROLL_ABOVE_YAW
    x_back = ylo[0] - GAP - 0.01                     # yaw case rear face (minus gap)
    bracket = box((x_back - 4.0, -11.0, R_Z - 11.0), (x_back, 11.0, yhi[2] + GAP + WALL))
    bracket += box((x_back - 4.0, -8.0, yhi[2] + GAP), (yhi[0] + 2.0, 8.0, yhi[2] + GAP + WALL))  # top strap
    bracket += box((yhi[0] + GAP, -8.0, yhi[2] - 8.0), (yhi[0] + GAP + WALL, 8.0, yhi[2] + GAP + WALL))  # front lip
    parts["roll_bracket"] = (bracket, "yaw_roll_motion", "printed")
    parts["head_yaw_servo"] = (sy.solid(), "yaw_roll_motion", "scs0009")
    Rr = np.array([x_back - 4.0, 0.0, R_Z])                   # head_roll anchor (horn face)
    parts["head_roll_horn"] = (cyl(Rr, Rr - (HORN_T, 0, 0), HORN_R), "yaw_roll_motion", "horn")

    # ---------------- head (body "jaw_soft") ------------------------------
    sr = Servo(tip=Rr - (HORN_T - 0.5, 0, 0), shaft_dir=(1, 0, 0), long_dir=(0, -1, 0))   # lying flat, as in the original head
    parts["head_roll_servo"] = (sr.solid(), "jaw_soft", "scs0009")
    rlo, rhi = sr.bbox(); relo, rehi = sr.ear_box()

    shell = {}
    for f in sorted(POLLEN.glob("*.stl")):
        t = trimesh.load(f)
        t.vertices = shell_xf(t.vertices)
        shell[f.stem] = t
    # floor opening: a vertical cylinder round the yaw axis, through the floor
    hole = cyl((Y[0], Y[1], Y[2] - 30), (Y[0], Y[1], Y[2] + 12.0), FLOOR_HOLE_R, 96)
    for n in ("bottom_head_shell", "jaw", "jaw_soft", "soft_mouth_top"):
        shell[n] = to_tm(from_tm(shell[n]) - hole)
    hull = from_tm(trimesh.util.concatenate([shell["top_head_shell"], shell["bottom_head_shell"]]).convex_hull)

    # bulkhead for the roll servo, in its ear plane: everything inside the
    # head hull from just under the servo to BULKHEAD_TOP, minus the case.
    bh = box((relo[0] - WALL, -60, rlo[2] - 2.0), (relo[0], 60, rhi[2] + BULKHEAD_ABOVE)) ^ hull
    bh -= box((rlo[0] - 1, rlo[1] - GAP, rlo[2] - GAP), (rhi[0] + 1, rhi[1] + GAP, rhi[2] + GAP))
    parts["roll_bulkhead"] = (bh, "jaw_soft", "printed")

    # Bought parts, real size, at the spots cad/head placement search found
    # free of the shell walls and of everything that moves inside the head.
    if JAW_SERVO is not None:
        tip, sd, ld = JAW_SERVO
        sj = Servo(tip=tip, shaft_dir=sd, long_dir=ld)
        parts["jaw_servo"] = (sj.solid(ears=JAW_SERVO_EARS), "jaw_soft", "scs0009")
        jlo, jhi = sj.bbox()
        cradle = box(jlo - GAP - WALL, jhi + GAP + WALL) - box(jlo - GAP, jhi + GAP)
        # open the cradle on the shaft side and on top so the servo drops in
        sdv = np.asarray(sd, float); c = (jlo + jhi) / 2
        cut_lo, cut_hi = jlo - GAP - WALL - 1, jhi + GAP + WALL + 1
        for i in range(3):
            if sdv[i] > 0: cut_lo[i] = c[i]
            elif sdv[i] < 0: cut_hi[i] = c[i]
        cut_lo[2] = max(cut_lo[2], c[2])
        parts["jaw_servo_cradle"] = ((cradle - box(cut_lo, cut_hi)) ^ hull, "jaw_soft", "printed")
    for name, kind, lo_, size in ELEC:
        lo_ = np.asarray(lo_, float)
        parts[name] = (box(lo_, lo_ + np.asarray(size, float)), "jaw_soft", kind)
    cy, cz = CAMERA_AXIS_YZ
    xl = CAMERA_LENS_FRONT_X - 14.38
    cam = box((xl - 1.6, cy - 16.0, cz - 16.0), (xl, cy + 16.0, cz + 16.0)) + \
        box((xl, cy - 6.6, cz - 6.6), (CAMERA_LENS_FRONT_X, cy + 6.6, cz + 6.6))
    parts["camera_8m_219"] = (cam, "jaw_soft", "camera")
    for n, t in shell.items():
        if n in ("m12_lens_holder", "lens"):       # replaced by the camera's own lens
            continue
        parts[f"shell_{n}"] = (t, "jaw_soft", "printed")

    # ---------------- write -----------------------------------------------
    info = {"parts": {}, "anchors": {}, "sites": {}, "params": {
        "P_Z": P_Z, "SHELL_SCALE": SHELL_SCALE, "SHELL_LIFT": SHELL_LIFT, "GAP": GAP, "WALL": WALL,
        "FLOOR_HOLE_R": FLOOR_HOLE_R, "ROLL_ABOVE_YAW": ROLL_ABOVE_YAW}}
    for name, (geo, body, kind) in parts.items():
        t = geo if isinstance(geo, trimesh.Trimesh) else to_tm(geo)
        assert t.is_watertight, name
        t.export(OUT / f"{name}.stl")
        info["parts"][name] = dict(body=body, kind=kind, volume_cm3=round(t.volume / 1000, 3),
                                   bbox=[np.round(t.bounds[0], 2).tolist(), np.round(t.bounds[1], 2).tolist()])
    info["anchors"] = {"head_pitch": P.tolist(), "head_yaw": Y.tolist(), "head_roll": Rr.tolist()}
    info["sites"] = {k: np.round(shell_xf(v), 3).tolist() for k, v in OLD_SITES.items()}
    info["servos"] = {n: dict(tip=s.p((0, SC["tip"], SC["shaft_z"])).round(3).tolist(),
                              R=s.R.round(6).tolist())
                      for n, s in (("head_pitch", sp), ("head_yaw", sy), ("head_roll", sr)) + ((("jaw", sj),) if JAW_SERVO else ())}
    (OUT / "head_design.json").write_text(json.dumps(info, indent=1))
    for k, v in info["parts"].items():
        print(f"{k:26s} {v['body']:16s} {v['kind']:8s} {v['volume_cm3']:7.2f} cm3  {v['bbox']}")
    print("anchors", info["anchors"])
    print("sites", info["sites"])


if __name__ == "__main__":
    main()
