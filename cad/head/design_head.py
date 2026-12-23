#!/usr/bin/env python
"""Neck + head for the ST3215-HS / SCS0009 Microduck: parametric mesh CAD.

Writes one STL per part into cad/head/stl/, in the same frame as the user's
assembly STLs after `build_mjcf.to_trunk` (trunk frame, mm, every joint at 0:
x forward, y left, z up), plus cad/head/stl/head_design.json (joint anchors,
sites, part -> body/kind). `cad/build_mjcf.py` reads both and builds the
neck/head bodies from them, exactly as it builds the legs from the user's CAD.
The vendor-accurate servo and horn meshes (not watertight) go to
cad/head/visual/, listed under "visual" in head_design.json, for renders,
the coloured model (cad/head/export_colored.py) and the CAD designer.

Design (2026-12-09, rev 2). Kept from the original Microduck: the joint chain
neck_pitch -> head_pitch -> head_yaw -> head_roll, every axis direction, and
the look of the head (the Pollen shell parts, scaled by SHELL_SCALE).

  servos    Feetech SCS0009 from the vendor model (cad/head/feetech/), each
            with the two-sided horn, screwed to the part it drives through
            the horn's inner holes (7.2 and 10.2 mm from the axis).
  neck      The neck ST3215's CASE is the neck link. On top of it a cap and a
            yoke: the +y arm clamps the head_pitch horn, the -y arm carries a
            bore round an idle shaft on the pod, so the pod is held on both
            sides of the head_pitch axis. The -y arm bolts on last.
  pod       (body neck_pitch) the head_pitch SCS0009 lying in a sleeve, shaft
            +y; the idle shaft is coaxial on the sleeve's -y end. The sleeve's
            top plate carries the head_yaw horn.
  yaw stage (body yaw_roll_motion) the head_yaw SCS0009 standing, shaft down.
            A collar under its ears (both ear screws go into it) and a plate
            behind it carry the head_roll horn. Nothing above the servo.
  head      (body jaw_soft) the head_roll SCS0009 behind the yaw stage, shaft
            forward, held by a bulkhead at its ears; the jaw SCS0009 (see
            JAW_LAYOUT); Radxa Zero 3W, Radxa Camera 8M 219, speaker + I2S amp,
            I2S mic; the Pollen shell scaled to SHELL_SCALE with an opening in
            its floor that clears the pod at every yaw and roll. The face's ToF
            window is closed (no ToF; the `tof` site stays for sim/tof.py).
  weight    hexagon cutouts (HEX_*) in the head floor, over the computer in the
            crown (a vent), in the roll bulkhead and in the jaw servo mount.

Fit: 0.4 mm pocket gap, as in the user's CAD.

Run with any Python that has numpy, trimesh, manifold3d and shapely:

    python -I cad/head/design_head.py
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
POLLEN = HERE / "pollen"      # original Pollen head parts, trunk frame (CC BY-NC-SA 4.0)
KIT = HERE / "feetech"        # SCS0009 + horns, servo frame (extract_feetech.py)
OUT = HERE / "stl"
VIS = HERE / "visual"

# ---------------------------------------------------------------------------
# Fixed by the user's CAD
NECK_AXIS = np.array([31.3, 14.5, 36.03])      # neck_pitch axis point (y is free)
ST_TOP_Z = 71.1                                # top of the neck ST3215 case
ST_X = (18.9, 43.7)                            # its x extent
ST_Y = (-19.4, 18.4)
# SCS0009, servo frame (mm), measured off the vendor model: case x +-6.05,
# y from -24.1 (shaft face) to +1.5, z +-11.65; spline axis along -y at
# (x 0, z -5.7), tip y -27; ears z +-16.4 (holes +-14.25), plate y
# -16.95..-15.35. Horn socket face at y -24.35, arms y -26.35..-27.85,
# hub to y -28.65 (cad/head/feetech/extract_feetech.py).
SC = dict(hx=6.05, y0=-24.1, y1=1.5, hz=11.65, shaft_z=-5.7, tip=-27.0,
          ear_z=16.4, ear_y=(-16.95, -15.35), ear_hole_z=14.25, spline_r=2.0)
HORN = dict(seat=-24.35, arm0=-26.35, arm1=-27.85, out=-28.65, hub_r=2.9,
            holes=(7.2, 10.2), reach=17.25, arm_w=5.7)

# ---------------------------------------------------------------------------
# Design parameters
GAP = 0.4            # pocket clearance (user's CAD median 0.38-0.47 mm)
WALL = 2.0           # printed wall
P_Z = 96.0           # head_pitch axis height. Clears the pod's swing over the
                     # neck cap to ~-45 deg (looking up) at this height.
ROLL_ABOVE_YAW = 16.6  # roll horn hub clears the yaw servo's rear ear tab
SHELL_SCALE = 0.95   # Pollen head scaled: room for the computer, camera, speaker and jaw servo
SHELL_LIFT = 3.0     # mm, shell raised after scaling about its floor point
FLOOR_HOLE_R = 30.0  # jaw parts' opening around the yaw axis
FLOOR_HOLE_R_SHELL = 32.5  # bottom shell's opening (clears the pod at yaw +-80 with roll +-20)
FLOOR_HOLE_TOP = 15.0      # it also cuts the shelf above the floor up to Y + this
BULKHEAD_ABOVE = 0.0  # bulkhead top = roll servo top (the speaker lies on both)
IDLE_R = 3.0         # head_pitch idle shaft radius (or a 6 x 10 x 3 bearing, see docs/head_spec.md)
IDLE_LEN = 5.2
YOKE_T = 3.5         # neck yoke arm thickness
PILOT_D = 1.2        # pilot hole for the horn screws (the horn's own holes are ~1 mm)
# Hexagon lightening: across-flats, rib between cells, solid margin kept
# along every edge, hole and mounting face.
HEX_FLATS, HEX_RIB, HEX_MARGIN = 5.5, 1.6, 2.6
HEX_FLOOR = True     # head floor (bottom shell)
HEX_CROWN = True     # a vent in the top shell over the computer
HEX_INNER = True     # roll bulkhead, jaw servo mount
CROWN_FIELD = ((-6.0, -24.0, 0), (66.0, 24.0, 1))   # crown vent: x-y box the cells may use
CROWN_Z = 145.0      # ...where the crown's inner skin is above this
# Jaw. The jaw hinges about y. JAW_LAYOUT picks where its SCS0009 sits:
#   front      upright in front of the yaw stage on the -y side, shaft -y on a
#              new jaw hinge at JAW_HINGE_FRONT, horn bolted to the jaw's left
#              cheek; the right cheek turns on a pin. Direct drive.
#   rear       low behind the yaw stage on the +y side, shaft +y on a hinge at
#              the back of the head; the jaw's cheeks run back to it, the left
#              one on a pin. Direct drive; lower and further back, so lighter
#              on head_pitch. (A pushrod to Pollen's own hinge was tried: no
#              clean line for the rod between the shell wall and the cheek.)
JAW_LAYOUT = "front"
JAW_HINGE_FRONT = (57.5, 123.0)
JAW_REAR_TIP = (2.0, 35.4, 116.0)     # rear layouts: jaw servo spline tip
CHEEK_T = 2.2
JAW_CUT_X = 47.0      # front layout: the jaw is cut here; Pollen's hinge discs behind it become a fixed side cover
# Bought parts: (name, kind, lower corner, size) in mm. Sizes from the vendors'
# drawings where they exist (2026-12-09), masses in build_mjcf.LUMP_G. Boxes;
# the camera is its PCB + lens block (CAMERA below).
ELEC = [
    ("radxa_zero_3w", "compute", (-3.0, -15.0, 141.0), (65.0, 30.0, 5.0)),  # flat, under the crown vent; 65x30 (Radxa drawing), 5 mm with USB-C/HDMI. Can't sit lower: the jaw servo (top 140.35) is under its front end
    ("speaker", "speaker", (-9.0, -20.0, 127.6), (24.0, 40.0, 7.0)),      # 2440 4 ohm 2 W slim, flat on the roll servo / bulkhead, firing up through the crown vent; 7 mm ESTIMATE
    ("i2s_amp", "amp", (4.0, 8.0, 112.5), (3.0, 18.3, 18.3)),             # WeAct I2S Speaker Module (PCM5100A), 18.24 sq (WeAct outline), upright on the back of the roll bulkhead, +y
    ("i2s_mic", "mic", (68.0, 16.0, 127.0), (2.5, 14.0, 14.0)),           # INMP441 board, upright behind the face, +y of the camera
    ("head_wiring", "wiring", (30.0, 15.0, 124.0), (20.0, 20.0, 10.0)),   # cable slack, lumped
]
# Radxa Camera 8M 219 (IMX219), its own lens (Radxa product brief p.5): PCB
# 32 x 32 x 1.6, lens block 13.2 x 13.2 standing 14.38 proud of it (15.98 total).
# Optical axis +x on the face camera opening's centre line (head_camera site).
CAMERA_LENS_FRONT_X = 80.0
CAMERA_AXIS_YZ = (0.0, 136.06)
TOF_WINDOW = dict(x=(81.8, 84.0), y=21.27, z=134.17, r=3.4)   # face window to close (trunk frame, after shell_xf)
SITE_NAMES = ("head_camera", "tof", "head_imu", "mouth_tip")
# Old site positions (trunk frame, joints at 0) in the Pollen head:
OLD_SITES = {"head_camera": (86.7, -0.1, 134.7), "tof": (86.7, 22.4, 132.7),
             "head_imu": (64.5, 0.1, 134.5), "mouth_tip": (91.1, 0.0, 111.1)}
SHELL_PIVOT_OLD = np.array([31.3, 0.0, 101.8])   # old yaw axis at the old floor


# ---------------------------------------------------------------------------
def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def rot_onto(z):
    """Rotation taking +z onto unit vector z."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    a = np.cross([0, 0, 1], z); s = np.linalg.norm(a); cth = z[2]
    if s < 1e-9:
        return np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    a /= s; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - cth) * K @ K


def cyl(p0, p1, r, n=48):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    return xform(mf.Manifold.cylinder(L, r, r, n), rot_onto(p1 - p0), p0)


def xform(m, R, t):
    M = np.hstack([R, np.asarray(t, float)[:, None]])
    return m.transform(M.tolist())


def to_tm(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)


def from_tm(t):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                               tri_verts=np.asarray(t.faces, np.uint32)))


def hull(*ms):
    return mf.Manifold.batch_hull(list(ms))


@lru_cache(None)
def kit(name, visual=False):
    t = trimesh.load(KIT / f"{name}{'_visual' if visual else ''}.stl")
    return t if visual else from_tm(t)


def rot_y(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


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
        self.sd = sd
        self.ears = True      # True, "top" (+z ear only: shaft-end ear clipped) or "bottom" (-z ear only)

    def _ear_cut(self):
        s = SC
        lo_cut = box((-9, -40, -30), (9, 10, -s["hz"] - 0.05))
        hi_cut = box((-9, -40, s["hz"] + 0.05), (9, 10, 30))
        return {"top": lo_cut, "bottom": hi_cut}.get(self.ears, lo_cut + hi_cut)

    def p(self, v):
        return self.R @ np.asarray(v, float) + self.t

    def axis_at(self, y):
        """Trunk point on the spline axis at servo y."""
        return self.p((0, y, SC["shaft_z"]))

    def solid(self):
        m = kit("scs0009")
        if self.ears is not True:
            m -= self._ear_cut()
        return xform(m, self.R, self.t)

    def visual(self):
        t = kit("scs0009", True)
        v, f = t.vertices, t.faces
        if self.ears is not True:
            z = v[f][:, :, 2]
            keep = np.ones(len(f), bool)
            if self.ears != "bottom":
                keep &= np.all(z >= -SC["hz"] - 0.05, axis=1)
            if self.ears != "top":
                keep &= np.all(z <= SC["hz"] + 0.05, axis=1)
            f = f[keep]
        return trimesh.Trimesh(v @ self.R.T + self.t, f, process=False)

    def _horn_R(self, arm_dir):
        a = self.R.T @ np.asarray(arm_dir, float)        # servo frame, must be _|_ servo y
        return rot_y(np.arctan2(a[0], a[2]))              # takes servo +z onto a

    def horn(self, arm_dir, kind="horn_double", visual=False):
        """The horn on this servo's spline, its arms along trunk arm_dir."""
        Rh = self._horn_R(arm_dir)
        c = np.array([0, 0, SC["shaft_z"]])
        Rs, ts = self.R @ Rh, self.R @ (c - Rh @ c) + self.t
        if visual:
            t = kit(kind, True)
            return trimesh.Trimesh(t.vertices @ Rs.T + ts, t.faces, process=False)
        return xform(kit(kind), Rs, ts)

    def horn_holes(self, arm_dir, r=PILOT_D / 2, length=8.0, both=True):
        """Pilot holes through whatever sits against the horn's arms (outboard side)."""
        a = np.asarray(arm_dir, float) / np.linalg.norm(arm_dir)
        o = self.axis_at(HORN["arm1"])
        out = mf.Manifold()
        for d in HORN["holes"]:
            for sgn in ((1, -1) if both else (1,)):
                c = o + sgn * d * a
                out += cyl(c - self.sd * 0.5, c + self.sd * length, r, 16)
        return out

    def hub_pocket(self, depth=1.6):
        """Room for the horn hub (which stands 0.8 mm proud of the arms)."""
        o = self.axis_at(HORN["arm1"])
        return cyl(o - self.sd * 0.2, o + self.sd * depth, HORN["hub_r"] + GAP, 32)

    def pocket(self, ears=None, pad=GAP):
        """Case (+ ears) envelope grown by pad, for clearance cuts."""
        s = SC
        m = box((-s["hx"] - pad, s["y0"] - pad, -s["hz"] - pad), (s["hx"] + pad, s["y1"] + pad, s["hz"] + pad))
        ears = self.ears if ears is None else ears
        if ears:
            z0 = -s["hz"] if ears == "top" else -s["ear_z"]
            z1 = s["hz"] if ears == "bottom" else s["ear_z"]
            m += box((-s["hx"] - pad, s["ear_y"][0] - pad, z0 - pad),
                     (s["hx"] + pad, s["ear_y"][1] + pad, z1 + pad))
        m += cyl((0, s["y0"] + 0.5, s["shaft_z"]), (0, s["tip"] - 0.5, s["shaft_z"]), 3.5 + pad, 32)
        return xform(m, self.R, self.t)

    def ear_holes(self, r=PILOT_D / 2 + 0.1, length=12.0):
        """Pilot holes on the ear screw axes (servo y), both ears, both sides of the plate."""
        s = SC
        out = mf.Manifold()
        zs = {"top": (s["ear_hole_z"],), "bottom": (-s["ear_hole_z"],)}.get(self.ears, (-s["ear_hole_z"], s["ear_hole_z"]))
        for z in zs:
            out += cyl(self.p((0, s["ear_y"][0] - length, z)), self.p((0, s["ear_y"][1] + length, z)), r, 16)
        return out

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


# ---------------------------------------------------------------------------
# Hexagon lightening
def _frame(normal):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    u = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def hex_cut(region, origin, normal, depth, flats=HEX_FLATS, rib=HEX_RIB, margin=HEX_MARGIN, cell_ok=None):
    """Hexagonal prisms through a plate.

    region: shapely polygon in the plane's (u, v) coords (see _frame) where
    cells may go; each cell is kept only if it lies inside region shrunk by
    margin. Prisms run along normal from origin - depth to origin + depth."""
    u, v, n = _frame(normal)
    o = np.asarray(origin, float)
    R = flats / np.sqrt(3)                     # circumradius, vertex along u
    p = flats + rib
    ok = region.buffer(-margin)
    if ok.is_empty:
        return mf.Manifold(), 0
    x0, y0, x1, y1 = ok.bounds
    a1, a2 = np.array([0, p]), np.array([p * np.sqrt(3) / 2, p / 2])
    ang = np.radians(np.arange(6) * 60)
    hexo = np.column_stack([R * np.cos(ang), R * np.sin(ang)])
    cells = []
    imax = int((x1 - x0) / (p * np.sqrt(3) / 2)) + 3
    jmax = int((y1 - y0) / p) + imax + 3
    for i in range(-2, imax):
        for j in range(-jmax, jmax):
            c = np.array([x0, y0]) + i * a2 + j * a1
            if not (x0 - p <= c[0] <= x1 + p and y0 - p <= c[1] <= y1 + p):
                continue
            if ok.contains(Polygon(hexo + c)) and (cell_ok is None or cell_ok(o + c[0] * u + c[1] * v,
                                                                              [o + h[0] * u + h[1] * v for h in hexo + c])):
                cells.append(c)
    if not cells:
        return mf.Manifold(), 0
    proto = mf.Manifold.cylinder(2 * depth, R, R, 6).translate((0, 0, -depth))
    Rm = np.column_stack([u, v, n])
    ms = [xform(proto, Rm, o + c[0] * u + c[1] * v) for c in cells]
    return mf.Manifold.batch_boolean(ms, mf.OpType.Add), len(cells)


def plate_region(t, origin, normal):
    """Section of mesh t through the plane, as shapely polygons in (u, v)."""
    u, v, n = _frame(normal)
    s = t.section(plane_origin=origin, plane_normal=n)
    if s is None:
        return Polygon()
    T = np.eye(4); T[:3, :3] = np.vstack([u, v, n]); T[:3, 3] = -T[:3, :3] @ np.asarray(origin, float)
    p, _ = s.to_2D(to_2D=T)
    return unary_union(list(p.polygons_full))


def box_region(lo, hi, origin, normal):
    """An axis-aligned trunk box's footprint in the plane's (u, v) coords."""
    u, v, _ = _frame(normal)
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - origin
    U, V = C @ u, C @ v
    return Polygon([(U.min(), V.min()), (U.max(), V.min()), (U.max(), V.max()), (U.min(), V.max())])


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True); VIS.mkdir(exist_ok=True)
    for d in (OUT, VIS):
        for f in d.glob("*.stl"):
            f.unlink()
    parts = {}          # name -> (manifold or trimesh, body, kind)
    visual = {}         # name -> trimesh (vendor-accurate look, not watertight)
    notes = {}
    P = np.array([31.3, 14.5, P_Z])            # head_pitch anchor (spline tip)

    # ---------------- pod (body "neck_pitch") -----------------------------
    sp = Servo(tip=P, shaft_dir=(0, 1, 0), long_dir=(-1, 0, 0))
    lo, hi = sp.bbox()
    elo, ehi = sp.ear_box()
    inner_lo, inner_hi = lo - GAP, hi + GAP
    y_open = ehi[1] - 1.6               # sleeve stops under the ear plate
    sleeve = box((inner_lo[0] - WALL, inner_lo[1] - WALL, inner_lo[2] - WALL),
                 (inner_hi[0] + WALL, y_open, inner_hi[2] + WALL))
    sleeve -= box((inner_lo[0], inner_lo[1], inner_lo[2]), (inner_hi[0], y_open + 1, inner_hi[2]))
    for x0, x1 in ((elo[0] - 0.5, inner_lo[0] - WALL), (inner_hi[0] + WALL, ehi[0] + 0.5)):
        sleeve += box((x0, y_open - 3.0, inner_lo[2] - WALL), (x1, y_open, inner_hi[2] + WALL))
    sleeve -= sp.ear_holes()
    # idle shaft: coaxial with head_pitch on the sleeve's closed (-y) end
    y_end = inner_lo[1] - WALL
    sleeve += cyl((P[0], y_end + 0.5, P[2]), (P[0], y_end - IDLE_LEN, P[2]), IDLE_R, 48)
    sleeve += cyl((P[0], y_end + 0.5, P[2]), (P[0], y_end - 0.8, P[2]), IDLE_R + 2.0, 48)   # shoulder
    pod_top = inner_hi[2] + WALL
    Y = np.array([P[0], 0.0, pod_top])                          # head_yaw anchor
    # yaw servo: shaft down into the two-sided horn lying on the pod's top plate
    yaw_arm = (1.0, 0.0, 0.0)
    seat_z = pod_top + (HORN["seat"] - HORN["arm1"])            # horn socket face
    sy = Servo(tip=(Y[0], Y[1], seat_z - (HORN["seat"] - SC["tip"])), shaft_dir=(0, 0, -1), long_dir=(1, 0, 0))
    # the plate takes the horn's inner two holes a side; the arm tips overhang
    plate = box((Y[0] - 13.5, inner_lo[1] - WALL, pod_top - WALL), (Y[0] + 13.5, P[1] - 3.2, pod_top))
    plate += box((Y[0] - 13.5, -HORN["arm_w"] / 2 - 2.5, pod_top - WALL - 3.0),
                 (Y[0] + 13.5, HORN["arm_w"] / 2 + 2.5, pod_top - WALL + 0.01))     # rib under the horn arms
    plate -= sy.hub_pocket() + sy.horn_holes(yaw_arm)
    parts["pod_sleeve"] = (sleeve + plate, "neck_pitch", "printed")
    parts["head_pitch_servo"] = (sp.solid(), "neck_pitch", "scs0009")
    visual["head_pitch_servo"] = sp.visual()
    parts["head_yaw_horn"] = (sy.horn(yaw_arm), "neck_pitch", "horn")
    visual["head_yaw_horn"] = sy.horn(yaw_arm, visual=True)

    # ---------------- neck (body "neck"): cap + yoke + pitch horn ---------
    pitch_arm = (1.0, 0.0, 0.0)
    y_in = sp.axis_at(HORN["arm1"])[1]                  # horn arms' outer face
    y_idle0, y_idle1 = y_end - 1.2, y_end - 1.2 - YOKE_T
    cap = box((ST_X[0] - 0.5, y_idle1, ST_TOP_Z), (ST_X[1] + 0.5, y_in + YOKE_T, ST_TOP_Z + WALL))
    for x0, x1 in ((ST_X[0] - 0.5 - WALL, ST_X[0] - 0.5), (ST_X[1] + 0.5, ST_X[1] + 0.5 + WALL)):
        cap += box((x0, -15.0, ST_TOP_Z - 8.0), (x1, 15.0, ST_TOP_Z + WALL))
    arm = hull(box((P[0] - 12, y_in, ST_TOP_Z), (P[0] + 12, y_in + YOKE_T, ST_TOP_Z + WALL)),
               cyl((P[0] - 7.2, y_in, P[2]), (P[0] - 7.2, y_in + YOKE_T, P[2]), 4.5),
               cyl((P[0] + 7.2, y_in, P[2]), (P[0] + 7.2, y_in + YOKE_T, P[2]), 4.5),
               cyl((P[0], y_in, P[2]), (P[0], y_in + YOKE_T, P[2]), 6.0))
    arm -= sp.hub_pocket() + sp.horn_holes(pitch_arm)
    idle = hull(box((P[0] - 9, y_idle1, ST_TOP_Z + WALL), (P[0] + 9, y_idle0, ST_TOP_Z + WALL + 4)),
                cyl((P[0], y_idle1, P[2]), (P[0], y_idle0, P[2]), IDLE_R + 3.5))
    idle += box((P[0] - 9, y_idle1, ST_TOP_Z + WALL), (P[0] + 9, y_idle0 + 4.0, ST_TOP_Z + WALL + 2.5))  # foot
    idle -= cyl((P[0], y_idle0 + 1, P[2]), (P[0], y_idle1 - 1, P[2]), IDLE_R + 0.15, 48)
    for x in (P[0] - 6, P[0] + 6):
        idle -= cyl((x, y_idle0 + 2.0, ST_TOP_Z - 1), (x, y_idle0 + 2.0, ST_TOP_Z + WALL + 3), 0.8, 16)
        cap -= cyl((x, y_idle0 + 2.0, ST_TOP_Z - 1), (x, y_idle0 + 2.0, ST_TOP_Z + WALL + 3), 0.8, 16)
    parts["neck_cap"] = (cap, "neck", "printed")
    parts["neck_arm"] = (arm, "neck", "printed")
    parts["neck_arm_idle"] = (idle, "neck", "printed")
    parts["head_pitch_horn"] = (sp.horn(pitch_arm), "neck", "horn")
    visual["head_pitch_horn"] = sp.horn(pitch_arm, visual=True)

    # ---------------- yaw stage (body "yaw_roll_motion") ------------------
    ylo, yhi = sy.bbox(); yelo, yehi = sy.ear_box()
    R_Z = Y[2] + ROLL_ABOVE_YAW
    x_back = ylo[0] - GAP                              # yaw case rear face (minus gap)
    ear_bot = yelo[2]
    # collar: side rails under the case, open at the front so nothing of the
    # yaw stage reaches past the servo's own front face (the jaw servo sits
    # just ahead of it); the servo is held by its rear ear screw, the rails
    # and the rear plate
    collar = box((x_back - 3.0, ylo[1] - GAP - WALL, ear_bot - 3.0), (ylo[0] + 14.0, yhi[1] + GAP + WALL, ear_bot - 0.2))
    collar -= box((ylo[0] - GAP, ylo[1] - GAP, ear_bot - 5), (yhi[0] + 5, yhi[1] + GAP, ear_bot + 1))
    roll_arm = (0.0, 1.0, 0.0)
    rplate = box((x_back - 3.0, -12.0, ear_bot - 3.0), (x_back, 12.0, R_Z + 6.0))
    rplate -= box((yelo[0] - 0.3, yelo[1] - 0.3, yelo[2] - 0.2), (x_back + 0.1, yehi[1] + 0.3, yehi[2] + 0.3))  # rear ear slot
    rtip = np.array([x_back - 3.0 - (HORN["seat"] - HORN["arm1"]) - (SC["tip"] - HORN["seat"]), 0.0, R_Z])
    sr = Servo(tip=rtip, shaft_dir=(1, 0, 0), long_dir=(0, -1, 0))   # lying flat, as in the original head
    bracket = collar + rplate - sr.hub_pocket() - sr.horn_holes(roll_arm) - sy.ear_holes()
    parts["roll_bracket"] = (bracket, "yaw_roll_motion", "printed")
    parts["head_yaw_servo"] = (sy.solid(), "yaw_roll_motion", "scs0009")
    visual["head_yaw_servo"] = sy.visual()
    Rr = np.array([x_back - 3.0, 0.0, R_Z])                  # head_roll anchor (bracket face, on the axis)
    parts["head_roll_horn"] = (sr.horn(roll_arm), "yaw_roll_motion", "horn")
    visual["head_roll_horn"] = sr.horn(roll_arm, visual=True)

    # ---------------- head (body "jaw_soft") ------------------------------
    parts["head_roll_servo"] = (sr.solid(), "jaw_soft", "scs0009")
    visual["head_roll_servo"] = sr.visual()
    rlo, rhi = sr.bbox(); relo, rehi = sr.ear_box()

    shell = {}
    for f in sorted(POLLEN.glob("*.stl")):
        if f.stem in ("m12_lens_holder", "lens"):       # replaced by the camera's own lens
            continue
        t = trimesh.load(f)
        t.vertices = shell_xf(t.vertices)
        shell[f.stem] = t
    hole = cyl((Y[0], Y[1], Y[2] - 30), (Y[0], Y[1], Y[2] + 12.0), FLOOR_HOLE_R, 96)
    for n in ("jaw", "jaw_soft", "soft_mouth_top"):
        shell[n] = to_tm(from_tm(shell[n]) - hole)
    hole_b = cyl((Y[0], Y[1], Y[2] - 30), (Y[0], Y[1], Y[2] + FLOOR_HOLE_TOP), FLOOR_HOLE_R_SHELL, 96)
    shell["bottom_head_shell"] = to_tm(from_tm(shell["bottom_head_shell"]) - hole_b)
    hullm = from_tm(trimesh.util.concatenate([shell["top_head_shell"], shell["bottom_head_shell"]]).convex_hull)
    # close the ToF window
    tw = TOF_WINDOW
    face = from_tm(shell["face_part"]) + cyl((tw["x"][0], tw["y"], tw["z"]), (tw["x"][1], tw["y"], tw["z"]), tw["r"], 48)
    shell["face_part"] = to_tm(face)

    # roll bulkhead in the roll servo's ear plane
    bh = box((relo[0] - WALL, -60, rlo[2] - 2.0), (relo[0], 60, rhi[2] + BULKHEAD_ABOVE)) ^ hullm
    bh -= box((rlo[0] - 1, rlo[1] - GAP, rlo[2] - GAP), (rhi[0] + 1, rhi[1] + GAP, rhi[2] + GAP))
    bh -= sr.ear_holes()

    # ---------------- jaw ---------------------------------------------------
    jaw = from_tm(shell["jaw"])
    jaw_extra = {}
    if JAW_LAYOUT == "front":
        hx, hz = JAW_HINGE_FRONT
        tip_y = -35.8
        sj = Servo(tip=(hx, tip_y, hz), shaft_dir=(0, -1, 0), long_dir=(0, 0, 1))
        sj.ears = "top"                  # lower (shaft-end) ear clipped: it would sit in the mouth
        jarm = (1.0, 0.0, 0.0)
        y_arm = sj.axis_at(HORN["arm1"])[1]               # horn arms' outer face (-y side)
        lip_lo, lip_hi = (50.0, 106.5), (62.0, 113.0)
        def cheek(y0, y1):
            return hull(cyl((hx, y0, hz), (hx, y1, hz), 7.0),
                        cyl((hx - 10.2, y0, hz), (hx - 10.2, y1, hz), 4.0),
                        cyl((hx + 10.2, y0, hz), (hx + 10.2, y1, hz), 4.0),
                        box((lip_lo[0], y0, lip_lo[1]), (lip_hi[0], y1, lip_hi[1])))
        cl = cheek(y_arm - CHEEK_T, y_arm) - sj.hub_pocket() - sj.horn_holes(jarm)
        cr = cheek(-y_arm, -y_arm + CHEEK_T) - cyl((hx, -y_arm - 1, hz), (hx, -y_arm + CHEEK_T + 1, hz), 2.65, 32)
        # keep the cheeks 0.4 mm off the shell's side walls (which lean in above the hinge)
        walls = from_tm(shell["top_head_shell"]) + from_tm(shell["bottom_head_shell"])
        cl -= walls.translate((0, GAP, 0)) + walls
        cr -= walls.translate((0, -GAP, 0)) + walls
        # Pollen's jaw ran back to a hinge disc that fills a round window in each
        # side of the head. The part behind JAW_CUT_X stays as a fixed cover
        # (glued to the bottom shell); the jaw proper starts 1 mm ahead of it.
        side_cover = jaw ^ (box((0, -60, 100), (JAW_CUT_X - 1.0, -40.4, 140)) + box((0, 40.4, 100), (JAW_CUT_X - 1.0, 60, 140)))
        side_cover -= sj.horn(jarm) + sj.pocket(pad=GAP)
        jaw = (jaw - box((0, -60, 100), (JAW_CUT_X, 60, 140))) + cl + cr
        # servo mount: a frame in the ear plane, foot on the head floor
        jlo, jhi = sj.bbox(); jelo, jehi = sj.ear_box()
        fy0, fy1 = jehi[1], jehi[1] + WALL                         # inboard of the ear plate
        frame = box((jelo[0] - 2.5, fy0, 107.4), (jehi[0] + 2.5, fy1, jehi[2] + 1.5))
        frame += box((jelo[0] - 2.5, fy0 - 0.01, 107.4), (jehi[0] + 2.5, fy1 + 6.0, 109.4))      # foot
        frame -= sj.pocket(ears=False) + sj.ear_holes()
        frame = frame ^ hullm
        # idle pin for the right cheek, on a post from the floor
        post = box((hx - 5, -y_arm - 6.5, 107.4), (hx + 5, -y_arm - 0.5, hz + 4))
        post += cyl((hx, -y_arm - 0.6, hz), (hx, -y_arm + CHEEK_T + 0.6, hz), 2.5, 32)
        post = post ^ hullm
        jaw_extra = {"jaw_servo_mount": frame, "jaw_pin_post": post}
        shell["jaw_side_cover"] = to_tm(side_cover)
        jaw_horn = (sj.horn(jarm), sj.horn(jarm, visual=True))
        notes["jaw"] = dict(layout="front", hinge=[hx, None, hz], drive="direct, horn screwed to the left cheek")
    elif JAW_LAYOUT == "rear":
        tip = np.array(JAW_REAR_TIP)
        hx, hz = tip[0], tip[2]
        sj = Servo(tip=tip, shaft_dir=(0, 1, 0), long_dir=(-1, 0, 0))
        sj.ears = "bottom"               # far (rear) ear clipped: it would poke through the back of the shell
        jarm = (1.0, 0.0, 0.0)
        y_arm = sj.axis_at(HORN["arm1"])[1]               # horn arms' outer face (+y side)
        jlo, jhi = sj.bbox(); jelo, jehi = sj.ear_box()
        # tray on the head floor under the case, with low side lips
        tray = box((jlo[0] - 1.5, jlo[1] - 1.5, 107.4), (3.0, jhi[1] + 1.5, jlo[2] - GAP))
        tray += box((jlo[0] - 1.5, jlo[1] - 1.5, 107.4), (3.0, jlo[1] - GAP, jlo[2] + 4.0))
        tray += box((jlo[0] - 1.5, jhi[1] + GAP, 107.4), (3.0, jhi[1] + 1.5, jlo[2] + 4.0))
        tray += box((jlo[0] - 1.5, jlo[1] - 1.5, 107.4), (jlo[0] - GAP, jhi[1] + 1.5, jlo[2] + 4.0))
        tray = (tray - sj.pocket()) ^ hullm
        # the front ear screws to a boss on the roll bulkhead
        bh -= sj.pocket(pad=1.0)
        boss = box((relo[0] - WALL, jelo[1] - WALL, hz - 5.5), (jehi[0] + 0.5, jelo[1] - 0.1, hz + 5.5))
        bh += boss - sj.ear_holes()
        def cheek(y0, y1):
            return hull(cyl((hx, y0, hz), (hx, y1, hz), 6.0),
                        cyl((hx - 10.2, y0, hz), (hx - 10.2, y1, hz), 3.5),
                        cyl((hx + 10.2, y0, hz), (hx + 10.2, y1, hz), 3.5)) + \
                hull(cyl((hx + 10.2, y0, hz), (hx + 10.2, y1, hz), 3.5),
                     box((40.0, y0, 106.5), (52.0, y1, 112.0)))
        cl = cheek(y_arm, y_arm + CHEEK_T) - sj.hub_pocket() - sj.horn_holes(jarm)
        cr = cheek(-y_arm - CHEEK_T, -y_arm) - cyl((hx, -y_arm + 1, hz), (hx, -y_arm - CHEEK_T - 1, hz), 2.65, 32)
        walls = from_tm(shell["top_head_shell"]) + from_tm(shell["bottom_head_shell"])
        cl -= walls.translate((0, -GAP, 0)) + walls
        cr -= walls.translate((0, GAP, 0)) + walls
        jaw = (jaw - box((0, -60, 100), (40.0, 60, 140))) + cl + cr
        post = box((hx - 5, -y_arm + 0.5, 107.4), (hx + 5, -y_arm + 6.5, hz + 4))
        post += cyl((hx, -y_arm + 0.6, hz), (hx, -y_arm - CHEEK_T - 0.6, hz), 2.5, 32)
        jaw_extra = {"jaw_servo_mount": tray, "jaw_pin_post": post ^ hullm}
        notes["jaw"] = dict(layout="rear", hinge=[hx, None, hz], drive="direct, jaw cheeks run back to the servo")
        jaw_horn = (sj.horn(jarm), sj.horn(jarm, visual=True))
    else:
        raise SystemExit(f"JAW_LAYOUT {JAW_LAYOUT!r}")
    shell["jaw"] = to_tm(jaw)
    # trim Pollen's old inner ribs and shelf where the head's servos now sit
    for n in ("top_head_shell", "bottom_head_shell"):
        shell[n] = to_tm(from_tm(shell[n]) - sr.pocket(pad=GAP + 0.1) - sj.pocket(pad=GAP + 0.1))
    parts["jaw_servo"] = (sj.solid(), "jaw_soft", "scs0009")
    visual["jaw_servo"] = sj.visual()
    parts["jaw_horn"] = (jaw_horn[0], "jaw_soft", "horn")
    visual["jaw_horn"] = jaw_horn[1]

    # ---------------- weight: hexagon cutouts ------------------------------
    hexn = {}
    if HEX_INNER:
        x_mid = relo[0] - WALL / 2
        reg = plate_region(to_tm(bh), (x_mid, 0, 0), (1, 0, 0))
        reg = reg.difference(box_region(rlo - 3, rhi + 3, (x_mid, 0, 0), (1, 0, 0)))
        c, k = hex_cut(reg, (x_mid, 0, 0), (1, 0, 0), WALL)
        bh -= c; hexn["roll_bulkhead"] = k
        fr = jaw_extra["jaw_servo_mount"]
        fm = to_tm(fr); n_ = (0, 1, 0)
        o = np.array([0, (fm.bounds[0][1] + min(fm.bounds[1][1], fm.bounds[0][1] + WALL)) / 2, 0])
        reg = plate_region(fm, o, n_).difference(box_region(sj.ear_box()[0] - 2.5, sj.ear_box()[1] + 2.5, o, n_))
        reg = reg.difference(box_region((-100, -100, 100), (100, 100, 110.5), o, n_))
        c, k = hex_cut(reg, o, n_, WALL)
        jaw_extra["jaw_servo_mount"] = fr - c; hexn["jaw_servo_mount"] = k
    if HEX_FLOOR:
        zf = 106.5
        bs = from_tm(shell["bottom_head_shell"])
        reg = plate_region(shell["bottom_head_shell"], (0, 0, zf), (0, 0, 1))
        keep = [jaw_extra[k] for k in jaw_extra if k != "jaw_pushrod"] + [bh]
        for kpart in keep:
            t = to_tm(kpart)
            reg = reg.difference(box_region(t.bounds[0] - 1.5, t.bounds[1] + 1.5, (0, 0, zf), (0, 0, 1)))
        reg = reg.difference(box_region((48, -100, 0), (200, 100, 200), (0, 0, zf), (0, 0, 1)))   # mouth: leave as is
        c, k = hex_cut(reg, (0, 0, zf), (0, 0, 1), 2.5)
        shell["bottom_head_shell"] = to_tm(bs - c); hexn["shell_bottom_head_shell"] = k
    if HEX_CROWN:
        ts = from_tm(shell["top_head_shell"])
        tsm = shell["top_head_shell"]
        def crown_ok(c, verts):
            # cut only through plain skin: above CROWN_Z, one skin (2 hits), no rib under it
            for q in [c] + verts:
                hits, _, _ = tsm.ray.intersects_location([[q[0], q[1], 175.0]], [[0, 0, -1.0]])
                z = np.sort(hits[:, 2])[::-1] if len(hits) else []
                if len(z) < 2 or z[1] < CROWN_Z or (len(z) > 2 and z[2] > CROWN_Z - 12):
                    return False
            return True
        reg = box_region(CROWN_FIELD[0], CROWN_FIELD[1], (0, 0, 155), (0, 0, 1))
        c, k = hex_cut(reg, (0, 0, 157), (0, 0, 1), 12.0, margin=0.0, cell_ok=crown_ok)
        ts -= c
        shell["top_head_shell"] = to_tm(ts); hexn["shell_top_head_shell"] = k

    parts["roll_bulkhead"] = (bh, "jaw_soft", "printed")
    for k, m in jaw_extra.items():
        parts[k] = (m, "jaw_soft", "printed")
    for name, kind, lo_, size in ELEC:
        lo_ = np.asarray(lo_, float)
        parts[name] = (box(lo_, lo_ + np.asarray(size, float)), "jaw_soft", kind)
    cy, cz = CAMERA_AXIS_YZ
    xl = CAMERA_LENS_FRONT_X - 14.38
    cam = box((xl - 1.6, cy - 16.0, cz - 16.0), (xl, cy + 16.0, cz + 16.0)) + \
        box((xl, cy - 6.6, cz - 6.6), (CAMERA_LENS_FRONT_X, cy + 6.6, cz + 6.6))
    parts["camera_8m_219"] = (cam, "jaw_soft", "camera")
    for n, t in shell.items():
        parts[f"shell_{n}"] = (t, "jaw_soft", "printed")

    # ---------------- write -----------------------------------------------
    info = {"parts": {}, "anchors": {}, "sites": {}, "params": {
        "P_Z": P_Z, "SHELL_SCALE": SHELL_SCALE, "SHELL_LIFT": SHELL_LIFT, "GAP": GAP, "WALL": WALL,
        "FLOOR_HOLE_R": FLOOR_HOLE_R, "ROLL_ABOVE_YAW": ROLL_ABOVE_YAW, "JAW_LAYOUT": JAW_LAYOUT,
        "HEX": dict(flats=HEX_FLATS, rib=HEX_RIB, margin=HEX_MARGIN, cells=hexn)}}
    for name, (geo, body, kind) in parts.items():
        t = geo if isinstance(geo, trimesh.Trimesh) else to_tm(geo)
        assert t.is_watertight, name
        assert t.volume > 0, name
        t.export(OUT / f"{name}.stl")
        info["parts"][name] = dict(body=body, kind=kind, volume_cm3=round(t.volume / 1000, 3),
                                   bbox=[np.round(t.bounds[0], 2).tolist(), np.round(t.bounds[1], 2).tolist()])
    info["visual"] = {}
    for name, t in visual.items():
        t.export(VIS / f"{name}.stl")
        info["visual"][name] = f"../visual/{name}.stl"
    info["anchors"] = {"head_pitch": P.tolist(), "head_yaw": Y.tolist(), "head_roll": Rr.tolist()}
    info["sites"] = {k: np.round(shell_xf(v), 3).tolist() for k, v in OLD_SITES.items()}
    info["servos"] = {n: dict(tip=s.p((0, SC["tip"], SC["shaft_z"])).round(3).tolist(), R=s.R.round(6).tolist())
                      for n, s in (("head_pitch", sp), ("head_yaw", sy), ("head_roll", sr), ("jaw", sj))}
    info["notes"] = notes
    (OUT / "head_design.json").write_text(json.dumps(info, indent=1))
    for k, v in info["parts"].items():
        print(f"{k:26s} {v['body']:16s} {v['kind']:8s} {v['volume_cm3']:7.2f} cm3  {v['bbox']}")
    print("anchors", info["anchors"])
    print("hex cells", hexn)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:                 # try another jaw layout: design_head.py rear_link
        JAW_LAYOUT = sys.argv[1]
    main()
