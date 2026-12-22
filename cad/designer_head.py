#!/usr/bin/env python
"""The mechanical designer's head (Dec 16 export) as a build_mjcf head source.

Input: one directory of binary STLs (mm), in the SAME assembly frame as the
Dec 9 body export (z up, front = -y, +x = robot left). Checked 2026-12-16:
Pitch M Holder seats on the neck ST3215 ("Body to Neck M") with a 0.03 mm gap
and no interpenetration (cad/out/designer_head_alignment.png). Everything is
read off the parts; this module only names which body each part rides on.

Joint axes. The four SCS0009 ("Motor Pitch/Yaw/Roll/Jaw") are the vendor
model (cad/head/feetech/scs0009_visual.stl) placed rigidly: `fit_servo` finds
the pose (48 axis-aligned orientations, then ICP) and the residual is 0.000 mm
on all four, so the spline axis (servo frame: along -y through x 0, z -5.7,
tip at y -27) IS the joint axis. "Pitch M Gear" and "Gear Yaw" are not gear
stages: they are the vendor 18 mm horn DISC (same mesh, 0.393 cm3) on the
pitch and yaw splines (coaxial within 0.01 mm). Every head joint is direct drive.

Chain (who carries what; from which parts touch, and what fills each bore):
  neck            (neck_pitch)  ST3215 case + Pitch M Holder + Motor Pitch case
  neck_pitch      (head_pitch)  pitch disc (on Motor Pitch's spline) bolted to
                                Pitch M Fixture, a yoke round the pitch motor,
                                whose other arm turns on Pitch M Bearing (a
                                printed 6 x 20 x 3 ring on the Holder's pin);
                                Gear Yaw (yaw disc) bolted on the yoke's top
  yaw_roll_motion (head_yaw)    Motor Yaw case (spline down into Gear Yaw) +
                                Yaw M Fixture (clamps it) + Roll Bearing
                                (6 x 20 x 3 ring, front of Yaw M Fixture)
  jaw_soft        (head_roll)   Motor Roll case (in Bae Plate; spline forward
                                into the back of Yaw M Fixture; front pivot on
                                Roll Bearing over a Bae Plate pin), Bae Plate,
                                Head Cover, Face, Jaw (fixed, as before),
                                Motor Jaw (spline into the jaw's left cheek),
                                F Motor Jaw (right-cheek pivot, see below),
                                Controller, Driver 1/2, Camera, Mic

"F Motor Jaw" is a mirror image (x -> -x) of the shaft end (12.7 of 28.4 mm)
of an SCS0009, coaxial with the jaw motor, with its spline stub in the jaw's
right cheek: an idle pivot shaped like a servo, not a 5th servo. Modelled as a
printed part (its convex hull, shell + infill). DESIGNER TO CONFIRM.

    python -I cad/designer_head.py <designer-head-stl-dir>    # prints the description
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE / "head" / "feetech"

# part -> (body, kind). Kinds as build_mjcf: printed / scs0009 / horn / lumped electronics.
PARTS = {
    "Pitch M Holder": ("neck", "printed"),
    "Motor Pitch": ("neck", "scs0009"),
    "Pitch M Gear": ("neck_pitch", "horn"),
    "Pitch M Fixture": ("neck_pitch", "printed"),
    "Pitch M Bearing": ("neck_pitch", "printed"),
    "Gear Yaw": ("neck_pitch", "horn"),
    "Motor Yaw": ("yaw_roll_motion", "scs0009"),
    "Yaw M Fixture": ("yaw_roll_motion", "printed"),
    "Roll Bearing": ("yaw_roll_motion", "printed"),
    "Motor Roll": ("jaw_soft", "scs0009"),
    "Bae Plate": ("jaw_soft", "printed"),
    "Head Cover": ("jaw_soft", "printed"),
    "Face": ("jaw_soft", "printed"),
    "Jaw": ("jaw_soft", "printed"),
    "Motor Jaw": ("jaw_soft", "scs0009"),
    "F Motor Jaw": ("jaw_soft", "printed"),
    "Controller": ("jaw_soft", "compute"),
    "Driver 1": ("jaw_soft", "driver"),
    "Driver 2": ("jaw_soft", "driver_urt"),   # BOM: FE-URT-1 drives the SCS0009s (which outline is which: open)
    "Camera": ("jaw_soft", "camera"),
    "Mic": ("jaw_soft", "mic"),
}
# Not in the CAD: cable slack in the head, a lumped box (mass only). ESTIMATE.
WIRING = ("head_wiring", "wiring", (20.0, 20.0, 10.0))
# In the BOM, not in the designer's CAD: the 2440 speaker (24 x 40 x 7) and the WeAct I2S
# speaker module (18.3 x 18.3 x 3), lumped boxes (mass only, LUMP_G estimates). Head vs trunk
# and the spot are ASSUMED (open question to the user): centred on the Head Cover's mass
# centre, the module on the speaker.
HEAD_EXTRA = {"head_speaker": ("speaker", (24.0, 40.0, 7.0)), "head_amp": ("amp", (18.3, 18.3, 3.0))}
# joint -> its motor; the joint axis is that motor's spline axis
MOTOR_OF = {"head_pitch": "Motor Pitch", "head_yaw": "Motor Yaw", "head_roll": "Motor Roll"}
JAW_MOTOR = "Motor Jaw"
FIT_TOL_MM = 0.05            # vendor-model fit residual allowed (measured 0.000)
# Mass proxies: open meshes (boards with parts, the pivot stub) get their convex
# hull; the motors get the watertight vendor solid at the fitted pose.
HULL_PROXY = ("Controller", "Driver 1", "Driver 2", "Mic", "F Motor Jaw", "Camera")


def _load(path):
    import trimesh
    return trimesh.load(path, force="mesh")


def _signed_perms():
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, p[i]] = s[i]
            if np.linalg.det(R) > 0:
                yield R


def fit_servo(ref_V, tgt_V, n=6000, seed=0):
    """Rigid pose (R, t) with tgt ~ ref @ R.T + t; mean residual (mm)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    Vr = ref_V[rng.choice(len(ref_V), min(n, len(ref_V)), replace=False)]
    Vs = tgt_V[rng.choice(len(tgt_V), min(n, len(tgt_V)), replace=False)]
    kt = cKDTree(tgt_V)
    cr = (ref_V.min(0) + ref_V.max(0)) / 2
    ct = (tgt_V.min(0) + tgt_V.max(0)) / 2
    best = None
    for R in _signed_perms():
        t = ct - R @ cr
        P = Vr @ R.T + t
        sc = kt.query(P)[0].mean() + cKDTree(P).query(Vs)[0].mean()
        if best is None or sc < best[0]:
            best = (sc, R, t)
    _, R, t = best
    for _ in range(30):                                  # ICP (Kabsch)
        P = Vr @ R.T + t
        d, i = kt.query(P)
        w = d <= np.percentile(d, 90)
        pc, qc = P[w].mean(0), tgt_V[i][w].mean(0)
        U, _, Wt = np.linalg.svd((P[w] - pc).T @ (tgt_V[i][w] - qc))
        D = np.diag([1, 1, np.sign(np.linalg.det(Wt.T @ U.T))])
        dR = Wt.T @ D @ U.T
        R, t = dR @ R, dR @ (t - pc) + qc
    return R, t, float(kt.query(Vr @ R.T + t)[0].mean())


class DesignerHead:
    """Parts, axes, anchors and sites of the designer head, in the trunk frame (mm)."""

    def __init__(self, head_dir: Path, to_trunk, read_tris):
        self.dir = Path(head_dir)
        self.to_trunk, self.read_tris = to_trunk, read_tris
        files = {f.stem.strip().casefold(): f for f in self.dir.glob("*.stl")}
        missing = [p for p in PARTS if p.casefold() not in files]
        if missing:
            raise SystemExit(f"designer head: missing STLs {missing} in {self.dir}")
        self.files = {p: files[p.casefold()] for p in PARTS}
        extra = sorted(set(files) - {p.casefold() for p in PARTS})
        if extra:
            raise SystemExit(f"designer head: unassigned STLs {extra}: give them a body in PARTS")
        self._tri = {}
        self.fits = {}
        vend = _load(KIT / "scs0009_visual.stl")
        self._vendor_solid = _load(KIT / "scs0009.stl")
        for name, (_, kind) in PARTS.items():
            if kind != "scs0009":
                continue
            V = self.read_tris(self.files[name]).reshape(-1, 3)
            R, t, res = fit_servo(np.asarray(vend.vertices), np.unique(V, axis=0))
            if res > FIT_TOL_MM:
                raise SystemExit(f"designer head: vendor SCS0009 fits {name} only to {res:.3f} mm")
            self.fits[name] = (R, t, res)

    # -- geometry ----------------------------------------------------------
    def tris(self, name):
        """Trunk-frame triangles (mm) of a part as drawn."""
        if name == WIRING[0]:
            return self._wiring_box()
        if name in HEAD_EXTRA:
            return self._extra_box(name)
        if name not in self._tri:
            T = self.read_tris(self.files[name])
            self._tri[name] = self.to_trunk(T.reshape(-1, 3)).reshape(-1, 3, 3)
        return self._tri[name]

    def mass_tris(self, name):
        """Closed trunk-frame triangles for mass properties, or None (use tris)."""
        import trimesh
        if name in self.fits:
            R, t, _ = self.fits[name]
            v = self._vendor_solid.vertices @ R.T + t
            T = np.asarray(v)[self._vendor_solid.faces]
            return self.to_trunk(T.reshape(-1, 3)).reshape(-1, 3, 3)
        if name in HULL_PROXY:
            h = trimesh.Trimesh(self.tris(name).reshape(-1, 3)).convex_hull
            return np.asarray(h.triangles)
        return None

    def _extra_box(self, name):
        import trimesh
        P = trimesh.Trimesh(self.tris("Head Cover").reshape(-1, 3)).convex_hull
        c = np.array(P.center_mass)
        size = np.array(HEAD_EXTRA[name][1])
        if name == "head_amp":
            c = c + np.array([0.0, 0.0, (HEAD_EXTRA["head_speaker"][1][2] + size[2]) / 2])
        b = trimesh.creation.box(extents=size)
        b.apply_translation(c)
        return np.asarray(b.triangles)

    def _wiring_box(self):
        """Cable slack: a box on the Bae Plate's centre line, between the roll
        servo and the controller (placement ASSUMED; mass only)."""
        import trimesh
        P = self.tris("Bae Plate").reshape(-1, 3)
        size = np.array(WIRING[2])
        c = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, 0.0, P[:, 2].max() + size[2] / 2 + 1.0])
        b = trimesh.creation.box(extents=size)
        b.apply_translation(c)
        return np.asarray(b.triangles)

    # -- kinematics --------------------------------------------------------
    def spline(self, motor):
        """(axis unit vector, spline tip point) in the trunk frame, mm."""
        R, t, _ = self.fits[motor]
        tip_a = R @ np.array([0.0, -27.0, -5.7]) + t
        ax_a = R @ np.array([0.0, -1.0, 0.0])
        tip = self.to_trunk(tip_a[None])[0]
        ax = self.to_trunk((tip_a + ax_a)[None])[0] - tip
        return ax / np.linalg.norm(ax), tip

    def describe(self):
        parts = {n: {"body": b, "kind": k} for n, (b, k) in PARTS.items()}
        parts[WIRING[0]] = {"body": "jaw_soft", "kind": WIRING[1]}
        for n, (k, _) in HEAD_EXTRA.items():
            parts[n] = {"body": "jaw_soft", "kind": k}
        anchors, axes, servos = {}, {}, {}
        for j, mot in MOTOR_OF.items():
            ax, tip = self.spline(mot)
            anchors[j], axes[j] = tip.tolist(), ax.tolist()
            servos[j] = {"motor": mot, "shaft_dir_trunk": np.round(ax, 6).tolist(),
                         "spline_tip_mm": np.round(tip, 3).tolist(),
                         "case_on": PARTS[mot][0], "fit_residual_mm": round(self.fits[mot][2], 4)}
        ax, tip = self.spline(JAW_MOTOR)
        servos["jaw"] = {"motor": JAW_MOTOR, "shaft_dir_trunk": np.round(ax, 6).tolist(),
                         "spline_tip_mm": np.round(tip, 3).tolist(), "case_on": "jaw_soft",
                         "fit_residual_mm": round(self.fits[JAW_MOTOR][2], 4)}
        return {"parts": parts, "anchors": anchors, "axes": axes, "sites": self.sites(),
                "servos": servos, "params": {"source": "designer", "dir": str(self.dir)}}

    # -- sites -------------------------------------------------------------
    def sites(self):
        """head_camera: centre of the Camera's lens front face. mouth_tip: the
        Jaw's front edge on the centre line. tof: NO ToF in this head; kept for
        sim/tof.py at the stand-in's offset from the camera (+21.375 y, -1.9 z),
        on the Face's front plane. head_imu: NO head IMU (nothing reads the site);
        at the Controller's centre."""
        C = self.tris("Camera").reshape(-1, 3)
        front = C[C[:, 0] > C[:, 0].max() - 0.3]
        cam = np.array([C[:, 0].max(), (front[:, 1].min() + front[:, 1].max()) / 2,
                        (front[:, 2].min() + front[:, 2].max()) / 2])
        F = self.tris("Face").reshape(-1, 3)
        tof = np.array([F[:, 0].max(), cam[1] + 21.375, cam[2] - 1.9])
        import trimesh
        jm = trimesh.Trimesh(self.tris("Jaw").reshape(-1, 3), np.arange(len(self.tris("Jaw")) * 3).reshape(-1, 3))
        mid = trimesh.intersections.mesh_plane(jm, [0, 1, 0], [0, 0, 0]).reshape(-1, 3)   # centre-line section
        tipx = mid[:, 0].max()
        tipz = mid[mid[:, 0] > tipx - 0.5][:, 2]
        mouth = np.array([tipx, 0.0, (tipz.min() + tipz.max()) / 2])
        K = self.tris("Controller").reshape(-1, 3)
        imu = (K.min(0) + K.max(0)) / 2
        return {"head_camera": np.round(cam, 3).tolist(), "tof": np.round(tof, 3).tolist(),
                "head_imu": np.round(imu, 3).tolist(), "mouth_tip": np.round(mouth, 3).tolist()}


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    import build_mjcf as bm
    H = DesignerHead(Path(sys.argv[1]), bm.to_trunk, bm.read_tris).describe()
    print(json.dumps({k: v for k, v in H.items() if k != "parts"}, indent=1))
