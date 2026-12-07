"""Does the new servo fit the existing Microduck kinematics?

Reads joint anchors and axes out of the MJCF, drops a servo envelope on every
actuated joint, and measures interference. This decides how much of the
skeleton has to be redrawn: if neighbouring servos overlap, the link between
them has to grow, and that moves the feet.

The design freedom is that each servo can spin about its OWN joint axis -- the
shaft must sit on the axis, but the body can point anywhere in the plane
perpendicular to it. So "do they clash" is the wrong question; the right one is
"does ANY set of orientations fit". `--optimize` runs coordinate descent over
those angles to find out.

    uv run --with build123d --with mujoco python cad/fit_check.py
    uv run --with build123d --with mujoco python cad/fit_check.py --optimize
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from build123d import Location, Plane, Vector, export_step

sys.path.insert(0, str(Path(__file__).resolve().parent))
from servo_cad import SCS0009, ST3215_HS, servo_envelope  # noqa: E402

LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
HEAD = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
BIG = {f"{s}_{j}" for s in ("left", "right") for j in LEG} | {"neck_pitch"}
CLASH_EPS = 1.0  # mm^3; below this is numerical noise, not contact


def overlap_mm3(a, b) -> float:
    """Volume shared by two solids.

    Must use `&`: Shape.intersect() returns a ShapeList with no .volume, so
    reading .volume off it silently yields 0 and every pair looks clear.
    """
    try:
        r = a & b
    except Exception:
        return 0.0
    return float(getattr(r, "volume", 0.0) or 0.0)


def chain_for(joint: str) -> list[str]:
    for side in ("left", "right"):
        if joint.startswith(side):
            return [f"{side}_{j}" for j in LEG]
    return HEAD


class Rig:
    """Servo envelopes placed on the MJCF's joints, orientable about each axis."""

    def __init__(self, xml: str):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.joints = [j for j in
                       [f"{s}_{k}" for s in ("left", "right") for k in LEG] + HEAD
                       if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0]
        self.frames = {j: self._frame(j) for j in self.joints}
        self._cache: dict[tuple[str, int], object] = {}

    def _frame(self, joint: str):
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        anchor = self.data.xanchor[jid] * 1000.0
        axis = self.data.xaxis[jid] / np.linalg.norm(self.data.xaxis[jid])
        chain = chain_for(joint)
        i = chain.index(joint)
        if i > 0:
            pid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, chain[i - 1])
            toward = self.data.xanchor[pid] * 1000.0 - anchor
        else:
            toward = np.array([0.0, -np.sign(anchor[1] or 1.0) * 10.0, 0.0])
        ref = toward - np.dot(toward, axis) * axis
        if np.linalg.norm(ref) < 1e-6:
            ref = np.cross(axis, [1.0, 0.0, 0.0])
            if np.linalg.norm(ref) < 1e-6:
                ref = np.cross(axis, [0.0, 1.0, 0.0])
        ref /= np.linalg.norm(ref)
        return anchor, axis, ref

    def anchor(self, joint: str) -> np.ndarray:
        return self.frames[joint][0]

    def solid(self, joint: str, theta_deg: int):
        """Envelope for `joint` with its body rotated `theta_deg` about the axis."""
        key = (joint, int(theta_deg) % 360)
        if key in self._cache:
            return self._cache[key]
        anchor, axis, ref = self.frames[joint]
        t = math.radians(theta_deg)
        # Rodrigues rotation of the reference direction about the joint axis.
        d = (ref * math.cos(t) + np.cross(axis, ref) * math.sin(t)
             + axis * np.dot(axis, ref) * (1 - math.cos(t)))
        d /= np.linalg.norm(d)
        spec = ST3215_HS if joint in BIG else SCS0009
        env = servo_envelope(spec)
        plane = Plane(origin=Vector(*anchor), x_dir=Vector(*d), z_dir=Vector(*axis))
        self._cache[key] = Location(plane) * env
        return self._cache[key]

    def total_overlap(self, angles: dict[str, int], subset: list[str] | None = None) -> float:
        js = subset or self.joints
        return sum(overlap_mm3(self.solid(a, angles[a]), self.solid(b, angles[b]))
                   for a, b in itertools.combinations(js, 2))


def report(rig: Rig, angles: dict[str, int], title: str) -> list[tuple]:
    print(f"\n--- {title} ---")
    clashes = []
    for chain in (chain_for("left_hip_yaw"), chain_for("right_hip_yaw"), HEAD):
        js = [j for j in chain if j in rig.joints]
        for a, b in itertools.combinations(js, 2):
            v = overlap_mm3(rig.solid(a, angles[a]), rig.solid(b, angles[b]))
            if v <= CLASH_EPS:
                continue
            gap = float(np.linalg.norm(rig.anchor(a) - rig.anchor(b)))
            adjacent = js.index(b) - js.index(a) == 1
            clashes.append((a, b, gap, v, adjacent))
    if not clashes:
        print("  no interference")
        return clashes
    for a, b, gap, v, adj in sorted(clashes, key=lambda r: -r[3]):
        print(f"  {a:17s} x {b:17s} gap {gap:5.1f} mm  overlap {v:9,.0f} mm^3"
              f"  {'adjacent' if adj else 'non-adjacent'}")
    print(f"  total {sum(c[3] for c in clashes):,.0f} mm^3 over {len(clashes)} pairs")
    return clashes


def optimize(rig: Rig, step: int = 15, passes: int = 4) -> dict[str, int]:
    """Coordinate descent on each servo's rotation about its own joint axis."""
    angles = {j: 0 for j in rig.joints}
    # Optimise one leg and the head; the other leg is the mirror image.
    groups = [[j for j in chain_for("left_hip_yaw") if j in rig.joints],
              [j for j in HEAD if j in rig.joints]]
    for group in groups:
        for p in range(passes):
            improved = False
            for j in group:
                best, best_v = angles[j], rig.total_overlap(angles, group)
                for th in range(0, 360, step):
                    trial = dict(angles, **{j: th})
                    v = rig.total_overlap(trial, group)
                    if v < best_v - 1e-6:
                        best, best_v, improved = th, v, True
                angles[j] = best
            if not improved:
                break
        print(f"  group {group[0].split('_')[0]:5s}: residual "
              f"{rig.total_overlap(angles, group):,.0f} mm^3  "
              f"angles " + ", ".join(f"{j.split('_',1)[-1]}={angles[j]}" for j in group))
    # Mirror the left leg onto the right.
    for j in rig.joints:
        if j.startswith("right_"):
            angles[j] = -angles.get(j.replace("right_", "left_"), 0) % 360
    return angles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default="src/mjlab_microduck/robot/microduck/scene_walk.xml")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--step", type=int, default=15, help="angle search step, degrees")
    ap.add_argument("--export", default=None, help="write the layout as STEP")
    args = ap.parse_args()

    rig = Rig(args.xml)
    print(f"{len(rig.joints)} servos on {Path(args.xml).name}")
    print("convention: shaft on the joint axis, body tucked toward the previous joint")

    angles = {j: 0 for j in rig.joints}
    base = report(rig, angles, "baseline orientation")

    if args.optimize:
        print(f"\nsearching orientations (step {args.step} deg) ...")
        angles = optimize(rig, step=args.step)
        after = report(rig, angles, "after orientation search")
        b, a = sum(c[3] for c in base), sum(c[3] for c in after)
        print(f"\n  total interference {b:,.0f} -> {a:,.0f} mm^3")
        if a <= CLASH_EPS:
            print("  => the CURRENT kinematics can take the new servos; "
                  "no link lengths need to change.")
        else:
            print("  => residual interference; these links must grow "
                  "(or the layout must change):")
            for x, y, gap, v, adj in sorted(after, key=lambda r: -r[3]):
                if adj:
                    print(f"       {x} -> {y}: gap {gap:.1f} mm, overlap {v:,.0f} mm^3")

    if args.export:
        from build123d import Compound
        Compound(children=[rig.solid(j, angles[j]) for j in rig.joints])
        export_step(Compound(children=[rig.solid(j, angles[j]) for j in rig.joints]),
                    args.export)
        print(f"\nwrote {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# How far apart do two servos have to be?
# ---------------------------------------------------------------------------

def solve_gap(rig: Rig, a: str, b: str, *, step: int = 20, max_extra: float = 40.0,
              probe: float = 2.0) -> float | None:
    """Smallest extra separation along a->b that clears, with both free to rotate.

    Returns the extra millimetres needed beyond the current gap, or None if it
    never clears within max_extra.
    """
    anchor_a, axis_a, ref_a = rig.frames[a]
    anchor_b, axis_b, ref_b = rig.frames[b]
    d = anchor_b - anchor_a
    n = float(np.linalg.norm(d))
    u = d / n
    spec_b = ST3215_HS if b in BIG else SCS0009

    def solid_b(extra: float, theta: float):
        origin = anchor_a + u * (n + extra)
        t = math.radians(theta)
        dirv = (ref_b * math.cos(t) + np.cross(axis_b, ref_b) * math.sin(t)
                + axis_b * np.dot(axis_b, ref_b) * (1 - math.cos(t)))
        dirv /= np.linalg.norm(dirv)
        pl = Plane(origin=Vector(*origin), x_dir=Vector(*dirv), z_dir=Vector(*axis_b))
        return Location(pl) * servo_envelope(spec_b)

    extra = 0.0
    while extra <= max_extra:
        best = min(
            min(overlap_mm3(rig.solid(a, ta), solid_b(extra, tb))
                for tb in range(0, 360, step))
            for ta in range(0, 360, step))
        if best <= CLASH_EPS:
            return extra
        extra += probe
    return None
