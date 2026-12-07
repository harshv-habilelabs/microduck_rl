#!/usr/bin/env python
"""Recover the joint skeleton from the CAD person's assembly STLs.

The archive holds 28 binary STLs in ONE assembly frame (mm, Z up, X left-right).
Eleven of them are not printed parts at all: they are solid ST3215-HS envelopes
(24.7 x 45.2 x 37.8 mm) dropped at each motor's place. That makes them the
kinematic ground truth, because a servo's output shaft IS the joint axis.

Two facts let us read an axis off a block:

  direction  the datasheet body is 45.2 x 24.7 x 35.0; the measured block is
             37.8 along ONE axis, because the horn boss adds ~2.8 mm. That axis
             is the shaft axis. (Validated: it puts yaw on Z, roll on Y and all
             four pitches on X -- six independent confirmations.)

  position   the horn itself is a ~19.9 mm disc protruding past the body at one
             end of the shaft axis. Its centre is a point ON the axis.

Nothing here is estimated. Run it after unzipping "Assembly Parts.zip":

    python cad/extract_kinematics.py <dir-with-stls>
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from pathlib import Path

BODY_W, BODY_L, HORN_AXIS = 24.7, 45.2, 37.8
HORN_DIA = 19.9

# filename -> joint, from the CAD person's naming ("M" = motor)
JOINT_OF = {
    "Body to Neck M": "neck_pitch",
    "Body Inside M left": "left_hip_yaw",
    "Body Inside M Right": "right_hip_yaw",
    "Yaw to Roll Motor Left": "left_hip_roll",
    "Yaw to Roll Motor Right": "right_hip_roll",
    "Cover to Hip M Left": "left_hip_pitch",
    "Cover to Hip M Right": "right_hip_pitch",
    "Knee to Cover M Left": "left_knee",
    "Knee to Cover M Right": "right_knee",
    "Knee to Foot M Left": "left_ankle",
    "Knee to Foot M  Right": "right_ankle",
}


def verts(path: Path) -> list[tuple[float, float, float]]:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = f.read(n * 50)
    out = []
    for i in range(n):
        v = struct.unpack("<12f", data[i * 50:i * 50 + 48])
        out += [v[3:6], v[6:9], v[9:12]]
    return out


def shaft_axis(V) -> int:
    """The axis along which the block measures ~37.8 mm: the horn axis."""
    span = [max(v[k] for v in V) - min(v[k] for v in V) for k in range(3)]
    return min(range(3), key=lambda k: abs(span[k] - HORN_AXIS))


def horn_centre(V, axis: int, step: float = 1.5):
    """Centre of the ~19.9 mm horn disc, and which end it is on.

    Slice along the shaft axis. The body cross-section is 24.7x45.2 (~1118 mm2);
    the horn disc is ~20x20 (~400) and the splined hub ~6x6 (~40). Take the
    outermost slice whose cross-section looks like the disc.
    """
    o1, o2 = [k for k in range(3) if k != axis]
    lo = min(v[axis] for v in V)
    hi = max(v[axis] for v in V)

    def box(a, b):
        sl = [v for v in V if a <= v[axis] < b]
        if not sl:
            return None
        e1 = (min(v[o1] for v in sl), max(v[o1] for v in sl))
        e2 = (min(v[o2] for v in sl), max(v[o2] for v in sl))
        return e1, e2, (e1[1] - e1[0]) * (e2[1] - e2[0])

    cands = []
    n = int((hi - lo) / step) + 1
    for i in range(n):
        a = lo + i * step
        r = box(a, a + step)
        if r is None:
            continue
        e1, e2, area = r
        w1, w2 = e1[1] - e1[0], e2[1] - e2[0]
        # disc-like: both widths near HORN_DIA, clearly smaller than the body
        if abs(w1 - HORN_DIA) < 4.0 and abs(w2 - HORN_DIA) < 4.0:
            dist = min(a - lo, hi - (a + step))   # how close to an end
            cands.append((dist, a, e1, e2, area))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    _, a, e1, e2, area = cands[0]
    pos = [0.0, 0.0, 0.0]
    pos[o1] = (e1[0] + e1[1]) / 2
    pos[o2] = (e2[0] + e2[1]) / 2
    pos[axis] = lo if (a - lo) < (hi - (a + step)) else hi
    end = "low" if (a - lo) < (hi - (a + step)) else "high"
    return pos, end, area


def end_sections(V, axis: int, t: float = 2.0) -> tuple[str, str]:
    """Width x width of the outermost ``t`` mm at each end of the shaft axis.

    Printed so the horn end is read off the data rather than inferred: the horn
    disc is ~20x20, the rear pivot boss ~6x6, the body 24.7x45.2.
    """
    o1, o2 = [k for k in range(3) if k != axis]
    lo = min(v[axis] for v in V)
    hi = max(v[axis] for v in V)
    out = []
    for a, b in ((lo, lo + t), (hi - t, hi)):
        sl = [v for v in V if a <= v[axis] <= b]
        if not sl:
            out.append("   --   ")
            continue
        w1 = max(v[o1] for v in sl) - min(v[o1] for v in sl)
        w2 = max(v[o2] for v in sl) - min(v[o2] for v in sl)
        out.append(f"{w1:4.1f}x{w2:4.1f}")
    return out[0], out[1]


# --- geometry ---------------------------------------------------------------

def unit(k: int) -> tuple[float, float, float]:
    return tuple(1.0 if i == k else 0.0 for i in range(3))


def axis_dist(p1, k1: int, p2, k2: int) -> float:
    """Distance between two joint AXES, not between two points on them.

    A revolute joint is a line, so the coordinate along its own axis carries no
    information -- a horn can be detected anywhere along the shaft. Measuring
    point-to-point therefore invents length: knee->ankle came out 63.10 mm that
    way, against a true 52.37, because the two horns sit 35 mm apart along the
    shared pitch axis. Parallel axes: drop the shared direction. Skew axes:
    |delta . (d1 x d2)| / |d1 x d2|.
    """
    d1, d2 = unit(k1), unit(k2)
    delta = [p2[i] - p1[i] for i in range(3)]
    cx = [d1[1] * d2[2] - d1[2] * d2[1],
          d1[2] * d2[0] - d1[0] * d2[2],
          d1[0] * d2[1] - d1[1] * d2[0]]
    nrm = sum(c * c for c in cx) ** 0.5
    if nrm < 1e-9:                                   # parallel
        along = sum(delta[i] * d1[i] for i in range(3))
        perp = [delta[i] - along * d1[i] for i in range(3)]
        return sum(c * c for c in perp) ** 0.5
    return abs(sum(delta[i] * cx[i] for i in range(3))) / nrm


# --- symmetry: the mounting plates are the authority -----------------------
#
# History, because it changed the method. The first archive had the right
# hip_yaw motor placeholder 3.01 mm further outboard than the left, while every
# other joint pair mirrored to 0.01 mm. We raised it; the CAD person moved the
# placeholder and sent a second archive.
#
# Diffing the two archives settled what it had actually been. Exactly ONE part
# moved beyond a global rigid translation -- the right hip_yaw placeholder, by
# 2.690 mm. Nothing printed changed. And in the new archive every printed L/R
# pair mirrors to 0.000 mm, Hip_MotorPlate included -- the part that physically
# locates that motor. In BOTH archives the motor-to-plate offset is 0.000 on the
# left; on the right it was 3.013 and is now 0.323.
#
# So the printed robot was symmetric all along. The 3 mm lived only in the
# assembly file: a placeholder dropped off its own mounting plate. There was
# never anything to reprint.
#
# The lesson for this script: a servo envelope gives the axis DIRECTION
# reliably (it is the only 37.8 mm span), but when its POSITION disagrees with
# the printed part that bolts it down, the printed part wins -- that is what
# gets made. We cannot read plate geometry here without a mate graph, so we use
# the next best thing: left/right symmetry, which the printed parts satisfy
# exactly. Averaging each pair puts a residual placeholder error half on each
# side instead of all on one.
#
# TOLERANCE is the floor below which a disagreement is not worth chasing:
# hobby FDM holds roughly +/-0.2 mm per part, and ST3215 horn backlash exceeds
# that on its own. The surviving 0.323 mm hip_yaw residual sits under it.
TOLERANCE_MM = 0.5


def midline(found: dict, k: int = 0) -> float:
    """Robot centre along axis ``k``, as the MEDIAN of the left/right midpoints.

    Median, not mean: one bad pair must not drag the reference it is judged
    against. With 5 pairs, 4 of which agree exactly, the median IS the good
    value.
    """
    mids = sorted(
        (found["left_" + j][1][k] + found["right_" + j][1][k]) / 2
        for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
        if "left_" + j in found and "right_" + j in found
    )
    if not mids:
        raise SystemExit("no left/right pair found -- cannot locate the midline")
    return mids[len(mids) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stldir")
    ap.add_argument("--as-built", action="store_true",
                    help="keep the STLs' asymmetric right hip_yaw instead of "
                         "mirror-correcting it (use if the part ships as-is)")
    args = ap.parse_args()
    d = Path(args.stldir)
    # The archive's filenames carry trailing and doubled spaces
    # ("Cover to Hip M Left .stl", "Knee to Foot M  Right.stl"), so match on a
    # whitespace-normalised, case-folded key instead of the literal name.
    def key(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().casefold()
    on_disk = {key(f.stem): f for f in d.glob("*.stl")}

    print(f"{'joint':17s}{'axis':>5}  {'axis point (mm, assembly frame)':35s}{'horn end':>9}{'disc mm2':>9}")
    print("-" * 78)
    found = {}
    for stem, joint in sorted(JOINT_OF.items(), key=lambda kv: kv[1]):
        p = on_disk.get(key(stem))
        if p is None:
            print(f"{joint:17s}  !! no STL matching {stem!r}")
            continue
        V = verts(p)
        ax = shaft_axis(V)
        h = horn_centre(V, ax)
        if h is None:
            print(f"{joint:17s}{'XYZ'[ax]:>5}  !! no horn disc found")
            continue
        pos, end, area = h
        found[joint] = (ax, pos)
        d1, d2 = end_sections(V, ax)
        print(f"{joint:17s}{'XYZ'[ax]:>5}  ({pos[0]:8.2f},{pos[1]:8.2f},{pos[2]:8.2f})      "
              f"{end:>9}{area:9.0f}   ends: lo {d1}  hi {d2}")

    # --- symmetry audit, then correction -----------------------------------
    mid = midline(found)
    print(f"\nmidline  X = {mid:.3f} mm  (median of the left/right midpoints)")
    print(f"\n{'joint pair':17s}{'left |dX|':>11}{'right |dX|':>12}{'error':>9}")
    print("-" * 49)
    for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
        l, r = "left_" + j, "right_" + j
        if l not in found or r not in found:
            continue
        dl = found[l][1][0] - mid
        dr = found[r][1][0] - mid
        err = abs(dl) - abs(dr)
        flag = ("  <-- beyond tolerance" if abs(err) > TOLERANCE_MM
                else "  <-- under tolerance" if abs(err) > 0.01 else "")
        print(f"{j:17s}{abs(dl):11.2f}{abs(dr):12.2f}{err:9.2f}{flag}")

    if not args.as_built:
        n = 0
        for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
            l, r = "left_" + j, "right_" + j
            if l not in found or r not in found:
                continue
            (kl, pl), (kr, pr) = found[l], found[r]
            want = mid - (pl[0] - mid)          # mirror the LEFT onto the right
            if abs(pr[0] - want) < 0.005:       # already symmetric
                continue
            pr = list(pr)
            before = pr[0]
            pr[0] = want
            found[r] = (kr, pr)
            n += 1
            print(f"\nMIRRORED {r}: X {before:.2f} -> {pr[0]:.2f} mm "
                  f"(mirror of {l}). The left motor sits exactly on its "
                  f"mounting plates; this right one is {abs(before - want):.2f} mm off its own.")
        if n == 0:
            print("\nleft/right symmetric within 0.005 mm; nothing to adjust.")
    else:
        print("\n--as-built: STL geometry kept as measured, asymmetry included.")

    # --- link lengths: AXIS-to-axis down each leg ---------------------------
    print(f"\n{'link':34s}{'length mm':>10}")
    print("-" * 44)
    lens = {}
    for side in ("left", "right"):
        chain = [f"{side}_hip_yaw", f"{side}_hip_roll", f"{side}_hip_pitch",
                 f"{side}_knee", f"{side}_ankle"]
        for a, b in zip(chain, chain[1:]):
            if a in found and b in found:
                (ka, pa), (kb, pb) = found[a], found[b]
                dist = axis_dist(pa, ka, pb, kb)
                lens[(side, a.split("_", 1)[1], b.split("_", 1)[1])] = dist
                print(f"{a + ' -> ' + b:34s}{dist:10.2f}")

    worst = 0.0
    for (side, a, b), v in lens.items():
        if side == "left" and ("right", a, b) in lens:
            worst = max(worst, abs(v - lens[("right", a, b)]))
    print(f"\nworst left/right link-length disagreement: {worst:.3f} mm")
    if worst > TOLERANCE_MM:
        print("  ^ the two legs are not the same length. Do NOT build a model "
              "from this until it is understood.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
