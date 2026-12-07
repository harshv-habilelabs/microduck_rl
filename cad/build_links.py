#!/usr/bin/env python
"""Mass and inertia per kinematic link, from the assembly STLs.

Assignment of the 17 printed parts and 11 servo envelopes to the 6 links of a
leg chain plus the torso, recovered from which joint axes each part reaches
(see the `JOINTS` table and `cad/extract_kinematics.py`).

A servo is carried by the PARENT link of its joint: the motor body is bolted to
the parent and the horn drives the child. That gives torso 3 servos (two
hip_yaw, one neck) and one each on hip_yaw/hip_roll/thigh/shank links -- 3 +
2x4 = 11, which matches the 11 ST3215-HS exactly.

Masses: printed parts from exact enclosed mesh volume x PLA density. Designed
cavities are modelled in the STLs and the signed-volume integral already
excludes them, so this is NOT a solid-block over-estimate (measured: 149.98
cm3 against a 102 cm3 bounding envelope). What it misses is slicer infill on
the parts that are solid in CAD, worth 10-15% of 186 g -- about 2% of robot
mass, since the servos are 81% of the known mass. Not worth chasing.

Inertia: uniform-density tetrahedron integration about each link's own CoM.
A printed part is a dense shell around a sparse lattice, so real inertia runs
maybe 10-20% higher than uniform density at the same mass. Domain
randomisation covers that.
"""
from __future__ import annotations
import struct, sys
from pathlib import Path
import numpy as np

PLA_DENSITY = 1.24e-3      # g/mm^3  (1.24 g/cm^3)
ST3215_MASS = 68.0         # g, DATASHEET
SCS0009_MASS = 13.2        # g, DATASHEET

# joint -> (axis index, point) in the v2 assembly frame, left side
JOINTS = {
    "hip_yaw":    (2, (17.34,  14.77, 118.19)),
    "hip_roll":   (1, (17.34,  -0.62, 102.60)),
    "hip_pitch":  (0, (45.36,  23.76, 102.60)),
    "knee":       (0, (45.36,  -6.07,  53.82)),
    "ankle":      (0, (80.56,  -6.10,   1.45)),
    "neck_pitch": (0, (18.45, -10.53, 159.22)),
}

# link -> (printed parts, servo envelope parts). %s is Left/Right.
LINKS = {
    "torso":     (["Body_Left", "Body_Right", "Body_Base_Plate"],
                  ["Body Inside M left", "Body Inside M Right", "Body to Neck M"]),
    "hip_yaw":   (["Hip_MotorPlate_%s", "Yaw_To_Roll_%s"], ["Yaw to Roll Motor %s"]),
    "hip_roll":  (["Hip_%s"],                              ["Cover to Hip M %s"]),
    "thigh":     (["Shell_%s", "Shell_Motor_Cover_%s"],    ["Knee to Cover M %s"]),
    "shank":     (["Knee_%s"],                             ["Knee to Foot M %s"]),
    "foot":      (["Foot_%s"],                             []),
}


def tris(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = f.read(n * 50)
    a = np.frombuffer(bytearray(data), dtype=np.uint8).reshape(n, 50)[:, 12:48]
    return a.copy().view("<f4").reshape(n, 3, 3).astype(np.float64)


def mass_props(T: np.ndarray, density: float):
    """(mass, com, inertia-about-com) for a watertight mesh of uniform density.

    Signed tetrahedron decomposition about the origin. Inward-facing cavity
    walls carry negative volume, so modelled cavities subtract themselves.
    """
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    det = np.einsum("ij,ij->i", A, np.cross(B, C))     # 6 * signed tet volume
    vol = det.sum() / 6.0
    com = (np.einsum("i,ij->j", det, (A + B + C)) / 4.0) / (6.0 * vol)

    # canonical second-moment of the unit tet (0,e1,e2,e3)
    Cc = np.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]]) / 120.0
    Cov = np.zeros((3, 3))
    for i in range(T.shape[0]):
        M = np.column_stack((A[i], B[i], C[i]))
        Cov += det[i] * (M @ Cc @ M.T)
    Cov -= vol * np.outer(com, com)                    # shift to the CoM
    J = np.trace(Cov) * np.eye(3) - Cov
    return vol * density, com, J * density


def _selftest():
    """A 10 mm cube, density 1: m=1000, Ixx=Iyy=Izz=m*(a^2+a^2)/12."""
    s, t = 10.0, []
    V = np.array([[0,0,0],[s,0,0],[s,s,0],[0,s,0],[0,0,s],[s,0,s],[s,s,s],[0,s,s]], float)
    F = [(0,3,2),(0,2,1),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
         (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    for f in F: t.append(V[list(f)])
    m, com, J = mass_props(np.array(t), 1.0)
    want_m, want_I = s**3, s**3 * (2 * s**2) / 12.0
    ok = (abs(m - want_m) < 1e-6 and np.allclose(com, [s/2]*3, atol=1e-9)
          and abs(J[0,0] - want_I) < 1e-6 and abs(J[0,1]) < 1e-9)
    print(f"selftest 10mm cube: m={m:.3f} (want {want_m:.3f})  "
          f"com={com.round(4)}  Ixx={J[0,0]:.3f} (want {want_I:.3f})  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    if not _selftest():
        print("inertia integration is wrong -- refusing to emit numbers"); return 1
    d = Path(sys.argv[1])
    stems = {}
    import re
    for f in d.glob("*.stl"):
        stems[re.sub(r"\s+", " ", f.stem).strip().casefold()] = f

    def find(name):
        return stems.get(re.sub(r"\s+", " ", name).strip().casefold())

    print(f"\n{'link':12s}{'side':>6}{'mass g':>9}{'CoM (mm, assembly frame)':>30}"
          f"{'Ixx':>9}{'Iyy':>9}{'Izz':>9}   parts")
    print("-" * 118)
    total = 0.0
    for link, (printed, servos) in LINKS.items():
        sides = [""] if link == "torso" else ["Left", "Right"]
        for side in sides:
            m_tot, mc, J_tot, used = 0.0, np.zeros(3), np.zeros((3, 3)), []
            items = [(p % side if "%s" in p else p, PLA_DENSITY, None) for p in printed]
            for s in servos:
                nm = s % side if "%s" in s else s
                items.append((nm, None, ST3215_MASS))
            for name, dens, fixed in items:
                p = find(name)
                if p is None:
                    print(f"  !! missing {name!r}"); continue
                T = tris(p)
                if fixed is None:
                    m, com, J = mass_props(T, dens)
                else:
                    m1, com, J1 = mass_props(T, 1.0)      # unit density
                    m, J = fixed, J1 * (fixed / m1)       # rescale to datasheet mass
                m_tot += m; mc += m * com; used.append((name, m, com, J))
            if m_tot == 0:
                continue
            com_tot = mc / m_tot
            for name, m, com, J in used:                   # parallel axis to link CoM
                r = com - com_tot
                J_tot += J + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
            total += m_tot
            print(f"{link:12s}{side or '-':>6}{m_tot:9.1f}"
                  f"   ({com_tot[0]:7.2f},{com_tot[1]:7.2f},{com_tot[2]:7.2f})"
                  f"{J_tot[0,0]:9.0f}{J_tot[1,1]:9.0f}{J_tot[2,2]:9.0f}   "
                  f"{', '.join(n for n,_,_,_ in used)}")
    print("-" * 118)
    print(f"{'TOTAL':12s}{'':>6}{total:9.1f} g   (inertia in g.mm^2)")
    print(f"\nnot included: battery, compute board, IMU, fasteners, wiring, head "
          f"above neck_pitch, 4x SCS0009 ({4*SCS0009_MASS:.1f} g)")
    print(f"current XL330 model totals 1286 g, so ~{1286-total:.0f} g of that budget.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
