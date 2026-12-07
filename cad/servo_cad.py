"""Parametric CAD for the Waveshare/Feetech Microduck build (build123d).

Why this exists: `docs/servo_retarget.md` lists geometry + inertia tensors as
the gap that blocks the retarget. Onshape/onshape-to-robot is the production
path, but this module closes the same loop in code -- a solid in, STEP/STL and
an exact MJCF ``<inertial>`` out -- so brackets can be designed and their mass
properties fed into the model without round-tripping through CAD by hand.

Run it:
    uv run --with build123d python cad/servo_cad.py --out cad/out

Dimension provenance, same convention as robot/servo_specs.py:
  DATASHEET - Feetech STS3215 product specification, section 6 (Mechanical
              properties) and 9 (Outside Dimension). The Waveshare ST3215-HS
              shares the shell; only the gearing differs.
  ESTIMATE  - NOT in the datasheet's text layer (section 9 is a flat image).
              CONFIRM WITH CALIPERS before cutting anything.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from build123d import (
    Align, Axis, Box, Cylinder, Location, Mode, Part, Plane, Pos,
    export_step, export_stl, fillet,
)
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

# Densities, g/mm^3, for printed parts.
DENSITY = {"PLA": 1.24e-3, "PETG": 1.27e-3, "ABS": 1.04e-3, "NYLON": 1.14e-3}


@dataclass(frozen=True)
class ServoBody:
    """Envelope of a bus servo. Origin = centre of the output shaft axis."""
    name: str
    length: float       # DATASHEET
    width: float        # DATASHEET
    height: float       # DATASHEET
    mass_g: float       # DATASHEET
    horn_od: float      # DATASHEET, spline outside diameter
    shaft_from_end: float   # ESTIMATE, shaft axis to the near end face
    ear_thickness: float    # ESTIMATE
    ear_width: float        # ESTIMATE, flange protrusion per side
    screw: float = 3.0      # DATASHEET (M3x6 for ST3215)


# Waveshare ST3215-HS. 45.2x24.7x35 and the 25T/OD5.9 horn are DATASHEET;
# Waveshare lists 68 g for the HS (the 7.4 V STS3215 datasheet says 55+/-1 g).
ST3215_HS = ServoBody(
    name="st3215hs", length=45.2, width=24.7, height=35.0, mass_g=68.0,
    horn_od=5.9, shaft_from_end=9.6, ear_thickness=2.5, ear_width=5.0,
)

# Feetech SCS0009. 23.2x12.1x25.25 and 20T/OD3.95 are DATASHEET.
SCS0009 = ServoBody(
    name="scs0009", length=23.2, width=12.1, height=25.25, mass_g=13.2,
    horn_od=3.95, shaft_from_end=5.5, ear_thickness=1.8, ear_width=3.5,
    screw=2.0,
)


# ---------------------------------------------------------------------------
# Mass properties -> MJCF
# ---------------------------------------------------------------------------

def mass_properties(solid: Part) -> tuple[float, tuple[float, float, float], list[list[float]]]:
    """Volume (mm^3), centre of mass (mm), and the VOLUME inertia tensor about
    the centre of mass (mm^5). Multiply by density to get the mass tensor."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, props)
    com = props.CentreOfMass()
    centre = (com.X(), com.Y(), com.Z())

    # MatrixOfInertia() is about the GProp reference point, so recompute on a
    # copy translated to put the centroid at the origin -- avoids any ambiguity
    # about whether a parallel-axis shift has already been applied.
    at_origin = Pos(-centre[0], -centre[1], -centre[2]) * solid
    p2 = GProp_GProps()
    BRepGProp.VolumeProperties_s(at_origin.wrapped, p2)
    m = p2.MatrixOfInertia()
    tensor = [[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]
    return props.Mass(), centre, tensor


def mjcf_inertial(solid: Part, *, mass_kg: float | None = None,
                  material: str | None = None, origin: tuple[float, float, float] = (0, 0, 0)) -> str:
    """Emit a MuJoCo ``<inertial>`` element for a solid.

    Give ``mass_kg`` when the real mass is known (a bought servo) -- the tensor
    is then scaled to match it exactly. Give ``material`` for a printed part and
    the mass follows from the density.

    ``origin`` is the body frame's origin in the same mm coordinates as the
    solid; pos is reported relative to it. MuJoCo wants metres and the
    fullinertia order ixx iyy izz ixy ixz iyz.
    """
    volume_mm3, centre, t_vol = mass_properties(solid)
    if mass_kg is None:
        if material is None:
            raise ValueError("pass either mass_kg or material")
        mass_kg = volume_mm3 * DENSITY[material] / 1000.0
    # tensor currently has units mm^5; scale so it integrates to mass_kg, and
    # convert mm^2 -> m^2 (1e-6).
    k = (mass_kg / volume_mm3) * 1e-6
    ixx, iyy, izz = (t_vol[i][i] * k for i in range(3))
    ixy, ixz, iyz = t_vol[0][1] * k, t_vol[0][2] * k, t_vol[1][2] * k
    pos = tuple((c - o) / 1000.0 for c, o in zip(centre, origin))
    return (f'<inertial pos="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" '
            f'mass="{mass_kg:.6g}" '
            f'fullinertia="{ixx:.6g} {iyy:.6g} {izz:.6g} '
            f'{ixy:.6g} {ixz:.6g} {iyz:.6g}"/>')


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def servo_envelope(s: ServoBody, *, with_ears: bool = True) -> Part:
    """Solid envelope of a servo, for clearance checks and mass properties.

    Origin at the output shaft axis, +X along the body toward the far end,
    +Z up through the shaft. A servo is close to a solid block, so the block
    plus horn boss is a fair mass model; it is NOT a cosmetic model.
    """
    body = Pos(s.length / 2 - s.shaft_from_end, 0, 0) * Box(
        s.length, s.width, s.height, align=(Align.CENTER,) * 3)
    part = Part() + body
    if with_ears:
        ear = Pos(s.length / 2 - s.shaft_from_end, 0, s.height / 2 - s.ear_thickness / 2) * Box(
            s.length, s.width + 2 * s.ear_width, s.ear_thickness,
            align=(Align.CENTER,) * 3)
        part += ear
    # Horn boss on top, centred on the shaft axis.
    part += Pos(0, 0, s.height / 2) * Cylinder(
        s.horn_od / 2 + 3.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return part


def u_bracket(s: ServoBody, *, wall: float = 3.0, clearance: float = 0.4,
              web: float = 6.0) -> Part:
    """A parametric U-bracket that straddles a servo across its width.

    EXAMPLE geometry -- the screw pattern is the ESTIMATE above. Its purpose is
    to show the loop (parametric solid -> STL + exact inertia -> MJCF), not to
    be a finished part. Tune `wall`/`clearance`/`web` and the hole pattern once
    the real bolt circle is measured.
    """
    inner_w = s.width + 2 * clearance
    inner_h = s.height + 2 * clearance
    outer_w = inner_w + 2 * wall
    outer_h = inner_h + wall

    shell = Box(web, outer_w, outer_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    cavity = Pos(0, 0, 0) * Box(web + 2, inner_w, inner_h,
                                align=(Align.CENTER, Align.CENTER, Align.MIN))
    part = shell - cavity

    # Through-holes for the servo's side screws.
    for y in (-1, 1):
        part -= (Location((0, y * (inner_w / 2 + wall / 2), outer_h - wall * 1.5),
                          (0, 90, 0))
                 * Cylinder(s.screw / 2, web + 4))
    try:
        part = fillet(part.edges().filter_by(Axis.X), wall / 3)
    except Exception:
        pass  # filleting is cosmetic; never fail the build on it
    return part


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cad/out")
    ap.add_argument("--material", default="PETG", choices=sorted(DENSITY))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=== servo envelopes (mass pinned to the datasheet value) ===")
    for s in (ST3215_HS, SCS0009):
        env = servo_envelope(s)
        vol, centre, _ = mass_properties(env)
        print(f"\n{s.name}: envelope volume {vol:,.0f} mm^3, "
              f"CoM ({centre[0]:.2f}, {centre[1]:.2f}, {centre[2]:.2f}) mm")
        print("  " + mjcf_inertial(env, mass_kg=s.mass_g / 1000.0))
        export_step(env, str(out / f"{s.name}_envelope.step"))
        export_stl(env, str(out / f"{s.name}_envelope.stl"))

    print(f"\n=== example ST3215-HS U-bracket, {args.material} ===")
    br = u_bracket(ST3215_HS)
    vol, _, _ = mass_properties(br)
    mass_g = vol * DENSITY[args.material]
    print(f"  volume {vol:,.0f} mm^3  ->  {mass_g:.1f} g in {args.material}")
    print("  " + mjcf_inertial(br, material=args.material))
    export_step(br, str(out / "st3215hs_u_bracket.step"))
    export_stl(br, str(out / "st3215hs_u_bracket.stl"))

    print(f"\nwrote STEP + STL to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
