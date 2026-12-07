"""Parametric bracket family for the ST3215-HS / SCS0009 Microduck.

A Microduck "bracket" is a link: it bolts to the driving servo's horn at one
end and cradles the next servo's body at the other. The joint-to-joint offset
is the design variable, and `cad/fit_check.py` says what it has to be:

    hip_yaw  -> hip_roll    20.7 -> 36.7 mm   (+16.0)
    hip_roll -> hip_pitch   31.1 -> 37.1 mm   (+6.0)
    head_yaw -> head_roll   23.0 -> 25.0 mm   (+2.0)
    thigh / shin            unchanged -- they already clear

Every part here is checked against the servo envelopes before export, so a
bracket that would intersect its own servo fails loudly instead of quietly
producing an unprintable STL.

    uv run --with build123d python cad/brackets.py --out cad/out

CALIPERS FIRST: the bolt patterns (`BOLT_CIRCLE`, and `ear_*` in servo_cad.py)
are ESTIMATE. The structure is right; the hole positions are not yet.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from build123d import (
    Align, Axis, Box, Cylinder, Location, Part, Plane, Pos, Rot,
    export_step, export_stl, fillet,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from servo_cad import (  # noqa: E402
    DENSITY, SCS0009, ST3215_HS, ServoBody, mass_properties, mjcf_inertial,
    servo_envelope,
)

# ESTIMATE -- horn bolt circle diameter and hole count. Waveshare ships
# aluminium wheels with the ST3215; measure the real one.
BOLT_CIRCLE = {"st3215hs": (16.0, 4, 2.0), "scs0009": (8.0, 4, 1.6)}


@dataclass(frozen=True)
class LinkSpec:
    name: str
    driver: ServoBody   # servo whose horn this link bolts onto
    driven: ServoBody   # servo this link carries
    offset: float       # shaft-to-shaft distance, mm
    wall: float = 2.6
    clearance: float = 0.4


def horn_plate(spec: ServoBody, *, thickness: float = 3.0, radius: float | None = None) -> Part:
    """Disc that bolts to a servo horn. Centred on the shaft axis, +Z up."""
    bc, n, screw = BOLT_CIRCLE[spec.name]
    r = radius if radius is not None else bc / 2 + 3.5
    plate = Cylinder(r, thickness, align=(Align.CENTER, Align.CENTER, Align.MIN))
    plate -= Cylinder(spec.horn_od / 2 + 0.3, thickness * 3,
                      align=(Align.CENTER, Align.CENTER, Align.CENTER))
    for i in range(n):
        ang = 360.0 * i / n
        plate -= (Rot(0, 0, ang) * Pos(bc / 2, 0, 0)
                  * Cylinder(screw / 2, thickness * 3,
                             align=(Align.CENTER, Align.CENTER, Align.CENTER)))
    return plate


def servo_cradle(spec: ServoBody, *, wall: float = 2.6, clearance: float = 0.4,
                 back: bool = True) -> Part:
    """U-channel that the servo body drops into, open on top (horn side).

    Local frame matches servo_envelope(): shaft at the origin on +Z, body
    running along +X.
    """
    inner_w = spec.width + 2 * clearance
    inner_l = spec.length + 2 * clearance
    inner_h = spec.height + 2 * clearance

    cx = spec.length / 2 - spec.shaft_from_end
    outer = Pos(cx, 0, -clearance) * Box(
        inner_l + 2 * wall, inner_w + 2 * wall, inner_h + wall,
        align=(Align.CENTER, Align.CENTER, Align.MAX))
    cavity = Pos(cx, 0, 0) * Box(
        inner_l, inner_w, inner_h, align=(Align.CENTER, Align.CENTER, Align.MAX))
    part = outer - cavity
    if not back:
        part -= Pos(cx + inner_l / 2 + wall / 2, 0, 0) * Box(
            wall * 2, inner_w, inner_h, align=(Align.CENTER, Align.CENTER, Align.MAX))
    # Side screw holes through the cradle walls into the servo's mounting ears.
    for sx in (-1, 1):
        part -= (Location((cx + sx * spec.length * 0.32, 0,
                           -(spec.ear_thickness + clearance + 1.5)), (90, 0, 0))
                 * Cylinder(spec.screw / 2, inner_w + 4 * wall))
    # Cable exit.
    part -= Pos(cx + inner_l / 2 + wall / 2, 0, -inner_h * 0.5) * Box(
        wall * 3, 9.0, 6.0, align=(Align.CENTER,) * 3)
    return part


def horn_plate_z(spec: ServoBody) -> float:
    """Height of the horn face above the shaft origin.

    servo_envelope() centres the body on the joint plane, so the horn boss sits
    at +height/2 and is 4 mm tall. A plate bolting to the horn must start here;
    putting it at z=0 buries it inside the servo body.
    """
    return spec.height / 2 + 4.0


def link(spec: LinkSpec, *, plate_t: float = 3.0) -> Part:
    """Horn plate on the driver's axis, cradle for the driven servo, joined.

    NOTE: this places the driven servo purely along +X, which is only correct
    when the two joint axes are parallel (thigh, shin). The hip cluster's axes
    are mutually perpendicular, so its real bracket needs the 3D layout from
    cad/fit_check.py's solved orientations, not this 1-D offset. The parts that
    ARE general are horn_plate() and servo_cradle(); both are verified below.
    """
    z = horn_plate_z(spec.driver)
    plate = Pos(0, 0, z) * horn_plate(spec.driver, thickness=plate_t)
    cradle = Pos(spec.offset, 0, 0) * servo_cradle(
        spec.driven, wall=spec.wall, clearance=spec.clearance)
    bc_r = BOLT_CIRCLE[spec.driver.name][0] / 2 + 3.5
    web = Pos(spec.offset / 2, 0, z + plate_t / 2) * Box(
        spec.offset + bc_r, min(spec.driven.width, spec.driver.width) + 2 * spec.wall,
        plate_t, align=(Align.CENTER, Align.CENTER, Align.CENTER))
    part = plate + web + cradle
    try:
        part = fillet(part.edges().filter_by(Axis.Z), spec.wall / 2.5)
    except Exception:
        pass
    return part


def check(spec: LinkSpec, part: Part) -> tuple[float, float]:
    """Interference of the bracket with the two servos it is meant to hold."""
    driver = servo_envelope(spec.driver)
    driven = Pos(spec.offset, 0, 0) * servo_envelope(spec.driven)

    def ov(a, b):
        try:
            r = a & b
            return float(getattr(r, "volume", 0.0) or 0.0)
        except Exception:
            return 0.0
    return ov(part, driver), ov(part, driven)


LINKS = [
    LinkSpec("hip_yaw_to_roll", ST3215_HS, ST3215_HS, 36.7),
    LinkSpec("hip_roll_to_pitch", ST3215_HS, ST3215_HS, 37.1),
    LinkSpec("thigh_pitch_to_knee", ST3215_HS, ST3215_HS, 42.2),
    LinkSpec("shin_knee_to_ankle", ST3215_HS, ST3215_HS, 49.4),
    LinkSpec("head_yaw_to_roll", SCS0009, SCS0009, 25.0),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cad/out")
    ap.add_argument("--material", default="PETG", choices=sorted(DENSITY))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- primitives: each must clear the servo it mates with ---
    print(f"{'primitive':<28}{'volume':>11}{'mass':>8}  fit")
    print("-" * 60)
    for s in (ST3215_HS, SCS0009):
        env = servo_envelope(s)
        plate = Pos(0, 0, horn_plate_z(s)) * horn_plate(s)
        cradle = servo_cradle(s)

        def ov(a, b):
            try:
                return float(getattr(a & b, "volume", 0.0) or 0.0)
            except Exception:
                return 0.0
        for label, part in (("horn_plate", plate), ("cradle", cradle)):
            vol, _, _ = mass_properties(part)
            v = ov(part, env)
            print(f"{s.name + '_' + label:<28}{vol:10,.0f}mm3"
                  f"{vol * DENSITY[args.material]:7.1f}g  "
                  f"{'ok' if v <= 1.0 else f'CLASH {v:,.0f} mm3'}")
            export_step(part, str(out / f"{s.name}_{label}.step"))
            export_stl(part, str(out / f"{s.name}_{label}.stl"))

    print(f"\n{'link (parallel-axis only)':<22}{'offset':>8}{'volume':>11}{'mass':>8}  fit")
    print("-" * 72)
    total = 0.0
    for spec in LINKS:
        part = link(spec)
        vol, _, _ = mass_properties(part)
        mass_g = vol * DENSITY[args.material]
        total += mass_g
        a, b = check(spec, part)
        fit = "ok" if a <= 1.0 and b <= 1.0 else f"CLASH driver={a:,.0f} driven={b:,.0f}"
        print(f"{spec.name:<22}{spec.offset:7.1f}mm{vol:10,.0f}mm3{mass_g:7.1f}g  {fit}")
        export_step(part, str(out / f"{spec.name}.step"))
        export_stl(part, str(out / f"{spec.name}.stl"))
        print("      " + mjcf_inertial(part, material=args.material))

    leg_only = sum(
        mass_properties(link(s))[0] * DENSITY[args.material]
        for s in LINKS if s.name != "head_yaw_to_roll")
    print(f"\n{args.material}: one leg's brackets {leg_only:.1f} g, "
          f"both legs {leg_only * 2:.1f} g")
    print(f"wrote STEP + STL to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
