#!/usr/bin/env python
"""Retarget the Microduck MJCF from Dynamixel XL330 to the Waveshare/Feetech build.

Applies, to every robot_*.xml (and joints_properties.xml):

  1. ``chosen_actuator``        -> ST3215-HS gains / forcerange / armature
  2. ``chosen_actuator_small``  -> new class, SCS0009 values
  3. head_pitch / head_yaw / head_roll reassigned to the small class
  4. head_yaw range clipped to +/-145 deg (SCS0009 only travels 300 deg)
  5. body masses and inertias updated for the new servo masses

What this does NOT do, and cannot without the new CAD:
  * link lengths and joint origins (ST3215-HS is 45x25x35 mm vs XL330 20x34x26)
  * true inertia tensors (here: old tensor scaled by the mass ratio)
  * the ``*_servo_collision`` geoms on the allcollisions model (still XL330-sized)

Usage:
    uv run scripts/retarget_servos.py            # patch in place
    uv run scripts/retarget_servos.py --dry-run  # report only
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mjlab_microduck.robot.servo_specs import (  # noqa: E402
    BODY_SERVO_COUNT,
    SCS0009,
    SERVO_TRAVEL_CLIP_RAD,
    SMALL_JOINTS,
    ST3215_HS,
    XL330_M288T,
    mujoco_actuator_params,
)

ROBOT_DIR = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/microduck"
SMALL_CLASS = "chosen_actuator_small"

BIG = mujoco_actuator_params(ST3215_HS)
SMALL = mujoco_actuator_params(SCS0009)


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def patch_actuator_defaults(text: str) -> tuple[str, int]:
    """Rewrite the <default class="chosen_actuator"> block and append the small one."""
    pat = re.compile(
        r'(<default class="chosen_actuator">.*?)'
        r'(<joint damping=")[^"]*(" frictionloss=")[^"]*(" armature=")[^"]*(")'
        r'(.*?)'
        r'(<position kp=")[^"]*(" kv="0.0" forcerange=")[^"]*\s+[^"]*(")',
        re.DOTALL,
    )

    def repl(m: re.Match) -> str:
        fr = _fmt(BIG["forcerange"])
        return (
            f'{m.group(1)}{m.group(2)}{_fmt(BIG["damping"])}'
            f'{m.group(3)}{_fmt(BIG["frictionloss"])}'
            f'{m.group(4)}{_fmt(BIG["armature"])}{m.group(5)}'
            f'{m.group(6)}'
            f'{m.group(7)}{_fmt(BIG["kp"])}{m.group(8)}-{fr} {fr}{m.group(9)}'
        )

    text, n = pat.subn(repl, text, count=1)
    if n == 0:
        return text, 0

    # Append the SCS0009 class right after the (now patched) chosen_actuator block.
    anchor = re.search(r'<default class="chosen_actuator">.*?</default>\s*\n', text, re.DOTALL)
    if anchor and SMALL_CLASS not in text:
        indent = " " * 4
        fr = _fmt(SMALL["forcerange"])
        block = (
            f'{indent}<default class="{SMALL_CLASS}">\n'
            f'{indent}  <!-- Feetech SCS0009: head_pitch / head_yaw / head_roll.\n'
            f'{indent}       300 deg travel, 1024 steps, no bearing + POM horn.\n'
            f'{indent}       Gains ESTIMATED from datasheet torque; refit with BAM. -->\n'
            f'{indent}  <geom contype="0" conaffinity="0"/>\n'
            f'{indent}  <joint damping="{_fmt(SMALL["damping"])}" '
            f'frictionloss="{_fmt(SMALL["frictionloss"])}" '
            f'armature="{_fmt(SMALL["armature"])}"/>\n'
            f'{indent}  <position kp="{_fmt(SMALL["kp"])}" kv="0.0" '
            f'forcerange="-{fr} {fr}" ctrlrange="-10.0 10.0"/>\n'
            f'{indent}</default>\n'
        )
        text = text[: anchor.end()] + block + text[anchor.end():]
    return text, n


def reassign_head_joints(text: str) -> int:
    """Point the three head joints and their actuators at the small servo class."""
    n = 0
    for j in SMALL_JOINTS:
        # <joint ... name="head_x" ... class="chosen_actuator"/>
        text_new, k = re.subn(
            rf'(name="{j}" type="hinge"[^/]*?class=")chosen_actuator(")',
            rf'\1{SMALL_CLASS}\2', text)
        n += k
        text = text_new
        # <position class="chosen_actuator" name="head_x" .../>
        text_new, k = re.subn(
            rf'(<position class=")chosen_actuator(" name="{j}")',
            rf'\1{SMALL_CLASS}\2', text)
        n += k
        text = text_new
    return text, n


def clip_ranges(text: str) -> tuple[str, list[str]]:
    """Clip joint ranges that exceed the servo's mechanical travel."""
    notes = []
    for joint, lim in SERVO_TRAVEL_CLIP_RAD.items():
        pat = re.compile(rf'(name="{joint}" type="hinge" range=")([^"]+)(")')

        def repl(m: re.Match) -> str:
            lo, hi = (float(v) for v in m.group(2).split())
            nlo, nhi = max(lo, -lim), min(hi, lim)
            if (nlo, nhi) != (lo, hi):
                notes.append(
                    f"{joint}: {math.degrees(lo):.0f}..{math.degrees(hi):.0f} -> "
                    f"{math.degrees(nlo):.0f}..{math.degrees(nhi):.0f} deg")
            return f"{m.group(1)}{nlo:.10g} {nhi:.10g}{m.group(3)}"

        text = pat.sub(repl, text)
    return text, notes


def patch_masses(text: str) -> tuple[str, list[str]]:
    """Swap XL330 mass out of each servo-carrying body and the new servo in."""
    notes = []
    inertial_re = re.compile(
        r'<inertial pos="[^"]*" mass="([0-9.eE+-]+)" fullinertia="([^"]*)"')
    for body, (servo, count) in BODY_SERVO_COUNT.items():
        # Each of these bodies carried exactly one XL330 in the stock build.
        delta = servo.mass_kg * count - XL330_M288T.mass_kg
        open_tag = re.search(rf'<body name="{body}"[^>]*>', text)
        if open_tag is None:
            continue
        # The body's own <inertial> is the first one after its opening tag, and
        # always precedes any nested <body> (backlash models insert an extra
        # passive_*_backlash <joint> in between, hence the forward search).
        m = inertial_re.search(text, open_tag.end())
        nested = text.find("<body ", open_tag.end())
        if m is None or (nested != -1 and nested < m.start()):
            notes.append(f"!! {body}: inertial not matched")
            continue
        old = float(m.group(1))
        new = old + delta
        if new <= 0:
            raise SystemExit(f"{body}: mass would go non-positive ({new})")
        # Inertia scaled by the mass ratio -- APPROXIMATION. The real tensor
        # must come from onshape-to-robot on the new CAD.
        ratio = new / old
        inert = " ".join(f"{float(v) * ratio:.6g}" for v in m.group(2).split())
        notes.append(f"{body}: {old*1000:.1f} -> {new*1000:.1f} g ({servo.name} x{count})")
        text = (text[:m.start()]
                + f'<inertial pos="{text[m.start():m.end()].split(chr(34))[1]}" '
                  f'mass="{new:.6g}" fullinertia="{inert}"'
                + text[m.end():])
    return text, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = sorted(ROBOT_DIR.glob("robot_*.xml")) + [ROBOT_DIR / "joints_properties.xml"]
    for path in targets:
        if not path.exists():
            continue
        src = path.read_text()
        # Not idempotent: the mass patch SUBTRACTS the XL330 and ADDS the new
        # servo, so a second pass subtracts a servo that is no longer there and
        # dies with a confusing "mass would go non-positive". Refuse up front.
        # Regenerating from CAD produces fresh unpatched XML, which is the
        # intended way to re-run this.
        if SMALL_CLASS in src:
            raise SystemExit(
                f"{path.name} already carries '{SMALL_CLASS}' -- it has been "
                "retargeted. This script is single-pass: re-running it would "
                "subtract the XL330 masses a second time. Regenerate the MJCF "
                "from CAD (or `git checkout` these files) and run it on the "
                "stock export."
            )
        out, n_def = patch_actuator_defaults(src)
        out, n_head = reassign_head_joints(out)
        out, range_notes = clip_ranges(out)
        out, mass_notes = patch_masses(out)

        changed = out != src
        print(f"\n=== {path.name} ===")
        print(f"  actuator default block: {'patched' if n_def else 'not found'}")
        print(f"  head joint/actuator reassignments: {n_head}")
        for note in range_notes:
            print(f"  range clip: {note}")
        if mass_notes:
            print(f"  masses: {len(mass_notes)} bodies")
            for note in mass_notes:
                if note.startswith("!!"):
                    print(f"    {note}")
        if changed and not args.dry_run:
            path.write_text(out)
            print("  -> written")
        elif not changed:
            print("  -> no change")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
