"""The printed-part masses come from ONE table, cad/part_masses.json, with no uniform factor."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))
import build_mjcf as bm  # noqa: E402

TABLE = ROOT / "cad" / "part_masses.json"


def test_no_uniform_factor_and_the_servo_listing():
    assert not hasattr(bm, "MASS_CALIBRATION") and not hasattr(bm, "BATTERY_G")
    assert bm.ST3215_G == 55.0 and bm.NOBATT_TOTAL_G == 1120.0
    assert bm.SLICER_TO_SCALE == pytest.approx(36.0 / 46.0)
    assert bm.HEAD_PAST_NECK_G == 210.0


def test_slicer_grams_scaled_by_the_weighed_part():
    t, g, ratio = bm.load_part_masses(TABLE)
    assert g["Head Cover"] == 36.0                                   # weighed: used as is
    assert g["Foot_Left"] == pytest.approx(32.5 * 36 / 46)           # the middle of the friend's 27-38 g
    assert "Body_Base_Plate" not in g                                # not sliced: own estimate on the same footing
    assert ratio == pytest.approx(0.8208, abs=1e-4) == bm.SHELL_PER_SLICER


def test_every_row_has_its_sources():
    t = json.loads(TABLE.read_text())
    for name, r in t["parts"].items():
        assert r["body"] and r["shell_infill_estimate_g"] > 0, name
        if r.get("slicer_g") is not None:
            assert "CAD friend, approx, 2026-12-21" in r["slicer_source"], name
        if r.get("weighed_g") is not None:
            assert "weighed" in r["weighed_source"], name


def test_one_fastener_line_closes_the_weighed_total():
    z = (0.0, 0.0)
    raw = {"trunk_base": [("a", "servo", 500.0, *z), ("b", "printed", 400.0, *z)],
           "leg": [("c", "servo", 100.0, *z)], "jaw_soft": [("d", "servo", 50.0, *z)]}   # the head's servo carries none
    r = bm.fastener_line(raw)
    assert r["fasteners_horns_leg_wiring_g"] == 70.0 and r["carriers"] == 2 and r["per_st3215_g"] == 35.0
    raw["trunk_base"][1] = ("b", "printed", 600.0, *z)                                    # overshoot: reported, nothing scaled
    r = bm.fastener_line(raw)
    assert r["overshoot_g"] == 130.0 and r["fasteners_horns_leg_wiring_g"] == 0 and r["per_st3215_g"] == 0
