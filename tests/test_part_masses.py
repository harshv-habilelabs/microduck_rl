"""The printed-part masses come from ONE table, cad/part_masses.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))
import build_mjcf as bm  # noqa: E402

TABLE = ROOT / "cad" / "part_masses.json"


def test_training_model_uses_the_calibrated_estimate():
    t = json.loads(TABLE.read_text())
    assert t["use"] == "model" and t["calibrate"] is True
    assert bm.MEASURED_G == {} and bm.MASS_CALIBRATION is not None


def test_every_row_has_its_sources():
    t = json.loads(TABLE.read_text())
    for name, r in t["parts"].items():
        assert r["body"] and r["shell_infill_estimate_g"] > 0 and r["model_g"] > 0, name
        if r.get("cad_friend_g") is not None:
            assert "CAD friend, approx, 2026-12-21" in r["cad_friend_source"], name


def test_friend_column_drops_in_as_given(tmp_path):
    t = json.loads(TABLE.read_text())
    t["use"] = "cad_friend_g"
    p = tmp_path / "t.json"
    p.write_text(json.dumps(t))
    _, g = bm.load_part_masses(p)
    assert g["Head Cover"] == 51.0 and g["Foot_Left"] == 32.5
    assert "Body_Base_Plate" not in g          # no friend weight: keeps the shell/infill model
    assert bm.cal_group("jaw_soft", "printed", "Head Cover") == "head"   # only the table in use fixes a part
