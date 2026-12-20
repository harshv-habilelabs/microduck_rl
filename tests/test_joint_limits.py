"""Motors-off limit test: angle conversion, wrap, and that it writes nothing but torque-off."""
import importlib.util, io, json, math, sys, types
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
spec = importlib.util.spec_from_file_location("joint_limits", DEPLOY / "joint_limits.py")
jl = importlib.util.module_from_spec(spec); spec.loader.exec_module(jl)


def test_conversion_matches_harness_formula_and_unwraps():
    t = jl.Tracker({"k": {"sign": -1, "zero_steps": 4000}})
    t.update({"k": 4000}); t.update({"k": 4090}); t.update({"k": 50})   # crosses 4095 -> 0
    step = 360 / 4096
    assert math.isclose(t.lo["k"], -146 * step) and math.isclose(t.hi["k"], 0.0)
    t.update({"k": None})                                                 # dropped reply ignored
    assert math.isclose(t.now["k"], -146 * step)


def test_only_writes_torque_off(tmp_path, monkeypatch):
    names = jl.ORDER
    rm = {"ports": {"st": "x"}, "joints": [{"name": n, "id": i + 1, "servo": "st3215", "sign": 1, "zero_steps": 2048} for i, n in enumerate(names)]}
    pc = {"joint_names": names, "joint_range_rad": [[-1.0, 1.0]] * len(names)}
    d = tmp_path / "h"; d.mkdir()
    (d / "robot_map.json").write_text(json.dumps(rm)); (d / "policy_constants.json").write_text(json.dumps(pc))
    writes, regs = [], {}

    class Fake:
        def __init__(self, port): self.ser = types.SimpleNamespace(flush=None)
        def write(self, i, addr, data): writes.append((i, addr, data)); regs[(i, addr)] = data
        def read(self, i, addr, n): return regs.get((i, addr), [1])
        def sync_read_positions(self, ids): return {i: 2048 + 10 * i for i in ids}
        def sync_move(self, *a, **k): raise AssertionError("must not command motion")
    (d / "st3215.py").write_text("")
    monkeypatch.setitem(sys.modules, "st3215", types.SimpleNamespace(ST3215=Fake))
    monkeypatch.setattr(jl, "D", str(d) + "/")
    monkeypatch.setattr(jl.select, "select", lambda r, w, x, t: (r, [], []))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n" * 20))
    monkeypatch.setattr("builtins.input", lambda *a: "")
    assert jl.main(["--only", "left_knee,right_knee"]) == 0
    assert writes and all(a == jl.TORQUE_ENABLE and v == [0] for _, a, v in writes)
    out = json.loads(next(tmp_path.glob("joint_limits_*.json")).read_text())["joint_limits_deg"]
    assert set(out) == {"left_knee", "right_knee"}
