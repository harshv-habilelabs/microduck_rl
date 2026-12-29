"""The gate table: robot logs replayed in the sim (scripts/replay_log.py), robot number against sim number.

    python scripts/replay_gates.py --logs <folder with robot_logs> --walks <good_walk logs> --turn <good_turn folder> [--mods '{}'] [--out gates.json]

Limits were fixed on 2026-12-29 BEFORE the first run of this table (EXPLORATION until the owner agrees them):
  still pitch / roll      |sim - robot| <= 1.5 deg          (the repo's regression tolerance)
  joint tracking          leg RMS <= 1.5 deg                 (the motor audit's limit)
  duty                    RMS error / RMS <= 0.15            (the motor audit's limit)
  roll swing              within 15 % of the robot
  fore-aft swing          |sim - robot| <= 1.0 deg peak to peak
  lean timing             |sim - robot| <= 0.05 cycle (1.5 ticks at 0.6 s)
  yaw over a gait         same sign when the robot turns more than 5 deg, and within max(5 deg, 50 %)
  decay                   roll-rate RMS 0.2-1.2 s after the gait within 30 % or 0.5 deg/s
  late stride             roll(walk 3) - roll(walk 1) and phase(walk 3) - phase(walk 1): same sign, within 1.5 deg / 0.05 cycle
  no fall                 the sim does not fall where the robot did not
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_log as rl

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True); ap.add_argument("--walks", required=True); ap.add_argument("--turn", required=True)
ap.add_argument("--mods", default="{}"); ap.add_argument("--out"); ap.add_argument("--only", default="")
a = ap.parse_args()
SEGS = [("rock A (25 Dec, in place)", f"{a.logs}/play_20261225_165311_full.csv", "play stomp 1 T"),
        ("rock B (25 Dec, in place)", f"{a.logs}/play_20261225_165311_full.csv", "play stomp 3 T"),
        ("walk 1", f"{a.walks}/play_20261227_075704_full.csv", "play stomp 1 T"),
        ("walk 2", f"{a.walks}/play_20261227_075704_full.csv", "play stomp 2 T"),
        ("walk 3", f"{a.walks}/play_20261227_075704_full.csv", "play stomp 3 T"),
        ("walk 3 again", f"{a.walks}/play_20261227_080020_full.csv", "play stomp 4 T"),
        ("turn piece 2", f"{a.turn}/play_20261226_092426_full.csv", "play stomp 2 T"),
        ("turn piece 5", f"{a.turn}/play_20261226_092426_full.csv", "play stomp 5 T")]
mods, res, rows = json.loads(a.mods), {}, []


def row(gate, rob, sim, ok):
    rows.append((gate, rob, sim, "pass" if ok else "FAIL"))
    print(f"{gate:38s} {rob!s:>14s} {sim!s:>14s}  {'pass' if ok else 'FAIL'}", flush=True)


for name, path, label in SEGS:
    if a.only and a.only not in name:
        continue
    L = rl.load_rows(path, label, 80, 70)
    C = rl.compare(L, rl.replay(L, mods))
    res[name] = C
    r, m = C["robot"], C["sim"]
    row(f"{name}: no fall", "stands", "stands" if C["fell_at_row"] is None else f"falls row {C['fell_at_row']}", C["fell_at_row"] is None)
    rp, sp = C["still_robot_pitch_roll"], C["still_sim_pitch_roll"]
    row(f"{name}: still pitch deg", round(rp[0], 2), round(sp[0], 2), abs(rp[0] - sp[0]) <= 1.5)
    row(f"{name}: still roll deg", round(rp[1], 2), round(sp[1], 2), abs(rp[1] - sp[1]) <= 1.5)
    row(f"{name}: joint tracking RMS deg", "-", round(C["pos_rms_legs"], 2), C["pos_rms_legs"] <= 1.5)
    row(f"{name}: duty error / duty RMS", "-", round(C["duty_err_frac"], 2), C["duty_err_frac"] <= 0.15)
    if m is None:
        for g in ("roll swing", "fore-aft swing", "lean timing", "yaw", "decay"):
            row(f"{name}: {g}", "-", "fell", False)
        continue
    row(f"{name}: roll swing deg pp", round(r["roll_pp"], 2), round(m["roll_pp"], 2), abs(m["roll_pp"] - r["roll_pp"]) <= 0.15 * r["roll_pp"])
    row(f"{name}: fore-aft swing deg pp", round(r["pitch_pp"], 2), round(m["pitch_pp"], 2), abs(m["pitch_pp"] - r["pitch_pp"]) <= 1.0)
    dph = (m["roll_phase"] - r["roll_phase"] + 0.5) % 1.0 - 0.5
    row(f"{name}: lean timing, cycle", round(r["roll_phase"], 3), round(m["roll_phase"], 3), abs(dph) <= 0.05)
    ok = abs(m["yaw_deg"] - r["yaw_deg"]) <= max(5.0, 0.5 * abs(r["yaw_deg"])) and (abs(r["yaw_deg"]) <= 5 or m["yaw_deg"] * r["yaw_deg"] > 0)
    row(f"{name}: yaw over the gait deg", round(r["yaw_deg"], 1), round(m["yaw_deg"], 1), ok)
    row(f"{name}: decay roll rate deg/s", round(r["decay_rms"], 2), round(m["decay_rms"], 2), abs(m["decay_rms"] - r["decay_rms"]) <= max(0.5, 0.3 * r["decay_rms"]))
if "walk 1" in res and "walk 3" in res and res["walk 1"]["sim"] and res["walk 3"]["sim"]:
    r1, r3, m1, m3 = res["walk 1"]["robot"], res["walk 3"]["robot"], res["walk 1"]["sim"], res["walk 3"]["sim"]
    dr, dm = r3["roll_pp"] - r1["roll_pp"], m3["roll_pp"] - m1["roll_pp"]
    row("late stride: roll swing change deg", round(dr, 2), round(dm, 2), dr * dm > 0 and abs(dr - dm) <= 1.5)
    pr, pm = ((r3["roll_phase"] - r1["roll_phase"] + .5) % 1 - .5), ((m3["roll_phase"] - m1["roll_phase"] + .5) % 1 - .5)
    row("late stride: lean timing change, cycle", round(pr, 3), round(pm, 3), pr * pm > 0 and abs(pr - pm) <= 0.05)
n = sum(r[3] == "pass" for r in rows)
print(f"\n{n} of {len(rows)} rows pass   mods={mods}")
if a.out:
    json.dump(dict(mods=mods, rows=rows, detail=res), open(a.out, "w"), indent=1, default=float)
