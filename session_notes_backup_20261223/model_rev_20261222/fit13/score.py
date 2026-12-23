"""score.py <dir>...: the 13 points (12 tips + neck tip) vs the robot, RMS, widths."""
import json, sys, math
FACTS = "src/mjlab_microduck/robot/robot_facts_nobatt.json"
f = json.load(open(FACTS))
ROB = {"friend": f["tip_windows_deg"]["value"], "G": f["tip_windows_deg_G"]["value"]}
NECK_ROBOT = -47.0      # char_20261222_105206 (chief: tipped at -47 rel. G, held at -46)
def load(dd):
    v, w = {}, {}
    for p in ("friend", "G"):
        r = json.load(open(f"{dd}/{p}.json"))
        for k, t in r["tips"].items():
            for s in ("back", "forward"):
                v[f"{p} {k} {s}"] = (t[s], ROB[p][k][s])
            w[f"{p} {k}"] = (None if None in (t["back"], t["forward"]) else t["back"] - t["forward"],
                              ROB[p][k]["back"] - ROB[p][k]["forward"])
    n = json.load(open(f"{dd}/neck.json"))
    v["neck tip"] = (n["neck_tip"] if n["neck_tip"] is not None else -80.0, NECK_ROBOT)
    return v, w, n
def score(dd, neck_w=1.0):
    v, w, n = load(dd)
    e = [(s - r) * (neck_w if k == "neck tip" else 1.0) for k, (s, r) in v.items() if s is not None]
    e12 = [(s - r) for k, (s, r) in v.items() if k != "neck tip" and s is not None]
    return dict(rms13=math.sqrt(sum(x * x for x in e) / len(e)), rms12=math.sqrt(sum(x * x for x in e12) / len(e12)),
                n_none=sum(1 for s, _ in v.values() if s is None), neck=v["neck tip"][0], neck_raw=n["neck_tip"],
                widths={k: a for k, (a, b) in w.items()}, still_G=n["still"]["pitch_deg"], vals=v)
if __name__ == "__main__":
    for dd in sys.argv[1:]:
        s = score(dd)
        print(dd.split("/")[-1], f"rms13 {s['rms13']:.2f} rms12 {s['rms12']:.2f} none {s['n_none']} neck {s['neck_raw']} stillG {s['still_G']:.2f} widths", s["widths"])
