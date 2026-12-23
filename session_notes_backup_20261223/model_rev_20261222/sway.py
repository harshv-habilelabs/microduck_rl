"""simsine 'table' (squat / sway_lr / sway_fb at 0.5, 1 Hz; robot's Dec 20 probes) on any model dir.
usage: sway.py <robot_dir> <out>"""
import sys, json, os
D, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(__file__))
import simsine as ss
rr = ss.rr
rr.StandSim.__init__.__defaults__ = (D + "/scene_walk_backlash_nobatt.xml", "friend")
res = []
for kind, fs in (("squat", (0.5, 1.0, 2.0)), ("sway_lr", (0.5, 1.0)), ("sway_fb", (0.5, 1.0))):
    for f in fs:
        r = ss.run(kind, f); res.append(r); print("RES", json.dumps(r), flush=True)
json.dump(res, open(out, "w"), indent=1)
