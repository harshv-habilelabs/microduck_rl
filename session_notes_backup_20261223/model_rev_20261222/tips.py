"""Tip windows + still pose (+ roll per hip roll for friend) of one model dir in one pose, the gate's procedure.
usage: tips.py <checkout> <robot_dir> <pose friend|G> <out.json>"""
import sys, json, time
W, D, pose, out = sys.argv[1:5]
sys.path.insert(0, W + "/scripts")
import robot_regression as rr
t0 = time.time()
sim = rr.StandSim(scene=D + "/scene_walk_backlash_nobatt.xml", pose=pose)
res = dict(pose=pose, dir=D, tips=rr.tip_windows(sim), still=rr.still_pose(sim))
if pose == "friend":
    res["roll_per_hip_roll"] = rr.roll_per_hip_roll(sim)
res["secs"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float); print("DONE", out, res["secs"])
