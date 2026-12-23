"""sway_fb (ankles +-2.5 deg, the robot's Dec 20 probe) at one frequency on one model dir. usage: fbsweep.py <robot_dir> <f> [amp_scale]"""
import sys, json, os
D, f = sys.argv[1], float(sys.argv[2])
sys.path.insert(0, os.path.dirname(__file__))
import simsine as ss
ss.rr.StandSim.__init__.__defaults__ = (D + "/scene_walk_backlash_nobatt.xml", "friend")
r = ss.run("sway_fb", f, secs=5.0)
print("RES", json.dumps(dict(f=f, pitch=r["pitch_amp"], fell=r["fell"], ankle_gain=r["left_ankle"]["gain"])), flush=True)
