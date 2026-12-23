"""The chief's rule set: R from 337 counts/N.m, lost back-EMF damping into viscous, armature kept; load-friction
(external + its stribeck partner) scaled by c so the sim's knee friction/gravity on the squat = the robot's."""
import sys, json, numpy as np; sys.path.insert(0, "/private/tmp/claude-501/s/137930389786/scratchpad/servo")
import lf
S0 = lf.SHIPPED; kt = S0["kt"]
R = lf.R_for(337.0)
base = dict(R=R, friction_viscous=S0["friction_viscous"] + kt ** 2 / S0["R"] - kt ** 2 / R)
def with_c(c):
    return base | dict(load_friction_external=S0["load_friction_external"] * c,
                       load_friction_external_stribeck=S0["load_friction_external_stribeck"] * c)
def knee_ratio(p, K):
    """pass mean (G) and half difference (F) of the mirrored knee pair, lean 0, counts -> ratio, robot and sim"""
    rows, out = lf.replay_table(p); B = [b for b in lf.pair_bins(lf.squat_bins(rows, out)) if b["joint"] == "knee" and b["lean"] == 0]
    r = {}
    for who in ("r", "s"):
        up = np.mean([b[who + "d"] for b in B if b["pas"] == "up"]); dn = np.mean([b[who + "d"] for b in B if b["pas"] == "down"])
        r[who] = ((up + dn) / 2, (up - dn) / 2)
    return r
if __name__ == "__main__":
    print("R", R, "viscous", base["friction_viscous"])
    for c in [float(x) for x in sys.argv[1:]]:
        r = knee_ratio(with_c(c), 337)
        print(f"c {c:.2f}: robot G {r['r'][0]:+.0f} F {r['r'][1]:+.0f} F/G {r['r'][1]/r['r'][0]:.2f} | sim G {r['s'][0]:+.0f} F {r['s'][1]:+.0f} F/G {r['s'][1]/r['s'][0]:.2f}", flush=True)
