import sys; sys.path.insert(0, "/private/tmp/claude-501/s/137930389786/scratchpad/servo")
import recipe as rc, lf
S0 = lf.SHIPPED; s = rc.R / S0["R"]; kt = S0["kt"]
LF = [k for k in S0 if k.startswith("load_friction")]
def p_for(c):
    # free air: every servo torque per duty is 1/s of the shipped model's, so the shipped air motion is kept when the
    # inertia and damping the motor drives are 1/s too: armature / s, total damping (kt^2/R + b) / s
    return dict(R=rc.R, armature=S0["armature"] / s, friction_base=S0["friction_base"] / s,
                friction_viscous=(S0["friction_viscous"] + kt ** 2 / S0["R"]) / s - kt ** 2 / rc.R) | {k: S0[k] * c for k in LF}
if __name__ == "__main__":
    for c in [float(x) for x in sys.argv[1:]]:
        p = p_for(c); r = rc.knee_ratio(p, 337)
        print(f"load x{c:.2f} visc {p['friction_viscous']:.4f} arm {p['armature']:.5f} fb {p['friction_base']:.4f}: robot G {r['r'][0]:+.0f} F {r['r'][1]:+.0f} F/G {r['r'][1]/r['r'][0]:.2f} | sim G {r['s'][0]:+.0f} F {r['s'][1]:+.0f} F/G {r['s'][1]/r['s'][0]:.2f} | air train {lf.air(p)[0]['train']:.3f}", flush=True)
