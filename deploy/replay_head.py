import json, sys, math, numpy as np
sys.path.insert(0, sys.argv[2])
import show
L = [json.loads(l) for l in open(sys.argv[1])]
cm = [m for m in L if m["dir"] == "cmd"]
t0, t1 = cm[0]["wall"], cm[-1]["wall"]
dt = 0.02
ts = np.arange(t0, t1, dt)
k = 0; tgt = []
for t in ts:
    while k + 1 < len(cm) and cm[k + 1]["wall"] <= t: k += 1
    m = cm[k]
    tgt.append([m.get("head_yaw", 0.0), m.get("head_pitch", 0.0)] if m["mode"] == "look" else [0.0, 0.0])
tgt = np.clip(np.array(tgt), [-0.8, -0.35], [0.8, 0.5])
def stats(x, name):
    v = np.diff(x, axis=0) / dt; a = np.diff(v, axis=0) / dt
    moves = int(np.sum(np.any(np.abs(v) > 0.05, axis=1)[1:] & ~np.any(np.abs(v) > 0.05, axis=1)[:-1]))
    print(f"{name:28s} max jump/tick {math.degrees(np.abs(np.diff(x,axis=0)).max()):5.2f} deg | peak speed {np.abs(v).max():4.2f} rad/s | "
          f"peak accel {np.abs(a).max():6.1f} rad/s^2 | max speed change/tick {np.abs(np.diff(v,axis=0)).max():4.2f} rad/s | "
          f"moving {100*np.mean(np.any(np.abs(v)>0.02,axis=1)):4.1f}% of time, starts {moves}")
stats(tgt, "raw targets (brain, 15 Hz)")
x = np.zeros(2); out = []
for g in tgt:
    x = x + np.clip(g - x, -2.0 * dt, 2.0 * dt); out.append(x.copy())
stats(np.array(out), "OLD: slew 2 rad/s only")
f = show.HeadFilter([0, 0], dt); out = []
for g in tgt:
    f.set_goal(g); out.append(f.step().copy())
out = np.array(out)
stats(out, "NEW: deadband+2nd order")
print("NEW tracking error vs target: median %.1f deg, p90 %.1f deg" % tuple(math.degrees(v) for v in np.percentile(np.abs(out - tgt).max(axis=1), [50, 90])))
