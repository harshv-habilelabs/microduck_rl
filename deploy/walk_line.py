"""walk_line.py FULL.csv PART : one line about the walk that just ended, from its own log. Runs beside the motion program on another core and only reads.
There is NO measured distance in it: the IMU failed the known-answer checks (27 Dec: 100 to 900 mm wrong), so the tape is read by the user.
No distance is worked out from the joint angles either: on 27 Dec it was wrong."""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def heading_rate(gx, gy, gz, wy, wz):          # the same as play.heading_rate, + = to its left
    roll = np.arctan2(-gy, -gz)
    return np.degrees((wy * np.sin(roll) + wz * np.cos(roll)) / np.maximum(0.1, np.sqrt(np.maximum(0.0, 1 - gx ** 2))))


def work(path, part, tail=3_000_000):
    with open(path, "rb") as f:
        head = f.readline().decode().strip().split(",")
        f.seek(0, 2)
        n = f.tell()
        f.seek(max(len(",".join(head)) + 1, n - tail))
        L = f.read().decode("utf-8", "replace").split("\n")
    R = [x.strip().split(",") for x in L]
    R = [x for x in R if len(x) == len(head) and re.match(rf"play stomp {part} T", x[2])]
    if len(R) < 200:
        return None
    num = lambda s: float(s) if s else math.nan  # noqa: E731
    F = lambda c: np.array([num(x[head.index(c)]) for x in R])  # noqa: E731
    T = float(re.search(r" T([\d.]+)", R[0][2]).group(1))
    t = F("t_read")
    t -= t[0]
    gx, gy, gz = F("g_body_x"), F("g_body_y"), F("g_body_z")
    pitch, roll = np.degrees(np.arctan2(gx, -gz)), np.degrees(np.arctan2(-gy, -gz))
    c = json.load(open(os.path.join(HERE, "policy_constants_onerobot53_G.json")))
    from play import Gait
    names = c["joint_names"]
    g = Gait(c, np.array(c["home_rad"], float), names)

    def foot(kind, side, sgn):                 # mm, ankle forward of the hip
        _, _, hp, kn, _ = g.ix[side]
        a = sgn * (np.radians(F(f"{kind}_{side}_hip_pitch")) - g.home[hp])
        b = a - sgn * (np.radians(F(f"{kind}_{side}_knee")) - g.home[kn])
        return 1000 * (g.l1 * np.sin(g.p10 - a) + g.l2 * np.sin(g.p20 - b))
    ramp = 3 * T
    mid = (t > ramp) & (t < t[-1] - ramp)
    xl, xr = foot("q", "left", 1.0), foot("q", "right", -1.0)
    cl, cr = foot("cmd", "left", 1.0), foot("cmd", "right", -1.0)
    ok = np.isfinite(xl) & np.isfinite(xr)
    xl, xr = np.interp(t, t[ok], xl[ok]), np.interp(t, t[ok], xr[ok])
    k3 = lambda v: np.convolve(np.nan_to_num(np.abs(v)), np.ones(3) / 3, "same")  # noqa: E731
    kl, kr = k3(F("load_left_knee")), k3(F("load_right_knee"))
    loads = max(np.nanmax(kl), np.nanmax(kr)) > 0          # none in the sim
    legs = [n for n in names if n.split("_", 1)[-1] in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    dt = np.gradient(t)
    v = {n: np.nanmax(np.abs(np.gradient(F("q_" + n)) / dt)) for n in legs}
    m = max(v, key=v.get)
    cyc = [(t >= i * T) & (t < (i + 1) * T) for i in range(3, int(t[-1] / T) - 3)]
    pp = lambda a: float(np.median([np.ptp(a[q]) for q in cyc]))  # noqa: E731
    return dict(stride_real=round(float(np.nanpercentile((xl - xr)[mid], 99) - np.nanpercentile((xl - xr)[mid], 1)) / 2, 1),
                stride_asked=round(float(np.nanpercentile((cl - cr)[mid], 99) - np.nanpercentile((cl - cr)[mid], 1)) / 2, 1),
                heading=round(float(np.nansum(heading_rate(gx, gy, gz, -F("gyr_y"), F("gyr_z")) * dt)), 1),
                roll=round(pp(roll), 1), pitch=round(pp(pitch), 1), pitch_mean=round(float(np.nanmean(pitch[mid])), 1),
                lighter=round(100 * float(np.median(np.minimum(kl, kr)[mid] / np.maximum(1e-6, np.maximum(kl, kr)[mid])))) if loads else None, speed=round(float(v[m])), joint=m.replace("_", " "))


def text(d):
    if not d:
        return "  (no numbers: the walk was too short)"
    a = f"lighter foot carries {d['lighter']} % of the other (knee load)" if d["lighter"] is not None else "no load readings"
    return (f"  heading {d['heading']:+.0f} deg | sway {d['roll']:.0f}, front-back {d['pitch']:.0f} deg | {a}\n"
            f"  step {d['stride_real']:.0f} of {d['stride_asked']:.0f} mm | fastest joint {d['speed']} deg/s | distance: the tape")


if __name__ == "__main__":
    print(json.dumps(work(sys.argv[1], int(sys.argv[2]))))
