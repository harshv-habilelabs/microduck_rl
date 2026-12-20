"""Search the scripted gait's parameters for a walk the hardware can do.

The gait the phase-walk reference is baked from (phase_walk/scripted_gait.py) is
searched in the bake's own CPU deployment sim, under the SAME limits the
pre-training gate enforces (mjlab_microduck/pretrain_gate.py), so a result of
this search bakes into a table that passes the gate:

  - gait period = reference.GAIT_PERIOD_S (the search never touches cadence),
  - phase-averaged joint speed  <= SPEED_FRACTION of the servo's no-load speed,
  - phase-averaged target speed <= the servo's no-load speed,
  - every leg target and joint angle >= --margin-deg from its joint limit
    (the IK's knee cap is set to the same margin, so the gait cannot ask for more;
    the margin is stored in the parameter file and the bake reads it back).

Three stages, each one pool of the same evaluation (the leg has no ankle roll, so
weight moves from foot to foot by rocking over the sole edges: the result depends
on the sole geometry and must be re-run when the foot model changes):

  0. random stepping in place, no feedback: a wide random sample of sway, leg push,
            lift and timing. Lifting a foot without the matching weight shift falls in
            ~1.5 s and a CEM started at "stand still" stays there; this finds the first
            set that steps.
  A. CEM    stepping in place (stride 0): sway, lift, timing, balance feedback.
  B. CEM    walking: everything, scored at stride 0 / 0.5 / 1.

Score (per stride, 2 seeds): survival; how far each foot unloads in its swing
(continuous from standing = 0.5 to airborne = 1, so there is a slope before any
foot leaves the floor); foot lift once airborne; one swing per foot per cycle; no
flight phase; low tilt; no drift at stride 0, forward speed in proportion to the
stride otherwise.

    uv run python scripts/search_phase_gait.py --robot nobatt --out walk_slow_bk
    uv run python scripts/bake_phase_reference.py --robot nobatt --params walk_slow_bk
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
SEEDS = (1, 2)
RUN_S = 8.0
LIFT_CAP_MM = 10.0    # lift is rewarded up to here (the knee's headroom gives 5-10 mm)
V_TOP = 0.15          # m/s rewarded at full stride (0.5 s cycle x 37 mm steps)
# Search box overrides (the rest: scripted_gait.PARAMS). crouch < 0 = legs longer than
# HOME, i.e. a straighter knee: that is where the room for a foot lift is.
BOX = {"h": (0.002, 0.016), "crouch": (-0.004, 0.003), "S": (0.0, 0.07), "ds": (0.25, 0.5),
       "Ar": (0.0, 0.16), "splay": (-0.05, 0.08), "push": (0.0, 0.004), "sq": (0.3, 3.0),
       "eroll": (-0.12, 0.12), "lean": (-0.1, 0.1), "yaw": (-0.1, 0.1)}
ALWAYS_FIXED = ("f", "neck")
STAGE_A_FIXED = ("S", "push", "fp", "xph", "yaw")
FEEDBACK = ("kr", "krd", "kp", "kpd", "ka", "kad", "kl", "kld")

_W = {}


def _init(robot, period, margin_deg, scene, limit_margin_deg=10.5):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import phase_walk_rehearsal as rh
        from mjlab_microduck import pretrain_gate as pg
        from mjlab_microduck.phase_walk.scripted_gait import ScriptedGait
        from mjlab_microduck.robot import servo_specs

        if scene:
            rh.SCENES[robot] = scene
        sim = rh.Rehearsal(robot=robot)
    suffix = "_nobatt" if robot == "nobatt" else ""
    limits = pg.mjcf_joint_limits(pg._ROBOT_DIR / f"robot_walk{suffix}.xml")
    lim = np.array([limits[sim.names[i]] for i in LEGS])
    gait = ScriptedGait.from_model(sim.home, xml=rh.SCENES[robot], knee_margin=math.radians(margin_deg))
    vmax = servo_specs.ST3215_HS.max_speed_rad_s
    weight = float(sim.model.body_subtreemass[sim.trunk]) * 9.81
    _W.update(sim=sim, gait=gait, period=period, lim=lim, margin=math.radians(limit_margin_deg), weight=weight,
              v_joint=pg.SPEED_FRACTION * vmax, v_target=pg.TARGET_SPEED_FRACTION * vmax,
              ticks=int(round(period / 0.02)))
    assert abs(_W["ticks"] * 0.02 - period) < 1e-9, "period must be a whole number of 20 ms ticks"


def controller(gait, p, period):
    def f(k, sim):
        d = sim.data
        R = d.xmat[sim.trunk].reshape(3, 3)
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
        w = d.qvel[3:6]
        tgt, _ = gait.targets(p, k / 50, (roll, pitch, w[0], w[1]), phase=(k * 0.02 / period) % 1.0)
        tgt[5:9] = sim.home[5:9]
        return tgt

    return f


def gait_numbers(rec, n, weight, t0=100):
    """What the feet did, from one run that stayed up (ticks >= t0, whole cycles)."""
    k0 = t0 + (-t0) % n
    cyc = (len(rec["contact"]) - k0) // n
    sl = slice(k0, k0 + cyc * n)
    con = rec["contact"][sl].reshape(cyc, n, 2)
    load = rec["load"][sl].reshape(cyc, n, 2) / weight
    clear = rec["clear"][sl].reshape(cyc, n, 2) * 1000.0
    # 3-tick mean before the minimum: one tick of contact chatter is not unloading
    sm = (load + np.roll(load, 1, axis=1) + np.roll(load, -1, axis=1)) / 3.0
    unload = float(np.clip(1.0 - sm.min(axis=1), 0.0, 1.0).mean())      # 0.5 standing, 1 = each foot leaves the floor every cycle
    lift = float(np.median(clear.max(axis=1), axis=0).min())            # mm, the worse foot's median peak clearance per cycle
    flight = float((~con.any(axis=2)).mean())                           # share of time with both feet in the air
    air = (~con).mean(axis=(0, 1))                                      # share of time each foot is in the air
    return dict(unload=unload, lift=lift, flight=flight, air=[round(float(a), 2) for a in air],
                targets=rec["targets"][sl][:, LEGS].reshape(cyc, n, 10), joints=rec["joints"][sl][:, LEGS].reshape(cyc, n, 10))


def evaluate(job) -> dict:
    """Score one parameter set at the given strides. Returns the score and the numbers behind it."""
    params, strides = job
    sim, gait, period, n = _W["sim"], _W["gait"], _W["period"], _W["ticks"]
    score, falls, rows = 0.0, 0, []
    v_joint_peak = v_target_peak = 0.0
    margin_min = math.inf
    for stride in strides:
        p = dict(params)
        p["S"], p["yaw"] = params["S"] * stride, params["yaw"] * stride
        outs, nums = [], []
        for seed in SEEDS:
            out, rec = sim.run(controller(gait, p, period), T=RUN_S, seed=seed)
            outs.append(out)
            if out["fell"] is None:
                nums.append(gait_numbers(rec, n, _W["weight"]))
        f = sum(o["fell"] is not None for o in outs)
        falls += f
        # Time survived gives the search a slope while every sample still falls.
        score += -25.0 * f + 20.0 * float(np.mean([(o["fell"] or RUN_S) / RUN_S for o in outs]))
        row = dict(stride=stride, falls=f)
        if nums:
            tm = np.concatenate([x["targets"] for x in nums]).mean(0)  # phase-binned means, [ticks, 10]: what the bake writes
            jm = np.concatenate([x["joints"] for x in nums]).mean(0)
            v_target_peak = max(v_target_peak, float(np.abs(np.roll(tm, -1, 0) - np.roll(tm, 1, 0)).max() / 0.04))
            v_joint_peak = max(v_joint_peak, float(np.abs(np.roll(jm, -1, 0) - np.roll(jm, 1, 0)).max() / 0.04))
            # every tick of every run (what the kill criteria judge), plus the phase-binned targets (what the gate reads)
            both = np.concatenate([tm] + [x["joints"].reshape(-1, 10) for x in nums])
            margin_min = min(margin_min, float(min((both - _W["lim"][:, 0]).min(), (_W["lim"][:, 1] - both).min())))
            up = [o for o in outs if o["fell"] is None]
            vx = float(np.mean([o["v"][0] for o in up]))
            vy = float(np.mean([abs(o["v"][1]) for o in up]))
            wz = float(np.mean([abs(o["v"][2]) for o in up]))
            tilt = float(np.mean([o["tilt_deg"] for o in up]))
            sps = float(np.mean([o["steps_per_s"] for o in up]))
            unload = float(np.mean([x["unload"] for x in nums]))
            lift = float(np.mean([x["lift"] for x in nums]))
            flight = float(np.mean([x["flight"] for x in nums]))
            # Standing still must lose to stepping by more than a fall costs a stepping gait
            # now and then: the draft search (and this one's first run) learned to stand.
            score += 16.0 * (unload - 0.5) + 3.0 * min(max(lift, 0.0), LIFT_CAP_MM)
            score -= 4.0 * abs(sps - 2.0 / period) + 40.0 * flight + 0.3 * tilt + 10.0 * vy + 3.0 * wz
            score += -20.0 * abs(vx) if stride == 0.0 else 120.0 * min(vx, V_TOP * stride)
            row.update(vx=round(vx, 3), lift_mm=round(lift, 1), unload=round(unload, 2), steps_per_s=round(sps, 2),
                       tilt_deg=round(tilt, 1), flight=round(flight, 3), air=nums[0]["air"])
        rows.append(row)
    if not math.isfinite(margin_min):
        margin_min = 0.0
    # The gate's limits, with headroom so the baked table (finer bins) still passes.
    score -= 8.0 * max(0.0, v_joint_peak - 0.9 * _W["v_joint"])
    score -= 4.0 * max(0.0, v_target_peak - 0.9 * _W["v_target"])
    score -= 8.0 * max(0.0, math.degrees(_W["margin"] - margin_min))
    return dict(score=score, falls=falls, rows=rows, v_joint=round(v_joint_peak, 2), v_target=round(v_target_peak, 2),
                margin_deg=round(math.degrees(margin_min), 1))


def show(tag, r):
    def one(x):
        if "vx" not in x:
            return f"x{x['stride']}: fell {x['falls']}/{len(SEEDS)}"
        return (f"x{x['stride']}: {x['vx']} m/s lift {x['lift_mm']} mm unload {x['unload']} {x['steps_per_s']} st/s "
                f"tilt {x['tilt_deg']} falls {x['falls']}")

    print(f"{tag} score {r['score']:7.2f} falls {r['falls']} v_joint {r['v_joint']} v_target {r['v_target']} "
          f"margin {r['margin_deg']} | " + " | ".join(one(x) for x in r["rows"]), flush=True)


def cem(pool, mean, free, box, strides, pop, elite, iters, rng, tag, sd_frac=0.12):
    lo, hi = np.array([box[n][0] for n in free]), np.array([box[n][1] for n in free])
    mu = np.clip(np.array([mean[n] for n in free]), lo, hi)
    sd = sd_frac * (hi - lo)

    def as_params(x):
        p = dict(mean)
        p.update({n: float(v) for n, v in zip(free, x)})
        return p

    best = None
    if iters == 0:
        r = pool.map(evaluate, [(dict(mean), strides)])[0]
        show(f"{tag} (no search)", r)
        return dict(mean), r
    for it in range(iters):
        xs = np.clip(mu + sd * rng.standard_normal((pop, len(free))), lo, hi)
        xs[0] = mu
        if best is not None:
            xs[1] = best[0]
        res = pool.map(evaluate, [(as_params(x), strides) for x in xs])
        order = np.argsort([-r["score"] for r in res])
        el = xs[order[:elite]]
        # smoothed update: the sample spread must not collapse on one lucky survivor
        mu = 0.3 * mu + 0.7 * el.mean(0)
        sd = np.maximum(0.3 * sd + 0.7 * el.std(0), 0.015 * (hi - lo))
        top = res[order[0]]
        if best is None or top["score"] > best[1]["score"]:
            best = (xs[order[0]].copy(), top)
        show(f"{tag} it {it:2d}", top)
        if os.environ.get("SEARCH_CHECKPOINT"):  # the best so far, in case the run is stopped
            with open(os.environ["SEARCH_CHECKPOINT"], "w") as fh:
                json.dump(dict(stage=tag, it=it, params=as_params(best[0]), result=best[1]), fh, indent=1)
    return as_params(best[0]), best[1]


def main():
    from mjlab_microduck.phase_walk import reference as ref
    from mjlab_microduck.phase_walk.scripted_gait import DATA_DIR, NAMES, PARAMS

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="nobatt", choices=("nobatt", "battery"))
    ap.add_argument("--margin-deg", type=float, default=11.0, help="knee clearance the gait's own leg solver keeps")
    ap.add_argument("--limit-margin-deg", type=float, default=10.5, help="clearance from every leg joint limit, on every tick of every run")
    ap.add_argument("--init", help="start the walking stage from data/gait_params_<name>.json (skips the random and in-place stages)")
    ap.add_argument("--out", default="walk_slow_bk")
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elite", type=int, default=10)
    ap.add_argument("--random", type=int, default=384, help="stage-0 random samples")
    ap.add_argument("--iters-a", type=int, default=15)
    ap.add_argument("--iters-b", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", help="another scene XML of the same robot (e.g. a regenerated model in another checkout)")
    ap.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--period", type=float, help="EXPERIMENT ONLY: search at another gait period (the bake refuses "
                                                 "a gait whose period is not reference.GAIT_PERIOD_S)")
    a = ap.parse_args()
    period = a.period or ref.GAIT_PERIOD_S

    box = {n: (lo, hi) for n, lo, hi in PARAMS}
    box.update(BOX)
    mean = {n: 0.0 for n in NAMES}
    mean.update(f=1.0 / period, ds=0.38, sq=1.0, lp=1.0)
    rng = np.random.default_rng(a.seed)
    record = {}

    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.robot, period, a.margin_deg, a.scene, a.limit_margin_deg)) as pool:
        if a.init:
            mean = dict(mean, **json.loads((DATA_DIR / f"gait_params_{a.init}.json").read_text())["params"])
            mean["f"] = 1.0 / period
            record["init"] = a.init
        else:
            # Stage 0: random open-loop samples of the in-place parameters (no feedback, no stride).
            # This leg has no ankle roll: weight goes from foot to foot by rocking the whole robot
            # over the edges of its soles, driven by hip-roll sway (Ar, pr) and by pushing with one
            # leg (d, pd). A lift without the matching rock falls within ~1.5 s, and a CEM started
            # at "stand still" never leaves it; a wide random sample finds the first stepping set.
            free_0 = ("Ar", "pr", "sq", "h", "lp", "ds", "crouch", "d", "pd", "eroll", "splay")
            lo0, hi0 = np.array([box[n][0] for n in free_0]), np.array([box[n][1] for n in free_0])
            grid = [dict(mean, **{n: float(v) for n, v in zip(free_0, rng.uniform(lo0, hi0))}) for _ in range(a.random)]
            res = pool.map(evaluate, [(g, (0.0,)) for g in grid])
            i = int(np.argmax([r["score"] for r in res]))
            mean = grid[i]
            show("random", res[i])
            record["random"] = dict(samples=a.random, survived=sum(r["falls"] == 0 for r in res), result=res[i])
            print(f"random: {record['random']['survived']}/{a.random} samples stayed up; "
                  f"{sum(r['falls'] == 0 and r['rows'][0].get('lift_mm', 0) >= 2 for r in res)} of them lift >= 2 mm", flush=True)

            free_a = [n for n in NAMES if n not in ALWAYS_FIXED + STAGE_A_FIXED]
            mean, record["in_place"] = cem(pool, mean, free_a, box, (0.0,), a.pop, a.elite, a.iters_a, rng, "A")

            mean["S"] = 0.012  # start with 12 mm strides: the stage-A gait must survive the first walking samples

        free_b = [n for n in NAMES if n not in ALWAYS_FIXED]
        mean, record["walk"] = cem(pool, mean, free_b, box, (0.0, 0.5, 1.0), a.pop, a.elite, a.iters_b, rng, "B", sd_frac=0.08)

    out = DATA_DIR / f"gait_params_{a.out}.json"
    out.write_text(json.dumps({
        "provenance": f"scripts/search_phase_gait.py --robot {a.robot} --margin-deg {a.margin_deg} --pop {a.pop} --elite {a.elite} "
                      f"--limit-margin-deg {a.limit_margin_deg} --random {a.random} --iters-a {a.iters_a} --iters-b {a.iters_b} --seed {a.seed}"
                      + (f" --init {a.init}" if a.init else "")
                      + (f" --scene {a.scene}" if a.scene else "") + ". Grid + two-stage CEM in the bake's CPU deployment sim "
                      "under the pre-training gate's limits (joint speed, target speed, joint-limit margin); f = 1/period, neck 0.",
        "period_s": period, "knee_margin_deg": a.margin_deg, "params": mean, "search_record": record}, indent=1))
    print("wrote", out)
    show("final", record["walk"])


if __name__ == "__main__":
    main()
