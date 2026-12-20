"""What does each reward term of the phase-walk task pay, per second, to a given behaviour?

Runs behaviours inside the TRAINING env (CPU, 8 envs, no pushes) under fixed
forward commands and prints reward per second by term, speed, falls and lift.
A sanity check of the reward design, not proof that training will find the gait.

    uv run scripts/phase_walk_reward_table.py                       # scripted behaviours
    uv run scripts/phase_walk_reward_table.py --onnx name=path.onnx # + policies (51- or 53-input)

Behaviours:
  reference        the scripted gait the table was baked from (with its balance
                   feedback), on the env's phase clock, stride matched to the command
  hold HOME        zero action
  ref in place     the same gait with stride 0 (steps on the spot under a forward command)
  ref half lift    the same gait with 50 % of the foot lift
  ref low lift     the same gait with 25 % of the foot lift
  ref off-phase    the same gait a quarter cycle away from the env's clock
  table open-loop  the baked action table replayed with no feedback
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mjlab_microduck.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

from mjlab_microduck.phase_walk import reference as ref  # noqa: E402
from mjlab_microduck.phase_walk.scripted_gait import ScriptedGait, load_params  # noqa: E402
from mjlab_microduck.tasks import mdp as M  # noqa: E402

N = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt")
    ap.add_argument("--commands", default="0.1,0.2,0.25")
    ap.add_argument("--onnx", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--only", default="")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--json", help="also dump results here")
    ap.add_argument("--params", default="walk_E_bk", help="scripted gait parameter set (data/gait_params_<name>.json)")
    args = ap.parse_args()

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = N
    cfg.events.pop("push_robot", None)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset(seed=3)
    robot = env.scene["robot"]
    act_term = env.action_manager.get_term("joint_pos")
    names = list(act_term.target_names)
    canon = [n for n in robot.joint_names if not n.startswith("passive_")]
    assert names == canon and len(names) == 14, names
    home = robot.data.default_joint_pos[0, act_term.target_ids].numpy().astype(float)
    gait = ScriptedGait.from_model(home)
    P = load_params(args.params)
    table = ref.load_reference(cfg.rewards["imitation"].params.get("reference", "nobatt"))  # the task's own table
    strides = np.asarray(table.meta["stride_scales"], float)
    terms = list(env.reward_manager._term_names)
    tw = env.command_manager.get_term("twist")
    hp = env.command_manager.get_term("head_pose")
    lin_std = cfg.rewards["track_linear_velocity"].params["std"]

    def scripted(stride_of_cmd, lift=1.0, phase_shift=0.0):
        def f(k, obs, want):
            d = robot.data
            w, x, y, z = d.root_link_quat_w.numpy().T
            roll = np.arctan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
            pitch = -np.arcsin(np.clip(2 * (x * z - w * y), -1, 1))
            wv = d.root_link_ang_vel_b.numpy()
            ph = M.phase_walk_phase(env).numpy()
            t_ep = env.episode_length_buf.numpy() * env.step_dt  # the gait's 0.6 s start-up ramp
            p = dict(P)
            s = stride_of_cmd(float(want[0, 0]))
            p["S"], p["yaw"], p["h"] = P["S"] * s, P["yaw"] * s, P["h"] * lift
            out = np.zeros((N, 14), np.float32)
            for i in range(N):
                t, _ = gait.targets(p, float(t_ep[i]), (roll[i], pitch[i], wv[i, 0], wv[i, 1]), phase=float(ph[i]) + phase_shift)
                t[5:9] = home[5:9]
                out[i] = t - home
            return torch.from_numpy(out)
        return f

    match = lambda vx: float(np.interp(vx, table.speeds, strides))  # noqa: E731

    def open_loop(k, obs, want):
        return torch.from_numpy(table.full_action(want.numpy(), M.phase_walk_phase(env).numpy()))

    def policy(path):
        import onnxruntime as ort

        s = ort.InferenceSession(path)
        n_in = s.get_inputs()[0].shape[1]
        name = s.get_inputs()[0].name

        def f(k, obs, want):
            o = obs[:, :n_in].numpy().astype(np.float32)
            return torch.from_numpy(np.concatenate([s.run(None, {name: o[i:i + 1]})[0] for i in range(N)]))
        return f

    B = {
        "reference": scripted(match),
        "hold HOME": lambda k, obs, want: torch.zeros(N, 14),
        "ref in place": scripted(lambda vx: 0.0),
        "ref half lift": scripted(match, lift=0.5),
        "ref low lift": scripted(match, lift=0.25),
        "ref off-phase": scripted(match, phase_shift=0.25),
        "table open-loop": open_loop,
    }
    for spec in args.onnx:
        n, path = spec.split("=", 1)
        B[n] = policy(path)
    if args.only:
        B = {k: v for k, v in B.items() if k in args.only.split(",")}

    def get_obs(want):
        tw.vel_command_b[:] = want
        tw.is_standing_env[:] = False
        tw.time_left[:] = 1e6
        hp.command[:] = 0
        o = env.observation_manager.compute()["actor"].clone()
        return o

    def run(fn, cmd, T, warm=1.0):
        env.reset()
        want = torch.tensor(cmd, dtype=torch.float32).repeat(N, 1)
        R = torch.zeros(len(terms))
        n = falls = 0
        vx, H, stock, air = [], [], [], []
        obs = get_obs(want)
        for k in range(int(T * 50)):
            tw.vel_command_b[:] = want
            tw.is_standing_env[:] = False
            a = fn(k, obs, want)
            _, _, term, trunc, _ = env.step(a)
            falls += int(term.sum())
            v = robot.data.root_link_lin_vel_b
            if k >= int(warm * 50):
                R += env.reward_manager._step_reward.mean(0)
                n += 1
                vx.append(float(v[:, 0].mean()))
                H.append(env.scene["foot_height_scan"].data.heights.clone())
                air.append((env.scene["feet_ground_contact"].data.found == 0).float().mean(0))
                e = (want[:, :2] - v[:, :2]).square().sum(1) + v[:, 2].square()
                stock.append(float(torch.exp(-e / lin_std**2).mean()))
            obs = get_obs(want)
        H = torch.stack(H)
        return dict(rew={t: float(R[i] / n) for i, t in enumerate(terms)}, vx=float(np.mean(vx)), falls=falls,
                    lift_mm=float(1000 * torch.quantile(H.flatten(), 0.98)), air=float(torch.stack(air).mean()),
                    stock_lin=float(np.mean(stock)))

    w_lin = cfg.rewards["track_linear_velocity"].weight
    allres = {}
    for vx in [float(c) for c in args.commands.split(",")]:
        res = {n: run(f, (vx, 0.0, 0.0), args.seconds) for n, f in B.items()}
        allres[vx] = res
        print(f"\n=== command {vx} m/s forward: reward per second, mean of {N} envs, {args.seconds - 1:.0f} s after a 1 s warm-up")
        print(f"{'':26s}" + "".join(f"{n:>16s}" for n in res))
        for key, label in (("vx", "speed m/s"), ("falls", "falls"), ("lift_mm", "foot height p98 mm"), ("air", "foot airborne fraction")):
            print(f"{label:26s}" + "".join(f"{res[n][key]:16.3f}" for n in res))
        for t in terms:
            print(f"{t:26s}" + "".join(f"{res[n]['rew'][t]:16.3f}" for n in res))
        print(f"{'TOTAL':26s}" + "".join(f"{sum(res[n]['rew'].values()):16.3f}" for n in res))
        print(f"{'lin vel raw: this task':26s}" + "".join(f"{res[n]['rew']['track_linear_velocity'] / w_lin:16.3f}" for n in res))
        print(f"{'lin vel raw: mjlab stock':26s}" + "".join(f"{res[n]['stock_lin']:16.3f}" for n in res), flush=True)
    if args.json:
        json.dump(allres, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
