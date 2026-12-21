"""Deterministic evaluation of a walk checkpoint (or of zero actions) in the TRAINING
sim, for the stop rules of the pose-G walk (docs/walk_stop_rules.md).

Same task cfg, randomisation and pushes as training (play=False); the curricula are
evaluated at --iteration (CoM ranges), except the standing-env fraction, which is
the split being judged:

  --split standing   every env gets the exact-zero command (rel_standing_envs = 1)
  --split moving     no standing envs (rel_standing_envs = 0): the training command mix
                     (vx, vy, wz uniform in the task's ranges, 15 % turn-in-place)
  --split turning    every env turns on the spot (vx = vy = 0, |wz| in 40-100 % of its
                     range): the show's main move on a table
The head-look command (if the task has one) is sampled as in training at --iteration.

Metrics, over each env's FIRST episode from a common reset, capped at --steps:
  mean_first_episode_len, envs_fell (terminated before the cap, not by time-out),
  falls_all_episodes (every fall in the window, after automatic resets);
  standing: drift_mm (mean horizontal trunk travel per env over its first episode,
  fallen envs excluded), mean_speed (|v_xy|, m/s);
  moving: lin_err (mean |v_xy - cmd_xy|, m/s, body frame), yaw_err (rad/s), and the
  same for the zero-action robot is the "does nothing" line;
  turning: yaw_err as above, lin_err = how far it slides while turning (cmd 0);
  head_err: mean |head joint delta - head-look command| over the commanded dims, rad.

  uv run python scripts/eval_walk.py --zero --split standing --iteration 0 [--no-push]
  uv run python scripts/eval_walk.py --checkpoint logs/.../model_2000.pt --iteration 2000 --split moving
Prints one line 'EVAL {json}'.
"""

import argparse
import json
import time
from dataclasses import asdict, replace

import torch

TASK = "Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt"
NUM_STEPS_PER_ENV = 24


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default=TASK)
    p.add_argument("--iteration", type=int, required=True, help="curricula (CoM ranges) as at this iteration")
    p.add_argument("--checkpoint")
    p.add_argument("--zero", action="store_true", help="zero actions: the robot holds the default pose")
    p.add_argument("--split", choices=("standing", "moving", "turning"), required=True)
    p.add_argument("--no-push", action="store_true", help="no pushes (training pushes otherwise)")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    assert a.zero != bool(a.checkpoint), "give exactly one of --checkpoint / --zero"
    t0 = time.time()

    import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.envs
    if hasattr(cfg, "seed"):
        cfg.seed = a.seed
    cfg.curriculum.pop("standing_envs", None)
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = 1.0 if a.split == "standing" else 0.0
    if a.split == "turning":
        tw.rel_turn_in_place_envs = 1.0
    has_head = "head_look" in cfg.commands
    if a.no_push:
        cfg.events.pop("push_robot", None)
    agent_cfg = load_rl_cfg(a.task)
    env = ManagerBasedRlEnv(cfg, device=a.device)
    env.common_step_counter = a.iteration * NUM_STEPS_PER_ENV   # curricula at --iteration
    torch.manual_seed(a.seed)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if a.zero:
        policy = lambda obs: torch.zeros(venv.num_envs, venv.num_actions, device=a.device)  # noqa: E731
    else:
        runner = (load_runner_cls(a.task) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device=a.device)
        runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
        policy = runner.get_inference_policy(device=a.device)   # deterministic: the mean action
    venv.reset()
    obs = venv.get_observations()
    robot = env.scene["robot"]
    t1 = time.time()

    n = a.envs
    first = torch.full((n,), -1, dtype=torch.long, device=a.device)
    fell = torch.zeros(n, dtype=torch.bool, device=a.device)
    falls_all = 0
    start_xy = robot.data.root_link_pos_w[:, :2].clone()
    last_xy = start_xy.clone()
    lin_err = torch.zeros(n, device=a.device)
    yaw_err = torch.zeros(n, device=a.device)
    speed = torch.zeros(n, device=a.device)
    count = torch.zeros(n, device=a.device)
    head_err = torch.zeros(n, device=a.device)
    if has_head:
        import mjlab_microduck.tasks.microduck_velocity_nobatt_env_cfg as va
        hd = list(va.HEAD_LOOK_DIMS)
        hid = [robot.joint_names.index(nm) for nm in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        hid = [hid[i] for i in hd]
    with torch.inference_mode():
        for k in range(a.steps):
            cmd = env.command_manager.get_command("twist").clone()
            hcmd = env.command_manager.get_command("head_look")[:, hd].clone() if has_head else None
            obs, _, dones, extras = venv.step(policy(obs))
            alive = first < 0
            v = robot.data.root_link_lin_vel_b[:, :2]
            w = robot.data.root_link_ang_vel_b[:, 2]
            d = dones.bool()
            ok = alive & ~d   # judge the step only while the first episode runs and the env did not just reset
            lin_err += torch.where(ok, (v - cmd[:, :2]).norm(dim=1), 0.0)
            yaw_err += torch.where(ok, (w - cmd[:, 2]).abs(), 0.0)
            speed += torch.where(ok, v.norm(dim=1), 0.0)
            if has_head:
                q = robot.data.joint_pos[:, hid] - robot.data.default_joint_pos[:, hid]
                head_err += torch.where(ok, (q - hcmd).abs().mean(dim=1), 0.0)
            count += ok.float()
            last_xy[ok] = robot.data.root_link_pos_w[ok, :2]
            if d.any():
                to = extras.get("time_outs")
                to = to.bool() if to is not None else torch.zeros_like(d)
                falls_all += int((d & ~to).sum())
                new = d & alive
                first[new] = k + 1
                fell |= new & ~to
    first[first < 0] = a.steps
    c = count.clamp(min=1)
    stay = ~fell
    drift = (last_xy - start_xy).norm(dim=1)
    res = dict(task=a.task, iteration=a.iteration, split=a.split, push=not a.no_push,
               policy="zero actions" if a.zero else "deterministic " + a.checkpoint.split("/")[-1],
               envs=n, steps=a.steps, mean_first_episode_len=round(float(first.float().mean()), 1),
               envs_fell=int(fell.sum()), falls_all_episodes=falls_all,
               lin_err=round(float((lin_err / c).mean()), 4), yaw_err=round(float((yaw_err / c).mean()), 4),
               mean_speed=round(float((speed / c).mean()), 4),
               head_err=round(float((head_err / c).mean()), 4) if has_head else None,
               drift_mm=round(1000 * float(drift[stay].mean()), 1) if stay.any() else None,
               build_s=round(t1 - t0, 1), rollout_s=round(time.time() - t1, 1), device=a.device)
    print("EVAL " + json.dumps(res), flush=True)
    env.close()


if __name__ == "__main__":
    main()
