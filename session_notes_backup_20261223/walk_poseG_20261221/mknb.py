"""Writes notebooks/microduck_train_walk_poseG.ipynb from notebooks/microduck_train_nobatt_walk.ipynb.
usage: python mknb.py <repo> <commit-or-PENDING>"""
import json, sys, copy
repo, commit = sys.argv[1], sys.argv[2]
src = json.load(open(f"{repo}/notebooks/microduck_train_nobatt_walk.ipynb"))
C = src["cells"]
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
cells = []
cells.append(md("""
# Microduck: the WALK in pose G (the original's recipe), free GPU: Kaggle or Colab

Trains `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt` at a PINNED commit of the `one-robot` branch:
- the original Microduck's reference-free velocity recipe;
- default pose = pose G (the robot's `deploy/pose_G.json`);
- standing = walking at zero speed (25 % zero-command envs, exact-zero commands, pushes);
- a turn-in-place bucket;
- the head-look command (neck pitch, head pitch, head yaw: 54-D observation);
- elliptic contact.

The run stops itself when a checkpoint misses a stop line (`docs/walk_stop_rules.md`):
- first the notebook measures the zero-action robot on this GPU (the baselines the lines are fractions of);
- then it evaluates checkpoints at 1000, 1500, 2000, 3000, 4000 and 5000 deterministically while training continues.

**Before you run anything**

| | Kaggle (recommended) | Google Colab |
|---|---|---|
| GPU | Settings → Accelerator → **GPU T4 x2** | Runtime → Change runtime type → **T4 GPU** |
| Internet | Settings → **Internet: On** | on by default |
| W&B key | Add-ons → Secrets → `WANDB_API_KEY` | Secrets panel → `WANDB_API_KEY`, enable notebook access |
| Long runs | **Save Version → Save & Run All (Commit)**, up to 12 h | keep the tab open |

Only edit the **Settings** cell. Gate and smoke test first; if either fails, stop there.
"""))
cells.append(C[1])
cells.append(code(f'''
import time
T_START     = time.time()   # Kaggle's 12 h limit counts from here
TIME_BUDGET_H = 10.5     # training + evals + export end by then; MAX_ITERS is cut to fit (rate from the first 20 iterations)
MIN_ITERS_OK  = 2500     # a projected cut below this prints a loud warning
BRANCH      = "one-robot"
COMMIT      = "{commit}"   # pinned: the notebook refuses any other commit
TASK        = "Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt"
NUM_ENVS    = 2048     # fits a 16 GB T4
MAX_ITERS   = 5000
SAVE_EVERY  = 250
RUN_NAME    = "walk_poseG_original"
EVAL_ENVS   = 256      # deterministic evals for the stop rules (docs/walk_stop_rules.md)
EVAL_STEPS  = 1000     # 20 s

# Resume a run that was cut off: paste its W&B run path ("user/mjlab_microduck/abc123xy"). "" = fresh.
RESUME_WANDB_RUN = ""
'''))
cells += [C[3], C[4], C[5], C[6]]
cells.append(md("## 4. Install uv, clone the repo at the pinned commit, install dependencies (~3–6 min)"))
cells.append(code('''
!curl -LsSf https://astral.sh/uv/install.sh | sh
os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ["PATH"]
FORK = "https://github.com/harshv-habilelabs/microduck_rl"
REPO = WORK / "microduck_rl"
if not REPO.exists():
    !git clone --branch {BRANCH} {FORK} "{REPO}"
%cd {REPO}
!git checkout -q {COMMIT}
head = subprocess.run("git rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
assert head.startswith(COMMIT), f"HEAD {head} is not the pinned commit {COMMIT}"
!git log -1 --oneline
if not pathlib.Path("logs").is_symlink():
    shutil.rmtree("logs", ignore_errors=True)
    os.symlink(KEEP / "logs", "logs")
os.environ["MUJOCO_GL"] = "egl"
!uv sync 2>&1 | tail -3
!uv run python -c "import torch, warp; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available()); warp.init()"
'''))
cells += [C[9], C[10]]
cells.append(md("""
## 6. Zero-action baselines on this GPU (~10-40 min), then the stop lines
The robot that holds pose G and does nothing, evaluated exactly as the checkpoints will be (same script, envs,
steps, seed, pushes, curricula at the iteration). Saved to `baselines.json` and reused on a resume.
"""))
cells.append(code('''
import json, time
N_GPU = len([l for l in subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU")])
EVAL_DEVICE = "cuda:1" if N_GPU > 1 else "cuda:0"     # Kaggle T4 x2: evals on the second GPU, training on the first
print("GPUs:", N_GPU, "  evals on", EVAL_DEVICE)
def run_eval(split, iteration, checkpoint=None):
    c = (f"uv run python scripts/eval_walk.py --task {TASK} --split {split} --iteration {iteration} "
         f"--envs {EVAL_ENVS} --steps {EVAL_STEPS} --device {EVAL_DEVICE} " + (f'--checkpoint "{checkpoint}"' if checkpoint else "--zero"))
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("EVAL ")]
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"eval failed: {c}\\n{r.stdout[-1500:]}\\n{r.stderr[-1500:]}")
    return json.loads(lines[-1][5:])

BASE_FILE = KEEP / "baselines.json"
RUNS = json.loads(subprocess.run(
    "uv run python -c \\"import json; from mjlab_microduck.tasks import microduck_velocity_nobatt_env_cfg as v; "
    "print(json.dumps(v.BASELINE_RUNS))\\"", shell=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
base = json.loads(BASE_FILE.read_text()) if BASE_FILE.exists() else {}
for name, split, it in RUNS:
    if name not in base:
        t0 = time.time(); base[name] = run_eval(split, it); base[name]["seconds"] = round(time.time() - t0, 1)
        print(f"{name}: {base[name]}")
        BASE_FILE.write_text(json.dumps(base, indent=1))
r = subprocess.run(
    "uv run python -c \\"import json, sys; from mjlab_microduck.tasks import microduck_velocity_nobatt_env_cfg as v; "
    f"print(json.dumps(v.stop_rules(json.load(open('{BASE_FILE}')))))\\"", shell=True, capture_output=True, text=True)
STOP_RULES = json.loads(r.stdout.strip().splitlines()[-1])
(KEEP / "stop_rules.json").write_text(json.dumps(STOP_RULES, indent=1))
print(f"\\n{'iter':>5} {'split':9} {'metric':10} {'max':>8}  why")
for x in STOP_RULES:
    print(f"{x['iteration']:>5} {x['split']:9} {x['metric']:10} {x['max']:>8}  {x['why']}")
'''))
cells.append(md("""
## 7. Train, with the stop rules
Watch on https://wandb.ai (project `mjlab_microduck`):
- `Train/mean_reward` rising;
- `Episode_Termination/fell_over` dropping;
- every penalty term ≤ 0.

**Time budget:** the rate over iterations 1-20 sets the last checkpoint that fits so that training, the last
evals and the export end by `TIME_BUDGET_H` (10.5 h). Training stops there (`TIME_CUT`), and the line is saved to
`time_budget.txt`. Under 2500 iterations it prints a loud warning. Checkpoints are saved every 250, so a cut-off
run still leaves a usable policy.

At each stop iteration the checkpoint is evaluated in a background thread while training continues. Results are
appended to `evals.jsonl`. The first missed line interrupts training (`KILLED` says which). A stopped run is not
restarted with a changed reward. Interrupting this cell stops training; the latest checkpoint is already saved.
"""))
cells.append(code('''
import glob, re, signal, threading, queue
args = [
    TASK,
    f"--env.scene.num-envs {NUM_ENVS}",
    f"--agent.max-iterations {MAX_ITERS}",
    f"--agent.save-interval {SAVE_EVERY}",
    f"--agent.logger {LOGGER}",
    f"--agent.run-name {RUN_NAME}",
]
if RESUME_WANDB_RUN:
    args += ["--agent.resume True", f"--wandb-run-path {RESUME_WANDB_RUN}"]
cmd = "uv run train " + " ".join(args)
print(cmd, "\\n")

EVALS = KEEP / "evals.jsonl"
done = set()
if EVALS.exists():
    for l in EVALS.read_text().splitlines():
        e = json.loads(l); done.add((e["iteration"], e["split"]))
due = sorted({x["iteration"] for x in STOP_RULES})
KILLED = None
jobs = queue.Queue()

def find_ckpt(n):
    c = [p for p in glob.glob(f"logs/rsl_rl/**/*{RUN_NAME}*/model_{n}.pt", recursive=True)]
    return max(c, key=os.path.getmtime) if c else None

def worker(interrupt):
    global KILLED
    while True:
        n = jobs.get()
        if n is None:
            return
        ck = None
        for _ in range(120):                      # the checkpoint is written right after the iteration log
            ck = find_ckpt(n)
            if ck: break
            time.sleep(5)
        if ck is None:
            print(f"[stop rules] no checkpoint model_{n}.pt found: not evaluated", flush=True); continue
        for split in sorted({x["split"] for x in STOP_RULES if x["iteration"] == n}):
            if (n, split) in done: continue
            res = run_eval(split, n, ck)
            res["iteration"] = n
            with open(EVALS, "a") as f: f.write(json.dumps(res) + "\\n")
            for x in STOP_RULES:
                if x["iteration"] == n and x["split"] == split:
                    ok = res[x["metric"]] <= x["max"]
                    print(f"[stop rules] it {n} {split} {x['metric']} = {res[x['metric']]} (max {x['max']}) "
                          f"{'ok' if ok else 'MISSED'}", flush=True)
                    if not ok and KILLED is None:
                        KILLED = dict(x, value=res[x["metric"]])
            if KILLED is not None:
                print(f"[stop rules] STOPPING the run: {KILLED}", flush=True)
                interrupt()
                return

proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        start_new_session=True,
                        env=dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0"))
def interrupt():                                  # SIGINT to the whole group (shell, uv, trainer)
    try: os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError: pass
th = threading.Thread(target=worker, args=(interrupt,), daemon=True); th.start()

# Time budget: measured rate over iterations 1-20, then the last checkpoint that fits by TIME_BUDGET_H.
EVAL_S = max(b.get("seconds", 600) for b in base.values())
RESERVE_S = 3 * EVAL_S + 1500                     # the last stop evals (3 splits) + export + kill criteria
STOP_AT, TIME_CUT, t_it = MAX_ITERS, None, {}
queued = set()
for line in proc.stdout:
    if "warn" not in line.lower():
        print(line, end="")
    m = re.search(r"Learning iteration (\\d+)/", line)
    if not m:
        continue
    it = int(m.group(1)); t_it.setdefault(it, time.time())
    for n in due:
        if n not in queued and it >= n + 1:
            queued.add(n); jobs.put(n)
    if it == 20 and 1 in t_it:
        s_per_it = (t_it[20] - t_it[1]) / 19 * 1.05    # +5 %: the evals share the machine
        left = T_START + TIME_BUDGET_H * 3600 - RESERVE_S - time.time()
        fit = 20 + int(left / s_per_it)
        STOP_AT = min(MAX_ITERS, fit // SAVE_EVERY * SAVE_EVERY)
        msg = (f"[time budget] {s_per_it:.2f} s/iteration; {left / 3600:.1f} h left for training -> "
               f"{fit} iterations fit; training stops at {STOP_AT} (checkpoint model_{STOP_AT}.pt)")
        print("\\n" + msg + "\\n", flush=True)
        (KEEP / "time_budget.txt").write_text(msg + "\\n")
        if STOP_AT < MIN_ITERS_OK:
            print("!" * 100 + f"\\n!!! WARNING: only {STOP_AT} iterations fit in {TIME_BUDGET_H} h "
                  f"(< {MIN_ITERS_OK}). The run will be short: plan a resume (RESUME_WANDB_RUN) or a bigger GPU.\\n"
                  + "!" * 100, flush=True)
    if STOP_AT < MAX_ITERS and it >= STOP_AT + 1 and TIME_CUT is None:
        for _ in range(60):                           # model_{STOP_AT}.pt is written right after that iteration
            if find_ckpt(STOP_AT): break
            time.sleep(5)
        TIME_CUT = STOP_AT
        print(f"\\n[time budget] stopping training after iteration {STOP_AT} to stay inside {TIME_BUDGET_H} h", flush=True)
        interrupt()
proc.wait()
for n in due:                                     # the last one(s) after training ends
    if n <= STOP_AT and n not in queued and find_ckpt(n): queued.add(n); jobs.put(n)
jobs.put(None); th.join()
print("\\nKILLED:", KILLED, "  TIME_CUT:", TIME_CUT,
      f"  (stop lines after {TIME_CUT} not evaluated)" if TIME_CUT else "")
'''))
cells.append(C[13])
cells.append(code('''
assert KILLED is None, f"The run missed a stop line ({KILLED}): it is not a robot candidate"
ckpts = [p for p in glob.glob(f"logs/rsl_rl/**/*{RUN_NAME}*/model_*.pt", recursive=True)]
assert ckpts, "No checkpoints found — did training run?"
latest = max(ckpts, key=os.path.getmtime)
onnx_out = KEEP / f"{TASK}_{pathlib.Path(latest).stem}.onnx"
print("checkpoint:", latest)
!uv run scripts/export.py {TASK} --checkpoint-file "{latest}" --onnx-file "{onnx_out}" 2>&1 | tail -2
print("\\nONNX saved to:", onnx_out)
'''))
cells.append(md("""
## 9. Kill criteria (CPU deployment sim, pose G, ~2 min)
Runs the exported policy through the servo model + command delay at 0, 0.10 and 0.15 m/s, 5 seeds each.
The head-look command is zero (look ahead). A fail here means this checkpoint does not go on the robot.
"""))
cells.append(code('''
!uv run python scripts/walk_kill_criteria.py --robot nobatt_g --commands 0.10,0.15 --onnx "{onnx_out}" --json "{KEEP}/kill_criteria.json"
'''))
cells += [C[17], C[18], C[19]]
nb = copy.deepcopy(src); nb["cells"] = cells
json.dump(nb, open(f"{repo}/notebooks/microduck_train_walk_poseG.ipynb", "w"), indent=1)
print(len(cells), "cells")
