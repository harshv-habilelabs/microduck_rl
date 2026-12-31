# Access and first day

Companion to `START_HERE.md` (what the project is), `TASKS.md` / the issue cards (what to do) and `docs/KAGGLE_SETUP.md` (training on Kaggle). This file covers what those leave out: which accounts you need, Google Colab, and a first-day run that proves your setup works before you start a real task.

Part A is for the project owner. Part B is for each new person.

---

## Part A. Owner's checklist (once per new person)

| # | Give | How | Why |
|---|---|---|---|
| 1 | Write access to the team repository | Invite their GitHub user as a collaborator on the repository | They push their own branch and open pull requests into the team branch |
| 2 | The team branch name and the list of cards | Send the repository link and the branch to clone | Everyone starts from the same code |
| 3a | Colab: the company account | Sign the person in yourself, or share the login through the password manager; set `WANDB_API_KEY` once in that account's Colab Secrets | It is the paid account; secrets set there work for everyone using it |
| 3 | A place for training curves | Either invite them to one shared Weights & Biases team, or agree that everyone uses their own free account and posts run links | So runs can be compared in one place |
| 4 | Material that is not in the repository | Trained policy files (`.onnx`, checkpoints), CAD source files, any private notes: share from a team drive folder, read-only | These are large, or not ours to publish |
| 5 | A named reviewer | One person who reviews their pull requests and answers "ask the owner" questions | Otherwise questions wait |
| 6 | The robot rule | Tell them plainly: the robot is not theirs to run yet; a robot measurement is requested with the form in section B7 | One driver at a time; the duck is fragile |

**Two platforms, two rules.**
- **Kaggle: everyone uses their own free account.** The free GPU hours are counted per account, so four people have four times the hours.
- **Google Colab: the team uses the one company account, because it is the paid one.** The owner signs each person in, or hands over the login through the company's password manager. Its paid compute is one shared pool, so the run register (B6) is not optional there.

In both cases: no password or API key in a chat, a file, a commit or a notebook cell.

**What can be shared instead:** on Kaggle a notebook has a Share button where you add another Kaggle user as a collaborator (view or edit). A Colab notebook is a Google Drive file and is shared like any Drive file. Secrets (the API key box) are never shared this way; each person adds their own.

---

## Part B. New person's checklist

### B1. Accounts (20 minutes)
1. **GitHub.** Send your username to the owner; accept the invitation.
2. **Kaggle.** Make an account and verify your phone number (without it: no GPU, no internet in notebooks). Details: `docs/KAGGLE_SETUP.md`.
3. **Google Colab:** you use the company's paid account, not your own. The owner signs you in.
4. **Weights & Biases** (wandb.ai), free account. Copy your API key from its settings page. It goes only into the Secrets box of Kaggle or Colab.

### B2. Your laptop (30 minutes)
Needs: Python 3.12, `git`, and `uv` (the package manager the repository uses). macOS and Linux work directly; on Windows use WSL.
```bash
git clone --branch sim-team https://github.com/harshv-habilelabs/microduck_rl
cd microduck_rl
uv sync
bash scripts/unpack_team_logs.sh
uv run --with pytest pytest tests/
```
A laptop has no NVIDIA GPU, so it does not train. It runs the tests, the viewer, the scripted walks in the simulator and all log analysis.

### B3. Kaggle
Follow `docs/KAGGLE_SETUP.md`. Use Kaggle for long runs: "Save Version, Save and Run All" keeps going after you close the tab.

### B4. Google Colab (same notebooks)
The training notebooks detect Colab by themselves. Steps:
0. Make sure the browser is signed in to the **company** Google account (top right corner), not your personal one. Check the run register first: if someone else has a long run going, ask before you start another.
1. Go to colab.research.google.com, File, Upload notebook, pick a notebook from the repository's `notebooks/` folder. Rename your copy `<your-initials>_<what-it-is>` so copies do not get mixed up.
2. Runtime, Change runtime type, choose **T4 GPU**.
3. Left side, the key icon (Secrets): `WANDB_API_KEY` is already stored in the company account; switch on "Notebook access" for your notebook. Do not paste a key anywhere else.
4. Run the cells from the top. The notebook asks to connect Google Drive; allow it. Checkpoints and the exported policy are saved to `MyDrive/microduck_out/` of the company account. Everyone's runs land in that one folder, so set `RUN_NAME` in the Settings cell to start with your initials.
5. Only edit the **Settings** cell.

Differences from Kaggle that matter:
- Colab normally runs while the browser tab stays open. If a session is cut off, the notebooks have saved a checkpoint every few hundred iterations, and `RESUME_WANDB_RUN` in the Settings cell continues the run.
- The paid account spends compute units while a GPU session is connected, even when nothing is training. When you finish: Runtime, Disconnect and delete runtime. Look at the remaining units (the resources panel shows them) before a long run.
- How many sessions the account can run at once depends on its plan; if a second session refuses to start, someone else is using it. That is what the run register is for.
- Kaggle stays the place for your own free long runs. Use the company Colab when you need a faster GPU, a longer session, or a second run in parallel.

### B5. First-day proof: "hello duck"
Do these in order and paste the result of each into your first message to the reviewer. If a step fails, stop there and send the error; do not work around it.

| Step | Command or action | You should see |
|---|---|---|
| 1 | `uv run --with pytest pytest tests/` | 494 passed, 10 failed on 31 Dec 2026 (the 10 are known, see `onboarding/SIM_TEAM.md`); report any other failure by name |
| 2 | Scripted walk in the simulator: `uv run python deploy/play_sim.py --walk 3 --repo .` (add `--video walk3.mp4` for a film) | about a minute, then a result ending in `"rc": 0` and `"fallen_at_end": false` |
| 3 | The robot-against-simulator table: `uv run python scripts/replay_gates.py --logs robot_logs --walks robot_logs --turn robot_logs` | one row per check, and `49 of 82 rows pass` at the end |
| 4 | Open one robot log (`*_full.csv`) and plot body roll against time | a wave repeating every 0.6 s during a walk |
| 5 | On Kaggle: run a training notebook up to and including the **smoke test** cell, then stop | the gate report (today it says GATE NOT PASSED, two balance checks; that is known) and "SMOKE TEST PASSED" |
| 6 | Copy the line starting `commit:` that the notebook printed | the commit id; it goes next to every result you report |

When all six are done, your setup is proven. Then take a card.

### B6. Working rhythm
- **Your own branch**, pull request into the team branch. Small pull requests, one result each.
- **Run register.** Before a long training run, add one line to the shared run list: who, which notebook, which branch and commit, which task, what question the run answers. After it: the run link and one sentence on the result. Nobody should burn GPU hours repeating a run someone else already did.
- **Name runs** so they can be found: `<your-initials>_<task>_<what-changed>`.
- **A run you have not looked at for an hour is "unknown", not "running".** Check it; free sessions stop by themselves.
- **Weekly show.** Ten minutes each: one plot or one video, what it means, what is next.
- **With your AI assistant:** start each session by giving it `START_HERE.md` and the card you own. The repository's `AGENTS.md` is loaded by coding assistants automatically; it holds the training rules.

### B7. Asking for a robot measurement
You will not run the robot at first. When the logs cannot answer your question, write a request with exactly these five lines and send it to the reviewer:
1. The question, in one sentence.
2. Why existing logs cannot answer it (which logs you checked).
3. The motion you need: which menu key or which smooth move, how long, how many repeats.
4. What you will read from the log (columns), and what answer would change your next step.
5. The known-answer check: how the same reading behaves on a case where the answer is already known.

### B8. Things that will bite you
- A notebook cell that prints your API key, or a key pasted into a cell: revoke the key at once and make a new one.
- Training with `--skip-pretrain-gate`: the result is not a candidate for the robot.
- Judging a policy by reward alone: always watch a video.
- Trusting a simulated walk: the simulator matches the robot for rocking and turning, not yet for walking with a stride.
- Editing the generated robot model files by hand: they are rebuilt from CAD and your change disappears.
