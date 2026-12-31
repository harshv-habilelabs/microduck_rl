# Training on Kaggle (free GPU)

Training needs an NVIDIA GPU. Kaggle gives one for free. Tests, viewing and the
scripted walks run on a normal laptop.

## Once

1. Make a Kaggle account and verify your phone number (Settings, Phone verification).
   Without it there is no GPU and no internet in notebooks.
2. Optional, for live curves and checkpoints that survive the session: a free account at
   wandb.ai. Copy your API key from its settings page. You will paste it into Kaggle's
   own Secrets box in step 4. Never put it in a notebook cell, a file or a chat.

## Every run

3. Kaggle, Create, New Notebook, then File, Import Notebook, and upload one of:
   - `notebooks/microduck_train_stand_poseG.ipynb` (stand under pushes)
   - `notebooks/microduck_train_walk_poseG.ipynb` (gait-clock walk)
4. In the right-hand panel:
   - Accelerator: **GPU T4 x2**
   - Internet: **On**
   - Add-ons, Secrets: add `WANDB_API_KEY` and attach it to this notebook (optional)
5. Run the cells from the top. The notebook clones the repo, installs, checks the model
   against the robot's measurements, and runs a 5-iteration smoke test before the real
   training. If the smoke test fails, stop and report the message; do not skip it.
6. For a long run use Save Version, Save and Run All. It keeps going after you close the
   tab. A session ends after 12 hours; the notebooks stop by themselves before that.

## Limits

- GPU time is limited per week (Kaggle shows what is left under your profile).
- Results are in the notebook's Output tab, folder `microduck_out/`: checkpoints, the
  exported `.onnx`, the eval numbers.
- A cut-off run can continue: paste its wandb run path into `RESUME_WANDB_RUN` in the
  settings cell and run again.

## Reading a run

- Mean reward goes up and the episode gets longer.
- Every penalty line is zero or negative. A positive penalty is a sign error: stop.
- The main task line grows, not only the small ones.
- Then watch a video. Numbers can pass while the motion is wrong.

The full rules are in `AGENTS.md`.
