#!/bin/bash
# Walk settings found by the MuJoCo simulation (2026-12-22, sim/optimize.py on the calibrated round-2 model,
# 6 randomised robots, no falls). TURN kept at 2 = what walks straight on the REAL robot.
# Sim vs walk_best.sh: pitch rms 0.55 vs 1.11, roll rms 1.51 vs 2.84.
# Main changes vs walk_best.sh: more side-step (SIDE 5), bigger body shift (SHIFT 2.3), shorter swing (0.36),
# lower lift (11.4), slightly faster (2.2 Hz), earlier roll phase (-0.25), stronger hip-roll balance (WKR 1.6),
# ankle KP 0 (damping only), almost no hip bend (WHIP 0.07), head roll counterbalance on.
# Usage: ./walk_sim_best.sh [cycles=8]      (any setting can be overridden: WKR=1.0 ./walk_sim_best.sh)
: "${ROLL:=2.48}" "${SHIFT:=2.32}" "${SWING:=0.358}" "${LIFT:=11.4}" "${FREQ:=2.2}" "${COM:=-0.44}"
: "${KP:=0}" "${KD:=0.021}" "${WHIP:=0.065}" "${WKR:=1.64}" "${WKRD:=0.038}" "${TURN:=2}" "${SIDE:=5.0}"
export ROLL SHIFT SWING LIFT FREQ COM KP KD WHIP WKR WKRD TURN SIDE
EXTRA="--phase -0.25 --head-k15 -2.29 --head-k14 2.97 --head-k12 -0.70 ${EXTRA}" exec ./walk_wholebody.sh "${1:-8}"
