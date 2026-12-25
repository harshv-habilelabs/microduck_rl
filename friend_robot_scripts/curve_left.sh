#!/bin/bash
# CURVE LEFT with full steps (2026-12-22 real test): walk_best + steer -10 mm (left step shorter), calm head
# neck counterbalance 1.5 (2026-12-22): less forward tipping (left curve pitch 2.05 -> 1.88) and the turn kept.
# WHIP 1.0 (2026-12-22): stronger hip bend-back stops the forward tipping in curves: 3 runs, forward lean max +3.0 (before: one run tipped +10 and fell).
# (neck/head gain 1, head yaw follows body). 10 cycles -> ~42 deg left, roll 1.34 rms. Usage: ./curve_left.sh [cycles=10]
# NOTE on this robot steer - = LEFT, + = RIGHT (gait.py help text has it the other way).
cd ~/robot_scripts; : "${STEER:=-10}" "${WHIP:=1.0}"; export WHIP
HOLD=0 EXTRA="--steer $STEER --head-k15 -1.5 --head-k14 1.5 --head-k13 0 ${EXTRA}" exec ./walk_best.sh "${1:-10}"
