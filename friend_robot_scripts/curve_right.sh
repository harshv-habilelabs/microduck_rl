#!/bin/bash
# CURVE RIGHT with full steps (2026-12-22 real test): walk_best + steer +10 mm, calm head.
# neck counterbalance 1.5 (2026-12-22): less forward tipping (left curve pitch 2.05 -> 1.88) and the turn kept.
# WHIP 1.0 (2026-12-22): stronger hip bend-back stops the forward tipping in curves: 3 runs, forward lean max +3.0 (before: one run tipped +10 and fell).
# 10 cycles -> ~55 deg right, even 5.5 deg per cycle, roll 1.25 rms. Usage: ./curve_right.sh [cycles=10]
cd ~/robot_scripts; : "${STEER:=10}" "${WHIP:=1.0}"; export WHIP
HOLD=0 EXTRA="--steer $STEER --head-k15 -1.5 --head-k14 1.5 --head-k13 0 ${EXTRA}" exec ./walk_best.sh "${1:-10}"
