#!/bin/bash
# 2026-12-22 evening: WKR 1.0->1.4, ROLL 2->2.5, head roll stabilizer k12 1 (real: pitch 1.27 roll 1.25 rms, turn 4 L; was 1.34/1.40, 15 L). Backup walk_best_before_wkr14_20261222.sh
# 2026-12-22 night: --head-smooth 0.2 (head reacts in ~50 ms, softer; was 0.4 jumpy). Body pitch/roll 1.53/1.29 vs 1.35/1.23. Backup walk_best_before_hsmooth_20261222.sh
# BEST BALANCED WALK (2026-12-22), from walk_wholebody.sh tuning on the real robot, head on.
# Usage: ./walk_best.sh [cycles=8]      (2 cycles = 1 s at 2 Hz). Hold the robot / be ready to catch.
# What is different from walk_wholebody.sh defaults, and why (8-cycle tests, WOBBLE line = rms deg):
#   WKR 1.0   hip-roll balance pushes against side lean: roll rms 2.16 -> 1.46, largest swing 8.1 -> 5.3
#   neck x2   neck/head counterbalance (--head-k15 -2 --head-k14 2, face stays level, head roll off):
#             pitch rms 2.08 -> ~1.45 (flipped/'level head' was worse)
#   TURN 2    less built-in left twist: the neck counterbalance made it drift left with TURN 8
# Kept: ROLL 2 (ROLL 1 rocked MORE), ankles KP 0.4 KD 0.05 (flipped ankles FELL backward), guard 10 deg.
# Any setting can still be overridden, e.g.  WKR=0.6 TURN=4 ./walk_best.sh 8
cd ~/robot_scripts
: "${WKR:=1.4}" "${ROLL:=2.5}" "${TURN:=2}"
export WKR ROLL TURN
EXTRA="--head-k15 -2 --head-k14 2 --head-k12 1 --head-smooth 0.2 ${EXTRA}" exec ./walk_wholebody.sh "${1:-8}"
