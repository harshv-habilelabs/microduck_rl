#!/bin/bash
# TURN LEFT on the spot (2026-12-22 real tests): turn +25, heading hold off -> ~25 deg per 8 cycles, pitch 1.55 roll 1.49 rms.
# (turn +15 is calmer, 1.14/0.95, but only ~15 deg per 8 cycles: TURN=15 ./turn_left.sh)   Usage: ./turn_left.sh [cycles=8]
cd ~/robot_scripts; : "${TURN:=25}"; STRIDE=0 HOLD=0 TURN=$TURN exec ./walk_best.sh "${1:-8}"
