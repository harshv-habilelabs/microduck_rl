#!/bin/bash
# TURN RIGHT on the spot (2026-12-22 real tests): turn -15, heading hold off -> ~44 deg per 8 cycles, pitch 1.23 roll 1.28 rms.
# (it turns right more easily than left; turn -10 was WORSE: roll 2.41)   Usage: ./turn_right.sh [cycles=8]
cd ~/robot_scripts; STRIDE=0 HOLD=0 TURN=-15 exec ./walk_best.sh "${1:-8}"
