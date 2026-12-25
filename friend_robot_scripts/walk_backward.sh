#!/bin/bash
# BACKWARD (2026-12-22 real tests): walk_best settings, stride -24, side-step OFF.
# head yaw OFF (--head-k13 0, 2026-12-22): head no longer swings side to side; 16-cycle tests fwd 1.53/1.29, back 0.73/1.13.
# SIDE 4: roll 2.60 rms (p-p 11.8)  ->  SIDE 0: pitch 0.68 roll 1.10 rms, 1 deg drift.  Usage: ./walk_backward.sh [cycles=8]
cd ~/robot_scripts; STRIDE=-24 SIDE=0 EXTRA="--head-k13 0 ${EXTRA}" exec ./walk_best.sh "${1:-8}"
