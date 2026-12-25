#!/bin/bash
# FORWARD (2026-12-22 real tests): = walk_best.sh. pitch 1.35 roll 1.23 rms, ~3 deg drift. Usage: ./walk_forward.sh [cycles=8]
# head yaw OFF (--head-k13 0, 2026-12-22): head no longer swings side to side; 16-cycle tests fwd 1.53/1.29, back 0.73/1.13.
cd ~/robot_scripts; EXTRA="--head-k13 0 ${EXTRA}" exec ./walk_best.sh "${1:-8}"
