#!/bin/bash
# FORWARD (2026-12-22 real tests): = walk_best.sh. pitch 1.35 roll 1.23 rms, ~3 deg drift. Usage: ./walk_forward.sh [cycles=8]
cd ~/robot_scripts; exec ./walk_best.sh "${1:-8}"
