#!/bin/bash
# Microduck-style forward walk (tuned 2026-12-19 with head fitted).
# Usage: ./walk_microduck.sh [cycles]   (default 16)
cd ~/robot_scripts
python3 gait.py run --port /dev/ttyS3 --freq 2.0 --swing 0.40 --lift 13 --roll 5 --shift 0.5 --side 4 --turn 8 \
  --com 2 --stride 24 --kp 0.4 --kd 0.05 --hold 3.0 --head --go --keep-torque --cycles "${1:-16}"
