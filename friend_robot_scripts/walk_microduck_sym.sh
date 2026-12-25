#!/bin/bash
# Microduck-style forward walk from the SYMMETRIC stand pose (stand_pose_sym.json, 2026-12-20),
# with the fall guard: tilt > 10 deg past standing -> stop stepping, plant both feet.
# Usage: ./walk_microduck_sym.sh [cycles=8] [stride_mm=24]
cd ~/robot_scripts
python3 gait.py run --port /dev/ttyS3 --pose stand_pose_sym.json --guard 10 \
  --freq 2.0 --swing 0.40 --lift 13 --roll 5 --shift 0.5 --side 4 --turn 8 \
  --com 2 --stride "${2:-24}" --kp 0.4 --kd 0.05 --hold 3.0 --head --go --keep-torque --cycles "${1:-8}"
