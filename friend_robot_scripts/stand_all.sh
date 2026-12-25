#!/bin/bash
# Full standing pose from ANY position: neck + head first, then legs. Hold the robot.
# Uses head_pose_centered.json and stand_pose_sym.json.
# Usage: ./stand_all.sh [leg_seconds=0.8] [head_speed=3]
#   fast (default): ./stand_all.sh          slow/safe: ./stand_all.sh 4 1
cd ~/robot_scripts
echo "== neck + head"; python3 headpose.py "${2:-3}"
echo "== legs";        python3 sym.py "${1:-0.8}"
