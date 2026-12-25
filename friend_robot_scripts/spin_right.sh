#!/bin/bash
# SLOW TURN RIGHT ON THE SPOT, gyro-steered (2026-12-22): same as spin_left.sh, target heading negative.
# Usage: ./spin_right.sh [degrees=30] [cycles=14]
cd ~/robot_scripts
STRIDE=0 HOLD=1.5 TURN=0 EXTRA="--heading -${1:-30} --turn-rate 6 --max-twist 15 --head-k15 -1 --head-k14 1 --head-k13 0 ${EXTRA}" exec ./walk_best.sh "${2:-14}"
