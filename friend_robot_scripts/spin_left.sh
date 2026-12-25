#!/bin/bash
# SLOW TURN LEFT ON THE SPOT, gyro-steered (2026-12-22): target heading moves 6 deg/s, hip twist max 15, calm head.
# Real test: roll 0.80 rms (calmest), neck nod ~4 deg; turns slowly (~11 deg in 7 s on this table: feet grip).
# Usage: ./spin_left.sh [degrees=30] [cycles=14]
cd ~/robot_scripts
STRIDE=0 HOLD=1.5 TURN=0 EXTRA="--heading ${1:-30} --turn-rate 6 --max-twist 15 --head-k15 -1 --head-k14 1 --head-k13 0 ${EXTRA}" exec ./walk_best.sh "${2:-14}"
