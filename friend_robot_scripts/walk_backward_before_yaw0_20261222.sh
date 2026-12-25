#!/bin/bash
# BACKWARD (2026-12-22 real tests): walk_best settings, stride -24, side-step OFF.
# SIDE 4: roll 2.60 rms (p-p 11.8)  ->  SIDE 0: pitch 0.68 roll 1.10 rms, 1 deg drift.  Usage: ./walk_backward.sh [cycles=8]
cd ~/robot_scripts; STRIDE=-24 SIDE=0 exec ./walk_best.sh "${1:-8}"
