#!/bin/sh
# Stand and balance against gentle pushes (front and back), fixed settings.
# Usage: ./balance.sh [seconds]   default 30
cd "$(dirname "$0")"
exec python3 gait.py stand --port /dev/ttyS3 --com 3 --kp 0.5 --kd 0.05 --back-gain 1.8 \
    --legs-back-only --leg-dz 4 --kx 1.0 --max-shift 10 --lead 0 --react 0.15 \
    --hip-k 1.0 --hip-back-only --hip-flip --seconds "${1:-30}" --go --keep-torque
