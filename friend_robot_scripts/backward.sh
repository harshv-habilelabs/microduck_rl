#!/bin/sh
# Walk backward, fixed settings, gyro heading hold. Usage: ./backward.sh [cycles]  (default 20 = 10 s)
cd "$(dirname "$0")"
exec python3 gait.py run --port /dev/ttyS3 --com 6 --freq 2.0 --stride -30 --shift 0 --steer 8 --hold 2.0 \
    --cycles "${1:-20}" --go --keep-torque
