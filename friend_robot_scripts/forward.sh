#!/bin/sh
# Walk forward, fixed settings, gyro heading hold. Usage: ./forward.sh [cycles]  (default 20 = 10 s)
cd "$(dirname "$0")"
exec python3 gait.py run --port /dev/ttyS3 --com 6 --freq 2.0 --stride 30 --hold 2.0 \
    --cycles "${1:-20}" --go --keep-torque
