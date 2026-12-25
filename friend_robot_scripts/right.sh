#!/bin/sh
# Turn to its right on the spot (hip twist, servos 3/4), fixed settings.
# Usage: ./right.sh [degrees]   default 45. Measured on the table: about 33 deg in 10 cycles (gentler twist, -15)
# (slow first 2 cycles, then about 8 deg per cycle). The gyro prints the real angle at the end.
cd "$(dirname "$0")"
DEG="${1:-45}"
CYCLES=$(awk -v d="$DEG" 'BEGIN { c = int(2.5 + d / 5.5 + 0.5); if (c < 4) c = 4; if (c > 60) c = 60; print c }')
echo "Turning about $DEG deg to its right ($CYCLES cycles)"
exec python3 gait.py run --port /dev/ttyS3 --com 6 --freq 2.0 --stride 0 --shift 0 --turn -15 \
    --cycles "$CYCLES" --go --keep-torque
