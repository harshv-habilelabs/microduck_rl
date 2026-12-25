#!/bin/sh
# Get up after falling on the front. Fixed sequence, tested 8/8 on 2026-12-14:
#   standing pose (legs straight) -> 25 tuck -> 44 crouch face down (feet flat under hips)
#   -> 5 crouch (body rises over the feet) -> walking stance.
# No face-down check (--air): it runs from however it lies; use it only after a FRONT fall.
# Stop it any time with: touch /tmp/getup_stop
# Usage: ./getup.sh [first_step_seconds]   (default 2)
cd "$(dirname "$0")"
rm -f /tmp/getup_stop
exec python3 getup.py play --air --seq "stance@${1:-2},25@1,44@1,5@1,stance@1" \
    --seconds 3 --pause 0 --com 6 --go --keep-torque
