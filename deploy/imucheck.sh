#!/bin/bash
# 5 s check of the fast motion-sensor reader. Opens no servo port: nothing moves. Refuses if another python program is running.
cd "$(dirname "$0")" || exit 1
ssh -i ~/.ssh/id_ed25519_radxa radxa@radxa-zero3.local 'if pgrep -a python; then echo "another program is running (above): stop it first"; exit 1; fi; cd ~/microduck_robot_harness && PYTHONPATH=~/mdlibs python3 imu_fast.py --probe 5' || exit 1
exec ./robot_run.sh --fetch-only
