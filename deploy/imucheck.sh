#!/bin/bash
# 5 s check of the fast motion-sensor reader. Opens no servo port: nothing moves. Refuses if another python program is running.
cd "$(dirname "$0")" || exit 1
. ./robot_env.sh || exit 2
ssh "${K[@]}" "$LOGIN@$ROBOT_HOST" 'if pgrep -a python; then echo "another program is running (above): stop it first"; exit 1; fi; cd ~/microduck_robot_harness && PYTHONPATH=~/mdlibs python3 imu_fast.py --probe 5' || exit 1
exec ./robot_run.sh --fetch-only
