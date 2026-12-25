#!/bin/bash
# Whole-body balanced, smooth Microduck-style walk from the symmetric stand pose.
# Ankles (KP/KD) + hip bend (WHIP) + optional hip roll (WKR) + head/neck stabilizer + heading hold,
# fall guard 10 deg.  Usage: ./walk_wholebody.sh [cycles=12]
# Change any setting with NAME=value in front, e.g.:  FREQ=2.15 SWING=0.45 ./walk_wholebody.sh 12
# Extra gait.py options: EXTRA="--head-k15 -1 --head-k14 1" ./walk_wholebody.sh 12
cd ~/robot_scripts
: "${STRIDE:=24}" "${FREQ:=2.0}" "${ROLL:=2}" "${SHIFT:=1.0}" "${SWING:=0.40}" "${LIFT:=13}"
: "${TURN:=8}" "${SIDE:=4}" "${COM:=0.5}" "${HOLD:=3.0}" "${KP:=0.4}" "${KD:=0.05}"
: "${WKR:=0}" "${WKRD:=0.02}" "${WHIP:=0.5}" "${LIFTCOMP:=0}"
python3 gait.py run --port /dev/ttyS3 --pose stand_pose_sym.json --guard 10 \
  --freq "$FREQ" --swing "$SWING" --lift "$LIFT" --roll "$ROLL" --shift "$SHIFT" --side "$SIDE" --turn "$TURN" \
  --com "$COM" --stride "$STRIDE" --kp "$KP" --kd "$KD" --hold "$HOLD" \
  --wkr "$WKR" --wkrd "$WKRD" --whip "$WHIP" --lift-comp "$LIFTCOMP" --head --go --keep-torque --cycles "${1:-12}" ${EXTRA}
