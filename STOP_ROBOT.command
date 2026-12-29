#!/bin/bash
# Double-click: EMERGENCY STOP. Cuts the motors at once: the duck goes limp and drops where it is. (deploy/cut_now.py on the robot)
rc=1
if . "$(cd "$(dirname "$0")" && pwd)/deploy/robot_env.sh"; then
for H in "$ROBOT_HOST" "$ROBOT_IP"; do
  ssh "${K[@]}" -o ConnectTimeout=3 -o BatchMode=yes "$LOGIN@$H" 'touch /tmp/harness_cut; python3 -E ~/microduck_robot_harness/cut_now.py'; rc=$?
  [ $rc = 255 ] || break          # 255 = could not reach it by this address: try the other one
done
fi
if [ $rc = 0 ]; then echo "STOP DONE: motors off"; say "motors off" & else echo "STOP FAILED: SWITCH OFF THE SERVO POWER"; say "stop failed, switch off servo power" & fi
sleep 2
exit $rc
