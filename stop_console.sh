#!/bin/bash
# Robot stop console: ANY key = EMERGENCY STOP: motors cut at once, the duck goes limp where it is. (deploy/cut_now.py on the robot)
. "$(cd "$(dirname "$0")" && pwd)/deploy/robot_env.sh" || { echo "STOP CONSOLE NOT READY: it cannot reach the robot. Use the servo power switch."; exit 2; }
S=(-i "$ROBOT_KEY" -o ControlMaster=auto -o ControlPath=/tmp/md_stop_%r@%h -o ControlPersist=600 -o ConnectTimeout=3)
R="$LOGIN@$ROBOT_HOST"
ssh "${S[@]}" -fN "$R"  # keep one connection open so a stop goes out in ~50 ms
clear
while true; do
  printf '\n\033[1;41;97m  ROBOT STOP CONSOLE: press ANY key to STOP the robot  \033[0m\n'
  read -rsn1 _
  ssh "${S[@]}" "$R" 'touch /tmp/harness_cut; python3 -E ~/microduck_robot_harness/cut_now.py' && printf '\033[1;32mSTOP DONE\033[0m  (motors off)\n' || printf '\033[1;31mSTOP FAILED: SWITCH OFF THE SERVO POWER\033[0m\n'
  say "stopped" &
done
