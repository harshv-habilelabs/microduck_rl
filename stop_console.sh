#!/bin/bash
# Robot stop console: ANY key = stop the robot policy now (it then holds its pose).
K="-i $HOME/.ssh/id_ed25519_radxa -o ControlMaster=auto -o ControlPath=/tmp/md_stop_%r@%h -o ControlPersist=600 -o ConnectTimeout=3"
R=radxa@radxa-zero3.local
ssh $K -fN $R  # keep one connection open so a stop goes out in ~50 ms
clear
while true; do
  printf '\n\033[1;41;97m  ROBOT STOP CONSOLE: press ANY key to STOP the robot  \033[0m\n'
  read -rsn1 _
  ssh $K $R 'tmux send-keys -t md C-c' && printf '\033[1;32mSTOP SENT\033[0m  (robot holds its pose; release it in the other tab)\n' || printf '\033[1;31mSTOP FAILED: switch off servo power\033[0m\n'
  say "stopped" &
done
