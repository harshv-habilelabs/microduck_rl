#!/bin/bash
# Double-click: stops the robot policy at once (Ctrl+C to the harness). The robot then HOLDS its pose.
ssh -o ConnectTimeout=3 -i ~/.ssh/id_ed25519_radxa radxa@radxa-zero3.local 'tmux send-keys -t md C-c' && echo "STOP sent" || echo "STOP FAILED - switch off servo power"
say "Robot stopped" &
sleep 2
