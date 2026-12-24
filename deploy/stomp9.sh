#!/bin/bash
# Turn on the spot: run 4 (12 mm lower, 0.75 s, leg pressure 4 mm, x3) with one change: each foot turns 6 deg (end to end) while it is light.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=0.75,stomp_push=4,stomp_crouch=12,stomp_repeat=3,stomp_guard=15,stomp_turn=6,stomp_sphase=0.05' 'turn on the spot: hip yaw 6 deg at the light moment, else as run 4 (x3)'
