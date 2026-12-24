#!/bin/bash
# Robot run 4: stand up, sway 8 s (head still), hand tip and release left / right, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+sway+tip+sit' \
  --purpose 'run 4: rise, sway with head still, hand tip and release, sit'
