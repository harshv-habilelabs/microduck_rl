#!/bin/bash
# Robot run 5: stand up, count 3 good hand tips to each side, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+tip+sit' --purpose 'run 5: hand tip and release, counted, left and right'
