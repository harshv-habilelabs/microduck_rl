#!/bin/bash
# Robot run 6: stand up, count 3 good hand tips to each side in any order, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+tip+sit' --purpose 'run 6: hand tips, any order, wider guard'
