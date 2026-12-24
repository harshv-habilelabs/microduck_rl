#!/bin/bash
# Stomp run 4: head only, four rhythms, feet stay down. Stand up, stomps with 2 s standing between, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+stomp+sit,stomp_t=1.5+1+0.7+0.5,stomp_push=0,stomp_rock=0,stomp_side=0,stomp_head=8,imu_fast=1' --purpose 'stomp run 4: head only, four rhythms, feet stay down'
