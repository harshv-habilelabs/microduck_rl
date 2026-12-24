#!/bin/bash
# Stomp run 3: head still, tilting with the body, tilting against it. Stand up, stomps with 2 s standing between, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+stomp+sit,stomp_t=0.5,stomp_push=4.5,stomp_head=0+8+-8,imu_fast=1' --purpose 'stomp run 3: head still, tilting with the body, tilting against it'
