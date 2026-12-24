#!/bin/bash
# Stomp run 1: one rhythm 0.5 s, push grows until the feet lift. Stand up, stomps with 2 s standing between, sit. Nothing moves before Enter.
cd "$(dirname "$0")" && exec ./robot_run.sh play --constants policy_constants_onerobot53_G.json \
  --play-opts 'hz=50,parts=rise+stomp+sit,stomp_t=0.5,stomp_push=3+4.5+5.5,imu_fast=1' --purpose 'stomp run 1: one rhythm 0.5 s, push grows until the feet lift'
