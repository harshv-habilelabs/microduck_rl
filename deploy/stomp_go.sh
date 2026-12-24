#!/bin/bash
# stomp_go.sh 'stomp options' 'purpose': one stomp run (stand up, tries, sit). Nothing moves before Enter. The live viewer may stay on.
# The robot is found by name, else at ROBOT_IP; either way only its known ssh key is accepted.
DEST="$(cd "$(dirname "$0")/../robot_logs" && pwd)"
IP="${ROBOT_IP:-192.168.1.6}"
O=(-o HostKeyAlias=radxa-zero3.local -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -i ~/.ssh/id_ed25519_radxa)
H=radxa-zero3.local
ping -c1 -t2 $H >/dev/null 2>&1 || H=$IP
opts="hz=50,parts=rise+stomp+sit,imu_fast=1,$1"
args="play --constants policy_constants_onerobot53_G.json --play-opts $(printf %q "$opts") --purpose $(printf %q "$2")"
ssh -t "${O[@]}" radxa@$H "cd ~/microduck_robot_harness && PYTHONPATH=~/mdlibs python3 run_when_free.py $args"
n=0
for f in $(ssh "${O[@]}" radxa@$H 'cd ~/microduck_robot_harness/logs && ls -1'); do
  [ "$f" = index.tsv ] || [ -e "$DEST/$f" ] || { scp -q "${O[@]}" "radxa@$H:microduck_robot_harness/logs/$f" "$DEST/$f" && n=$((n+1)); }
done
scp -q "${O[@]}" "radxa@$H:microduck_robot_harness/logs/index.tsv" "$DEST/index.tsv"
echo "fetch: $n new file(s) copied to the Mac"
