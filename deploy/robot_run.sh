#!/bin/bash
# Run harness.py on the robot, then copy every new log file to the Mac (never overwriting).
#   deploy/robot_run.sh lean --set-kp --purpose "load sweep, friend pose" --constants policy_constants_friendsteps.json
#   deploy/robot_run.sh --fetch-only        (just copy new logs)
# Mac copy: robot_logs/ next to deploy/; robot_logs/index.tsv mirrors the robot's logs/index.tsv.
set -u
. "$(cd "$(dirname "$0")" && pwd)/robot_env.sh" || exit 2
HOST=$LOGIN@$ROBOT_HOST
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/robot_logs"
mkdir -p "$DEST"
rc=0
if [ "${1:-}" != "--fetch-only" ]; then
  args=""
  for a in "$@"; do args="$args $(printf '%q' "$a")"; done
  ssh -t -i "$ROBOT_KEY" $HOST "cd ~/microduck_robot_harness && PYTHONPATH=~/mdlibs python3 harness.py$args"
  rc=$?
fi
cd /tmp || exit 1
remote=$(ssh -i "$ROBOT_KEY" $HOST 'cd ~/microduck_robot_harness/logs && ls -1') || { echo "fetch: robot not reachable; logs stay on the robot"; exit $rc; }
n=0
for f in $remote; do
  [ "$f" = "index.tsv" ] && continue
  if [ ! -e "$DEST/$f" ]; then
    scp -q -i "$ROBOT_KEY" "$HOST:microduck_robot_harness/logs/$f" "$DEST/$f" && n=$((n+1))
  fi
done
scp -q -i "$ROBOT_KEY" "$HOST:microduck_robot_harness/logs/index.tsv" "$DEST/index.tsv" 2>/dev/null
echo "fetch: $n new file(s) -> $DEST"
[ -f "$DEST/index.tsv" ] && tail -1 "$DEST/index.tsv"
exit $rc
