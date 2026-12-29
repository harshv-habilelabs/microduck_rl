#!/bin/bash
# stomp_go.sh 'stomp options' 'purpose': one stomp run: the tries, then ALWAYS the friend's fold by itself (user, 25 Dec:
# ending = folded and seated, never a torque question). The live viewer may stay on.
# The robot is found by name, else at ROBOT_IP; either way only its known ssh key is accepted.
mkdir -p "$(dirname "$0")/../robot_logs"; DEST="$(cd "$(dirname "$0")/../robot_logs" && pwd)"
. "$(cd "$(dirname "$0")" && pwd)/robot_env.sh" || exit 2
O=("${K[@]}" -o ConnectTimeout=6 -o ServerAliveInterval=5 -o ServerAliveCountMax=3)
H=$ROBOT_HOST
ping -c1 -t2 $H >/dev/null 2>&1 || H=$ROBOT_IP
[ -x "$(dirname "$0")/friend_call.sh" ] || { echo "Not started: friend_call.sh (get-up and fold, another group's program) is not in this folder. Ask the project owner."; exit 2; }
# A hot board slows itself down and the gait falls apart (25 Dec: 85 C, 408 MHz, commands at half speed). HOT_OK=1 starts anyway.
read -r temp mhz < <(ssh "${O[@]}" $LOGIN@$H 'echo $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) $(($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)/1000))')
[ "${mhz:-0}" -ge 1800 ] || echo "*** the robot computer is slow: ${mhz:-?} MHz (full = 1800) ***"
if [ -z "$HOT_OK" ] && { [ "${temp:-999}" -ge 77 ] || [ "${mhz:-0}" -lt 1100 ]; }; then echo "Not started: the robot computer is hot or not connected (${temp:-?} C). Nothing moved. Let it cool below 77 C."; exit 5; fi
# STANDING=1: it already stands with its motors on. Look again (it may have been moved while the menu waited; this also makes the friend's balance let go).
if [ -n "$STANDING" ] && ! "$(dirname "$0")/friend_call.sh" status 2>&1 | grep -q "DONE status .*: OK standing"; then echo "Not started: it does not stand any more. Nothing moved."; exit 6; fi
# Since python3.9 has cap_sys_nice (25 Dec), fuser cannot see which servo line a python program holds. So look by name: any python
# program that is not known to leave the servos alone, and whose open files cannot be read, counts as holding them.
held="$(ssh "${O[@]}" $LOGIN@$H 'for d in /proc/[0-9]*; do a=$( { tr "\0" " " < $d/cmdline; } 2>/dev/null); case "${a%% *}" in *python3*) ;; *) continue;; esac
  case "$a" in *rtsp_cam.py*|*send_video.py*|*duck_server.py*|*mic_stream.py*|*"duck.py supervise"*) continue;; esac
  [ "$a" = "python3 -u - listen " ] && continue   # play_work/duck_watch: the viewer that only listens (no serial library loaded, it cannot open a servo line)
  f=$(ls -l $d/fd 2>&1); case "$f" in *ttyS3*|*ttyS5*|*"ermission denied"*|*"annot read"*) echo "  $a" | cut -c1-110;; esac; done; echo CHECKED')"
case "$held" in CHECKED) ;; *) echo "Not started: another program may be holding the motors. Nothing moved."; echo "$held" | grep -v CHECKED; exit 6;; esac
opts="hz=50,parts=rise+stomp+sit,imu_fast=1,simple=1,$1"
# GETUP=1 (asked for by the user in the start menu): the friend's own get-up first, unchanged; then our program takes over the standing duck.
up=""; rc=""
[ -z "$STANDING$HELD" ] || up=1; [ -z "$STANDING" ] || opts="$opts,standing=2"      # its motors are on: from here on every end folds it
if [ -n "$GETUP" ]; then
  echo "Getting up by itself: do not touch."; up=1
  if out="$("$(dirname "$0")/friend_call.sh" getup 2>&1)"; then opts="$opts,standing=1"; else echo "*** could not get up: $(echo "$out" | tail -1 | cut -c1-140) ***"; rc=8; fi
fi
args="play --constants policy_constants_onerobot53_G.json --play-opts $(printf %q "$opts") --purpose $(printf %q "$2")"
# No video and no picture unless VIDEO=1 (user, 25 Dec: not on every run). Video: this Mac's camera, picture only. A camera problem never stops the run.
BOOTH="$(cd "$(dirname "$0")/../../play_work/booth" 2>/dev/null && pwd)"; VID="$DEST/video"; mkdir -p "$VID"; cam=""; new="$VID/new_$$"
if [ -n "$VIDEO" ] && [ -x "$BOOTH/runcam" ]; then
  "$BOOTH/runcam" rec "$new.mov" 600 < /dev/null > "$new.txt" 2>&1 & cam=$!
  trap '[ -n "$cam" ] && kill -TERM $cam 2>/dev/null' EXIT
  for i in $(seq 130); do grep -q "STARTED\|NO CAMERA\|REFUSED\|FAILED" "$new.txt" 2>/dev/null && break; kill -0 $cam 2>/dev/null || break; sleep .5; done
  grep -q STARTED "$new.txt" && echo "*** VIDEO IS ON: this Mac's camera is recording (no sound). Point the screen at the duck. ***" || { echo "no video this time: $(head -1 "$new.txt"). The run goes on without it."; kill -TERM $cam 2>/dev/null; cam=""; }
fi
[ -n "$rc" ] || { ssh -t "${O[@]}" $LOGIN@$H "cd ~/microduck_robot_harness || exit 4; trap '' HUP; trap : INT; export PYTHONIOENCODING=utf-8 PYTHONPATH=~/mdlibs; python3 run_when_free.py $args; r=\$?; case \$r in 3|4) ;; *) python3 fold_alone.py;; esac; exit \$r" 2> >(grep -v "^Connection to .* closed" >&2) | grep -v --line-buffered "^policy (\|^full log\|^servo lines free"; rc=${PIPESTATUS[0]}; }      # ssh keeps the keyboard; only technical lines are held back
# The end, whatever happened: fold, head on the table, motors off. 3 and 4 = it never started, the motors were never on (unless the get-up switched them on).
if [ -n "$up" ] || { [ $rc -ne 3 ] && [ $rc -ne 4 ]; }; then
  # The robot has already folded by itself (fold_alone.py). This is the second look from here; it folds if that failed.
  folded=""; [ $rc -ne 8 ] || echo "Folding."
  [ $rc -eq 255 ] && echo "*** WiFi lost. The duck sits and folds by itself, within 18 minutes at most. Stay near, I keep checking. ***"
  trap 'echo; echo "Still folding, wait"' INT
  # After a WiFi drop: our program may go on for a whole run + 15 min; friend_call.sh waits for its end by itself. So keep trying for 19 min, else 6 times.
  i=0; t0=$SECONDS
  while i=$((i+1)); [ $i -le 6 ] || { [ $rc -eq 255 ] && [ $((SECONDS-t0)) -lt ${WAIT_LOST:-1140} ]; }; do
    out="$("$(dirname "$0")/friend_call.sh" fold 2>&1)" && { folded=1; break; }
    echo "$out" >> "$DEST/fold_problems.txt"
    [ $i = 1 ] && [ $rc -ne 255 ] && echo "*** Cannot fold from here. Stand it on its feet, I keep trying. ***"
    sleep 4
  done
  trap - INT
  case "$out" in *"motors were already off"*) echo "Checked: motors are off."; folded=2;; esac
  if [ $rc -eq 255 ] && [ -z "$folded" ]; then echo "*** Still no WiFi. The duck folds by itself; if it does not, hold it and run: $(dirname "$0")/duck.sh fold ***"; folded=2; fi
  [ "$folded" = 2 ] || { [ -n "$folded" ] && echo "Folded, motors off."; } || { echo "*** Fold not confirmed: the motors may be ON. Hold the duck, then: $(dirname "$0")/duck.sh fold ***"; echo "$out" | tail -2; }
fi
if [ -n "$cam" ]; then kill -TERM $cam 2>/dev/null; wait $cam 2>/dev/null; cam=""; echo "video off"; fi
n=0
for f in $(ssh "${O[@]}" $LOGIN@$H 'cd ~/microduck_robot_harness/logs && ls -1'); do
  [ "$f" = index.tsv ] || [ -e "$DEST/$f" ] || { scp -q "${O[@]}" "$LOGIN@$H:microduck_robot_harness/logs/$f" "$DEST/$f" && n=$((n+1)); }
done
scp -q "${O[@]}" "$LOGIN@$H:microduck_robot_harness/logs/index.tsv" "$DEST/index.tsv"
echo "Logs copied ($n files)"
last="$(ls -t "$DEST"/play_*_full.csv 2>/dev/null | head -1)"; [ "$n" -gt 0 ] && [ -n "$last" ] && python3 "$(dirname "$0")/rhythm.py" "$last" > "$DEST/rhythm_last.txt" 2>&1
if [ -n "$VIDEO" ] && [ "$n" -gt 0 ] && [ -n "$last" ]; then
  k="$(basename "$last" _full.csv)"; k="${k#play_}"
  [ -s "$new.mov" ] && mv "$new.mov" "$VID/run_$k.mov" && mv "$new.txt" "$VID/run_$k.txt" && echo "video: $VID/run_$k.mov"
  echo "making the picture of this run (about 20 s) ..."; pic="$(uv run --offline --with matplotlib --with numpy python "$BOOTH/summary.py" "$k" 2>/dev/null | tail -1)"
  [ -s "$pic" ] && echo "picture: $pic" && open "$pic" || echo "the picture could not be made; the log is safe"
fi
exit $rc
