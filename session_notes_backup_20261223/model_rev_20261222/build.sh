#!/bin/bash
# Rebuild the robot XMLs from a checkout's cad/ in a scratch copy (the checkout is not written).
# usage: build.sh <checkout> <outdir> [total_com_shift_mm]     -> <outdir>/robot holds the regenerated robot dir
set -e
W="$1"; O="$2"; I="$W/../cad_inputs"
rm -rf "$O"; mkdir -p "$O"
cp -R "$W/cad" "$O/cad"; cp -R "$I/feetech" "$O/cad/head/feetech"
if [ -n "$3" ]; then sed -i '' -E "s/^TOTAL_COM_SHIFT_MM = [0-9.]+/TOTAL_COM_SHIFT_MM = $3/" "$O/cad/measured_model.py"; grep "^TOTAL_COM_SHIFT_MM" "$O/cad/measured_model.py"; fi
# what-if knobs (scratch copy only): SERVO_G=55 sets ST3215_G; MASS_USE=cad_friend_g picks the
# part-mass table's column and turns the uniform calibration off
if [ -n "$SERVO_G" ]; then sed -i '' -E "s/^ST3215_G = [0-9.]+/ST3215_G = $SERVO_G/" "$O/cad/build_mjcf.py"; grep "^ST3215_G" "$O/cad/build_mjcf.py"; fi
if [ -n "$MASS_USE" ]; then /usr/bin/python3 -I -c "import json,sys; p=sys.argv[1]; t=json.load(open(p)); t['use']=sys.argv[2]; t['calibrate']=False; json.dump(t,open(p,'w'),indent=1)" "$O/cad/part_masses.json" "$MASS_USE"; fi
# HEAD_MOM=<kg m>: pin the head-subtree moment about the neck to this absolute value (the measured
# one) instead of HEAD_MOMENT_SCALE x this model's own moment (a ratio to the calibrated model)
if [ -n "$HEAD_MOM" ]; then /usr/bin/python3 -I -c "import sys; p=sys.argv[1]; t=open(p).read(); a='    kmass = (HEAD_G / 1000.0) / mh'; assert t.count(a)==1; open(p,'w').write(t.replace(a, '    target = target * (' + sys.argv[2] + ' / np.linalg.norm(target))\n' + a))" "$O/cad/measured_model.py" "$HEAD_MOM"; grep -n "np.linalg.norm(target))$" "$O/cad/measured_model.py"; fi
cp -R "$W/src/mjlab_microduck/robot/microduck" "$O/robot"
PY="$W/../md_cloud_wt/.venv/bin/python"
cd "$O"
"$PY" -I cad/build_mjcf.py "$I/asm_v3" "$I/asm_v3" --head-dir "$I/head" --robot-dir "$O/robot" --report "$O/report_batt.json" > "$O/b1.log" 2>&1
"$PY" -I cad/build_mjcf.py "$I/asm_v3" --no-battery --head-dir "$I/head" --robot-dir "$O/robot" --report "$O/report.json" > "$O/b2.log" 2>&1
echo BUILD_OK
