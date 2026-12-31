#!/usr/bin/env bash
# Unpack robot_logs/team/ into robot_logs/ (ignored by git). Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
n=0
for f in robot_logs/team/*; do
  b=$(basename "$f")
  case "$b" in
    README.md) continue ;;
    *.gz) out="robot_logs/${b%.gz}"; [ -f "$out" ] || { gzip -dc "$f" > "$out"; n=$((n+1)); } ;;
    *)    out="robot_logs/$b";       [ -f "$out" ] || { cp "$f" "$out"; n=$((n+1)); } ;;
  esac
done
echo "unpacked $n files into robot_logs/ ($(ls robot_logs | wc -l | tr -d ' ') entries there now)"
