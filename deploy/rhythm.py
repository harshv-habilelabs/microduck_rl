"""python3 rhythm.py <play_..._full.csv>: did the stomp keep its rhythm? One line. The gait counts loop steps of 20 ms, so slow steps = slow gait."""
import csv, json, re, sys
f = sys.argv[1]; R = [r for r in csv.DictReader(open(f)) if " push" in r["label"] and r["tick_dt_ms"]]
if not R: sys.exit("rhythm: no stomp in this log")
o = json.load(open(f.replace("_full.csv", "_meta.json")))["args"]["play_opts"]; hz = float((re.search(r"hz=([\d.]+)", o) or [0, 50])[1])
out, bad = [], False
for l in dict.fromkeys(r["label"] for r in R):
    d = [float(r["tick_dt_ms"]) for r in R if r["label"] == l]; k = sum(d) / len(d) * hz / 1000; T = float(re.search(r"T([\d.]+)", l)[1])
    out.append(f"{k * T:.2f}"); bad |= abs(k - 1) > 0.02; want = T
print(f"measured cycle: {', '.join(out)} s (asked {want:.2f})" + ("   *** RHYTHM OFF: do not compare this run with the reference ***" if bad else "   rhythm OK"))
