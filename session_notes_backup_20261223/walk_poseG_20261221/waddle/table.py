"""Summarise a waddle sweep. usage: table.py <sweep.json> [n]"""
import json, sys
r = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
runs = r["runs"]
up = [x for x in runs if not x["fell"]]
print(r["pose"], "runs", len(runs), "stayed up 20 s:", len(up))
for T in (0.8, 1.0, 1.2):
    s = [x for x in up if x["T"] == T]
    b = max(s, key=lambda x: (x["clear_min_mm"] or -9)) if s else None
    print(f"  T {T}: up {len(s)}/{sum(1 for x in runs if x['T'] == T)}; clean (min clearance >= 2 mm): "
          f"{sum(1 for x in s if (x['clear_min_mm'] or -9) >= 2)}; best min/med clearance "
          f"{b and b['clear_min_mm']}/{b and b['clear_med_mm']} at sway {b and b['sway_deg']} lift {b and b['lift_mm']} c {b and b['c']}")
print("best by min clearance (stayed up):")
print("  T    sway lift  c      clr min/med  L/R          roll pk pitch pk knee lag hiproll lag drift")
for x in sorted(up, key=lambda x: -(x["clear_min_mm"] or -9))[:n]:
    print(f"  {x['T']:<4} {x['sway_deg']:>4} {x['lift_mm']:>4}  {x['c']:<6} {x['clear_min_mm']:>5}/{x['clear_med_mm']:<6} {str(x['clear_L_R']):<12} "
          f"{x['roll_pk']:>7} {x['pitch_pk']:>8} {x['knee_lag_p95']:>8} {x['roll_lag_p95']:>11} {x['drift_mm']:>5}")
fl = [x for x in runs if x["fell"]]
if fl: print("fell:", sorted({(x["T"], x["sway_deg"], x["lift_mm"]) for x in fl}))
