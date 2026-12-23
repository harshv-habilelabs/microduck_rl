import sys, os, re, json
F = "/private/tmp/claude-501/s/137930389786/scratchpad/fit13"; sys.path.insert(0, F); import score as S
V = sys.argv[1]; suf = sys.argv[2]
R = {}
for t in os.listdir(f"{F}/{V}"):
    if not t.endswith(suf): continue
    mo = re.match(r"t([0-9.]+)_h([0-9.]+)_", t)
    try: s = S.score(f"{F}/{V}/{t}")
    except Exception as e: continue
    R[(float(mo.group(1)), float(mo.group(2)))] = s
fs = sorted({k[0] for k in R}); bs = sorted({k[1] for k in R})
print("toe\\heel " + "".join(f"{b:>13g}" for b in bs))
for f in fs:
    print(f"{f:>8g} " + "".join((f"{R[(f,b)]['rms13']:6.2f}/{R[(f,b)]['neck_raw']}" if (f,b) in R else "-").rjust(13) for b in bs))
k = min(R, key=lambda k: R[k]["rms13"]); s = R[k]
print("best", k, f"rms13 {s['rms13']:.2f} rms12 {s['rms12']:.2f} neck {s['neck_raw']} stillG {s['still_G']:.2f} none {s['n_none']}", s["widths"])
for name, (sv, rv) in s["vals"].items(): print(f"   {name:24s} sim {sv} robot {rv}")
