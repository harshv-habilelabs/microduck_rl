import sys, json, os
F = "/private/tmp/claude-501/s/137930389786/scratchpad/fit13"; sys.path.insert(0, F); import score as S
tags = sys.argv[1:] or ["base"] + sorted(os.listdir(F + "/v"))
for t in tags:
    dd = F + "/base" if t == "base" else f"{F}/v/{t}"
    if not all(os.path.exists(f"{dd}/{p}.json") for p in ("friend", "G", "neck")):
        print(t, "incomplete"); continue
    try:
        s = S.score(dd)
    except ZeroDivisionError:
        print(t, "all none"); continue
    rep = json.load(open(dd + "/friend.json"))["rep"]; w = s["widths"]
    print(f"{t:14s} rms13 {s['rms13']:.2f} rms12 {s['rms12']:.2f} neck {str(s['neck_raw']):6s} none {s['n_none']} stillG {s['still_G']:6.2f} "
          f"wF {w['friend neck_-15']},{w['friend neck_0']},{w['friend neck_+15']} wG {w['G neck_-15']},{w['G neck_0']},{w['G neck_+15']} {rep.get('head_lever_mm','')}")
