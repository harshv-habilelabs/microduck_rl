"""RMS of the 12 tip points (friend + G) vs the robot facts, per model; prints the table."""
import json, sys, math
R = "/private/tmp/claude-501/s/137930389786/scratchpad/rev"
facts = json.load(open(sys.argv[1]))
rob = {"friend": facts["tip_windows_deg"]["value"], "G": facts["tip_windows_deg_G"]["value"]}
tags = sys.argv[2:]
rows = {}
for t in tags:
    v = {}
    for p in ("friend", "G"):
        r = json.load(open(f"{R}/tips_{t}_{p}.json"))
        for k, w in r["tips"].items():
            for dd in ("back", "forward"):
                v[f"{p} {k} {dd}"] = w[dd]
        v[f"{p} still pitch"] = r["still"]["pitch_deg"]; v[f"{p} still roll"] = r["still"]["roll_deg"]
        if "roll_per_hip_roll" in r: v["roll per hip roll"] = r["roll_per_hip_roll"]["slope"]
    err = [(v[f"{p} {k} {dd}"] - rob[p][k][dd]) for p in rob for k in rob[p] for dd in ("back", "forward")
           if v[f"{p} {k} {dd}"] is not None]
    n_none = sum(1 for p in rob for k in rob[p] for dd in ("back", "forward") if v[f"{p} {k} {dd}"] is None)
    v["RMS"] = math.sqrt(sum(e * e for e in err) / len(err)); v["n_none"] = n_none; v["mean_err"] = sum(err) / len(err)
    rows[t] = v
keys = list(rows[tags[0]])
print(f"{'':28s}" + "".join(f"{t:>9s}" for t in tags) + "    robot")
for k in keys:
    p = k.split()[0]
    rb = ""
    if p in rob and k.split()[1].startswith("neck"):
        rb = rob[p][k.split()[1]][k.split()[2]]
    print(f"{k:28s}" + "".join(f"{(rows[t][k] if rows[t][k] is not None else float('nan')):9.2f}" for t in tags) + f"    {rb}")
json.dump(rows, open(f"{R}/fit_rows.json", "w"), indent=1)
