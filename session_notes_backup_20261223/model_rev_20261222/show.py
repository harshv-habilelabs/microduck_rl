import sys, numpy as np; sys.path.insert(0, "/private/tmp/claude-501/s/137930389786/scratchpad/servo")
import lf
def summary(p, tag):
    rows, out = lf.replay_table(p)
    b = lf.squat_bins(rows, out); h = lf.holds(rows, out)
    print(f"== {tag}: table loss {lf.table_loss(b):.2f}")
    for lean in (-8, 0, 8):
        s = f" lean {lean:+d}"
        for jn in ("left_knee", "right_knee"):
            for ps in ("down", "up"):
                B = [x for x in b if x["lean"] == lean and x["joint"] == jn and x["pas"] == ps]
                s += f" | {jn[0].upper()}K {ps:4s} duty r{np.mean([x['rd'] for x in B]):+5.0f} s{np.mean([x['sd'] for x in B]):+5.0f} err r{np.mean([x['re'] for x in B]):+.2f} s{np.mean([x['se'] for x in B]):+.2f}"
        print(s)
    for t in ("hip_pitch", "ankle"):
        B = [x for x in b if x["joint"].endswith(t)]
        print(f"  {t}: |duty err| {np.mean([abs(x['sd']-x['rd']) for x in B]):.0f} counts, |pos err diff| {np.mean([abs(x['se']-x['re']) for x in B]):.2f} deg")
    Bk = [x for x in b if x["joint"].endswith("knee")]
    print(f"  knee: |duty diff| {np.mean([abs(x['sd']-x['rd']) for x in Bk]):.0f} counts, |pos err diff| {np.mean([abs(x['se']-x['re']) for x in Bk]):.2f} deg")
    print("  static holds |err| robot vs sim (deg), per joint type:")
    for t in ("knee", "hip_pitch", "ankle"):
        H = [x for x in h if x["joint"].endswith(t)]
        print(f"   {t:9s} robot {np.mean([abs(x['re']) for x in H]):.2f}  sim {np.mean([abs(x['se']) for x in H]):.2f}  ratio {np.mean([abs(x['re']) for x in H])/max(1e-6,np.mean([abs(x['se']) for x in H])):.1f}   duty robot {np.mean([x['rd'] for x in H]):+.0f} sim {np.mean([x['sd'] for x in H]):+.0f}")
    R = lf.replay_table(p, "rises")
    for k, (rows, out) in enumerate(R):
        r = lf.rise_stats(rows, out)
        print(f"  rise {k}: " + " ".join(f"{jn[0].upper()}K err r{v['err_robot']:+.2f} s{v['err_sim']:+.2f} duty r{v['duty_robot']:+.0f} s{v['duty_sim']:+.0f} qRMS {v['q_rms']:.2f} jerk r{v["jerk_robot"]:.3f} s{v["jerk_sim"]:.3f} stuck r{v["stuck_robot"]:.2f} s{v["stuck_sim"]:.2f};" for jn, v in r.items() if jn != 'pitch') + f" pitch peak r{r['pitch']['robot']:.2f} s{r['pitch']['sim']:.2f}")
    return b, h
if __name__ == "__main__":
    summary({}, "shipped")
