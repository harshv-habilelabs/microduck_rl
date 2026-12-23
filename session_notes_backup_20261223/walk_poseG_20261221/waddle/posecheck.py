"""Pose and lift-IK check for waddle.py. usage: posecheck.py <checkout>"""
import sys, math, os
W = sys.argv[1]
sys.argv = [sys.argv[0], W, "/dev/null", "G"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "waddle.py")).read().split("POSEDEF = make_pose(POSE)")[0]
exec(src)
for name in ("G", "k10", "k20"):
    q, pitch, z = make_pose(name)
    mm, dd = fk_model(); set_pose(mm, dd, q, z, pitch)
    com = dd.subtree_com[1]
    fx = [dd.site_xpos[mm.site(f"{s}_foot").id][0] for s in SIDES]
    fp = [math.degrees(foot_pitch(dd.site_xmat[mm.site(f"{s}_foot").id].reshape(3, 3))) for s in SIDES]
    off = lift_offsets(q, z, pitch, 0.010)
    print(name, "L knee/hip/ankle", [round(math.degrees(q[f"left_{j}"]), 1) for j in ("knee", "hip_pitch", "ankle")],
          "R", [round(math.degrees(q[f"right_{j}"]), 1) for j in ("knee", "hip_pitch", "ankle")],
          "| trunk z %.1f mm | CoM x - foot x %.1f / %.1f mm | foot pitch %.1f / %.1f deg | lowest sole %.2f mm"
          % (1000 * z, 1000 * (com[0] - fx[0]), 1000 * (com[0] - fx[1]), fp[0], fp[1], 1000 * lowest_sole(mm, dd)),
          "| 10 mm lift offsets L", [round(math.degrees(v), 1) for v in off["left"]])
