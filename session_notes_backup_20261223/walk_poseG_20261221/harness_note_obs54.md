# Harness note for the robot session: the pose-G walk's observation is 54-D (2026-12-21)

For `deploy/` (owned by the robot session; nothing there was changed by this work).

Policy input, in this order (all as the 51-D walk before it):
base_ang_vel 3, projected_gravity 3, joint_pos 14 (minus the DEFAULT POSE = pose G, deploy/pose_G.json),
joint_vel 14, last action 14, twist command [vx, vy, wz] 3, then NEW:
head-look command 3 = [neck_pitch, head_pitch, head_yaw], deltas in rad from pose G.
- [0, 0, 0] = look straight ahead (trained with 25 % exact-zero samples).
- Trained caps: neck +-0.26 rad (+-15 deg), head pitch +-1.10, head yaw +-1.40; outside them is untrained.
- head_roll is not an input: the policy holds it at pose G.
- The head-look command is NOT added to the joint targets: the policy moves the head itself.
Action: 14 offsets from pose G, scaled as before. Leg P = 32.
Reference implementation: scripts/infer_policy.py (head_look_obs; head_offset[:3] is the command), set
automatically by scripts/phase_walk_rehearsal.py when the ONNX has 54 inputs.
