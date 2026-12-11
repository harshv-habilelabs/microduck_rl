"""Phase-clock walking: scripted reference gait, baked reference table, phase rule.

See docs/phase_walk.md. `reference` is torch-free (numpy + json) so the training
env, scripts/infer_policy.py and a robot runtime can share one implementation.
"""
