"""The security cameras' near-field limit, in one place for the planner (cameras.py) and the GPU
session's depth check (isaac/gpu_session/session_runner.py, which runs in Isaac's own Python:
so this module imports nothing).

A camera's frame is blocked near the lens where a solid is closer than NEAR_REACH; a mount may
lose at most NEAR_BLOCK_MAX of the frame that way. Both are the GPU session's near-field filter
defaults (session_runner.py --nf-dist, --nf-max-share; now read from here), the values it used
when it found Lot_0046's FrontDoor camera behind its own coach lantern (Dec 8). They were a
judgement call when that filter was written, not derived from a standard or a measurement.
"""
NEAR_REACH = 1.5         # metres in front of the lens
NEAR_BLOCK_MAX = 0.05    # share of the frame that may be blocked within NEAR_REACH
