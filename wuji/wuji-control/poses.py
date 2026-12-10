"""Pose routine shared by sim_poses.py (MuJoCo) and real_poses.py (real hand).

Only numpy here, so it imports in both the sim (pixi) and the SDK (.venv) environments.

Joint order (same as the real hand / SDK, 4 per finger):
    thumb:  cmc_flex, cmc_abd, mcp, ip
    index/middle/ring/pinky: mcp_flex, mcp_abd, pip, dip
"""
import numpy as np

JOINT_COUNT = 20
KP, KD = 1.0, 0.03          # MIT_V2 gains, same units on sim and real hand (N*m/rad, N*m*s/rad)


def finger(mcp_flex=0.0, abd=0.0, pip=0.0, dip=0.0):
    return [mcp_flex, abd, pip, dip]


# 20 joint targets in radians, ordered thumb, index, middle, ring, pinky.
POSES = {
    "open":  [0.0] * 20,
    "fist":  [0.6, 0.4, 0.8, 0.6] + finger(1.4, 0, 1.6, 1.0) * 4,
    "point": [0.6, 0.4, 0.8, 0.6] + finger() + finger(1.4, 0, 1.6, 1.0) * 3,
    "pinch": [0.9, 0.8, 0.5, 0.5] + finger(0.7, 0, 0.6, 0.4) + finger() * 3,
}
# (pose, seconds to blend into it). The first entry is only the starting pose; its time is unused.
SEQUENCE = [("open", 0.0), ("fist", 1.5), ("open", 1.5), ("point", 1.5), ("pinch", 1.5), ("open", 1.5)]

# Left-hand joint ranges (rad) from the Wuji MuJoCo model, same order as above.
JOINT_RANGE = np.array(
    [[-1.19, 1.29], [-1.48, 0.70], [-1.05, 1.57], [-1.05, 1.57]]
    + [[-1.05, 1.57], [-0.70, 0.70], [-1.05, 2.09], [-1.05, 1.57]] * 4
)


def duration(sequence=SEQUENCE):
    return sum(seconds for _, seconds in sequence[1:])


def reference(t, sequence=SEQUENCE):
    """Smoothly blend between poses in sequence; returns (q_des, qd_des)."""
    start = np.array(POSES[sequence[0][0]], dtype=float)
    for name, seconds in sequence[1:]:
        goal = np.array(POSES[name], dtype=float)
        if t <= seconds:
            s = 0.5 - 0.5 * np.cos(np.pi * t / seconds)          # cosine ease 0 -> 1
            ds = 0.5 * np.pi / seconds * np.sin(np.pi * t / seconds)
            return start + (goal - start) * s, (goal - start) * ds
        t -= seconds
        start = goal
    return start, np.zeros(JOINT_COUNT)
