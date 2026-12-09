"""Turn Quest (WebXR) hand-joint positions into Wuji Hand 2 joint angles.

Only numpy here, so it imports in both the simulator (pixi) and the SDK (.venv) environments.

Input: 25 WebXR joint positions (metres, any world frame), in the order of JOINTS.
Output: 20 Wuji joint angles (rad) in the SDK order:
    thumb:  cmc_flex, cmc_abd, mcp, ip
    index/middle/ring/pinky: mcp_flex, mcp_abd, pip, dip

How each angle is found:
  * Finger bends (mcp_flex, pip, dip, thumb mcp/ip): the angle between neighbouring bones.
    mcp_flex is measured in the palm's frame so that bending toward the palm is positive.
  * Finger spread (mcp_abd): the sideways angle of the first finger bone relative to its
    metacarpal. Positive moves the finger toward the pinky, as on the Wuji model.
  * Thumb base (cmc_flex, cmc_abd): the direction of the thumb metacarpal in the palm frame is
    looked up in thumb_table.npz, built from Wuji's MuJoCo model by build_thumb_table.py.
"""
import os

import numpy as np

JOINTS = [
    "wrist",
    "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip",
    "index-finger-metacarpal", "index-finger-phalanx-proximal", "index-finger-phalanx-intermediate",
    "index-finger-phalanx-distal", "index-finger-tip",
    "middle-finger-metacarpal", "middle-finger-phalanx-proximal", "middle-finger-phalanx-intermediate",
    "middle-finger-phalanx-distal", "middle-finger-tip",
    "ring-finger-metacarpal", "ring-finger-phalanx-proximal", "ring-finger-phalanx-intermediate",
    "ring-finger-phalanx-distal", "ring-finger-tip",
    "pinky-finger-metacarpal", "pinky-finger-phalanx-proximal", "pinky-finger-phalanx-intermediate",
    "pinky-finger-phalanx-distal", "pinky-finger-tip",
]
J = {name: i for i, name in enumerate(JOINTS)}
FINGERS = ("index", "middle", "ring", "pinky")
JOINT_NAMES = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"] + [
    f"{f}_{j}" for f in FINGERS for j in ("mcp_flex", "mcp_abd", "pip", "dip")]
TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thumb_table.npz")


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def palm_frame(wrist, index_mcp, middle_mcp, pinky_mcp, handedness="left"):
    """Rows: forward (wrist -> middle knuckle), palmar (out of the palm), thumb side.

    The same construction is used for the human hand and the robot model, so directions
    expressed in this frame can be compared between them.
    """
    fwd = _unit(middle_mcp - wrist)
    across = index_mcp - pinky_mcp                     # points toward the thumb side
    palmar = _unit(np.cross(fwd, across))
    if handedness == "right":
        palmar = -palmar
    thumb_side = _unit(across - np.dot(across, fwd) * fwd - np.dot(across, palmar) * palmar)
    return np.stack([fwd, palmar, thumb_side])


def _angle(a, b):
    """Unsigned angle between two vectors."""
    c = np.dot(_unit(a), _unit(b))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


class Retargeter:
    def __init__(self, handedness="left", table_path=TABLE_PATH):
        self.handedness = handedness
        table = np.load(table_path)
        self.table_dirs = table["dirs"]          # (N, 3) thumb metacarpal direction in palm frame
        self.table_q = table["q"]                # (N, 2) cmc_flex, cmc_abd
        # Quest tracking reports finger bends of about 0.1 rad on a flat, open hand (measured on
        # the 2026-12-08 recording, 5th percentile). Subtract it so an open hand opens the robot.
        self.offset = np.zeros(20)
        self.offset[[2, 3]] = [0.15, 0.10]
        for k, (mcp, pip, dip) in enumerate([(0.0, 0.12, 0.08), (0.05, 0.15, 0.0),
                                             (0.0, 0.13, 0.06), (0.0, 0.15, 0.10)]):
            self.offset[[4 + 4 * k, 6 + 4 * k, 7 + 4 * k]] = [mcp, pip, dip]

    def thumb_base(self, d):
        """cmc_flex, cmc_abd whose thumb direction is closest to d (palm frame, unit)."""
        return self.table_q[int(np.argmax(self.table_dirs @ d))]

    def raw(self, p):
        """p: (25, 3) joint positions -> 20 joint angles (rad), before calibration."""
        p = np.asarray(p, dtype=float)
        R = palm_frame(p[J["wrist"]], p[J["index-finger-phalanx-proximal"]],
                       p[J["middle-finger-phalanx-proximal"]], p[J["pinky-finger-phalanx-proximal"]],
                       self.handedness)
        fwd, palmar, thumb_side = R
        q = np.zeros(20)

        # Thumb
        t = [p[J[n]] for n in ("thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip")]
        meta = t[1] - t[0]
        q[0:2] = self.thumb_base(_unit(R @ meta))
        q[2] = _angle(meta, t[2] - t[1])
        q[3] = _angle(t[2] - t[1], t[3] - t[2])

        # Fingers
        for k, f in enumerate(FINGERS):
            name = f"{f}-finger"
            m0, m1, m2, m3, tip = (p[J[f"{name}-{s}"]] for s in (
                "metacarpal", "phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip"))
            meta, prox, mid, dist = m1 - m0, m2 - m1, m3 - m2, tip - m3
            # Flexion plane of this finger: its metacarpal direction and the palm normal.
            m_dir = _unit(meta - np.dot(meta, palmar) * palmar)
            side = np.cross(palmar, m_dir)                 # perpendicular, in the palm plane
            if np.dot(side, thumb_side) < 0:
                side = -side                               # point toward the thumb
            i = 4 + 4 * k
            q[i] = np.arctan2(np.dot(prox, palmar), np.dot(prox, m_dir))           # mcp_flex
            in_plane = np.dot(prox, m_dir) * m_dir + np.dot(prox, side) * side
            q[i + 1] = -np.arctan2(np.dot(in_plane, side), np.dot(in_plane, m_dir))  # toward pinky = +
            q[i + 2] = _angle(prox, mid)                                            # pip
            q[i + 3] = _angle(mid, dist)                                            # dip
        return q

    def calibrate(self, open_q):
        """Make the given open-hand angles map to the robot's open pose (all zeros).

        Only the bend joints are offset; the thumb base and finger spread keep their
        direct mapping.
        """
        self.offset = np.zeros(20)
        bend = [2, 3] + [4 + 4 * k + j for k in range(4) for j in (0, 2, 3)]
        self.offset[bend] = np.asarray(open_q)[bend]

    def __call__(self, p):
        return self.raw(p) - self.offset
