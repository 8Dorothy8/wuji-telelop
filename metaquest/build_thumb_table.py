"""Build thumb_table.npz: thumb metacarpal direction (palm frame) for a grid of thumb-base angles.

Uses Wuji's MuJoCo model of the left hand. Run once from ~/wuji/wuji-sim:
    pixi run -e mujoco python ~/metaquest/build_thumb_table.py
"""
import os
import sys

import mujoco
import numpy as np
from wuji_sim import assets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget import TABLE_PATH, palm_frame  # noqa: E402

STEP = 0.02  # rad


def main():
    asset = assets.resolve("left", None, strict=False)
    m = mujoco.MjModel.from_xml_path(str(asset.mjcf))
    d = mujoco.MjData(m)
    body = lambda name: m.body(name).id
    jq = lambda name: m.jnt_qposadr[m.joint(name).id]
    flex, abd = jq("l_thumb_cmc_flex"), jq("l_thumb_cmc_abd")
    base, tip = body("l_thumb_proximal"), body("l_thumb_middle")

    mujoco.mj_forward(m, d)
    R = palm_frame(d.xpos[body("l_wrist")], d.xpos[body("l_index_finger_proximal")],
                   d.xpos[body("l_middle_finger_proximal")], d.xpos[body("l_pinky_proximal")], "left")

    lo_f, hi_f = m.jnt_range[m.joint("l_thumb_cmc_flex").id]
    lo_a, hi_a = m.jnt_range[m.joint("l_thumb_cmc_abd").id]
    dirs, qs = [], []
    for qf in np.arange(lo_f, hi_f + 1e-9, STEP):
        for qa in np.arange(lo_a, hi_a + 1e-9, STEP):
            d.qpos[:] = 0
            d.qpos[flex], d.qpos[abd] = qf, qa
            mujoco.mj_kinematics(m, d)
            v = d.xpos[tip] - d.xpos[base]
            dirs.append(R @ (v / np.linalg.norm(v)))
            qs.append((qf, qa))
    dirs, qs = np.array(dirs), np.array(qs)
    np.savez(TABLE_PATH, dirs=dirs, q=qs)
    zero = dirs[np.argmin(np.abs(qs).sum(1))]
    print(f"wrote {TABLE_PATH}: {len(qs)} entries; thumb direction at 0,0 (fwd, palmar, thumb-side) = {np.round(zero, 2)}")


if __name__ == "__main__":
    main()
