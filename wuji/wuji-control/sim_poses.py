"""Drive the simulated Wuji Hand 2 (MuJoCo) through named poses.

Run from ~/wuji/wuji-sim:
    pixi run -e mujoco python ~/wuji/wuji-control/sim_poses.py            # opens a viewer window
    pixi run -e mujoco python ~/wuji/wuji-control/sim_poses.py --headless # writes a video instead

The poses, the routine and the gains live in poses.py, shared with real_poses.py (real hand).
"""
import sys
import time

import mujoco
import numpy as np
from wuji_sim import assets, framing, mit, records, scene
from wuji_sim.platforms import mujoco as platform

from poses import KD, KP, duration, reference

HAND = "left"
VIDEO_FPS = 25


def main():
    headless = "--headless" in sys.argv
    asset = assets.resolve(HAND, None, strict=False)
    view = framing.view(asset.mjcf, HAND, platform.PLATFORM, "tracking")
    loaded = platform.load(asset.mjcf, scene=lambda spec: scene.add_scene(spec, HAND, view),
                           description_version=asset.expected_version)
    model, data = loaded.model, loaded.data
    names, n = list(loaded.joint_names), len(loaded.joint_names)
    qpos_adr, dof_adr, act = list(loaded.qpos_adr), list(loaded.dof_adr), list(loaded.actuator_ids)
    tau_limit = np.array(loaded.tau_limit)
    kp, kd, tau_ff = np.full(n, KP), np.full(n, KD), np.zeros(n)
    platform.set_mit_gains(loaded, kp, kd)

    dt = float(model.opt.timestep)
    total = duration()
    steps = round(total / dt)
    frame_steps = round(1.0 / (VIDEO_FPS * dt))
    run = records.RunRecord(platform=platform.PLATFORM, demo="90_sim_poses", hand=HAND,
                            output_dir=None, argv=sys.argv)

    with scene.SceneRenderer(model, *view.render_size) as renderer, \
         scene.Display(model, data, view, headless=headless) as display, \
         run.open_video(scene.PREVIEW_CAMERA, VIDEO_FPS) as video:
        max_err = np.zeros(n)
        t0 = time.perf_counter()
        for step in range(steps):
            q_des, qd_des = reference(step * dt)
            # This is the "send a command" line: MIT_V2 target -> actuator input.
            data.ctrl[act] = kp * q_des + kd * qd_des + tau_ff
            mujoco.mj_step(model, data)
            max_err = np.maximum(max_err, np.abs(q_des - data.qpos[qpos_adr]))
            if (step + 1) % frame_steps == 0:
                video.append(renderer.render(data, scene.PREVIEW_CAMERA))
                display.sync()
                if not headless:   # run in real time when a window is open
                    time.sleep(max(0.0, (step + 1) * dt - (time.perf_counter() - t0)))
        video_path = video.path
    print("video:", video_path)
    worst = np.argsort(max_err)[::-1][:3]
    print("largest tracking errors (rad):", {names[i]: round(float(max_err[i]), 3) for i in worst})


if __name__ == "__main__":
    main()
