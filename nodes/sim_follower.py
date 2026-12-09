"""MuJoCo helper for wuji_driver_node.py's sim mode (runs in the pixi Python 3.11 environment).

Reads lines of 20 joint angles (rad) from stdin and drives Wuji's simulated left hand toward the
newest one with the same MIT_V2 law as the real hand, in real time. Exits when stdin closes
(the driver stopped) or the viewer window is closed.

    cd ~/wuji/wuji-sim && pixi run -e mujoco python ~/metaquest/nodes/sim_follower.py [--headless]
"""
import os
import sys
import threading
import time

import mujoco
import numpy as np
from wuji_sim import assets, framing, scene
from wuji_sim.platforms import mujoco as platform

sys.path.insert(0, os.path.expanduser("~/wuji/wuji-control"))
from poses import KD, KP  # noqa: E402

VIEW_HZ = 30


def main():
    headless = "--headless" in sys.argv
    asset = assets.resolve("left", None, strict=False)
    view = framing.view(asset.mjcf, "left", platform.PLATFORM, "tracking")
    loaded = platform.load(asset.mjcf, scene=lambda spec: scene.add_scene(spec, "left", view),
                           description_version=asset.expected_version)
    model, data = loaded.model, loaded.data
    act = list(loaded.actuator_ids)
    platform.set_mit_gains(loaded, np.full(20, KP), np.full(20, KD))
    dt = float(model.opt.timestep)

    latest = {"q": np.zeros(20), "open": True}

    def read_stdin():
        for line in sys.stdin:
            parts = line.split()
            if len(parts) == 20:
                try:
                    latest["q"] = np.array([float(x) for x in parts])
                except ValueError:
                    pass
        latest["open"] = False            # the driver closed the pipe: stop
    threading.Thread(target=read_stdin, daemon=True).start()

    with scene.Display(model, data, view, headless=headless) as display:
        t0, steps, next_view = time.perf_counter(), 0, 0.0
        while latest["open"] and (headless or display.is_running()):
            data.ctrl[act] = KP * latest["q"]
            mujoco.mj_step(model, data)
            steps += 1
            now = time.perf_counter() - t0
            if now >= next_view:
                display.sync()
                next_view = now + 1.0 / VIEW_HZ
            time.sleep(max(0.0, steps * dt - (time.perf_counter() - t0)))   # real time
    print("sim_follower: stopped")


if __name__ == "__main__":
    main()
