#!/usr/bin/env python3
"""Touch test: can the Wuji Hand 2 feel your hand through its joints?

The fingertip tactile modules on this hand are offline, so touch has to show up in the joints:
effort (motor torque) rising, and joints pushed away from their targets. This holds the hand
open and records every joint-state frame (about 1,000 per second) while it prompts you through
timed steps: no touch, resting your hand in its palm, pressing its fingers, and a handshake.

RUN THIS YOURSELF: it powers the hand. Same gentle settings and safe startup/shutdown as
teleop.py (MIT_V2, kp=1, kd=0.03, low torque limits). Ctrl-C at any time disables the hand.

    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/tools/touch_test.py

Saves recordings/touch_test_<date>_<time>.npz (frames, phase labels, commanded pose).
"""
import argparse
import math
import os
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METAQUEST = os.path.dirname(HERE)
sys.path.insert(0, METAQUEST)
import teleop  # noqa: E402  (Real: safe connect / enable / disable / restore)

CONTROL_HZ = 100
RAMP_SPEED = 0.5   # rad/s: ease from wherever the hand is to open, slowly
# (seconds, label, what to tell the person)
PHASES = [
    (8, "settle", "Opening the hand. Don't touch it."),
    (10, "baseline", "Don't touch it: measuring the quiet level."),
    (8, "palm_rest", "Rest your hand LIGHTLY in its palm. Don't push the fingers."),
    (6, "release", "Take your hand away."),
    (8, "finger_press", "Gently press its fingers closed with your hand, then hold."),
    (6, "release", "Let go."),
    (8, "handshake", "Hold it like a handshake: your palm in its palm, fingers around."),
    (6, "release", "Let go."),
    (8, "finger_tap", "Tap its fingertips a few times, lightly."),
    (6, "release", "Let go. Almost done."),
]


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sn", help="connect to this serial number")
    args = parser.parse_args()
    args.headless = False

    def _terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)

    print(__doc__.split("RUN THIS")[0])
    from wuji_sdk import WujiHand2
    out = teleop.Real(args)          # connects, sets MIT_V2 gains + torque limits, enables, reads pose
    rows, labels = [], []
    target = np.zeros(20)            # the open pose
    phase_name = "settle"
    try:
        q_cmd = out.start.copy()
        max_step = RAMP_SPEED / CONTROL_HZ
        schedule, t = [], 0.0
        for seconds, label, prompt in PHASES:
            schedule.append((t, t + seconds, label, prompt))
            t += seconds
        total = t
        t0 = time.monotonic()
        k, shown = 0, None
        while True:
            now = time.monotonic() - t0
            if now >= total:
                break
            for start, end, label, prompt in schedule:
                if start <= now < end:
                    phase_name = label
                    if shown != (start, label):
                        shown = (start, label)
                        print(f"\n[{start:4.0f}-{end:3.0f} s]  {prompt}", flush=True)
                    left = end - now
                    break
            if k % CONTROL_HZ == 0:
                print(f"   {left:3.0f} s", end="\r", flush=True)
            q_cmd = q_cmd + np.clip(target - q_cmd, -max_step, max_step)
            out.publisher.send([out.JointCommand(float(p), 0.0, 0.0) for p in q_cmd])
            while (frame := out.sub.recv()) is not None:
                pos, vel, eff = np.full(20, np.nan), np.full(20, np.nan), np.full(20, np.nan)
                for j in frame.joints:
                    i = WujiHand2.nid_to_joint_index(j.nid)
                    pos[i], vel[i], eff[i] = j.position, j.velocity, j.effort
                rows.append(np.concatenate([[now], pos, vel, eff, q_cmd]))
                labels.append(phase_name)
            k += 1
            time.sleep(max(0.0, t0 + k / CONTROL_HZ - time.monotonic()))
        print("\nDone.")
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("\nStopped early.")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        out.close()                  # disable the hand and restore its settings first
        if rows:
            os.makedirs(os.path.join(METAQUEST, "recordings"), exist_ok=True)
            path = os.path.join(METAQUEST, "recordings", time.strftime("touch_test_%Y%m%d_%H%M%S.npz"))
            data = np.array(rows)
            np.savez(path, t=data[:, 0], position=data[:, 1:21], velocity=data[:, 21:41],
                     effort=data[:, 41:61], command=data[:, 61:81], phase=np.array(labels))
            print(f"Saved {len(rows)} frames to {path}")


if __name__ == "__main__":
    main()
