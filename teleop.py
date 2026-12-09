#!/usr/bin/env python3
"""Move the Wuji Hand 2 with your own hand, tracked by the Meta Quest 3.

The Quest page (index.html) streams your hand's joint positions to this program; retarget.py turns
them into the robot's 20 joint angles; this program sends them out, smoothed and speed-limited.

Three outputs:
    preview   prints the joint angles; nothing moves (any Python with numpy)
    sim       drives Wuji's MuJoCo simulator
    real      drives the real hand

    cd ~/metaquest && python3 teleop.py preview
    cd ~/wuji/wuji-sim && pixi run -e mujoco python ~/metaquest/teleop.py sim
    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/teleop.py real

Add --replay recordings/<file>.csv to play back a recording instead of the live headset.
Only one program can serve the Quest page at a time: stop server.py before running this.

Safety (real hand): the same MIT_V2 gains and torque limits as real_poses.py, targets clamped
inside the joint ranges, joint speed capped (--max-speed), and the hand holds its last pose
whenever tracking is lost. Ctrl-C disables the hand and restores its settings.
"""
import argparse
import csv
import math
import os
import signal
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WUJI_CONTROL = os.path.expanduser("~/wuji/wuji-control")
sys.path[:0] = [HERE, WUJI_CONTROL]

from poses import JOINT_RANGE, KD, KP  # noqa: E402
from retarget import JOINT_NAMES, JOINTS, Retargeter  # noqa: E402

CONTROL_HZ = 100
STALE_SECONDS = 0.25     # no new hand data for this long = tracking lost: hold the last pose
SMOOTH_SECONDS = 0.06    # low-pass time constant on the targets
RANGE_MARGIN = 0.05      # rad kept away from each end of the robot's joint ranges
BEND_MIN = -0.1          # don't hyperextend bend joints more than this (rad)
SPREAD_MAX = 0.5         # cap finger spread (rad); the robot allows 0.7

LO = JOINT_RANGE[:, 0] + RANGE_MARGIN
HI = JOINT_RANGE[:, 1] - RANGE_MARGIN
BEND = [2, 3] + [4 + 4 * k + j for k in range(4) for j in (0, 2, 3)]
SPREAD = [5 + 4 * k for k in range(4)]
LO[BEND] = np.maximum(LO[BEND], BEND_MIN)
LO[SPREAD], HI[SPREAD] = -SPREAD_MAX, SPREAD_MAX


def clamp(q):
    return np.clip(q, LO, HI)


# ----------------------------------------------------------------------------- hand data sources

class LiveSource:
    """Serves the Quest page and keeps the newest frame of the chosen hand."""

    def __init__(self, hand):
        from server import Handler, make_server
        self.hand, self.lock = hand, threading.Lock()
        self.latest, self.stamp, self.frames = None, 0.0, 0
        Handler.on_hand = self._on_hand
        self.httpd = make_server(https=True)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        print("Open https://10.42.0.1:8443 in the headset, press Start, and show your "
              f"{hand} hand.")

    def _on_hand(self, body):
        flat = body.get(self.hand)
        if flat and len(flat) == 75:
            with self.lock:
                self.latest, self.stamp = np.array(flat, dtype=float).reshape(25, 3), time.monotonic()
                self.frames += 1

    def get(self):
        with self.lock:
            return self.latest, time.monotonic() - self.stamp

    def done(self):
        return False

    def close(self):
        self.httpd.shutdown()


class RosSource:
    """Subscribes to the ROS 2 topic /quest/<hand>_hand (geometry_msgs/msg/PoseArray, 25 joint poses in
    retarget.JOINTS order), which the Quest page publishes through rosbridge when opened with ?ros.

    Still serves the Quest page itself, so the headset has something to load; the hand data comes
    over ROS, not over the page's HTTP connection.
    """

    def __init__(self, hand):
        if os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST":
            print("WARNING: ROS_AUTOMATIC_DISCOVERY_RANGE is not LOCALHOST, so ROS programs on other computers "
                  "on this network could publish to the hand topic. See the setup notes.", file=sys.stderr)
        import rclpy
        from geometry_msgs.msg import PoseArray
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from server import make_server
        self.rclpy, self.lock = rclpy, threading.Lock()
        self.latest, self.stamp, self.frames = None, 0.0, 0
        # Keep our own Ctrl-C handling (clean stop of the real hand) instead of rclpy's.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("wuji_teleop")
        self.topic = f"/quest/{hand}_hand"
        self.node.create_subscription(PoseArray, self.topic, self._on_msg, 1)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        from rclpy.executors import ExternalShutdownException

        def spin():
            try:
                self.executor.spin()
            except ExternalShutdownException:
                pass                         # normal: close() shut ROS down
        self.spin_thread = threading.Thread(target=spin, daemon=True)
        self.spin_thread.start()
        self.httpd = make_server(https=True)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        print(f"Subscribed to ROS 2 topic {self.topic}. Open https://10.42.0.1:8443/?ros in the headset, "
              f"press Start, and show your {hand} hand.")

    def _on_msg(self, msg):
        if len(msg.poses) != 25:
            return
        p = np.array([[q.position.x, q.position.y, q.position.z] for q in msg.poses])
        with self.lock:
            self.latest, self.stamp = p, time.monotonic()
            self.frames += 1

    def get(self):
        with self.lock:
            return self.latest, time.monotonic() - self.stamp

    def done(self):
        return False

    def close(self):
        self.httpd.shutdown()
        # Stop spinning and wait for the spin thread to finish before tearing the node down;
        # destroying it while the thread still runs crashes rclpy ("terminate called ...").
        self.rclpy.try_shutdown()            # wakes the executor so spin() returns
        self.spin_thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()


class ReplaySource:
    """Plays a recordings/*.csv file back in real time."""

    def __init__(self, path, hand):
        frames = {}
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["hand"] == hand:
                    frames.setdefault(float(r["t_ms"]), {})[r["joint"]] = (float(r["x"]), float(r["y"]), float(r["z"]))
        items = sorted((t, f) for t, f in frames.items() if len(f) == 25)
        if not items:
            raise SystemExit(f"no complete {hand}-hand frames in {path}")
        self.t = np.array([t for t, _ in items]) / 1000.0
        self.t -= self.t[0]
        self.p = np.array([[f[j] for j in JOINTS] for _, f in items])
        self.t0 = time.monotonic()
        self.frames = len(items)
        print(f"Replaying {len(items)} {hand}-hand frames ({self.t[-1]:.1f} s) from {path}")

    def get(self):
        now = time.monotonic() - self.t0
        i = int(np.searchsorted(self.t, now, side="right")) - 1
        if i < 0:
            return None, math.inf
        return self.p[i], now - self.t[i]

    def done(self):
        return time.monotonic() - self.t0 > self.t[-1] + 0.5

    def close(self):
        pass


# ----------------------------------------------------------------------------- outputs

class Preview:
    def __init__(self, args):
        self.next_print = 0.0

    def start_pose(self):
        return np.zeros(20)

    def send(self, q, tracking):
        now = time.monotonic()
        if now >= self.next_print:
            self.next_print = now + 0.2
            state = "tracking" if tracking else "HOLD (no hand)"
            groups = [q[i:i + 4] for i in range(0, 20, 4)]
            print(f"{state:15s} " + " | ".join(" ".join(f"{x:+.2f}" for x in g) for g in groups), flush=True)

    def running(self):
        return True

    def close(self):
        pass


class Sim:
    """Wuji's MuJoCo model, driven with the same MIT_V2 law as sim_poses.py."""

    def __init__(self, args):
        import mujoco
        from wuji_sim import assets, framing, records, scene
        from wuji_sim.platforms import mujoco as platform
        self.mujoco = mujoco
        asset = assets.resolve("left", None, strict=False)
        view = framing.view(asset.mjcf, "left", platform.PLATFORM, "tracking")
        loaded = platform.load(asset.mjcf, scene=lambda spec: scene.add_scene(spec, "left", view),
                               description_version=asset.expected_version)
        self.model, self.data = loaded.model, loaded.data
        self.act = list(loaded.actuator_ids)
        platform.set_mit_gains(loaded, np.full(20, KP), np.full(20, KD))
        self.substeps = max(1, round(1.0 / (CONTROL_HZ * self.model.opt.timestep)))
        self.headless = args.headless
        self.renderer = scene.SceneRenderer(self.model, *view.render_size)
        self.display = scene.Display(self.model, self.data, view, headless=self.headless)
        self.video = None
        if self.headless:
            run = records.RunRecord(platform=platform.PLATFORM, demo="91_quest_teleop", hand="left",
                                    output_dir=None, argv=sys.argv)
            self.video_ctx = run.open_video(scene.PREVIEW_CAMERA, 25)
            self.video = self.video_ctx.__enter__()
            self.camera = scene.PREVIEW_CAMERA
        self.tick = 0

    def start_pose(self):
        return np.zeros(20)

    def send(self, q, tracking):
        self.data.ctrl[self.act] = KP * q
        for _ in range(self.substeps):
            self.mujoco.mj_step(self.model, self.data)
        self.tick += 1
        if self.tick % (CONTROL_HZ // 25) == 0:
            if self.video is not None:
                self.video.append(self.renderer.render(self.data, self.camera))
            self.display.sync()

    def running(self):
        return self.headless or self.display.is_running()

    def close(self):
        if self.video is not None:
            self.video_ctx.__exit__(None, None, None)
            print("video:", self.video.path)
        self.display.close()
        self.renderer.__exit__(None, None, None)


class Real:
    """The real Wuji Hand 2. Setup and cleanup follow real_poses.py."""

    def __init__(self, args):
        from wuji_sdk import ControlMode, JointCommand, SdkManager, WujiHand2
        import real_poses as rp
        self.ControlMode, self.JointCommand, self.rp = ControlMode, JointCommand, rp
        self.manager = self.hand = self.publisher = self.sub = None
        self.original = None
        operation = "initialize SDK"
        try:
            self.manager = SdkManager.instance()
            operation = "connect"
            device = (self.manager.connect(sn=args.sn, device_name="quest_teleop") if args.sn
                      else self.manager.auto_connect(device_name="quest_teleop"))
            if not isinstance(device, WujiHand2):
                raise RuntimeError(f"expected Wuji Hand 2, got {type(device).__name__}")
            self.hand = device
            print(f"Connected: {self.hand.serial_number}")
            operation = "check online joints"
            if int(self.hand.online_joints_count().get()) != 20:
                raise RuntimeError("all 20 joints must be online")
            operation = "disable joints"
            self.hand.disable()
            operation = "read current control mode"
            try:
                original_mode = self.hand.control_mode().get()
            except Exception:
                original_mode = None
            operation = "set MIT_V2 mode"
            self.hand.control_mode().set(ControlMode.MitV2)
            operation = "read current MIT_V2 gains and effort limits"
            self.original = (original_mode, list(self.hand.effort_limit().get()),
                             [(g.kp, g.kd) for g in self.hand.mit_params().get()])
            operation = "set MIT_V2 gains and torque limits"
            self.hand.mit_params().set((KP, KD))
            self.hand.effort_limit().set(rp.TORQUE_LIMITS_NM)
            rp.verify(self.hand)
            operation = "enable joints"
            self.hand.enable()
            rp.wait_enabled(self.hand)
            operation = "read joint positions"
            self.sub = self.hand.joint_states().subscribe()
            self.start = rp.read_positions(self.sub)
            self.publisher = self.hand.joint_command().publish()
        except BaseException as error:
            print(f"{operation} failed: {error}", file=sys.stderr)
            self.close()
            raise SystemExit(1)

    def start_pose(self):
        return self.start.copy()     # the measured pose; the speed cap brings it into range gently

    def send(self, q, tracking):
        self.publisher.send([self.JointCommand(float(p), 0.0, 0.0) for p in q])
        self.start = self.rp.drain_positions(self.sub, self.start)   # keep the queue empty

    def running(self):
        return True

    def close(self):
        ok = True
        for closable in (self.publisher, self.sub):
            if closable is not None:
                try:
                    closable.close()
                except Exception as error:
                    print(f"close failed: {error}", file=sys.stderr)
                    ok = False
        if self.hand is not None:
            try:
                self.hand.disable()
                if self.original is not None:
                    mode, limits, gains = self.original
                    self.hand.mit_params().set(gains)
                    self.hand.effort_limit().set(limits)
                    if mode is not None and mode not in (self.ControlMode.Off, self.ControlMode.MitV2):
                        self.hand.control_mode().set(mode)
                print("Hand disabled and its settings restored.")
            except Exception as error:
                print(f"disable/restore failed: {error}. Check the hand's mode, gains and effort limits, "
                      "or power-cycle it, before running other programs.", file=sys.stderr)
                ok = False
        if self.manager is not None:
            try:
                self.manager.disconnect_all()
            except Exception as error:
                print(f"disconnect failed: {error}", file=sys.stderr)
                ok = False
        self.hand = None
        return ok


# ----------------------------------------------------------------------------- main loop

def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n")[0])
    parser.add_argument("output", choices=["preview", "sim", "real"])
    parser.add_argument("--replay", metavar="CSV", help="play a recording instead of the live headset")
    parser.add_argument("--source", choices=["http", "ros"], default="http",
                        help="live hand data over the page's HTTP connection (default) or the ROS 2 topic "
                             "/quest/<hand>_hand (needs rosbridge; open the page with ?ros)")
    parser.add_argument("--hand", choices=["left", "right"], default="left",
                        help="which of your hands to follow (the robot is a left hand)")
    parser.add_argument("--max-speed", type=float, default=2.0, help="joint speed cap, rad/s (default 2)")
    parser.add_argument("--headless", action="store_true", help="sim: write a video instead of opening a window")
    parser.add_argument("--sn", help="real: connect to this serial number")
    args = parser.parse_args()
    if not 0 < args.max_speed <= 6:
        parser.error("--max-speed must be in (0, 6] rad/s")
    if args.hand == "right":
        print("Note: following your RIGHT hand on a LEFT robot hand: the motion is mirrored.")

    def _terminate(*_):
        raise KeyboardInterrupt      # a kill/terminate signal gets the same clean stop as Ctrl-C
    signal.signal(signal.SIGTERM, _terminate)

    retarget = Retargeter(handedness=args.hand)
    out = {"preview": Preview, "sim": Sim, "real": Real}[args.output](args)
    source = None
    try:
        if args.replay:
            source = ReplaySource(args.replay, args.hand)
        elif args.source == "ros":
            source = RosSource(args.hand)
        else:
            source = LiveSource(args.hand)
        q_cmd = out.start_pose()
        target = q_cmd.copy()
        alpha = 1.0 - math.exp(-1.0 / (CONTROL_HZ * SMOOTH_SECONDS))
        max_step = args.max_speed / CONTROL_HZ
        was_tracking = None
        print(f"Running {args.output} at {CONTROL_HZ} Hz, joint speed cap {args.max_speed} rad/s. Ctrl-C stops.")
        t0 = time.monotonic()
        k = 0
        while out.running() and not source.done():
            p, age = source.get()
            tracking = p is not None and age < STALE_SECONDS
            if tracking:
                target = clamp(retarget(p))
            if tracking != was_tracking and args.output != "preview":
                print("tracking your hand" if tracking else "no hand data: holding the last pose", flush=True)
            was_tracking = tracking
            step = np.clip(alpha * (target - q_cmd), -max_step, max_step)
            q_cmd = q_cmd + step     # target is clamped; q_cmd approaches it at the capped speed
            out.send(q_cmd, tracking)
            k += 1
            time.sleep(max(0.0, t0 + k / CONTROL_HZ - time.monotonic()))
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl-C must not cut cleanup short
        print("Stopped.")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # The robot first: disable the hand and restore its settings before anything else can fail.
        out.close()
        if source is not None:
            try:
                source.close()
            except Exception as error:
                print(f"closing the hand-data source failed: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
