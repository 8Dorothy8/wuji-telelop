#!/usr/bin/env python3
"""ROS 2 driver node for the Wuji Hand 2: the only node that touches the hardware.

Subscribes:  /wuji/joint_target   sensor_msgs/JointState  20 joint targets (rad), from any source
                                                          (quest_retarget_node today; a glove or policy later)
Publishes:   /wuji/joint_command  sensor_msgs/JointState  what was actually sent, after the safety layer
             /wuji/joint_states   sensor_msgs/JointState  joint angles measured by the hand (real mode only)

Safety lives here, so every source is limited the same way: targets are clamped to safe joint
ranges, smoothed, and speed-capped (--max-speed); if targets stop arriving for 0.25 s the hand
holds its last pose; Ctrl-C disables the hand and restores its settings BEFORE ROS is shut down.

Run it yourself in a terminal (it moves hardware in real mode):
    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/nodes/wuji_driver_node.py preview
    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/nodes/wuji_driver_node.py sim
    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/nodes/wuji_driver_node.py real
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # ~/metaquest

import teleop  # noqa: E402  (reuses the tested safety constants and the Preview / Real outputs)
from retarget import JOINT_NAMES  # noqa: E402

CONTROL_HZ = teleop.CONTROL_HZ
STALE_SECONDS = teleop.STALE_SECONDS
SMOOTH_SECONDS = teleop.SMOOTH_SECONDS
WUJI_SIM = os.path.expanduser("~/wuji/wuji-sim")


class SimProcess:
    """The MuJoCo simulator runs on Python 3.11 (pixi), which can't load ROS 2 (Python 3.12), so it
    runs as a helper process (sim_follower.py) and gets the 20 commanded angles over a pipe."""

    def __init__(self, args):
        cmd = ["pixi", "run", "-e", "mujoco", "python", "-u", os.path.join(HERE, "sim_follower.py")]
        if args.headless:
            cmd.append("--headless")
        self.proc = subprocess.Popen(cmd, cwd=WUJI_SIM, stdin=subprocess.PIPE, text=True,
                                     start_new_session=True)   # our Ctrl-C handling stops it, not the terminal

    def start_pose(self):
        return np.zeros(20)

    def send(self, q, tracking):
        try:
            self.proc.stdin.write(" ".join(f"{x:.5f}" for x in q) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def measured(self):
        return None

    def running(self):
        return self.proc.poll() is None

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


def make_output(args):
    if args.output == "preview":
        out = teleop.Preview(args)
        out.measured = lambda: None
    elif args.output == "sim":
        out = SimProcess(args)
    else:
        out = teleop.Real(args)
        out.measured = lambda: out.start          # newest measured angles, kept fresh by Real.send()
    return out


class DriverNode:
    def __init__(self):
        import rclpy
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        self.rclpy, self.JointState = rclpy, JointState
        if os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST":
            print("WARNING: ROS_AUTOMATIC_DISCOVERY_RANGE is not LOCALHOST: ROS programs on other computers "
                  "on this network could send targets to the hand.", file=sys.stderr)
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # we handle Ctrl-C ourselves
        self.node = rclpy.create_node("wuji_driver")
        self.lock = threading.Lock()
        self.target, self.stamp, self.rejected = None, 0.0, 0
        self.node.create_subscription(JointState, "/wuji/joint_target", self._on_target, 1)
        self.pub_cmd = self.node.create_publisher(JointState, "/wuji/joint_command", 10)
        self.pub_meas = self.node.create_publisher(JointState, "/wuji/joint_states", 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        def spin():
            try:
                self.executor.spin()
            except ExternalShutdownException:
                pass
        self.spin_thread = threading.Thread(target=spin, daemon=True)
        self.spin_thread.start()

    def _on_target(self, msg):
        q = np.array(msg.position, dtype=float)
        if len(q) != 20 or not np.all(np.isfinite(q)) or (msg.name and list(msg.name) != JOINT_NAMES):
            self.rejected += 1
            if self.rejected in (1, 10, 100) or self.rejected % 1000 == 0:
                self.node.get_logger().warn(
                    f"ignored {self.rejected} bad /wuji/joint_target message(s): need 20 finite positions"
                    f" in the order {JOINT_NAMES[0]} ... {JOINT_NAMES[-1]}")
            return
        with self.lock:
            self.target, self.stamp = q, time.monotonic()

    def latest(self):
        with self.lock:
            return self.target, time.monotonic() - self.stamp

    def publish(self, pub, q):
        msg = self.JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = [float(x) for x in q]
        pub.publish(msg)

    def close(self):
        self.rclpy.try_shutdown()
        self.spin_thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n")[0])
    parser.add_argument("output", choices=["preview", "sim", "real"])
    parser.add_argument("--max-speed", type=float, default=2.0, help="joint speed cap, rad/s (default 2)")
    parser.add_argument("--headless", action="store_true", help="sim: no viewer window")
    parser.add_argument("--sn", help="real: connect to this serial number")
    args = parser.parse_args()
    if not 0 < args.max_speed <= 6:
        parser.error("--max-speed must be in (0, 6] rad/s")

    def _terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)

    out = make_output(args)          # real mode connects, enables, and reads the start pose here
    ros = None
    try:
        ros = DriverNode()
        q_cmd = out.start_pose()
        target = q_cmd.copy()
        alpha = 1.0 - math.exp(-1.0 / (CONTROL_HZ * SMOOTH_SECONDS))
        max_step = args.max_speed / CONTROL_HZ
        was_tracking = None
        print(f"wuji_driver: {args.output} at {CONTROL_HZ} Hz, speed cap {args.max_speed} rad/s. "
              "Listening on /wuji/joint_target. Ctrl-C stops.", flush=True)
        t0, k = time.monotonic(), 0
        while out.running():
            q_new, age = ros.latest()
            tracking = q_new is not None and age < STALE_SECONDS
            if tracking:
                target = teleop.clamp(q_new)          # never trust the source: clamp here
            if tracking != was_tracking and args.output != "preview":
                print("receiving targets" if tracking else "no targets: holding the last pose", flush=True)
            was_tracking = tracking
            step = np.clip(alpha * (target - q_cmd), -max_step, max_step)
            q_cmd = q_cmd + step
            out.send(q_cmd, tracking)
            ros.publish(ros.pub_cmd, q_cmd)
            measured = out.measured()
            if measured is not None:
                ros.publish(ros.pub_meas, measured)
            k += 1
            time.sleep(max(0.0, t0 + k / CONTROL_HZ - time.monotonic()))
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl-C must not cut cleanup short
        print("Stopped.")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        out.close()                                     # the robot first
        if ros is not None:
            try:
                ros.close()
            except Exception as error:
                print(f"ROS shutdown failed: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
