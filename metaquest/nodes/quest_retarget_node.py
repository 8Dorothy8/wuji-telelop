#!/usr/bin/env python3
"""ROS 2 node: Quest hand poses -> Wuji joint targets.

Subscribes:  /quest/<hand>_hand   geometry_msgs/PoseArray  25 WebXR joint poses (published by the
                                                           Quest page through rosbridge)
Publishes:   /wuji/joint_target   sensor_msgs/JointState   20 Wuji joint angles (rad), in the
                                                           SDK order (retarget.JOINT_NAMES)

Only converts (retarget.py) and clamps to the robot's joint ranges; it never touches hardware.
Smoothing, the speed cap and holding the pose when data stops are wuji_driver_node's job.

    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/nodes/quest_retarget_node.py [--hand left]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ~/metaquest
import teleop  # noqa: E402
from retarget import JOINT_NAMES, Retargeter  # noqa: E402


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n")[0])
    parser.add_argument("--hand", choices=["left", "right"], default="left",
                        help="which of your hands to follow (the robot is a left hand; right is mirrored)")
    args, _ = parser.parse_known_args()     # ignore the --ros-args that ros2 launch may append

    import rclpy
    from geometry_msgs.msg import PoseArray
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("quest_retarget")
    retarget = Retargeter(handedness=args.hand)
    pub = node.create_publisher(JointState, "/wuji/joint_target", 1)
    topic = f"/quest/{args.hand}_hand"

    def on_hand(msg):
        if len(msg.poses) != 25:
            return
        p = np.array([[q.position.x, q.position.y, q.position.z] for q in msg.poses])
        out = JointState()
        out.header.stamp = node.get_clock().now().to_msg()
        out.name = JOINT_NAMES
        out.position = [float(x) for x in teleop.clamp(retarget(p))]
        pub.publish(out)

    node.create_subscription(PoseArray, topic, on_hand, 1)
    node.get_logger().info(f"{topic} -> /wuji/joint_target")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
