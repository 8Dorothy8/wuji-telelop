"""Start everything on the Quest side of the teleop graph with one command:

    ros2 launch ~/metaquest/launch/quest_teleop.launch.py

  * page server   server.py on https://10.42.0.1:8443 (the headset loads index.html from here; open it
                  with ?ros), which also saves recordings when the page's checkbox is ticked
  * rosbridge     wss://10.42.0.1:9090, turns the page's messages into /quest/left_hand, /quest/right_hand
  * quest_retarget  /quest/left_hand -> /wuji/joint_target

It does NOT start the robot. Run wuji_driver_node.py yourself in a second terminal.
Arguments: hand:=left|right (default left)
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory

HOME = os.path.expanduser("~")
METAQUEST = os.path.join(HOME, "metaquest")
VENV_PYTHON = os.path.join(HOME, "wuji", "wuji-sdk-examples", ".venv", "bin", "python")


def generate_launch_description():
    rosbridge = os.path.join(get_package_share_directory("rosbridge_server"), "launch",
                             "rosbridge_websocket_launch.xml")
    return LaunchDescription([
        DeclareLaunchArgument("hand", default_value="left"),
        # Keep ROS traffic on this PC: nothing else on the network can publish to the robot's topics.
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        ExecuteProcess(cmd=["python3", "-u", os.path.join(METAQUEST, "server.py"), "--https"],
                       name="page_server", output="screen"),
        IncludeLaunchDescription(AnyLaunchDescriptionSource(rosbridge), launch_arguments={
            "ssl": "true",
            "certfile": os.path.join(METAQUEST, "cert.pem"),
            "keyfile": os.path.join(METAQUEST, "key.pem"),
        }.items()),
        ExecuteProcess(cmd=[VENV_PYTHON, "-u", os.path.join(METAQUEST, "nodes", "quest_retarget_node.py"),
                            "--hand", LaunchConfiguration("hand")],
                       name="quest_retarget", output="screen"),
    ])
