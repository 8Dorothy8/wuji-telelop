#!/usr/bin/env bash
# Install ROS 2 Jazzy (core, no graphical tools) and rosbridge on Ubuntu 24.04.
# Official method: docs.ros.org -> Jazzy -> Installation -> Ubuntu (deb packages).
# Run with:  sudo bash ~/metaquest/install_ros2.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run this with sudo:  sudo bash $0" >&2
  exit 1
fi

echo "== 1/3  Enabling the ROS 2 software source"
apt-get update
apt-get install -y software-properties-common curl
add-apt-repository -y universe
ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | grep -F '"tag_name"' | awk -F'"' '{print $4}')
CODENAME=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
TMP_DEB=$(mktemp --suffix=.deb)
curl -fL -o "$TMP_DEB" \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${CODENAME}_all.deb"
dpkg -i "$TMP_DEB"
rm -f "$TMP_DEB"

echo "== 2/3  Installing ROS 2 Jazzy and rosbridge (this takes a few minutes)"
apt-get update
apt-get install -y ros-jazzy-ros-base ros-jazzy-rosbridge-server

echo "== 3/3  Done"
echo "Installed: $(ls /opt/ros)"
echo "Open a NEW terminal (so the ROS settings in ~/.bashrc load), then tell Claude it's installed."
