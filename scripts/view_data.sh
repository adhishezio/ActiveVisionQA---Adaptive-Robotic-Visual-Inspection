#!/usr/bin/env bash
set -eo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID="${AVQA_ROS_DOMAIN_ID:-81}"
unset ROS_STATIC_PEERS
exec /usr/bin/python3 -m activevisionqa.view_data "$@"
