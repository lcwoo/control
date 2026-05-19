#!/usr/bin/env bash
set -euo pipefail

# Launch the full teleop stack in tmux windows:
# - ur5_bridge
# - gello teleop
#
# Usage:
#   ./scripts/run_teleop_stack_tmux.sh [session_name]
#   ./scripts/run_teleop_stack_tmux.sh [session_name] attach   # if session exists, attach only

SESSION_NAME="${1:-ur5_teleop}"
ATTACH_ONLY="${2:-}"
ROOT_DIR="/home/lcw/ur5_lerobot"
VENV="/home/lcw/ur5_lerobot/gello_software/.venv/bin/activate"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux not found. Install tmux first." >&2
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  if [[ "${ATTACH_ONLY}" == "attach" ]]; then
    exec tmux attach -t "${SESSION_NAME}"
  fi
  echo "tmux session '${SESSION_NAME}' already exists."
  echo "If you are inside this session, detach first (stack keeps running): tmux detach  (or Ctrl-b d)"
  echo "Then from your shell: tmux attach -t ${SESSION_NAME}"
  echo "Or: $0 ${SESSION_NAME} attach"
  echo "To start fresh: tmux kill-session -t ${SESSION_NAME} && $0 ${SESSION_NAME}"
  exit 1
fi

BASE_SETUP="source /opt/ros/jazzy/setup.bash && cd ${ROOT_DIR} && source ${VENV} && export PYTHONPATH=${ROOT_DIR}/ur5:\$PYTHONPATH"

tmux new-session -d -s "${SESSION_NAME}" -n bridge
tmux send-keys -t "${SESSION_NAME}:bridge" \
  "${BASE_SETUP} && python -m ur5.robots.ur5_bridge --ros-args \
    -p robot_ip:=192.168.0.44 \
    -p use_rtde_io:=false \
    -p force_robotiq_gripper:=true \
    -p servo_hz:=200.0 \
    -p servo_lookahead_time:=0.05 \
    -p servo_gain:=300" C-m

# Teleop: auto-calibrate GELLO to current robot pose at startup. (Stale gello_calibration.json
# with --load-calib aborts with Leader/robot mismatch; re-save calib at observe+leader-home, then add --load-calib back.)
tmux new-window -t "${SESSION_NAME}" -n teleop
tmux send-keys -t "${SESSION_NAME}:teleop" \
  "source /opt/ros/jazzy/setup.bash && /home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.teleop.gello_ros_teleop \
    --robot-ip 192.168.0.44 \
    --joint-topic /ur5/servo_joint \
    --hz 15 \
    --max-joint-step 0.03 \
    --use-ros-joint-state \
    --go-observe-on-start \
    --observe-wait-s 5.0" C-m

tmux select-window -t "${SESSION_NAME}:bridge"

echo "Started tmux session: ${SESSION_NAME}"
echo "Leave without stopping (stack keeps running): tmux detach  (or Ctrl-b d)"
echo "Attach again: tmux attach -t ${SESSION_NAME}"
echo "Windows: bridge, teleop"
