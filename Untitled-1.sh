# 터미널 1
source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source /home/lcw/ur5_lerobot/gello_software/.venv/bin/activate
export PYTHONPATH=/home/lcw/ur5_lerobot/ur5:$PYTHONPATH

python -m ur5.robots.ur5_bridge --ros-args \
  -p robot_ip:=192.168.0.44 \
  -p use_rtde_io:=false \
  -p force_robotiq_gripper:=true \
  -p tcp_rel_rotation_frame:=tool


# 터미널 2
cd /home/lcw/ur5_lerobot
source /opt/ros/jazzy/setup.bash

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python \
  scripts/tools/openvla_action_monitor_proxy.py \
  --listen-host 127.0.0.1 \
  --listen-port 8788 \
  --upstream http://127.0.0.1:8777/act \
  --scale-xyz 1.0 \
  --scale-rot 1.0 \
  --max-xyz-step 0.03 \
  --max-rot-step 0.3


# 터미널 3

cd /home/lcw/ur5_lerobot
source /opt/ros/jazzy/setup.bash

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python \
  scripts/tools/query_openvla_oft_live_realsense.py \
  --server http://127.0.0.1:8788/act \
  --camera front_right30 \
  --serial 843112073636 \
  --instruction "Put the shoe upright" \
  --rotate-image 180 \
  --execute-ros \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --loop \
  --period-s 0.5 \
  --execute-chunk \
  --chunk-step-s 0.1 \
  --tcp-delta-topic /ur5/goal_tcp_pose_r \
  --rotation-mode euler_xyz \
  --gripper-mode clamp \
  --max-xyz-step 0.03 \
  --max-rot-step 0.3 \
  --scale-xyz 1.0 \
  --scale-rot 1.0 \
  --verbose-publish



#replay
cd /home/lcw/ur5_lerobot
source /opt/ros/jazzy/setup.bash

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python \
  scripts/tools/replay_openvla_actions_csv.py \
  /home/lcw/ur5_lerobot/E_black_cam5_ep000017_data_jhkim_80k_server_actions.csv \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --max-steps 3 \
  --max-xyz-step 0.03 \
  --max-rot-step 0.3 \
  --scale-xyz 1.0 \
  --scale-rot 1.0 \
  --step-s 0.1 \
  --yes

cd /home/lcw/ur5_lerobot
source /opt/ros/jazzy/setup.bash

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python \
  scripts/tools/replay_openvla_actions_csv.py \
  /home/lcw/ur5_lerobot/E_black_cam5_ep000017_data_jhkim_80k_server_actions.csv \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --max-xyz-step 0.03 \
  --max-rot-step 0.3 \
  --scale-xyz 1.0 \
  --scale-rot 1.0 \
  --step-s 0.1 \
  --yes