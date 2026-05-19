# UR5 Teleop/Data Stack

UR5 + GELLO + RealSense 기반 데이터 수집/실행 레포입니다.

## 빠른 시작 (실사용)

## tmux로 한 번에 실행

```bash
cd /home/lcw/ur5_lerobot
./scripts/run_teleop_stack_tmux.sh ur5_teleop
tmux attach -t ur5_teleop
# 이미 세션이 떠 있으면 위 스크립트는 안내만 하고 종료합니다. 같은 터미널에서 붙으려면:
#   ./scripts/run_teleop_stack_tmux.sh ur5_teleop attach
# 처음부터 다시 띄우려면: tmux kill-session -t ur5_teleop 후 위 첫 줄만 다시 실행

#record
source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source /home/lcw/ur5_lerobot/gello_software/.venv/bin/activate

python -m ur5.data.ros_dataset_recorder \
  --camera-source realsense \
  --camera-map-file /home/lcw/ur5_lerobot/camera_port_map.json \
  --realsense-width 640 \
  --realsense-height 480 \
  --realsense-fps 30 \
  --robot-joint-topic /ur5/joint_state \
  --robot-tcp-topic /ur5/tcp_pose \
  --teleop-joint-cmd-topic /ur5/servo_joint \
  --teleop-gripper-cmd-topic /ur5/gripper_cmd \
  --gripper-state-topic /ur5/gripper_state \
  --out-dir /home/lcw/ur5_lerobot \
  --task-name put_shoe_test \
  --instruction "Put the shoe uprigt." \
  --hz 30 \
  --no-depth \
  --rgb-storage mp4 \
  --rotate-180
```

창 이름:
- `bridge`
- `teleop`

주의/권장:
- realsense-viewer는 실행 전에 닫아 주세요(디바이스 락 방지).
- 기본 경로는 카메라 토픽을 퍼블리시하지 않고, recorder가 pyrealsense2로 직접 캡처합니다.

### 1) UR5 bridge
```bash
source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source /home/lcw/ur5_lerobot/gello_software/.venv/bin/activate
export PYTHONPATH=/home/lcw/ur5_lerobot/ur5:$PYTHONPATH

python -m ur5.robots.ur5_bridge --ros-args \
  -p robot_ip:=192.168.0.44 \
  -p use_rtde_io:=false \
  -p force_robotiq_gripper:=true \
  -p servo_hz:=200.0 \
  -p servo_lookahead_time:=0.05 \
  -p servo_gain:=800
```

### 2) GELLO teleop (servo + fixed calib + observe start)
```bash
source /opt/ros/jazzy/setup.bash
   /home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.teleop.gello_ros_teleop \
     --robot-ip 192.168.0.44 \
     --joint-topic /ur5/servo_joint \
     --hz 15 \
     --max-joint-step 0.03 \
     --use-ros-joint-state \
     --load-calib \
     --calib-file /home/lcw/ur5_lerobot/gello_calibration.json \
     --go-observe-on-start \
     --observe-wait-s 5.0
```

### 3) ROS dataset recorder (direct RealSense capture, no camera ROS topics)
```bash
source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source /home/lcw/ur5_lerobot/gello_software/.venv/bin/activate
python -m ur5.data.ros_dataset_recorder \
  --camera-source realsense \
  --camera-map-file /home/lcw/ur5_lerobot/camera_port_map.json \
  --realsense-width 640 \
  --realsense-height 480 \
  --realsense-fps 15 \
  --robot-joint-topic /ur5/joint_state \
  --robot-tcp-topic /ur5/tcp_pose \
  --teleop-joint-cmd-topic /ur5/servo_joint \
  --teleop-gripper-cmd-topic /ur5/gripper_cmd \
  --gripper-state-topic /ur5/gripper_state \
  --out-dir /home/lcw/ur5_lerobot/data \
  --task-name point_red_black
  --instruction "Point at the red cup." \
  --hz 15 \
  --no-depth \
  --rgb-storage mp4 \
  --rotate-180
```

- `s`: 녹화 시작 (새 episode 생성)
- `q`: 녹화 정지
- `ESC`: 종료

저장 구조:
- `/home/lcw/ur5_lerobot/data/ros/<run_timestamp>/episode_000/*.pkl`
- `/home/lcw/ur5_lerobot/data/ros/<run_timestamp>/episode_001/*.pkl`

옵션 메모:
- `--gripper-state-topic /ur5/gripper_state`: bridge가 퍼블리시하는 실제 그리퍼 상태를 함께 저장합니다.
- `--rgb-storage mp4`: RGB를 카메라별 `mp4`로 저장합니다. `pkl`, `mp4`, `both` 중 선택할 수 있습니다.

카메라 키는 name 기반으로 저장됩니다:
- 예: `wrist_rgb`, `front_center_rgb`, `front_left30_rgb`

## 설치

```bash
cd /home/lcw/ur5_lerobot
pip install -e .
```

## 트러블슈팅
- 카메라 프레임 미도착/타임아웃:
  - realsense-viewer/republish 프로세스 종료 후 재시도
  - 메인보드 USB 포트 직결, 케이블 교체/짧은 케이블 사용
  - 낮은 모드에서 단일 확인: `--width 424 --height 240 --fps 15` 또는 `--fps 6`
- MJPEG 미지원:
  - 일부 장비/펌웨어에서 MJPEG가 광고되지 않습니다. 현재 기본은 YUYV→RGB8입니다.

## 자주 쓰는 /ur5/cmd

브릿지 실행 후 다른 터미널에서:

```bash
# 현재 TCP / Joint 확인
ros2 topic pub --once /ur5/cmd std_msgs/msg/String "{data: 'where'}"

# 현재 Joint를 이름으로 저장
ros2 topic pub --once /ur5/cmd std_msgs/msg/String "{data: 'save observe'}"

# 저장된 포즈 목록
ros2 topic pub --once /ur5/cmd std_msgs/msg/String "{data: 'list'}"

# 저장 포즈로 이동
ros2 topic pub --once /ur5/cmd std_msgs/msg/String "{data: 'go observe'}"
```

## 데이터 변환 / 학습

상세 파이프라인은 기존 스크립트를 사용하세요.
- LeRobot 변환: `scripts/data/convert_to_lerobot.py`
- 학습/실행: `ur5.policies.runner` 및 각 모델 레포 설정

## 프로젝트 구조

자세한 구조는 `PROJECT_STRUCTURE.md` 참고.

---
# 트러블 슈팅

## calibration 문제가 생겼다고 teleope 메세지에 떴다!!!
1) 로봇을 observe로 보내고 대기
```
source /opt/ros/jazzy/setup.bash
ros2 topic pub --once /ur5/cmd std_msgs/msg/String "{data: 'go observe'}"
```
(1-1) 만약 로봇이 안움직인다하면 bridge가 켜져있는지 혹은 ur5 팬던트에 thread가 이미 누가 쓰고 있다고 뜬다하면 ok 누르고 무시하기 (매우 나중에 수정)

2) GELLO를 “홈 자세”로 정확히 맞춤 + 새 캘리브레이션 저장 (--save-calib)
```
source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source /home/lcw/ur5_lerobot/gello_software/.venv/bin/activate

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.teleop.gello_ros_teleop \
  --robot-ip 192.168.0.44 \
  --joint-topic /ur5/servo_joint \
  --hz 30 \
  --max-joint-step 0.03 \
  --use-ros-joint-state \
  --save-calib \
  --calib-file /home/lcw/ur5_lerobot/gello_calibration.json \
  --go-observe-on-start \
  --observe-wait-s 5.0
```
성공하면 “saved calibration” 로그 후 종료됩니다.

3) 평소 모드로 재실행 (--load-calib)
```
source /opt/ros/jazzy/setup.bash

/home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.teleop.gello_ros_teleop \
  --robot-ip 192.168.0.44 \
  --joint-topic /ur5/servo_joint \
  --hz 15 \
  --max-joint-step 0.03 \
  --use-ros-joint-state \
  --load-calib \
  --calib-file /home/lcw/ur5_lerobot/gello_calibration.json \
  --go-observe-on-start \
  --observe-wait-s 5.0

```



## [gello] WARN: failed to disable Dynamixel torque (attempt 1/3) on port /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTA2U0WN-if00-port0: Failed to set torque mode for Dynamixel with ID 1 warning, comm failed: -3001

"이런메세지가 보였다. 그러면 gello 전원이 제대로 꽂혀있는지 확인 아니면 usb연결선이 잘 연결되어있는지 확인 거의 대부분 전원 접촉 불량"



# pkl에 joint 잘 모였는지 보고 싶어서 replay를 하고싶다

python -m ur5.robots.ur5_bridge --ros-args \
  -p robot_ip:=192.168.0.44 \
  -p use_rtde_io:=false \
  -p force_robotiq_gripper:=true \
  -p servo_hz:=200.0 \
  -p servo_lookahead_time:=0.05 \
  -p servo_gain:=800

source /opt/ros/jazzy/setup.bash
/home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.tools.replay_episode \
  --episode-dir /home/lcw/ur5_lerobot/demo/macbook \
  --joint-topic /ur5/servo_joint \
  --gripper-topic /ur5/gripper_cmd \
  --use-timestamps \
  --smooth-hz 100 \
  --start-ramp-s 5

source /opt/ros/jazzy/setup.bash
/home/lcw/ur5_lerobot/gello_software/.venv/bin/python -m ur5.tools.replay_episode \
  --episode-dir /home/lcw/ur5_lerobot/demo/shoe \
  --joint-topic /ur5/servo_joint \
  --gripper-topic /ur5/gripper_cmd \
  --use-timestamps \
  --smooth-hz 100 \
  --start-ramp-s 5





python scripts/data/export_episode001_to_mp4.py \
  --base-dir /media/bi/DATA/rw \
  --tasks point_red_cup_black \
  --episode all \
  --fps 15 \
  --grid --grid-cols 4 --grid-rows 2 \
  --only-grid


# action이랑 image가 잘 sync가 되는지 확인하기

python - << 'PY'
import os, sys, re, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

def parse_ts_from_stem(stem: str):
    # try ISO
    try:
        return datetime.fromisoformat(stem)
    except Exception:
        pass
    # try sec.nsec
    try:
        sec, nsec = stem.split('.')
        t = float(sec) + float('0.'+nsec)
        return datetime.fromtimestamp(t, tz=timezone.utc)
    except Exception:
        return None

base = Path('/media/bi/DATA/rw')
if not base.exists():
    print('[ERROR] Base not found')
    sys.exit(1)

exclude = {'trash'}

def detect_cam_keys(sample: dict):
    keys = []
    for k,v in sample.items():
        if isinstance(v, np.ndarray):
            if v.ndim == 3 and v.shape[2] in (3,4):
                name = str(k)
                if name.endswith('_rgb') or 'rgb' in name or name.endswith('_color') or 'color' in name:
                    keys.append(name)
    if not keys:
        for k,v in sample.items():
            if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[2] == 3:
                keys.append(str(k))
    return sorted(set(keys))

import pickle

def analyze_episode(ep: Path):
    pkls = sorted(ep.glob('*.pkl'))
    n = len(pkls)
    if n == 0:
        return {'frames':0}
    # timestamps
    ts = []
    missing_ctrl = 0
    missing_img = 0
    cam_keys = None
    for p in pkls:
        t = parse_ts_from_stem(p.stem)
        if t is not None:
            ts.append(t)
        try:
            d = pickle.load(open(p,'rb'))
        except Exception:
            # corrupted frame counts as missing both
            missing_ctrl += 1
            missing_img += 1
            continue
        # control present
        a = d.get('control', None)
        if a is None:
            missing_ctrl += 1
        # camera keys
        if cam_keys is None:
            cam_keys = detect_cam_keys(d)
        ok_img = True
        if not cam_keys:
            ok_img = False
        else:
            for k in cam_keys:
                if d.get(k, None) is None:
                    ok_img = False
                    break
        if not ok_img:
            missing_img += 1
    fps = 0.0
    duration = 0.0
    if len(ts) >= 2:
        ts.sort()
        duration = (ts[-1]-ts[0]).total_seconds()
        fps = (len(ts)-1)/duration if duration>0 else 0.0
    return {
        'frames': n,
        'fps_est': fps,
        'duration_s': duration,
        'missing_control_frames': missing_ctrl,
        'missing_image_frames': missing_img,
        'cam_keys': cam_keys or [],
    }

summary = {}
for task in sorted([d.name for d in base.iterdir() if d.is_dir() and d.name not in exclude]):
    tdir = base/task
    eps = [p for p in tdir.iterdir() if p.is_dir() and re.match(r'episode_\d+$', p.name)]
    eps.sort(key=lambda p: p.name)
    task_res = []
    for ep in eps:
        r = analyze_episode(ep)
        task_res.append((ep.name, r))
    if not task_res:
        continue
    # aggregate
    fps_vals = [r['fps_est'] for _,r in task_res if r.get('frames',0)>=2 and r['fps_est']>0]
    miss_ctrl_eps = sum(1 for _,r in task_res if r.get('missing_control_frames',0)>0)
    miss_img_eps = sum(1 for _,r in task_res if r.get('missing_image_frames',0)>0)
    summary[task] = {
        'episodes': len(task_res),
        'fps_min': float(np.min(fps_vals)) if fps_vals else 0.0,
        'fps_median': float(np.median(fps_vals)) if fps_vals else 0.0,
        'fps_max': float(np.max(fps_vals)) if fps_vals else 0.0,
        'episodes_with_missing_control': miss_ctrl_eps,
        'episodes_with_missing_image': miss_img_eps,
        'example_cam_keys': next((r['cam_keys'] for _,r in task_res if r.get('cam_keys')), []),
    }

# print human-readable
for task, info in summary.items():
    print(f"=== {task} ===")
    print(f"episodes: {info['episodes']}")
    print(f"fps (min/med/max): {info['fps_min']:.2f} / {info['fps_median']:.2f} / {info['fps_max']:.2f}")
    print(f"episodes with missing control: {info['episodes_with_missing_control']}")
    print(f"episodes with missing image  : {info['episodes_with_missing_image']}")
    print(f"example cams: {info['example_cam_keys']}")
PY







conda activate openvla-oft
cd ~/openvla-oft

python vla-scripts/deploy.py \
  --pretrained_checkpoint /data/jhkim/merged_oft_checkpoints/step_095000 \
  --unnorm_key custom_single_image_abs7d_eef_pos_gripper0 \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 1 \
  --use_proprio False \
  --center_crop True \
  --host 127.0.0.1 \
  --port 8777


source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source gello_software/.venv/bin/activate

python3 scripts/tools/openvla_action_monitor_proxy.py \
  --upstream http://127.0.0.1:8777/act \
  --listen-port 8788 \
  --no-ros

source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
source gello_software/.venv/bin/activate
export PYTHONPATH=/home/lcw/ur5_lerobot/ur5:$PYTHONPATH

python -m ur5.robots.ur5_bridge --ros-args \
  -p robot_ip:=192.168.0.44 \
  -p use_rtde_io:=false \
  -p force_robotiq_gripper:=true \
  -p tcp_rel_rotation_frame:=tool


ssh -N -L 8777:127.0.0.1:8777 BIVI_jhkim



python3 scripts/tools/query_openvla_oft_live_realsense.py \
  --server http://127.0.0.1:8788/act \
  --camera front_right45 \
  --serial 033422070567 \
  --instruction "Pull out the tissue." \
  --rotate-image 180 \
  --loop \
  --period-s 0.5 \
  --execute-ros \
  --execute-chunk \
  --chunk-step-s 0.1 \
  --tcp-delta-topic /ur5/goal_tcp_pose_r \
  --rotation-mode euler_xyz \
  --max-xyz-step 0.06 \
  --max-rot-step 0.5 \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --start-motion-timeout-s 60.0 \
  --record-dir /home/lcw/ur5_lerobot/real_experiments/shoe_cam6_ood \
  --record-fps 10


가우시안 노이즈
python3 scripts/tools/query_openvla_oft_live_realsense.py \
  --server http://127.0.0.1:8788/act \
  --camera front_left15 \
  --serial 943222070382 \
  --instruction "Point at the blue cup." \
  --rotate-image 180 \
  --loop \
  --period-s 0.5 \
  --execute-ros \
  --execute-chunk \
  --chunk-step-s 0.1 \
  --tcp-delta-topic /ur5/goal_tcp_pose_r \
  --rotation-mode euler_xyz \
  --max-xyz-step 0.06 \
  --max-rot-step 0.5 \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --start-motion-timeout-s 60.0 \
  --record-dir /home/lcw/ur5_lerobot/real_experiments/bluecup_cam_3_smudge \
  --record-fps 10 \
  --jitter-noise-sigma 50 \
  --jitter-shift-px 10


python3 scripts/tools/query_openvla_oft_live_realsense.py \
  --server http://127.0.0.1:8788/act \
  --camera front_left45 \
  --serial 327122079081\
  --instruction "Point at the yellow cup." \
  --rotate-image 180 \
  --loop \
  --period-s 0.5 \
  --execute-ros \
  --execute-chunk \
  --chunk-step-s 0.1 \
  --tcp-delta-topic /ur5/goal_tcp_pose_r \
  --rotation-mode euler_xyz \
  --max-xyz-step 0.06 \
  --max-rot-step 0.5 \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --start-motion-timeout-s 60.0 \
  --record-dir /home/lcw/ur5_lerobot/real_experiments/yellowcup_cam1_iid \
  --record-fps 10 \
  --jitter-smudge 0.9


python3 scripts/tools/query_openvla_oft_live_realsense.py \
  --server http://127.0.0.1:8788/act \
  --camera front_left45 \
  --serial 327122079081\
  --instruction "Point at the yellow cup." \
  --rotate-image 180 \
  --loop \
  --period-s 0.5 \
  --execute-ros \
  --execute-chunk \
  --chunk-step-s 0.1 \
  --tcp-delta-topic /ur5/goal_tcp_pose_r \
  --rotation-mode euler_xyz \
  --max-xyz-step 0.06 \
  --max-rot-step 0.5 \
  --go-pose-on-start \
  --start-pose observe \
  --start-wait-s 5.0 \
  --start-motion-timeout-s 60.0 \
  --record-dir /home/lcw/ur5_lerobot/real_experiments/yellowcup_cam1_iid \
  --record-fps 10 \
  --jitter-lighting dark

  --jitter-lighting bright

  --jitter-lighting orange




python3 /home/lcw/ur5_lerobot/scripts/tools/replay_lerobot_parquet_ee_delta.py \
  /media/bi/DATA/train/C_black_cam6/data/chunk-000/file-003.parquet \
  --yes \
  --ee-format pos_quat \
  --column observation.ee_pos_quat \
  --gripper-column action \
  --gripper-column-index 6 \
  --gripper-mode binary \
  --gripper-threshold 0.5 \
  --tcp-abs-topic /ur5/goal_tcp_pose \
  --tcp-delta-topic /ur5/goal_tcp_pose_r

# 5월16 
# 터미널1

source /opt/ros/jazzy/setup.bash
cd /home/lcw/ur5_lerobot
export PYTHONPATH=/home/lcw/ur5_lerobot/ur5:$PYTHONPATH
python -m ur5.robots.ur5_bridge --ros-args \
  -p robot_ip:=192.168.0.44 \
  -p use_rtde_io:=false \
  -p force_robotiq_gripper:=true \
  -p tcp_rel_rotation_frame:=tool

# 터미널2
python3 scripts/tools/query_disentangled_vla_live_realsense.py \
  --server http://BI-RTX5000:8000/predict \
  --camera front_left15 \
  --instruction "Place the red die in the basket." \
  --rotate-image 180 \
  --loop --period-s 0.5 \
  --execute-ros --execute-chunk --chunk-step-s 0.05 \
  --go-pose-on-start --start-pose observe \
  --state-space none \
  --action-space eef_delta \
  --rotation-mode rotvec
  


python3 scripts/tools/query_disentangled_vla_live_realsense.py   --server http://BI-RTX5000:8000/predict   --camera front_right45   --instruction "Close the laptop."   --rotate-image 180   --loop --period-s 0.5   --execute-ros --execute-chunk --chunk-step-s 0.1   --go-pose-on-start --start-pose observe

python3 scripts/tools/query_disentangled_vla_live_realsense.py \
  --server http://BI-RTX5000:8000/predict \
  --camera front_right30 \
  --instruction "Pull out the tissue." \
  --rotate-image 180 \
  --loop --period-cs 0.5 \
  --execute-ros --execute-chunk --chunk-step-s 0.05 \
  --go-pose-on-start --start-pose observe

  --jitter-noise-sigma 50 \
  --jitter-shift-px 10 \

  --jitter-smudge 0.9 \

  --jitter-lighting dark 