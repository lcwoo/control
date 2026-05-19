#!/usr/bin/env python3
"""Query OpenVLA-OFT /act with live frames from an OpenCV V4L2 camera (e.g. /dev/video5 -> index 5).

Use --execute-ros to publish deltas to /ur5/goal_tcp_pose_r (same contract as
query_openvla_oft_live_realsense.py). UR5 RTDE bridge subscribes there; OpenVLA is not inside ur5_bridge.
"""

import argparse
import base64
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests


def _load_realsense_helpers():
    """Reuse ROS publisher + action parsing from the RealSense live script (same repo)."""
    path = Path(__file__).resolve().parent / "query_openvla_oft_live_realsense.py"
    spec = importlib.util.spec_from_file_location("_openvla_realsense_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._format_action, mod._action_array, mod.RosTcpDeltaPublisher


def rotate_rgb_image(image: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 0:
        return image
    if degrees == 90:
        return np.rot90(image, k=1).copy()
    if degrees == 180:
        return np.rot90(image, k=2).copy()
    if degrees == 270:
        return np.rot90(image, k=3).copy()
    raise ValueError(f"Unsupported rotation: {degrees}")


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return {
            "__numpy__": base64.b64encode(arr.tobytes()).decode("ascii"),
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def query_server(server: str, instruction: str, image_rgb: np.ndarray, state_dim: int, timeout_s: float) -> str:
    observation = {
        "instruction": instruction,
        "task_description": instruction,
        "full_image": image_rgb,
        "state": np.zeros(state_dim, dtype=np.float32),
    }
    payload = {"encoded": json.dumps(_to_jsonable(observation))}
    response = requests.post(server, json=payload, timeout=timeout_s)
    response.raise_for_status()
    return response.text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8777/act")
    parser.add_argument("--camera-index", type=int, default=5, help="OpenCV device index (often matches /dev/videoN).")
    parser.add_argument(
        "--backend",
        default="v4l2",
        choices=["default", "v4l2"],
        help="cv2.CAP_V4L2 can be more reliable on Linux USB cams.",
    )
    parser.add_argument("--width", type=int, default=0, help="0 = driver default.")
    parser.add_argument("--height", type=int, default=0, help="0 = driver default.")
    parser.add_argument(
        "--rotate-image",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate RGB frame before sending to OpenVLA.",
    )
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--state-dim", type=int, default=7)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--loop", action="store_true", help="Repeat capture + /act every --period-s.")
    parser.add_argument("--period-s", type=float, default=1.0, help="Seconds between requests when --loop.")
    parser.add_argument("--show", action="store_true", help="OpenCV preview window.")
    parser.add_argument("--execute-ros", action="store_true", help="Publish OpenVLA actions to ROS2 robot topics.")
    parser.add_argument("--ros-connect-wait-s", type=float, default=1.0)
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--action-index", type=int, default=0)
    parser.add_argument("--execute-chunk", action="store_true")
    parser.add_argument("--chunk-step-s", type=float, default=0.25)
    parser.add_argument("--verbose-publish", action="store_true")
    parser.add_argument("--tcp-delta-topic", default="/ur5/goal_tcp_pose_r")
    parser.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument("--no-wait-motion", action="store_true")
    parser.add_argument("--motion-timeout-s", type=float, default=20.0)
    parser.add_argument("--gripper-mode", choices=["raw", "clamp", "binary"], default="clamp")
    parser.add_argument("--gripper-threshold", type=float, default=0.5)
    parser.add_argument("--cmd-topic", default="/ur5/cmd")
    parser.add_argument("--go-pose-on-start", action="store_true")
    parser.add_argument("--start-pose", default="observe")
    parser.add_argument("--start-wait-s", type=float, default=5.0)
    parser.add_argument("--start-motion-timeout-s", type=float, default=60.0)
    parser.add_argument("--max-xyz-step", type=float, default=0.01)
    parser.add_argument("--max-rot-step", type=float, default=0.03)
    parser.add_argument(
        "--rotation-mode",
        choices=["euler_xyz", "euler_zyx", "rotvec", "none"],
        default="euler_xyz",
    )
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    args = parser.parse_args()

    fmt_action = arr_action = ros_tcp_cls = None
    if args.execute_ros:
        fmt_action, arr_action, ros_tcp_cls = _load_realsense_helpers()

    cap_api = cv2.CAP_V4L2 if args.backend == "v4l2" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera_index, cap_api)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera index {args.camera_index} (backend={args.backend}).")

    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))

    print(
        f"[cam] index={args.camera_index} opened={cap.isOpened()} "
        f"size=({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})",
        flush=True,
    )

    ros_pub = None
    if args.execute_ros:
        ros_pub = ros_tcp_cls(
            args.tcp_delta_topic,
            args.gripper_topic,
            args.cmd_topic,
            args.status_topic,
            publish_gripper=not args.no_gripper,
            connect_wait_s=args.ros_connect_wait_s,
        )
        print(
            "ROS execution enabled: "
            f"tcp_delta_topic={args.tcp_delta_topic} gripper_topic={args.gripper_topic} "
            f"publish_gripper={not args.no_gripper} "
            f"tcp_subscribers={ros_pub.pub_tcp.get_subscription_count()} "
            f"max_xyz={args.max_xyz_step}m max_rot={args.max_rot_step}rad "
            f"rotation_mode={args.rotation_mode} action_index={args.action_index}",
            flush=True,
        )
        if args.go_pose_on_start:
            command = f"go {args.start_pose}"
            print(f"Sending start command: {args.cmd_topic}: {command}", flush=True)
            ros_pub.send_cmd(command, args.start_wait_s)
            if not args.no_wait_motion:
                ros_pub.wait_for_motion_done(args.start_motion_timeout_s)

    try:
        iteration = 0
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                print("[cam] read failed, retrying...", flush=True)
                time.sleep(0.05)
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if args.rotate_image:
                rgb = rotate_rgb_image(rgb, args.rotate_image)
            if args.show:
                cv2.imshow("opencv_cam (q=quit)", bgr)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            t0 = time.time()
            result = query_server(
                args.server,
                args.instruction,
                rgb,
                args.state_dim,
                args.request_timeout_s,
            )
            elapsed = time.time() - t0

            if ros_pub is not None:
                action_text = fmt_action(result)
                actions = arr_action(result)
                if args.execute_chunk:
                    indices = range(len(actions))
                else:
                    indices = [int(np.clip(args.action_index, 0, len(actions) - 1))]

                last = None
                sent_xyz = []
                for idx in indices:
                    last = ros_pub.publish(
                        actions[idx],
                        max_xyz=args.max_xyz_step,
                        max_rot=args.max_rot_step,
                        scale_xyz=args.scale_xyz,
                        scale_rot=args.scale_rot,
                        rotation_mode=args.rotation_mode,
                        gripper_mode=args.gripper_mode,
                        gripper_threshold=args.gripper_threshold,
                    )
                    xyz_i, drot_i, gripper_raw_i, gripper_cmd_i = last
                    sent_xyz.append(xyz_i)
                    if args.verbose_publish:
                        print(
                            f"[ROS] sent idx={idx} xyz={xyz_i} drot={drot_i} "
                            f"gripper_raw={gripper_raw_i:.4f} gripper_cmd={gripper_cmd_i:.4f}",
                            flush=True,
                        )
                    if not args.no_wait_motion:
                        ros_pub.wait_for_motion_done(args.motion_timeout_s)
                    if args.execute_chunk and idx != len(actions) - 1:
                        time.sleep(max(0.0, args.chunk_step_s))
                xyz, drot, gripper_raw, gripper_cmd = last
                total_xyz = np.sum(np.stack(sent_xyz), axis=0)
                print(
                    f"[OpenVLA] iter={iteration} request={elapsed:.3f}s published "
                    f"{'chunk' if args.execute_chunk else 'one'} "
                    f"count={len(sent_xyz)} total_xyz={total_xyz} "
                    f"last_xyz={xyz} last_drot={drot} "
                    f"last_gripper_raw={gripper_raw:.4f} last_gripper_cmd={gripper_cmd:.4f}\n{action_text}",
                    flush=True,
                )
            else:
                print(f"[OpenVLA] iter={iteration} request={elapsed:.3f}s response={result[:500]!r}...", flush=True)

            if not args.loop:
                break
            iteration += 1
            time.sleep(max(0.0, args.period_s))
    finally:
        if ros_pub is not None:
            ros_pub.close()
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
