#!/usr/bin/env python3
"""Query OpenVLA-OFT with live RGB frames from a RealSense camera."""

import argparse
import base64
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import requests


DEFAULT_CAMERA_SERIALS = {
    "wrist": "218622271492",
    "front_right45": "033422070567",
    "front_right15": "317622072917",
    "front_right30": "843112073636",
    "front_left15": "317622074693",
    "front_left30": "944622074342",
    "front_center": "327122077410",
    "front_left45": "327122079081",
}

LIGHTING_PRESETS = {
    "bright": {
        "exposure_ev": 0.65,
        "gamma": 0.92,
        "contrast": 0.96,
        "saturation": 0.98,
        "rgb_gain": (1.03, 1.03, 1.02),
        "lift": 0.035,
    },
    "dark": {
        "exposure_ev": -1.05,
        "gamma": 1.08,
        "contrast": 0.98,
        "saturation": 0.92,
        "rgb_gain": (0.96, 0.98, 1.0),
        "lift": -0.015,
    },
    "orange": {
        "exposure_ev": 0.18,
        "gamma": 0.97,
        "contrast": 0.98,
        "saturation": 1.06,
        "rgb_gain": (1.24, 1.06, 0.78),
        "lift": 0.010,
    },
}


def _parse_rgb_gain(text: str) -> tuple[float, float, float]:
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Use RGB gain as 'R,G,B', for example '1.24,1.06,0.78'.")
    try:
        values = tuple(float(part.strip()) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("RGB gain values must be floats.") from exc
    if any(v < 0.0 for v in values):
        raise argparse.ArgumentTypeError("RGB gain values must be non-negative.")
    return values  # type: ignore[return-value]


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


def _from_jsonable(value):
    if isinstance(value, str):
        try:
            return _from_jsonable(json.loads(value))
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        if {"__numpy__", "dtype", "shape"}.issubset(value):
            raw = base64.b64decode(value["__numpy__"])
            return np.frombuffer(raw, dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        return {k: _from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(v) for v in value]
    return value


def _format_action(result_text: str) -> str:
    decoded = _from_jsonable(result_text)
    if isinstance(decoded, list) and decoded and all(isinstance(x, np.ndarray) for x in decoded):
        arr = np.stack(decoded)
        return np.array2string(arr, precision=4, suppress_small=True)
    if isinstance(decoded, np.ndarray):
        return np.array2string(decoded, precision=4, suppress_small=True)
    return str(decoded)


def _action_array(result_text: str) -> np.ndarray:
    decoded = _from_jsonable(result_text)
    if isinstance(decoded, list) and decoded and all(isinstance(x, np.ndarray) for x in decoded):
        return np.stack(decoded).astype(np.float64)
    if isinstance(decoded, np.ndarray):
        arr = decoded.astype(np.float64)
        return arr[None] if arr.ndim == 1 else arr
    raise ValueError(f"Could not decode action array from response: {decoded!r}")


def _rotvec_to_quat(rv: np.ndarray):
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    axis = rv / theta
    half = 0.5 * theta
    s = math.sin(half)
    return float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(math.cos(half))


def _quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def _axis_quat(axis: str, angle: float):
    half = 0.5 * float(angle)
    s = math.sin(half)
    c = math.cos(half)
    if axis == "x":
        return s, 0.0, 0.0, c
    if axis == "y":
        return 0.0, s, 0.0, c
    if axis == "z":
        return 0.0, 0.0, s, c
    raise ValueError(f"Unknown axis: {axis}")


def _euler_to_quat(angles: np.ndarray, order: str):
    q = (0.0, 0.0, 0.0, 1.0)
    for axis, angle in zip(order, angles):
        q = _quat_multiply(q, _axis_quat(axis, float(angle)))
    norm = math.sqrt(sum(float(v) * float(v) for v in q))
    if norm < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return tuple(float(v) / norm for v in q)


def _euler_xyz_to_quat(rpy: np.ndarray):
    return _euler_to_quat(rpy, "xyz")


class RosTcpDeltaPublisher:
    def __init__(
        self,
        tcp_topic: str,
        gripper_topic: str,
        cmd_topic: str,
        status_topic: str,
        publish_gripper: bool,
        connect_wait_s: float,
    ):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import Float64
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.PoseStamped = PoseStamped
        self.Float64 = Float64
        self.String = String
        self._status = None
        rclpy.init()
        self.node = rclpy.create_node("openvla_realsense_action_executor")
        self.pub_tcp = self.node.create_publisher(PoseStamped, tcp_topic, 10)
        self.pub_gripper = self.node.create_publisher(Float64, gripper_topic, 10) if publish_gripper else None
        self.pub_cmd = self.node.create_publisher(String, cmd_topic, 10)
        self.sub_status = self.node.create_subscription(String, status_topic, self._on_status, 10)
        self._wait_for_subscribers(connect_wait_s)

    def _on_status(self, msg):
        self._status = (msg.data or "").strip().upper()

    def _wait_for_subscribers(self, timeout_s: float):
        deadline = time.time() + max(0.0, timeout_s)
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.pub_tcp.get_subscription_count() > 0:
                return
        self.node.get_logger().warn(
            f"No subscriber matched for TCP delta publisher yet "
            f"(subscription_count={self.pub_tcp.get_subscription_count()})."
        )

    def send_cmd(self, command: str, settle_s: float):
        msg = self.String()
        msg.data = command
        self.pub_cmd.publish(msg)
        end = time.time() + 0.2
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
        if settle_s > 0:
            time.sleep(settle_s)

    def wait_for_motion_done(self, timeout_s: float, moving_grace_s: float = 1.0) -> bool:
        deadline = time.time() + max(0.0, timeout_s)
        moving_deadline = time.time() + max(0.0, moving_grace_s)
        saw_moving = False
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if self._status == "MOVING":
                saw_moving = True
            if saw_moving and self._status == "IDLE":
                return True
            if not saw_moving and self._status == "IDLE" and time.time() >= moving_deadline:
                return True
        self.node.get_logger().warn(
            f"Timed out waiting for /ur5/status to return IDLE "
            f"(last_status={self._status!r}, timeout_s={timeout_s})."
        )
        return False

    def publish(
        self,
        action: np.ndarray,
        max_xyz: float,
        max_rot: float,
        scale_xyz: float,
        scale_rot: float,
        rotation_mode: str,
        gripper_mode: str,
        gripper_threshold: float,
    ):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size < 7:
            raise ValueError(f"Expected action dim >= 7, got {a.size}")

        xyz = np.clip(a[:3] * scale_xyz, -max_xyz, max_xyz)
        drot = np.clip(a[3:6] * scale_rot, -max_rot, max_rot)
        if rotation_mode == "none":
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        elif rotation_mode == "euler_xyz":
            qx, qy, qz, qw = _euler_xyz_to_quat(drot)
        elif rotation_mode == "euler_zyx":
            qx, qy, qz, qw = _euler_to_quat(drot[::-1], "zyx")
        else:
            qx, qy, qz, qw = _rotvec_to_quat(drot)

        msg = self.PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base"
        msg.pose.position.x = float(xyz[0])
        msg.pose.position.y = float(xyz[1])
        msg.pose.position.z = float(xyz[2])
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.pub_tcp.publish(msg)

        gripper_raw = float(a[6])
        gripper_cmd = gripper_raw
        if gripper_mode == "clamp":
            gripper_cmd = float(np.clip(gripper_raw, 0.0, 1.0))
        elif gripper_mode == "binary":
            gripper_cmd = 1.0 if gripper_raw >= gripper_threshold else 0.0

        if self.pub_gripper is not None:
            g = self.Float64()
            g.data = gripper_cmd
            self.pub_gripper.publish(g)
        end = time.time() + 0.05
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
        return xyz, drot, gripper_raw, gripper_cmd

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class RealSenseRGB:
    def __init__(self, serial: str, width: int, height: int, fps: int, warmup_frames: int):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.pipeline.start(config)
        for _ in range(max(0, warmup_frames)):
            self.pipeline.wait_for_frames()

    def capture(self) -> np.ndarray:
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("No color frame received from RealSense")
        return np.asanyarray(color.get_data()).copy()

    def stop(self):
        self.pipeline.stop()


def query_server(server: str, instruction: str, image: np.ndarray, state_dim: int, timeout_s: float):
    observation = {
        "instruction": instruction,
        "task_description": instruction,
        "full_image": image,
        "state": np.zeros(state_dim, dtype=np.float32),
    }
    payload = {"encoded": json.dumps(_to_jsonable(observation))}
    response = requests.post(server, json=payload, timeout=timeout_s)
    response.raise_for_status()
    return response.text


def save_rgb_image(path: str, image: np.ndarray):
    from PIL import Image

    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(out)
    return out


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


def _generate_smudge_mask(
    h: int,
    w: int,
    n_patches: int = 5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a float32 mask (0~1) with smooth blob-like smudge regions.

    Regions close to 1.0 will be heavily blurred (smudged), 0.0 = untouched.
    The mask is deterministic per *rng* state so it stays fixed across frames
    (simulating a static fingerprint on the lens).
    """
    import cv2

    rng = rng or np.random.default_rng()
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_patches):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        axes_x = int(rng.integers(w // 10, w // 3))
        axes_y = int(rng.integers(h // 10, h // 3))
        angle = float(rng.uniform(0, 360))
        intensity = float(rng.uniform(0.3, 1.0))
        cv2.ellipse(
            mask,
            (cx, cy),
            (axes_x, axes_y),
            angle,
            0,
            360,
            intensity,
            -1,
        )
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(w, h) * 0.08)
    if mask.max() > 0:
        mask /= mask.max()
    return mask


def _build_lighting_settings(args) -> dict | None:
    if args.jitter_lighting == "none":
        return None
    settings = dict(LIGHTING_PRESETS[args.jitter_lighting])
    overrides = {
        "exposure_ev": args.jitter_exposure_ev,
        "gamma": args.jitter_gamma,
        "contrast": args.jitter_contrast,
        "saturation": args.jitter_saturation,
        "rgb_gain": args.jitter_rgb_gain,
        "lift": args.jitter_lift,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value
    return settings


def apply_lighting(image: np.ndarray, settings: dict | None) -> np.ndarray:
    """Apply whole-frame exposure/color changes to an RGB uint8 image."""
    if settings is None:
        return image

    out = image.astype(np.float32) / 255.0
    out *= 2.0 ** float(settings["exposure_ev"])
    out *= np.array(settings["rgb_gain"], dtype=np.float32).reshape(1, 1, 3)
    out += float(settings["lift"])

    out = (out - 0.5) * float(settings["contrast"]) + 0.5
    luma = out[:, :, 0:1] * 0.2126 + out[:, :, 1:2] * 0.7152 + out[:, :, 2:3] * 0.0722
    out = luma + (out - luma) * float(settings["saturation"])

    out = np.clip(out, 0.0, 1.0)
    out = out ** float(settings["gamma"])
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_jitter(
    image: np.ndarray,
    noise_sigma: float = 0.0,
    shift_px: int = 0,
    smudge_alpha: float = 0.0,
    smudge_mask: np.ndarray | None = None,
    lighting_settings: dict | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply whole-frame lighting, gaussian noise, random spatial shift, and/or smudge."""
    if noise_sigma <= 0.0 and shift_px <= 0 and smudge_alpha <= 0.0 and lighting_settings is None:
        return image
    import cv2

    rng = rng or np.random.default_rng()
    out = apply_lighting(image, lighting_settings).astype(np.float32)

    if noise_sigma > 0.0:
        out += rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)

    if shift_px > 0:
        dx = int(rng.integers(-shift_px, shift_px + 1))
        dy = int(rng.integers(-shift_px, shift_px + 1))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        h, w = out.shape[:2]
        out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if smudge_alpha > 0.0 and smudge_mask is not None:
        ksize = max(15, int(min(out.shape[0], out.shape[1]) * 0.06) | 1)
        blurred = cv2.GaussianBlur(out, (ksize, ksize), 0)
        bright = blurred + 30.0
        alpha = (smudge_mask * smudge_alpha)[:, :, np.newaxis]
        out = out * (1.0 - alpha) + bright * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def image_fingerprint(image: np.ndarray, previous: np.ndarray | None):
    arr = np.ascontiguousarray(image)
    digest = hashlib.sha1(arr.tobytes()).hexdigest()[:12]
    mean_abs_diff = None
    if previous is not None and previous.shape == arr.shape:
        mean_abs_diff = float(np.mean(np.abs(arr.astype(np.int16) - previous.astype(np.int16))))
    return digest, mean_abs_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8777/act")
    parser.add_argument("--camera", default="front_right15", choices=sorted(DEFAULT_CAMERA_SERIALS))
    parser.add_argument("--serial", default="", help="Override RealSense serial number.")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--state-dim", type=int, default=7)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--rotate-image",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate captured RGB image before saving and sending to OpenVLA.",
    )
    parser.add_argument("--save-image", default="", help="Save the captured RGB frame to this image path.")
    parser.add_argument("--debug-image-dir", default="", help="Save every captured loop image for debugging.")
    parser.add_argument("--image-only", action="store_true", help="Capture/save one frame and skip the OpenVLA request.")
    parser.add_argument("--loop", action="store_true", help="Query repeatedly instead of once.")
    parser.add_argument("--period-s", type=float, default=1.0, help="Loop period when --loop is set.")
    parser.add_argument("--execute-ros", action="store_true", help="Publish OpenVLA actions to ROS2 robot topics.")
    parser.add_argument("--ros-connect-wait-s", type=float, default=1.0, help="Wait for ROS subscribers before first publish.")
    parser.add_argument("--no-gripper", action="store_true", help="Do not publish action[6] to the gripper topic.")
    parser.add_argument("--action-index", type=int, default=0, help="Which action in the returned chunk to execute.")
    parser.add_argument("--execute-chunk", action="store_true", help="Execute every action in the returned chunk open-loop.")
    parser.add_argument("--chunk-step-s", type=float, default=0.25, help="Delay between actions when --execute-chunk is set.")
    parser.add_argument("--verbose-publish", action="store_true", help="Print every published chunk action.")
    parser.add_argument("--tcp-delta-topic", default="/ur5/goal_tcp_pose_r")
    parser.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument(
        "--no-wait-motion",
        action="store_true",
        help="Do not wait for /ur5/status IDLE after start pose or action publishes.",
    )
    parser.add_argument("--motion-timeout-s", type=float, default=20.0, help="Max seconds to wait for each action motion to finish.")
    parser.add_argument(
        "--gripper-mode",
        choices=["raw", "clamp", "binary"],
        default="clamp",
        help="How to convert action[6] before publishing to the gripper.",
    )
    parser.add_argument("--gripper-threshold", type=float, default=0.5, help="Threshold used by --gripper-mode binary.")
    parser.add_argument("--cmd-topic", default="/ur5/cmd")
    parser.add_argument("--go-pose-on-start", action="store_true", help="Send 'go <pose>' to /ur5/cmd before querying OpenVLA.")
    parser.add_argument("--start-pose", default="observe", help="Saved pose name for --go-pose-on-start.")
    parser.add_argument("--start-wait-s", type=float, default=5.0, help="Wait this many seconds after sending the start pose command.")
    parser.add_argument("--start-motion-timeout-s", type=float, default=60.0, help="Max seconds to wait for the start pose motion to finish.")
    parser.add_argument("--max-xyz-step", type=float, default=0.01, help="Clip each translation delta axis to this many meters.")
    parser.add_argument("--max-rot-step", type=float, default=0.03, help="Clip each rotation-vector delta axis to this many radians.")
    parser.add_argument(
        "--rotation-mode",
        choices=["euler_xyz", "euler_zyx", "rotvec", "none"],
        default="euler_xyz",
        help="Interpret action[3:6] as droll/dpitch/dyaw, a rotation vector, or ignore rotation.",
    )
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    parser.add_argument(
        "--jitter-noise-sigma",
        type=float,
        default=0.0,
        help="Gaussian noise std-dev (pixel intensity scale 0-255). 0 = off. Try 5~15.",
    )
    parser.add_argument(
        "--jitter-shift-px",
        type=int,
        default=0,
        help="Max random translation per frame in pixels (view shake). 0 = off. Try 3~10.",
    )
    parser.add_argument(
        "--jitter-smudge",
        type=float,
        default=0.0,
        help="Lens smudge/fingerprint intensity (0.0~1.0). 0 = off. Try 0.3~0.7.",
    )
    parser.add_argument(
        "--jitter-lighting",
        choices=["none", *sorted(LIGHTING_PRESETS)],
        default="none",
        help="Apply whole-frame lighting/color shift before querying. Use bright, dark, or orange.",
    )
    parser.add_argument(
        "--jitter-exposure-ev",
        type=float,
        default=None,
        help="Override selected lighting preset exposure in EV stops.",
    )
    parser.add_argument(
        "--jitter-gamma",
        type=float,
        default=None,
        help="Override selected lighting preset gamma.",
    )
    parser.add_argument(
        "--jitter-contrast",
        type=float,
        default=None,
        help="Override selected lighting preset contrast multiplier.",
    )
    parser.add_argument(
        "--jitter-saturation",
        type=float,
        default=None,
        help="Override selected lighting preset saturation multiplier.",
    )
    parser.add_argument(
        "--jitter-rgb-gain",
        type=_parse_rgb_gain,
        default=None,
        help="Override selected lighting preset RGB gains, for example 1.24,1.06,0.78.",
    )
    parser.add_argument(
        "--jitter-lift",
        type=float,
        default=None,
        help="Override selected lighting preset brightness lift in normalized 0-1 units.",
    )
    parser.add_argument(
        "--record-dir",
        default="",
        help="If set, record every captured frame to an auto-incrementing mp4 + json in this directory.",
    )
    parser.add_argument("--record-fps", type=float, default=10.0, help="FPS for mp4 recording.")
    args = parser.parse_args()

    serial = args.serial or DEFAULT_CAMERA_SERIALS[args.camera]
    camera = RealSenseRGB(serial=serial, width=args.width, height=args.height, fps=args.fps, warmup_frames=args.warmup_frames)

    recorder = None
    if args.record_dir:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from experiment_recorder import ExperimentRecorder

        recorder = ExperimentRecorder(
            output_dir=args.record_dir,
            metadata={
                "instruction": args.instruction,
                "camera": args.camera,
                "serial": serial,
                "server": args.server,
                "width": args.width,
                "height": args.height,
                "camera_fps": args.fps,
                "rotate_image": args.rotate_image,
                "period_s": args.period_s,
                "execute_ros": args.execute_ros,
                "execute_chunk": args.execute_chunk,
                "chunk_step_s": args.chunk_step_s,
                "max_xyz_step": args.max_xyz_step,
                "max_rot_step": args.max_rot_step,
                "rotation_mode": args.rotation_mode,
                "jitter_noise_sigma": args.jitter_noise_sigma,
                "jitter_shift_px": args.jitter_shift_px,
                "jitter_smudge": args.jitter_smudge,
                "jitter_lighting": args.jitter_lighting,
            },
            fps=args.record_fps,
        )

    ros_pub = None
    if args.execute_ros:
        ros_pub = RosTcpDeltaPublisher(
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
    lighting_settings = _build_lighting_settings(args)
    jitter_active = (
        args.jitter_noise_sigma > 0
        or args.jitter_shift_px > 0
        or args.jitter_smudge > 0
        or lighting_settings is not None
    )
    jitter_rng = np.random.default_rng() if jitter_active else None
    smudge_mask = None
    if args.jitter_smudge > 0:
        smudge_rng = np.random.default_rng(12345)
        smudge_mask = _generate_smudge_mask(args.height, args.width, n_patches=5, rng=smudge_rng)
    if jitter_active:
        print(
            "Jitter enabled: "
            f"noise_sigma={args.jitter_noise_sigma} "
            f"shift_px={args.jitter_shift_px} "
            f"smudge={args.jitter_smudge} "
            f"lighting={args.jitter_lighting} "
            f"lighting_settings={lighting_settings}",
            flush=True,
        )
    try:
        print(f"RealSense ready: camera={args.camera} serial={serial} {args.width}x{args.height}@{args.fps}", flush=True)
        loop_idx = 0
        previous_image = None
        while True:
            image = rotate_rgb_image(camera.capture(), args.rotate_image)
            image_hash, image_diff = image_fingerprint(image, previous_image)
            diff_text = "first" if image_diff is None else f"{image_diff:.3f}"
            print(f"[Image] loop={loop_idx} sha1={image_hash} mean_abs_diff_from_prev={diff_text}", flush=True)
            if args.debug_image_dir:
                debug_path = Path(args.debug_image_dir).expanduser() / f"loop_{loop_idx:06d}_{image_hash}.jpg"
                saved = save_rgb_image(str(debug_path), image)
                print(f"[Image] saved_debug={saved}", flush=True)
            previous_image = image.copy()
            if args.save_image:
                saved = save_rgb_image(args.save_image, image)
                print(f"Saved RGB image: {saved}", flush=True)
            if args.image_only:
                break
            server_image = image
            if jitter_active:
                server_image = apply_jitter(
                    image,
                    noise_sigma=args.jitter_noise_sigma,
                    shift_px=args.jitter_shift_px,
                    smudge_alpha=args.jitter_smudge,
                    smudge_mask=smudge_mask,
                    lighting_settings=lighting_settings,
                    rng=jitter_rng,
                )
            if recorder is not None:
                try:
                    recorder.add_frame(server_image)
                except Exception as e:
                    print(f"[Recorder] Frame write error (ignored): {e}", flush=True)
            started = time.time()
            result = query_server(args.server, args.instruction, server_image, args.state_dim, args.request_timeout_s)
            elapsed = time.time() - started
            action_text = _format_action(result)
            if ros_pub is not None:
                actions = _action_array(result)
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
                    f"[OpenVLA] request={elapsed:.3f}s published "
                    f"{'chunk' if args.execute_chunk else 'one'} "
                    f"count={len(sent_xyz)} total_xyz={total_xyz} "
                    f"last_xyz={xyz} last_drot={drot} "
                    f"last_gripper_raw={gripper_raw:.4f} last_gripper_cmd={gripper_cmd:.4f}\n{action_text}",
                    flush=True,
                )
            else:
                print(f"[OpenVLA] request={elapsed:.3f}s action={action_text}", flush=True)
            if not args.loop:
                break
            loop_idx += 1
            time.sleep(max(0.0, args.period_s))
    finally:
        if recorder is not None:
            try:
                recorder.finalize()
            except Exception as e:
                print(f"[Recorder] Finalize error: {e}", flush=True)
        if ros_pub is not None:
            ros_pub.close()
        camera.stop()


if __name__ == "__main__":
    main()
