import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64

try:
    import cv2
except Exception:
    cv2 = None

try:
    import pyrealsense2 as rs
except Exception:
    rs = None


def _img_to_np(msg: Image) -> np.ndarray:
    h, w = int(msg.height), int(msg.width)
    if msg.encoding in ("rgb8", "bgr8"):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        arr = arr.reshape((h, w, 3))
        if msg.encoding == "bgr8":
            arr = arr[:, :, ::-1]
        return arr
    if msg.encoding in ("16UC1", "mono16"):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape((h, w))
        return arr[:, :, None]
    if msg.encoding == "yuv422":
        if cv2 is None:
            raise ValueError("Unsupported image encoding: yuv422 (OpenCV not available)")
        # Interpret data as packed YUYV (YUV422) and convert to RGB.
        # Each pixel uses 2 bytes (Y + alternating U/V), so shape is (h, w, 2).
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape((h, w, 2))
        rgb = cv2.cvtColor(arr, cv2.COLOR_YUV2RGB_YUY2)
        return rgb
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def _pose_to_pos_quat(msg: PoseStamped) -> np.ndarray:
    p = msg.pose.position
    q = msg.pose.orientation
    return np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float64)


class _KeyReader:
    """Non-blocking single-key reader for terminal (Linux).

    Note: This class manipulates the terminal mode (cbreak). To avoid leaving
    the terminal in a broken state when the process is interrupted (e.g. via
    Ctrl+C), we store and restore the original termios settings.
    """

    def __init__(self):
        self._stop = threading.Event()
        self.last_key: Optional[str] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        # Terminal restore state
        self._fd: Optional[int] = None
        self._old_termios = None

    def start(self):
        self._thread.start()

    def stop(self):
        # Signal the reader loop to stop and attempt to restore the terminal.
        self._stop.set()
        self._restore_terminal()

    def _restore_terminal(self):
        """Best-effort restoration of the terminal mode."""
        try:
            if self._fd is not None and self._old_termios is not None:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_termios)
        except Exception:
            # If restoration fails, don't crash the process.
            pass
        finally:
            self._fd = None
            self._old_termios = None

    def _run(self):
        try:
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old_termios = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            try:
                while not self._stop.is_set():
                    ch = sys.stdin.read(1)
                    if ch:
                        self.last_key = ch
            except KeyboardInterrupt:
                # Ensure we exit cleanly on Ctrl+C.
                self._stop.set()
            finally:
                # Always try to restore the terminal before exiting the thread.
                self._restore_terminal()
        except Exception:
            # Fallback: no key support
            return


@dataclass
class Args:
    camera_map_file: str = "/home/lcw/RFM_lerobot/camera_port_map.json"
    topic_prefix: str = "/rs"
    robot_joint_topic: str = "/ur5/joint_state"
    robot_tcp_topic: str = "/ur5/tcp_pose"
    teleop_joint_cmd_topic: str = "/ur5/goal_joint"
    teleop_gripper_cmd_topic: str = "/ur5/gripper_cmd"
    gripper_state_topic: str = "/ur5/gripper_state"
    out_dir: str = "/home/lcw/RFM_lerobot/data/ros"
    task_name: str = ""
    instruction: str = ""
    hz: float = 30.0
    save_depth: bool = True
    camera_source: str = "ros"  # ros | realsense
    realsense_width: int = 640
    realsense_height: int = 480
    realsense_fps: int = 15
    rgb_storage: str = "pkl"  # pkl | mp4 | both
    allow_missing_robot_state: bool = False


class _FfmpegVideoWriter:
    def __init__(self, path: Path, *, width: int, height: int, fps: float):
        ffmpeg = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required for --rgb-storage mp4, but it was not found.")
        self.path = Path(path)
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{int(width)}x{int(height)}",
            "-r",
            str(float(fps)),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_rgb: np.ndarray):
        if self._proc.stdin is None:
            raise RuntimeError(f"ffmpeg stdin is closed for {self.path}")
        if frame_rgb.dtype != np.uint8:
            frame_rgb = frame_rgb.astype(np.uint8, copy=False)
        self._proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())

    def release(self):
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        ret = self._proc.wait(timeout=10)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path} with exit code {ret}")


class _RealSenseMultiReader:
    """Direct RealSense capture for multi-camera recording without ROS image topics."""

    def __init__(self, camera_map_file: str, width: int, height: int, fps: int, save_depth: bool):
        if rs is None:
            raise RuntimeError("pyrealsense2 is not available. Install librealsense/pyrealsense2.")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.save_depth = bool(save_depth)
        self._latest_rgb: Dict[str, np.ndarray] = {}
        self._latest_depth: Dict[str, np.ndarray] = {}
        self._pipes: Dict[str, object] = {}

        with open(camera_map_file, "r") as f:
            mapping = json.load(f)
        self.camera_names = [str(ent["name"]) for ent in mapping]

        for ent in mapping:
            name = str(ent["name"])
            serial = str(ent["device_id"])
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            if self.save_depth:
                cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            pipe = rs.pipeline()
            pipe.start(cfg)
            self._pipes[name] = pipe

    def poll(self):
        for name, pipe in self._pipes.items():
            try:
                frames = pipe.poll_for_frames()
                if not frames:
                    continue
                cf = frames.get_color_frame()
                if cf:
                    rgb = np.asanyarray(cf.get_data()).copy()
                    self._latest_rgb[name] = rgb
                if self.save_depth:
                    df = frames.get_depth_frame()
                    if df:
                        depth = np.asanyarray(df.get_data()).copy()[:, :, None]
                        self._latest_depth[name] = depth
            except Exception:
                continue

    def get_latest_rgb(self, name: str) -> Optional[np.ndarray]:
        return self._latest_rgb.get(name)

    def get_latest_depth(self, name: str) -> Optional[np.ndarray]:
        return self._latest_depth.get(name)

    def close(self):
        for _, pipe in self._pipes.items():
            try:
                pipe.stop()
            except Exception:
                pass


def _sanitize_task_name(task_name: str) -> str:
    s = str(task_name).strip().replace(" ", "_")
    s = "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-"))
    return s


class RosDatasetRecorder(Node):
    def __init__(self, args: Args):
        super().__init__("rfm_ros_dataset_recorder")
        self.args = args
        # Optional runtime toggles (populated from parsed CLI via setattr before init in main)
        self._rotate_rgb_180: bool = getattr(args, "rotate_rgb_180", False)
        self._rotate_depth_180: bool = getattr(args, "rotate_depth_180", False)

        # Load camera names
        with open(args.camera_map_file, "r") as f:
            mapping = json.load(f)
        self.camera_names = [str(ent["name"]) for ent in mapping]
        self.get_logger().info(f"Cameras: {self.camera_names} (file={args.camera_map_file})")
        self._camera_source = str(getattr(args, "camera_source", "ros")).strip().lower()
        self._rs_reader: Optional[_RealSenseMultiReader] = None

        self._latest_joint: Optional[JointState] = None
        self._latest_tcp: Optional[PoseStamped] = None
        self._latest_rgb: Dict[str, Image] = {}
        self._latest_depth: Dict[str, Image] = {}
        self._latest_goal_joint: Optional[JointState] = None
        self._latest_gripper_cmd: Optional[Float64] = None
        self._latest_gripper_state: Optional[Float64] = None
        self._video_writers: Dict[str, object] = {}
        self._episode_frame_idx: int = 0
        self._last_wait_log_time: float = 0.0

        self.create_subscription(JointState, args.robot_joint_topic, self._on_joint, 10)
        self.create_subscription(PoseStamped, args.robot_tcp_topic, self._on_tcp, 10)
        # Optional: teleop commands. If a teleop node isn't running, these may stay None.
        self.create_subscription(JointState, args.teleop_joint_cmd_topic, self._on_goal_joint, 10)
        self.create_subscription(Float64, args.teleop_gripper_cmd_topic, self._on_gripper_cmd, 10)
        self.create_subscription(Float64, args.gripper_state_topic, self._on_gripper_state, 10)

        if args.rgb_storage in ("mp4", "both"):
            ffmpeg = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg is required for mp4 recording, but it was not found.")

        if self._camera_source == "ros":
            for name in self.camera_names:
                self.create_subscription(
                    Image,
                    f"{args.topic_prefix.rstrip('/')}/{name}/color/image_raw",
                    lambda msg, n=name: self._on_rgb(n, msg),
                    10,
                )
                if args.save_depth:
                    self.create_subscription(
                        Image,
                        f"{args.topic_prefix.rstrip('/')}/{name}/depth/image_raw",
                        lambda msg, n=name: self._on_depth(n, msg),
                        10,
                    )
        elif self._camera_source == "realsense":
            self._rs_reader = _RealSenseMultiReader(
                camera_map_file=args.camera_map_file,
                width=int(getattr(args, "realsense_width", 640)),
                height=int(getattr(args, "realsense_height", 480)),
                fps=int(getattr(args, "realsense_fps", 15)),
                save_depth=bool(args.save_depth),
            )
            self.get_logger().info(
                f"Camera source=realsense (w={getattr(args, 'realsense_width', 640)}, "
                f"h={getattr(args, 'realsense_height', 480)}, fps={getattr(args, 'realsense_fps', 15)})"
            )
        else:
            raise RuntimeError(f"Unsupported camera_source: {self._camera_source}")

        # recording control
        self._recording = False
        self._quit = False
        self._keys = _KeyReader()
        self._keys.start()

        # output folder per run
        ts = time.strftime("%m%d_%H%M%S")
        base = Path(os.path.expanduser(args.out_dir))
        task = _sanitize_task_name(args.task_name)
        # Preferred layout:
        #   <out_dir>/<task_name>/episode_000/*.pkl
        # If task_name is empty, keep timestamp folder fallback.
        run_name = task if task else ts
        self.run_dir = base / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._write_episode_meta()
        existing_episode_indices = []
        for p in self.run_dir.glob("episode_*"):
            if not p.is_dir():
                continue
            try:
                existing_episode_indices.append(int(p.name.split("_", 1)[1]))
            except Exception:
                continue
        self._episode_idx = (max(existing_episode_indices) + 1) if existing_episode_indices else 0
        self._episode_dir: Optional[Path] = None

        self.get_logger().info(f"Saving to: {self.run_dir}")
        self.get_logger().info("Keys: s=start, q=stop, ESC=quit")

        self._timer = self.create_timer(1.0 / float(args.hz), self._tick)

    def _write_episode_meta(self):
        """Write run-level metadata once under <task_name>/episode_meta.json."""
        meta_path = self.run_dir / "episode_meta.json"
        meta = {
            "schema_version": 1,
            "task_name": str(self.args.task_name),
            "instruction": str(getattr(self.args, "instruction", "")),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "camera_names": list(self.camera_names),
            "num_cameras": int(len(self.camera_names)),
            # UR5 arm is 6-DoF; recorder stores 7 dims by appending gripper slot.
            "robot_joint_dof": 6,
            "stored_joint_dof": 7,
            "control_dof": 7,
            "record_hz": float(self.args.hz),
            "camera_source": str(self._camera_source),
            "save_depth": bool(self.args.save_depth),
            "rotate_rgb_180": bool(self._rotate_rgb_180),
            "rotate_depth_180": bool(self._rotate_depth_180),
            "realsense_width": int(getattr(self.args, "realsense_width", 640)),
            "realsense_height": int(getattr(self.args, "realsense_height", 480)),
            "realsense_fps": int(getattr(self.args, "realsense_fps", 15)),
            "camera_map_file": str(self.args.camera_map_file),
            "topic_prefix": str(self.args.topic_prefix),
            "robot_joint_topic": str(self.args.robot_joint_topic),
            "robot_tcp_topic": str(self.args.robot_tcp_topic),
            "teleop_joint_cmd_topic": str(self.args.teleop_joint_cmd_topic),
            "teleop_gripper_cmd_topic": str(self.args.teleop_gripper_cmd_topic),
            "gripper_state_topic": str(self.args.gripper_state_topic),
            "rgb_storage": str(self.args.rgb_storage),
            "allow_missing_robot_state": bool(self.args.allow_missing_robot_state),
            "out_dir": str(self.args.out_dir),
            "run_dir": str(self.run_dir),
        }
        try:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            self.get_logger().info(f"Wrote episode meta: {meta_path}")
        except Exception as e:
            self.get_logger().warn(f"Failed to write episode_meta.json: {e}")

    def _on_joint(self, msg: JointState):
        self._latest_joint = msg

    def _on_tcp(self, msg: PoseStamped):
        self._latest_tcp = msg

    def _on_goal_joint(self, msg: JointState):
        self._latest_goal_joint = msg

    def _on_gripper_cmd(self, msg: Float64):
        self._latest_gripper_cmd = msg

    def _on_gripper_state(self, msg: Float64):
        self._latest_gripper_state = msg

    def _on_rgb(self, name: str, msg: Image):
        self._latest_rgb[name] = msg

    def _on_depth(self, name: str, msg: Image):
        self._latest_depth[name] = msg

    def _log_record_wait(self, reason: str):
        now = time.time()
        if now - self._last_wait_log_time < 2.0:
            return
        self._last_wait_log_time = now
        self.get_logger().warn(f"Recording is waiting: {reason}")

    def _tick(self):
        if self._rs_reader is not None:
            self._rs_reader.poll()

        # handle keys
        k = self._keys.last_key
        if k is not None:
            self._keys.last_key = None
            if k.lower() == "s":
                if not self._recording:
                    ep_name = f"episode_{self._episode_idx:03d}"
                    self._episode_dir = self.run_dir / ep_name
                    self._episode_dir.mkdir(parents=True, exist_ok=True)
                    self._episode_idx += 1
                    self._episode_frame_idx = 0
                    self._recording = True
                    self.get_logger().info(f"RECORDING: ON ({self._episode_dir})")
            elif k.lower() == "q":
                if self._recording:
                    self._stop_recording()
            elif ord(k) == 27:  # ESC
                if self._recording:
                    self._stop_recording()
                self._quit = True

        if self._quit:
            raise KeyboardInterrupt

        if not self._recording:
            return
        if self._episode_dir is None:
            return

        missing_state = []
        if self._latest_joint is None:
            missing_state.append(self.args.robot_joint_topic)
        if self._latest_tcp is None:
            missing_state.append(self.args.robot_tcp_topic)
        if missing_state:
            if not self.args.allow_missing_robot_state:
                self._log_record_wait("missing robot state topics: " + ", ".join(missing_state))
                return
            self._log_record_wait(
                "missing robot state topics; saving camera frames with NaN robot state: "
                + ", ".join(missing_state)
            )

        # Require at least one frame per camera (rgb, and depth if enabled)
        missing_rgb = []
        missing_depth = []
        for name in self.camera_names:
            if self._camera_source == "ros":
                if name not in self._latest_rgb:
                    missing_rgb.append(name)
                if self.args.save_depth and name not in self._latest_depth:
                    missing_depth.append(name)
            else:
                if self._rs_reader is None or self._rs_reader.get_latest_rgb(name) is None:
                    missing_rgb.append(name)
                if self.args.save_depth and self._rs_reader.get_latest_depth(name) is None:
                    missing_depth.append(name)
        if missing_rgb or missing_depth:
            parts = []
            if missing_rgb:
                parts.append("missing RGB cameras: " + ", ".join(missing_rgb))
            if missing_depth:
                parts.append("missing depth cameras: " + ", ".join(missing_depth))
            self._log_record_wait("; ".join(parts))
            return

        # Build obs dict (same key style as ZMQ pipeline)
        out: Dict[str, object] = {}
        rgb_frames: Dict[str, np.ndarray] = {}
        for name in self.camera_names:
            if self._camera_source == "ros":
                rgb = _img_to_np(self._latest_rgb[name])
            else:
                rgb = self._rs_reader.get_latest_rgb(name)
                if rgb is None:
                    return
            if self._rotate_rgb_180:
                rgb = rgb[::-1, ::-1]
            rgb_frames[name] = rgb
            if self.args.rgb_storage in ("pkl", "both"):
                out[f"{name}_rgb"] = rgb
            if self.args.save_depth:
                if self._camera_source == "ros":
                    depth = _img_to_np(self._latest_depth[name])
                else:
                    depth = self._rs_reader.get_latest_depth(name)
                    if depth is None:
                        return
                if self._rotate_depth_180:
                    # Depth may be uint16 mono; reversing axes is safe
                    depth = depth[::-1, ::-1]
                out[f"{name}_depth"] = depth

        # joints (6-DoF from bridge) + add gripper placeholder
        if self._latest_joint is None:
            q = np.full((7,), np.nan, dtype=np.float64)
        else:
            q = np.array(list(self._latest_joint.position), dtype=np.float64)
            if q.shape[0] == 6:
                q = np.concatenate([q, np.array([0.0])], axis=0)
        gripper_state = 0.0
        if self._latest_gripper_state is not None:
            gripper_state = float(self._latest_gripper_state.data)
        if q.shape[0] >= 7:
            q[6] = gripper_state
        out["joint_positions"] = q
        # velocity may be empty
        if self._latest_joint is None:
            v = np.full_like(q, np.nan)
        else:
            v = np.array(list(self._latest_joint.velocity), dtype=np.float64) if self._latest_joint.velocity else np.zeros_like(q)
            if v.shape[0] == 6:
                v = np.concatenate([v, np.array([0.0])], axis=0)
        out["joint_velocities"] = v
        out["ee_pos_quat"] = (
            _pose_to_pos_quat(self._latest_tcp)
            if self._latest_tcp is not None
            else np.full((7,), np.nan, dtype=np.float64)
        )
        out["gripper_position"] = np.array([gripper_state], dtype=np.float64)
        # Teleop command (if available). We store absolute target joint positions + last gripper command.
        # If teleop isn't publishing yet, fall back to zeros to keep shape stable.
        ctrl = np.zeros((7,), dtype=np.float64)
        if self._latest_goal_joint is not None and self._latest_goal_joint.position:
            cmd_q = np.array(list(self._latest_goal_joint.position), dtype=np.float64).reshape(-1)
            if cmd_q.shape[0] >= 6:
                ctrl[:6] = cmd_q[:6]
        if self._latest_gripper_cmd is not None:
            ctrl[6] = float(self._latest_gripper_cmd.data)
        out["control"] = ctrl
        out["frame_index"] = int(self._episode_frame_idx)

        if self.args.rgb_storage in ("mp4", "both"):
            self._write_rgb_videos(rgb_frames)

        stamp = self.get_clock().now().to_msg()
        fname = f"{stamp.sec}.{stamp.nanosec:09d}.pkl"
        path = self._episode_dir / fname
        with open(path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._episode_frame_idx += 1

    def _stop_recording(self):
        self._recording = False
        self._close_video_writers()
        self.get_logger().info("RECORDING: OFF")
        self._episode_dir = None

    def _close_video_writers(self):
        for writer in self._video_writers.values():
            try:
                writer.release()
            except Exception:
                pass
        self._video_writers.clear()

    def _get_video_writer(self, camera_name: str, frame: np.ndarray):
        if self._episode_dir is None:
            return None
        writer = self._video_writers.get(camera_name)
        if writer is not None:
            return writer

        h, w = frame.shape[:2]
        path = self._episode_dir / f"{camera_name}.mp4"
        writer = _FfmpegVideoWriter(path, width=int(w), height=int(h), fps=float(self.args.hz))
        self._video_writers[camera_name] = writer
        return writer

    def _write_rgb_videos(self, rgb_frames: Dict[str, np.ndarray]):
        for camera_name, frame in rgb_frames.items():
            writer = self._get_video_writer(camera_name, frame)
            if writer is None:
                continue
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Expected RGB frame for {camera_name}, got shape={frame.shape}")
            writer.write(frame)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--camera-map-file", default=Args.camera_map_file)
    p.add_argument("--topic-prefix", default=Args.topic_prefix)
    p.add_argument("--robot-joint-topic", default=Args.robot_joint_topic)
    p.add_argument("--robot-tcp-topic", default=Args.robot_tcp_topic)
    p.add_argument("--teleop-joint-cmd-topic", default=Args.teleop_joint_cmd_topic)
    p.add_argument("--teleop-gripper-cmd-topic", default=Args.teleop_gripper_cmd_topic)
    p.add_argument("--gripper-state-topic", default=Args.gripper_state_topic)
    p.add_argument("--out-dir", default=Args.out_dir)
    p.add_argument("--task-name", default=Args.task_name)
    p.add_argument("--instruction", default=Args.instruction, help="Natural-language instruction text saved to episode_meta.json")
    p.add_argument("--hz", type=float, default=Args.hz)
    p.add_argument("--no-depth", action="store_true", default=False)
    p.add_argument("--camera-source", choices=["ros", "realsense"], default=Args.camera_source)
    p.add_argument("--realsense-width", type=int, default=Args.realsense_width)
    p.add_argument("--realsense-height", type=int, default=Args.realsense_height)
    p.add_argument("--realsense-fps", type=int, default=Args.realsense_fps)
    p.add_argument("--rgb-storage", choices=["pkl", "mp4", "both"], default=Args.rgb_storage)
    p.add_argument(
        "--allow-missing-robot-state",
        action="store_true",
        default=Args.allow_missing_robot_state,
        help="Record camera frames even if joint/tcp topics are missing; robot arrays are saved as NaN.",
    )
    p.add_argument("--rotate-180", action="store_true", default=False, help="Rotate RGB frames 180° before saving")
    p.add_argument("--rotate-depth-180", action="store_true", default=False, help="Rotate depth frames 180° before saving")
    args_ns = p.parse_args()

    args = Args(
        camera_map_file=str(args_ns.camera_map_file),
        topic_prefix=str(args_ns.topic_prefix),
        robot_joint_topic=str(args_ns.robot_joint_topic),
        robot_tcp_topic=str(args_ns.robot_tcp_topic),
        teleop_joint_cmd_topic=str(args_ns.teleop_joint_cmd_topic),
        teleop_gripper_cmd_topic=str(args_ns.teleop_gripper_cmd_topic),
        gripper_state_topic=str(args_ns.gripper_state_topic),
        out_dir=str(args_ns.out_dir),
        task_name=str(args_ns.task_name),
        instruction=str(args_ns.instruction),
        hz=float(args_ns.hz),
        save_depth=(not bool(args_ns.no_depth)),
        camera_source=str(args_ns.camera_source),
        realsense_width=int(args_ns.realsense_width),
        realsense_height=int(args_ns.realsense_height),
        realsense_fps=int(args_ns.realsense_fps),
        rgb_storage=str(args_ns.rgb_storage),
        allow_missing_robot_state=bool(args_ns.allow_missing_robot_state),
    )
    # Attach extra runtime toggles not defined in dataclass
    setattr(args, "rotate_rgb_180", bool(args_ns.rotate_180))
    setattr(args, "rotate_depth_180", bool(args_ns.rotate_depth_180))

    rclpy.init()
    node = RosDatasetRecorder(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._close_video_writers()
        except Exception:
            pass
        try:
            if getattr(node, "_rs_reader", None) is not None:
                node._rs_reader.close()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
