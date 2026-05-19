import argparse
import pickle
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


def _timestamp_from_name(p: Path) -> float:
    """Extract float seconds from '<sec>.<nsec:09d>.pkl'."""
    sec_s, nsec_s = p.stem.split(".")
    return float(sec_s) + float("0." + nsec_s)


class EpisodeReplayer(Node):
    def __init__(
        self,
        episode_dir: Path,
        joint_topic: str,
        gripper_topic: str,
        use_timestamps: bool,
        fixed_fps: float,
        smooth_hz: float,
        start_ramp_s: float,
        joint_state_topic: str,
        joint_state_timeout_s: float,
    ):
        super().__init__("episode_replayer")
        self.episode_dir = episode_dir
        self.use_timestamps = bool(use_timestamps)
        self.fixed_dt = (1.0 / max(1e-6, float(fixed_fps))) if fixed_fps > 0 else (1.0 / 15.0)
        self.smooth_hz = float(smooth_hz)
        self.start_ramp_s = float(start_ramp_s)
        self.joint_state_timeout_s = float(joint_state_timeout_s)
        self._latest_joint_state: Optional[np.ndarray] = None
        self.pub_joint = self.create_publisher(JointState, joint_topic, 10)
        self.pub_gripper = self.create_publisher(Float64, gripper_topic, 10)
        self.sub_joint_state = self.create_subscription(JointState, joint_state_topic, self._on_joint_state, 10)

    def _on_joint_state(self, msg: JointState):
        q = np.asarray(msg.position, dtype=np.float64).reshape(-1)
        if q.size >= 6:
            self._latest_joint_state = q[:6].copy()

    @staticmethod
    def _frame_timestamp(p: Path) -> float:
        return _timestamp_from_name(p)

    @staticmethod
    def _extract_joint_and_gripper(d: dict):
        # Joint command: use stored joint_positions (7) — first 6 are UR arm
        q = d.get("joint_positions", None)
        if q is None:
            return None, None
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.size >= 6:
            joint = q[:6].astype(np.float64)
        else:
            joint = np.asarray(q.tolist() + [0.0] * max(0, 6 - q.size), dtype=np.float64)

        # Gripper: try 'control'[6], else 'gripper_position'[0] if available
        gval = None
        ctrl = d.get("control", None)
        if ctrl is not None:
            ctrl = np.asarray(ctrl, dtype=np.float64).reshape(-1)
            if ctrl.size >= 7:
                gval = float(ctrl[6])
        if gval is None:
            gp = d.get("gripper_position", None)
            if gp is not None:
                gp = np.asarray(gp, dtype=np.float64).reshape(-1)
                if gp.size >= 1:
                    gval = float(gp[0])
        return joint, gval

    def _publish(self, joint: np.ndarray, gripper):
        js = JointState()
        js.position = [float(v) for v in joint.tolist()]
        self.pub_joint.publish(js)

        if gripper is not None:
            gm = Float64()
            gm.data = float(gripper)
            self.pub_gripper.publish(gm)

    def _load_frames(self, files: List[Path]):
        frames = []
        for p in files:
            try:
                d = pickle.load(open(p, "rb"))
            except Exception as e:
                self.get_logger().warn(f"Failed to read {p.name}: {e}")
                continue
            joint, gripper = self._extract_joint_and_gripper(d)
            if joint is None:
                self.get_logger().warn(f"{p.name}: no 'joint_positions'")
                continue
            frames.append((p, joint, gripper))
        return frames

    def _frame_dt(self, files: List[Path], idx: int) -> float:
        if self.use_timestamps and idx + 1 < len(files):
            dt = self._frame_timestamp(files[idx + 1]) - self._frame_timestamp(files[idx])
            return max(0.0, float(dt))
        return self.fixed_dt

    def _ramp_to_first_frame(self, frames):
        if self.start_ramp_s <= 0 or not frames:
            return

        t0 = time.time()
        while rclpy.ok() and self._latest_joint_state is None and (time.time() - t0) < self.joint_state_timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)

        if self._latest_joint_state is None:
            self.get_logger().warn(
                f"No joint state received within {self.joint_state_timeout_s:.1f}s; skipping start ramp."
            )
            return

        start_q = self._latest_joint_state.copy()
        target_q = frames[0][1]
        target_g = frames[0][2]
        hz = self.smooth_hz if self.smooth_hz > 0 else 60.0
        steps = max(1, int(np.ceil(self.start_ramp_s * hz)))
        self.get_logger().info(
            f"Ramping from current joint_state to first frame over {self.start_ramp_s:.1f}s "
            f"({steps} steps @ {hz:.1f}Hz)."
        )
        for s in range(1, steps + 1):
            alpha = s / steps
            q = (1.0 - alpha) * start_q + alpha * target_q
            self._publish(q, target_g)
            time.sleep(self.start_ramp_s / steps)

    def _replay_smooth(self, frames):
        self._ramp_to_first_frame(frames)
        step_dt = 1.0 / max(1e-6, self.smooth_hz)
        for idx, (p, joint, gripper) in enumerate(frames):
            if idx + 1 >= len(frames):
                self._publish(joint, gripper)
                break

            _, next_joint, next_gripper = frames[idx + 1]
            frame_dt = self._frame_dt([f[0] for f in frames], idx)
            steps = max(1, int(np.ceil(frame_dt / step_dt)))
            for s in range(steps):
                alpha = s / steps
                q = (1.0 - alpha) * joint + alpha * next_joint
                if gripper is not None and next_gripper is not None:
                    g = (1.0 - alpha) * float(gripper) + alpha * float(next_gripper)
                else:
                    g = gripper
                self._publish(q, g)
                time.sleep(frame_dt / steps if frame_dt > 0 else step_dt)

    def replay(self):
        files: List[Path] = sorted(self.episode_dir.glob("*.pkl"))
        if not files:
            self.get_logger().error(f"No pkl files in {self.episode_dir}")
            return
        self.get_logger().info(f"Replaying {len(files)} frames from {self.episode_dir}")
        if self.smooth_hz > 0:
            frames = self._load_frames(files)
            self.get_logger().info(f"Smooth replay enabled: publishing interpolated targets at {self.smooth_hz:.1f}Hz")
            self._replay_smooth(frames)
            self.get_logger().info("Replay finished.")
            return

        last_ts = None
        t_start = time.time()
        for idx, p in enumerate(files):
            try:
                d = pickle.load(open(p, "rb"))
            except Exception as e:
                self.get_logger().warn(f"Failed to read {p.name}: {e}")
                continue

            # Joint command: use stored joint_positions (7) — first 6 are UR arm
            q = d.get("joint_positions", None)
            if q is None:
                self.get_logger().warn(f"{p.name}: no 'joint_positions'")
                continue
            q = np.asarray(q, dtype=np.float64).reshape(-1)
            js = JointState()
            # Publish only the first 6 joints (UR arm)
            if q.size >= 6:
                js.position = [float(v) for v in q[:6].tolist()]
            else:
                # Fallback: pad zeros
                js.position = [float(v) for v in q.tolist()] + [0.0] * max(0, 6 - q.size)
            self.pub_joint.publish(js)

            # Gripper: try 'control'[6], else 'gripper_position'[0] if available
            gval = None
            ctrl = d.get("control", None)
            if ctrl is not None:
                ctrl = np.asarray(ctrl, dtype=np.float64).reshape(-1)
                if ctrl.size >= 7:
                    gval = float(ctrl[6])
            if gval is None:
                gp = d.get("gripper_position", None)
                if gp is not None:
                    gp = np.asarray(gp, dtype=np.float64).reshape(-1)
                    if gp.size >= 1:
                        gval = float(gp[0])
            if gval is not None:
                gm = Float64()
                gm.data = float(gval)
                self.pub_gripper.publish(gm)

            # Timing
            if self.use_timestamps:
                ts = _timestamp_from_name(p)
                if last_ts is None:
                    last_ts = ts
                else:
                    target_elapsed = (ts - _timestamp_from_name(files[0]))
                    now_elapsed = time.time() - t_start
                    sleep_s = target_elapsed - now_elapsed
                    if sleep_s > 0:
                        time.sleep(sleep_s)
            else:
                time.sleep(self.fixed_dt)

        self.get_logger().info("Replay finished.")


def main():
    ap = argparse.ArgumentParser(description="Replay a recorded episode by publishing /ur5/servo_joint and /ur5/gripper_cmd.")
    ap.add_argument("--episode-dir", required=True, help="Path to an episode directory containing *.pkl files.")
    ap.add_argument("--joint-topic", default="/ur5/servo_joint")
    ap.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    ap.add_argument("--use-timestamps", action="store_true", help="Respect original timing from pkl filenames.")
    ap.add_argument("--fps", type=float, default=15.0, help="Fixed FPS when not using timestamps.")
    ap.add_argument(
        "--smooth-hz",
        type=float,
        default=0.0,
        help="If >0, linearly interpolate between recorded joint targets and publish at this rate.",
    )
    ap.add_argument(
        "--start-ramp-s",
        type=float,
        default=0.0,
        help="If >0 with --smooth-hz, move from current joint_state to the first frame over this many seconds.",
    )
    ap.add_argument("--joint-state-topic", default="/ur5/joint_state")
    ap.add_argument("--joint-state-timeout-s", type=float, default=3.0)
    args = ap.parse_args()

    rclpy.init()
    node = EpisodeReplayer(
        Path(args.episode_dir),
        args.joint_topic,
        args.gripper_topic,
        args.use_timestamps,
        args.fps,
        args.smooth_hz,
        args.start_ramp_s,
        args.joint_state_topic,
        args.joint_state_timeout_s,
    )
    try:
        node.replay()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
