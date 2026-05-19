#!/usr/bin/env python3
"""Replay OpenVLA predicted delta actions from a CSV over ROS2."""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np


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


def load_actions(csv_path: Path, start_step: int, max_steps: int | None):
    actions = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = [
            "step",
            "pred_dx",
            "pred_dy",
            "pred_dz",
            "pred_droll",
            "pred_dpitch",
            "pred_dyaw",
            "pred_gripper",
        ]
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")
        for row in reader:
            step = int(row["step"])
            if step < start_step:
                continue
            action = np.array(
                [
                    float(row["pred_dx"]),
                    float(row["pred_dy"]),
                    float(row["pred_dz"]),
                    float(row["pred_droll"]),
                    float(row["pred_dpitch"]),
                    float(row["pred_dyaw"]),
                    float(row["pred_gripper"]),
                ],
                dtype=np.float64,
            )
            actions.append((step, action))
            if max_steps is not None and len(actions) >= max_steps:
                break
    return actions


class CsvActionReplayer:
    def __init__(self, tcp_topic: str, gripper_topic: str, cmd_topic: str, status_topic: str, publish_gripper: bool):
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
        self.node = rclpy.create_node("openvla_csv_action_replayer")
        self.pub_tcp = self.node.create_publisher(PoseStamped, tcp_topic, 10)
        self.pub_gripper = self.node.create_publisher(Float64, gripper_topic, 10) if publish_gripper else None
        self.pub_cmd = self.node.create_publisher(String, cmd_topic, 10)
        self.sub_status = self.node.create_subscription(String, status_topic, self._on_status, 10)

    def _on_status(self, msg):
        self._status = (msg.data or "").strip().upper()

    def spin_for(self, seconds: float):
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def send_cmd(self, command: str):
        msg = self.String()
        msg.data = command
        self.pub_cmd.publish(msg)
        self.spin_for(0.2)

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
            f"Timed out waiting for motion to finish (last_status={self._status!r}, timeout_s={timeout_s})."
        )
        return False

    def publish_action(
        self,
        action: np.ndarray,
        scale_xyz: float,
        scale_rot: float,
        max_xyz: float,
        max_rot: float,
        gripper_mode: str,
        gripper_threshold: float,
    ):
        xyz = np.clip(action[:3] * scale_xyz, -max_xyz, max_xyz)
        drot = np.clip(action[3:6] * scale_rot, -max_rot, max_rot)
        qx, qy, qz, qw = _euler_to_quat(drot, "xyz")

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

        gripper_raw = float(action[6])
        gripper_cmd = gripper_raw
        if gripper_mode == "clamp":
            gripper_cmd = float(np.clip(gripper_raw, 0.0, 1.0))
        elif gripper_mode == "binary":
            gripper_cmd = 1.0 if gripper_raw >= gripper_threshold else 0.0
        if self.pub_gripper is not None:
            g = self.Float64()
            g.data = gripper_cmd
            self.pub_gripper.publish(g)
        self.spin_for(0.05)
        return xyz, drot, gripper_raw, gripper_cmd

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--tcp-delta-topic", default="/ur5/goal_tcp_pose_r")
    parser.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    parser.add_argument("--cmd-topic", default="/ur5/cmd")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument("--go-pose-on-start", action="store_true")
    parser.add_argument("--start-pose", default="observe")
    parser.add_argument("--start-wait-s", type=float, default=5.0)
    parser.add_argument("--start-motion-timeout-s", type=float, default=60.0)
    parser.add_argument("--motion-timeout-s", type=float, default=20.0)
    parser.add_argument("--step-s", type=float, default=0.1, help="Extra delay after each completed motion.")
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means replay all remaining steps.")
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    parser.add_argument("--max-xyz-step", type=float, default=0.03)
    parser.add_argument("--max-rot-step", type=float, default=0.3)
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--gripper-mode", choices=["raw", "clamp", "binary"], default="clamp")
    parser.add_argument("--gripper-threshold", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="Required to execute robot motions.")
    args = parser.parse_args()

    actions = load_actions(args.csv_path, args.start_step, args.max_steps or None)
    if not actions:
        raise SystemExit("No actions loaded.")

    scaled_xyz = np.stack([np.clip(a[:3] * args.scale_xyz, -args.max_xyz_step, args.max_xyz_step) for _, a in actions])
    scaled_rot = np.stack([np.clip(a[3:6] * args.scale_rot, -args.max_rot_step, args.max_rot_step) for _, a in actions])
    print(
        f"Loaded {len(actions)} actions from {args.csv_path}\n"
        f"steps={actions[0][0]}..{actions[-1][0]} "
        f"scale_xyz={args.scale_xyz} scale_rot={args.scale_rot} "
        f"max_xyz_step={args.max_xyz_step} max_rot_step={args.max_rot_step}\n"
        f"sum_xyz={np.sum(scaled_xyz, axis=0)} "
        f"max_abs_xyz={np.max(np.abs(scaled_xyz), axis=0)} "
        f"max_abs_rot={np.max(np.abs(scaled_rot), axis=0)}",
        flush=True,
    )

    if args.dry_run:
        return
    if not args.yes:
        raise SystemExit("Refusing to move robot without --yes. Run with --dry-run first, then add --yes.")

    replayer = CsvActionReplayer(
        args.tcp_delta_topic,
        args.gripper_topic,
        args.cmd_topic,
        args.status_topic,
        publish_gripper=not args.no_gripper,
    )
    try:
        replayer.spin_for(1.0)
        if args.go_pose_on_start:
            command = f"go {args.start_pose}"
            print(f"Sending start command: {args.cmd_topic}: {command}", flush=True)
            replayer.send_cmd(command)
            time.sleep(max(0.0, args.start_wait_s))
            replayer.wait_for_motion_done(args.start_motion_timeout_s)

        for step, action in actions:
            xyz, drot, gripper_raw, gripper_cmd = replayer.publish_action(
                action,
                scale_xyz=args.scale_xyz,
                scale_rot=args.scale_rot,
                max_xyz=args.max_xyz_step,
                max_rot=args.max_rot_step,
                gripper_mode=args.gripper_mode,
                gripper_threshold=args.gripper_threshold,
            )
            print(
                f"[Replay] step={step} xyz={xyz} drot={drot} "
                f"gripper_raw={gripper_raw:.4f} gripper_cmd={gripper_cmd:.4f}",
                flush=True,
            )
            replayer.wait_for_motion_done(args.motion_timeout_s)
            time.sleep(max(0.0, args.step_s))
    finally:
        replayer.close()


if __name__ == "__main__":
    main()
