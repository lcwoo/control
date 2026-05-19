#!/usr/bin/env python3
"""Replay one LeRobot parquet episode using absolute joint targets (/ur5/goal_joint).

The ``action`` and ``observation.state`` columns are 7D:
  [6x UR joint angles in radians, 1x gripper scalar]

This is NOT TCP pose. For EE replay use ``replay_lerobot_parquet_ee_delta.py`` with
``observation.ee_pos_quat`` (xyz + quaternion).

Example (episode 0 from A_white_cam1, ur5_bridge must be running):

    source /opt/ros/jazzy/setup.bash
    cd /home/lcw/ur5_lerobot && source gello_software/.venv/bin/activate
    python3 scripts/tools/replay_lerobot_parquet_joint.py \\
        --parquet /home/bi/datasets/disentangled-vla-train_cft/A_white_cam1/data/chunk-000/file-000.parquet \\
        --hz 15 --go-pose-on-start --start-pose observe
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", type=Path, required=True, help="Single episode parquet file.")
    p.add_argument("--column", default="action", choices=["action", "observation.state"])
    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="0 = all rows in file.")
    p.add_argument("--hz", type=float, default=15.0)
    p.add_argument("--joint-goal-topic", default="/ur5/goal_joint")
    p.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    p.add_argument("--status-topic", default="/ur5/status")
    p.add_argument("--cmd-topic", default="/ur5/cmd")
    p.add_argument("--go-pose-on-start", action="store_true")
    p.add_argument("--start-pose", default="observe")
    p.add_argument("--no-gripper", action="store_true")
    p.add_argument("--no-wait-motion", action="store_true")
    p.add_argument("--motion-timeout-s", type=float, default=30.0)
    p.add_argument(
        "--verify-state",
        action="store_true",
        help="After each step, compare /ur5/joint_state + gripper to parquet observation.state.",
    )
    p.add_argument("--verify-tol-joint", type=float, default=0.08)
    p.add_argument("--verify-tol-gripper", type=float, default=0.15)
    p.add_argument("--verify-report", type=Path, default=None)
    args = p.parse_args()

    table = pq.read_table(args.parquet)
    if args.column not in table.column_names:
        raise SystemExit(f"Column {args.column!r} not in {table.column_names}")
    rows = table[args.column].to_pylist()
    actions = np.asarray(rows, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise SystemExit(f"Expected (N, 7+) in {args.column}, got {actions.shape}")

    start = max(0, args.start_row)
    end = len(actions) if args.max_steps <= 0 else min(len(actions), start + args.max_steps)
    actions = actions[start:end]
    print(f"Replay {args.parquet.name} column={args.column} rows={start}:{end} ({len(actions)} steps)", flush=True)

    verifier = None
    if args.verify_state:
        import importlib.util

        import sys

        verify_path = Path(__file__).resolve().parent / "lerobot_parquet_verify.py"
        spec_v = importlib.util.spec_from_file_location("lerobot_parquet_verify", verify_path)
        verify_mod = importlib.util.module_from_spec(spec_v)
        sys.modules[spec_v.name] = verify_mod
        spec_v.loader.exec_module(verify_mod)
        states = verify_mod.load_parquet_column(
            args.parquet, "observation.state", start, end - start
        )
        if states is None:
            raise SystemExit("observation.state not in parquet (cannot --verify-state).")

    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64, String

    rclpy.init()
    node = rclpy.create_node("replay_lerobot_parquet_joint")
    pub_j = node.create_publisher(JointState, args.joint_goal_topic, 10)
    pub_g = None if args.no_gripper else node.create_publisher(Float64, args.gripper_topic, 10)
    pub_cmd = node.create_publisher(String, args.cmd_topic, 10)
    status = {"s": None}
    node.create_subscription(String, args.status_topic, lambda m: status.update(s=(m.data or "").strip().upper()), 10)

    if args.verify_state:
        verifier = verify_mod.ParquetReplayVerifier(
            node,
            states=states,
            thresholds=verify_mod.VerifyThresholds(
                joint_rad=args.verify_tol_joint,
                gripper=args.verify_tol_gripper,
            ),
        )
        print("[INFO] Verification: live joints vs observation.state", flush=True)

    def wait_idle(timeout_s: float):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if status["s"] == "IDLE":
                return True
        return False

    for _ in range(30):
        rclpy.spin_once(node, timeout_sec=0.05)
        if pub_j.get_subscription_count() > 0:
            break

    if args.go_pose_on_start:
        msg = String()
        msg.data = f"go {args.start_pose}"
        pub_cmd.publish(msg)
        time.sleep(0.5)
        if not args.no_wait_motion:
            wait_idle(60.0)

    period = 1.0 / max(1e-6, args.hz)
    try:
        for i, a in enumerate(actions):
            jmsg = JointState()
            jmsg.position = [float(v) for v in a[:6]]
            pub_j.publish(jmsg)
            if pub_g is not None:
                g = Float64()
                g.data = float(a[6])
                pub_g.publish(g)
            rclpy.spin_once(node, timeout_sec=0.01)
            if not args.no_wait_motion:
                wait_idle(args.motion_timeout_s)
            if verifier is not None:
                for _ in range(5):
                    rclpy.spin_once(node, timeout_sec=0.05)
                row_idx = start + i
                result = verifier.verify_row(row_idx)
                print(f"[VERIFY] {verifier.format_result(result)}", flush=True)
            if (i + 1) % 20 == 0 or i == 0:
                print(f"  step {i}: joints={[round(v,3) for v in a[:6]]} grip={a[6]:.4f}", flush=True)
            time.sleep(period)
    finally:
        if verifier is not None:
            print(f"[VERIFY] {verifier.summary()}", flush=True)
            if args.verify_report is not None:
                verifier.write_report(args.verify_report)
                print(f"[VERIFY] Wrote {args.verify_report}", flush=True)
        node.destroy_node()
        rclpy.shutdown()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
