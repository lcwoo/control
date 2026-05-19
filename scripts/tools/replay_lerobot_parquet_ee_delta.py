#!/usr/bin/env python3
"""Replay LeRobot parquet EE trajectories: optional first absolute pose, then TCP deltas.

Primary column (``--column``, default ``action``):

- ``--ee-format euler_xyz``: each row is ``[x,y,z, rx,ry,rz, gripper]`` (radians, Euler XYZ)
  as used by OpenVLA-style CSV replay.

- ``--ee-format pos_quat``: PKL / ``ur5_bridge`` / ``ee_pos_quat`` style:
  ``[x,y,z, qx,qy,qz,qw]``, optionally plus gripper as **8th** column **or**
  a separate ``--gripper-column`` (scalar per row, or **vector** row with ``--gripper-column-index``;
  discrete 0/1 commands work best with ``--gripper-mode binary``).

Relative rotation for ``pos_quat`` uses quaternion composition
``q_delta = q_{t-1}^{-1} * q_t`` so ``ur5_bridge`` tool-frame ``moveL`` matches
recorded absolute orientations.

Gripper commands are always taken as **absolute** values from the episode row,
not as frame differences.

Hybrid mode (``train_ctf_eef`` / ``delta_eef_pos_7d`` datasets):

- ``--first-abs-column observation.ee_pos_quat`` — row 0 absolute TCP (xyz+quat) on
  ``--tcp-abs-topic``.
- ``--delta-column action`` — rows 1..N-1 as precomputed OpenVLA-style deltas
  (``[dxyz, deuler_xyz, gripper]``) on ``--tcp-delta-topic`` (no second differencing).

Requires: pyarrow, NumPy, ROS2 at replay time, ``ur5_bridge`` subscribed to TCP topics.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np


# --- Pure NumPy rotation helpers (same conventions as ``ur5.utils.math``; no SciPy / no ROS). ---


def _np_quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _np_mat_to_quat(R: np.ndarray) -> np.ndarray:
    t = float(np.trace(R))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def _np_mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    cosang = (float(tr) - 1.0) / 2.0
    cosang = float(np.clip(cosang, -1.0, 1.0))
    ang = float(np.arccos(cosang))
    if ang < 1e-9:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    ) / (2.0 * np.sin(ang))
    return axis * ang


def _np_rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rv / ang
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def _np_quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product, xyzw (matches ``replay_openvla_actions_csv._quat_multiply``)."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out = np.array([x, y, z, w], dtype=np.float64)
    return out / (np.linalg.norm(out) + 1e-12)


def _np_quat_inv_unit(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    qc = np.array([-x, -y, -z, w], dtype=np.float64)
    return qc / (np.linalg.norm(qc) + 1e-12)


def _import_pyarrow():
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("Install pyarrow: pip install pyarrow") from exc
    return pq


def _load_replay_module():
    csv_script = Path(__file__).resolve().parent / "replay_openvla_actions_csv.py"
    spec = importlib.util.spec_from_file_location("_replay_csv_helpers", csv_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_actions_parquet(path: Path, column: str, start: int, max_steps: int | None) -> np.ndarray:
    pq = _import_pyarrow()
    table = pq.ParquetFile(path).read()
    if column not in table.column_names:
        raise SystemExit(f"Column '{column}' not in parquet. Available: {table.column_names}")
    rows = table[column].to_pylist()
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim == 1:
        raise SystemExit(f"Expected per-row vectors in '{column}', got shape {a.shape}")
    if start:
        a = a[start:]
    if max_steps is not None and max_steps > 0:
        a = a[:max_steps]
    return a


def load_gripper_column(
    path: Path,
    name: str,
    start: int,
    max_steps: int | None,
    expected_n: int,
    component_index: int | None = None,
) -> np.ndarray:
    """Load one gripper value per row.

    Supports a **scalar** column (one float per row) or a **vector** column
    (e.g. LeRobot ``observation.command`` / ``action``): use ``component_index``
    to pick the gripper slot (default: **last** index, usual for 6 joints + gripper).
    """
    pq = _import_pyarrow()
    table = pq.ParquetFile(path).read()
    if name not in table.column_names:
        raise SystemExit(f"Gripper column '{name}' not in parquet. Available: {table.column_names}")
    rows = table[name].to_pylist()
    if start:
        rows = rows[start:]
    if max_steps is not None and max_steps > 0:
        rows = rows[:max_steps]
    if len(rows) != expected_n:
        raise SystemExit(f"Gripper column length {len(rows)} != pose rows {expected_n}")
    if not rows:
        return np.zeros(0, dtype=np.float64)

    first = rows[0]
    if isinstance(first, (bool, int, float, np.floating, np.integer)):
        g = np.asarray(rows, dtype=np.float64).reshape(-1)
        return g

    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(-1)
    if arr.ndim == 2:
        idx = component_index
        if idx is None:
            idx = arr.shape[1] - 1
        elif idx < 0:
            idx = arr.shape[1] + idx
        if idx < 0 or idx >= arr.shape[1]:
            raise SystemExit(
                f"Gripper column '{name}' width={arr.shape[1]}: "
                f"--gripper-column-index {component_index} is out of range."
            )
        return arr[:, idx].reshape(-1)

    raise SystemExit(f"Gripper column '{name}' unsupported shape {arr.shape}")


def load_pose_and_gripper(
    path: Path,
    column: str,
    ee_format: str,
    gripper_column: str | None,
    gripper_component_index: int | None,
    start: int,
    max_steps: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load absolute pose rows and parallel gripper values."""
    raw = load_actions_parquet(path, column, start, max_steps)
    n = len(raw)
    if ee_format == "euler_xyz":
        if raw.shape[1] != 7:
            raise SystemExit(f"euler_xyz expects 7 columns per row, got shape {raw.shape}")
        pose = raw[:, :6].copy()
        grip = raw[:, 6].copy()
        return pose, grip
    if ee_format == "pos_quat":
        if raw.shape[1] == 8:
            pose = raw[:, :7].copy()
            grip = raw[:, 7].copy()
        elif raw.shape[1] == 7:
            pose = raw.copy()
            if gripper_column:
                grip = load_gripper_column(
                    path,
                    gripper_column,
                    start,
                    max_steps,
                    n,
                    component_index=gripper_component_index,
                )
            else:
                grip = np.zeros(n, dtype=np.float64)
                print(
                    "[WARN] pos_quat rows have 7 values (no gripper). Using 0.0; "
                    "set --gripper-column or add an 8th column.",
                    flush=True,
                )
        else:
            raise SystemExit(
                f"pos_quat expects 7 (xyz+quat) or 8 (+ gripper) columns per row, got shape {raw.shape}"
            )
        # Normalize quaternions per row
        for i in range(len(pose)):
            q = pose[i, 3:7]
            pose[i, 3:7] = q / (np.linalg.norm(q) + 1e-12)
        return pose, grip
    raise SystemExit(f"Unknown ee_format: {ee_format}")


def euler_pose_to_delta_rows(pose6: np.ndarray) -> np.ndarray:
    """Stack [dxyz, deuler] for OpenVLA-style delta publishing (6-DOF motion)."""
    d = np.zeros_like(pose6)
    if len(pose6) > 1:
        d[1:] = pose6[1:] - pose6[:-1]
    return d


def relative_quat_delta_tool_frame(q_prev: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """``q_delta`` such that ``R_curr ≈ R_prev @ R_delta`` (matches ``tcp_rel_rotation_frame:=tool``)."""
    qp = np.asarray(q_prev, dtype=np.float64).reshape(4)
    qc = np.asarray(q_curr, dtype=np.float64).reshape(4)
    qp = qp / (np.linalg.norm(qp) + 1e-12)
    qc = qc / (np.linalg.norm(qc) + 1e-12)
    return _np_quat_multiply(_np_quat_inv_unit(qp), qc)


def clip_quat_delta_by_rotvec(
    q_delta: np.ndarray, *, scale_rot: float, max_angle_rad: float
) -> np.ndarray:
    """Apply ``scale_rot`` and clip rotation magnitude to ``max_angle_rad``."""
    q = np.asarray(q_delta, dtype=np.float64).reshape(4)
    q = q / (np.linalg.norm(q) + 1e-12)
    r = _np_quat_to_mat(q)
    rv = _np_mat_to_rotvec(r) * float(scale_rot)
    ang = float(np.linalg.norm(rv))
    max_a = float(max_angle_rad)
    if ang > max_a and ang > 1e-12:
        rv *= max_a / ang
    r2 = _np_rotvec_to_mat(rv)
    return _np_mat_to_quat(r2)


def publish_tcp_delta_xyz_quat(
    replayer,
    dxyz: np.ndarray,
    q_delta_xyzw: np.ndarray,
    *,
    scale_xyz: float,
    scale_rot: float,
    max_xyz: float,
    max_rot: float,
):
    xyz = np.clip(np.asarray(dxyz, dtype=np.float64) * scale_xyz, -max_xyz, max_xyz)
    qc = clip_quat_delta_by_rotvec(q_delta_xyzw, scale_rot=scale_rot, max_angle_rad=max_rot)
    msg = replayer.PoseStamped()
    msg.header.stamp = replayer.node.get_clock().now().to_msg()
    msg.header.frame_id = "base"
    msg.pose.position.x = float(xyz[0])
    msg.pose.position.y = float(xyz[1])
    msg.pose.position.z = float(xyz[2])
    msg.pose.orientation.x = float(qc[0])
    msg.pose.orientation.y = float(qc[1])
    msg.pose.orientation.z = float(qc[2])
    msg.pose.orientation.w = float(qc[3])
    replayer.pub_tcp.publish(msg)
    replayer.spin_for(0.05)


def publish_absolute_row_pos_quat(replayer, pub_abs, row7: np.ndarray):
    """Absolute TCP from ``[x,y,z,qx,qy,qz,qw]``."""
    xyz = row7[:3].astype(np.float64)
    q = row7[3:7].astype(np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    msg = replayer.PoseStamped()
    msg.header.stamp = replayer.node.get_clock().now().to_msg()
    msg.header.frame_id = "base"
    msg.pose.position.x = float(xyz[0])
    msg.pose.position.y = float(xyz[1])
    msg.pose.position.z = float(xyz[2])
    msg.pose.orientation.x = float(q[0])
    msg.pose.orientation.y = float(q[1])
    msg.pose.orientation.z = float(q[2])
    msg.pose.orientation.w = float(q[3])
    pub_abs.publish(msg)
    replayer.spin_for(0.05)


def _wait_for_subscriber(replayer, pub, topic_name: str, timeout_s: float = 5.0) -> bool:
    """Avoid losing first messages before ur5_bridge matches the publisher."""
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        replayer.spin_for(0.05)
        if pub.get_subscription_count() > 0:
            return True
    return False


def _publish_gripper_if_any(replayer, gripper_raw: float, gripper_mode: str, gripper_threshold: float):
    if replayer.pub_gripper is None:
        return
    gripper_cmd = gripper_raw
    if gripper_mode == "clamp":
        gripper_cmd = float(np.clip(gripper_raw, 0.0, 1.0))
    elif gripper_mode == "binary":
        gripper_cmd = 1.0 if gripper_raw >= gripper_threshold else 0.0
    g = replayer.Float64()
    g.data = gripper_cmd
    replayer.pub_gripper.publish(g)


def publish_absolute_row(replayer, replay_mod, pub_abs, row7: np.ndarray):
    """Publish row[:6] as absolute PoseStamped (Euler XYZ rad → quaternion)."""
    xyz = row7[:3].astype(np.float64)
    euler = row7[3:6].astype(np.float64)
    qx, qy, qz, qw = replay_mod._euler_to_quat(euler, "xyz")
    msg = replayer.PoseStamped()
    msg.header.stamp = replayer.node.get_clock().now().to_msg()
    msg.header.frame_id = "base"
    msg.pose.position.x = float(xyz[0])
    msg.pose.position.y = float(xyz[1])
    msg.pose.position.z = float(xyz[2])
    msg.pose.orientation.x = float(qx)
    msg.pose.orientation.y = float(qy)
    msg.pose.orientation.z = float(qz)
    msg.pose.orientation.w = float(qw)
    pub_abs.publish(msg)
    replayer.spin_for(0.05)


def _run_hybrid_replay(args, abs_pose: np.ndarray, delta_actions: np.ndarray):
    """Row 0: absolute ee_pos_quat; rows 1..N-1: precomputed delta_eef from action column."""
    import importlib.util

    n = len(abs_pose)
    verifier = None
    states = None
    ee_refs = None
    if args.verify_state or args.verify_ee:
        verify_path = Path(__file__).resolve().parent / "lerobot_parquet_verify.py"
        spec_v = importlib.util.spec_from_file_location("lerobot_parquet_verify", verify_path)
        verify_mod = importlib.util.module_from_spec(spec_v)
        import sys

        sys.modules[spec_v.name] = verify_mod
        spec_v.loader.exec_module(verify_mod)
        if args.verify_state:
            states = verify_mod.load_parquet_column(
                args.parquet_path, "observation.state", args.start_row, args.max_steps or None
            )
        if args.verify_ee:
            ee_refs = verify_mod.load_parquet_column(
                args.parquet_path, "observation.ee_pos_quat", args.start_row, args.max_steps or None
            )

    replay_mod = _load_replay_module()
    replayer = replay_mod.CsvActionReplayer(
        args.tcp_delta_topic,
        args.gripper_topic,
        args.cmd_topic,
        args.status_topic,
        publish_gripper=not args.no_gripper,
    )
    if args.verify_state or args.verify_ee:
        verifier = verify_mod.ParquetReplayVerifier(
            replayer.node,
            states=states,
            ee_pos_quats=ee_refs,
            thresholds=verify_mod.VerifyThresholds(
                joint_rad=args.verify_tol_joint,
                gripper=args.verify_tol_gripper,
                xyz_m=args.verify_tol_xyz,
                quat_rad=args.verify_tol_quat,
            ),
        )

    def _verify(row_idx: int):
        if verifier is None:
            return
        replayer.spin_for(0.25)
        print(f"[VERIFY] {verifier.format_result(verifier.verify_row(row_idx))}", flush=True)

    pub_abs = replayer.node.create_publisher(replayer.PoseStamped, args.tcp_abs_topic, 10)
    try:
        _wait_for_subscriber(replayer, replayer.pub_tcp, args.tcp_delta_topic, args.ros_connect_wait_s)
        _wait_for_subscriber(replayer, pub_abs, args.tcp_abs_topic, args.ros_connect_wait_s)

        if args.go_pose_on_start:
            replayer.send_cmd(f"go {args.start_pose}")
            if not args.no_wait_motion:
                replayer.wait_for_motion_done(args.start_motion_timeout_s)

        print(
            f"[INFO] Hybrid abs row0 -> {args.tcp_abs_topic} xyz={abs_pose[0,:3]} quat={abs_pose[0,3:7]}",
            flush=True,
        )
        publish_absolute_row_pos_quat(replayer, pub_abs, abs_pose[0])
        _publish_gripper_if_any(
            replayer, float(delta_actions[0, 6]), args.gripper_mode, args.gripper_threshold
        )
        if not args.no_wait_motion:
            replayer.wait_for_motion_done(args.motion_timeout_s)
        time.sleep(max(0.0, args.step_s))
        _verify(0)

        published = 0
        for i in range(1, n):
            act = delta_actions[i]
            if np.allclose(act[:6], 0.0, atol=1e-12):
                continue
            if args.verbose:
                print(f"[hybrid delta {i}] dxyz={act[:3]} deuler={act[3:6]} grip={act[6]}", flush=True)
            replayer.publish_action(
                act,
                scale_xyz=args.scale_xyz,
                scale_rot=args.scale_rot,
                max_xyz=args.max_xyz_step,
                max_rot=args.max_rot_step,
                gripper_mode=args.gripper_mode,
                gripper_threshold=args.gripper_threshold,
            )
            published += 1
            if not args.no_wait_motion:
                replayer.wait_for_motion_done(args.motion_timeout_s)
            time.sleep(max(0.0, args.step_s))
            _verify(i)

        print(f"[INFO] Hybrid done: 1 absolute + {published} delta steps.", flush=True)
        if verifier is not None:
            print(f"[VERIFY] {verifier.summary()}", flush=True)
            if args.verify_report is not None:
                verifier.write_report(args.verify_report)
    finally:
        replayer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet_path", type=Path, help="LeRobot episode parquet file.")
    parser.add_argument(
        "--ee-format",
        choices=["euler_xyz", "pos_quat"],
        default="euler_xyz",
        help="How orientation is stored: euler_xyz (OpenVLA-style) vs pos_quat (PKL ee_pos_quat / UR TCP quaternion).",
    )
    parser.add_argument(
        "--gripper-column",
        default=None,
        help="Column for per-frame gripper (scalar per row, or vector row — see --gripper-column-index).",
    )
    parser.add_argument(
        "--gripper-column-index",
        type=int,
        default=None,
        help="If --gripper-column holds a vector per row (e.g. command): 0-based index of gripper "
        "(omit = last index, typical for joint_cmd + gripper). Use -1 for last element explicitly.",
    )
    parser.add_argument(
        "--column",
        default="action",
        help="Column with pose (+ optional gripper depending on --ee-format).",
    )
    parser.add_argument(
        "--first-abs-column",
        default=None,
        help="Hybrid: absolute TCP column for row 0 (7D xyz+quat). Use with --delta-column.",
    )
    parser.add_argument(
        "--delta-column",
        default=None,
        help="Hybrid: precomputed delta EEF column (7D dxyz+deuler+gripper) for rows 1..N-1.",
    )
    parser.add_argument("--start-row", type=int, default=0, help="Skip first N rows of action column.")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = use all rows after start-row.")
    parser.add_argument("--tcp-delta-topic", default="/ur5/goal_tcp_pose_r")
    parser.add_argument(
        "--tcp-abs-topic",
        default="/ur5/goal_tcp_pose",
        help="Absolute TCP goal (PoseStamped); used for dataset row 0 unless --no-go-first-absolute.",
    )
    parser.add_argument(
        "--no-go-first-absolute",
        action="store_true",
        help="Do not send row 0 as absolute pose; only publish deltas on --tcp-delta-topic (same as before).",
    )
    parser.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    parser.add_argument("--cmd-topic", default="/ur5/cmd")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument("--go-pose-on-start", action="store_true")
    parser.add_argument("--start-pose", default="observe")
    parser.add_argument("--start-wait-s", type=float, default=5.0)
    parser.add_argument("--start-motion-timeout-s", type=float, default=60.0)
    parser.add_argument("--motion-timeout-s", type=float, default=20.0)
    parser.add_argument("--step-s", type=float, default=0.1, help="Sleep after each motion wait.")
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    parser.add_argument("--max-xyz-step", type=float, default=0.03)
    parser.add_argument("--max-rot-step", type=float, default=0.3)
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--gripper-mode", choices=["raw", "clamp", "binary"], default="clamp")
    parser.add_argument("--gripper-threshold", type=float, default=0.5)
    parser.add_argument("--no-wait-motion", action="store_true")
    parser.add_argument(
        "--ros-connect-wait-s",
        type=float,
        default=5.0,
        help="Spin until ur5_bridge subscribes (delta topic; also absolute topic if used).",
    )
    parser.add_argument("--verbose", action="store_true", help="Print each published step index.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="Required to execute robot motions.")
    parser.add_argument(
        "--verify-state",
        action="store_true",
        help="After each step, compare /ur5/joint_state + gripper to parquet observation.state.",
    )
    parser.add_argument(
        "--verify-ee",
        action="store_true",
        help="After each step, compare /ur5/tcp_pose to parquet observation.ee_pos_quat.",
    )
    parser.add_argument("--verify-tol-joint", type=float, default=0.08, help="Max joint error (rad) for OK.")
    parser.add_argument("--verify-tol-gripper", type=float, default=0.15, help="Max gripper error for OK.")
    parser.add_argument("--verify-tol-xyz", type=float, default=0.025, help="Max |xyz| error (m) for OK.")
    parser.add_argument("--verify-tol-quat", type=float, default=0.12, help="Max quaternion angle error (rad) for OK.")
    parser.add_argument(
        "--verify-report",
        type=Path,
        default=None,
        help="Optional CSV path for per-row verification errors.",
    )
    args = parser.parse_args()

    hybrid = bool(args.first_abs_column and args.delta_column)
    if (args.first_abs_column or args.delta_column) and not hybrid:
        raise SystemExit("Hybrid replay requires both --first-abs-column and --delta-column.")

    if hybrid:
        abs_pose = load_actions_parquet(
            args.parquet_path, args.first_abs_column, args.start_row, args.max_steps or None
        )
        delta_actions = load_actions_parquet(
            args.parquet_path, args.delta_column, args.start_row, args.max_steps or None
        )
        if abs_pose.shape[1] != 7:
            raise SystemExit(f"{args.first_abs_column} expects 7D xyz+quat per row, got {abs_pose.shape}")
        if delta_actions.shape[1] != 7:
            raise SystemExit(f"{args.delta_column} expects 7D delta per row, got {delta_actions.shape}")
        if len(abs_pose) != len(delta_actions):
            raise SystemExit(
                f"Row count mismatch: {args.first_abs_column}={len(abs_pose)} vs "
                f"{args.delta_column}={len(delta_actions)}"
            )
        n = len(abs_pose)
        print(
            f"Hybrid replay: row0 abs from {args.first_abs_column}, "
            f"rows 1..{n - 1} delta from {args.delta_column} ({n} rows)",
            flush=True,
        )
        if args.dry_run:
            print(f"  abs[0] xyz={abs_pose[0,:3]} quat={abs_pose[0,3:7]}", flush=True)
            if n > 1:
                print(f"  delta[1] {delta_actions[1]}", flush=True)
            return
        if not args.yes:
            raise SystemExit("Refusing to move the robot without --yes.")
        _run_hybrid_replay(args, abs_pose, delta_actions)
        return

    pose, grip = load_pose_and_gripper(
        args.parquet_path,
        args.column,
        args.ee_format,
        args.gripper_column,
        args.gripper_column_index,
        args.start_row,
        args.max_steps or None,
    )
    n = len(pose)
    if len(grip):
        u = np.unique(np.asarray(grip))
        ustr = np.array2string(u, max_line_width=120, precision=4, separator=", ")
        print(f"[INFO] Gripper values unique ({len(u)}): {ustr}", flush=True)

    if args.ee_format == "euler_xyz":
        deltas6 = euler_pose_to_delta_rows(pose)
        mag = np.max(np.abs(deltas6[:, :3]), axis=0) if n else np.zeros(3)
        nonzero = (
            np.count_nonzero(np.any(np.abs(deltas6[:, :6]) > 1e-9, axis=1)) if n else 0
        )
        print(
            f"Loaded {n} rows ({args.ee_format}) from {args.parquet_path} column={args.column}\n"
            f"Euler pose deltas: max |dxyz| per axis ≈ {mag}\n"
            f"Non-zero motion rows (6D): {nonzero}",
            flush=True,
        )
        if args.dry_run:
            print("Dry run; first 5 pose deltas (dxyz, deuler):\n", deltas6[:5], flush=True)
            if not args.no_go_first_absolute and n:
                print(f"Would publish row0 absolute EE euler_xyz rad: {pose[0]}", flush=True)
            return

    elif args.ee_format == "pos_quat":
        max_dxyz_axis = np.zeros(3, dtype=np.float64)
        max_ang = 0.0
        for i in range(1, n):
            dxyz = pose[i, :3] - pose[i - 1, :3]
            max_dxyz_axis = np.maximum(max_dxyz_axis, np.abs(dxyz))
            qd = relative_quat_delta_tool_frame(pose[i - 1, 3:7], pose[i, 3:7])
            ang = float(np.linalg.norm(_np_mat_to_rotvec(_np_quat_to_mat(qd / (np.linalg.norm(qd) + 1e-12)))))
            max_ang = max(max_ang, ang)
        print(
            f"Loaded {n} rows ({args.ee_format}) from {args.parquet_path} column={args.column}\n"
            f"Sequential deltas: max |dxyz| per axis ≈ {max_dxyz_axis}\n"
            f"Max relative rotation angle between frames ≈ {max_ang:.6f} rad",
            flush=True,
        )
        if args.dry_run:
            if n >= 2:
                qd0 = relative_quat_delta_tool_frame(pose[0, 3:7], pose[1, 3:7])
                print(
                    "Dry run; step 0→1: dxyz=",
                    pose[1, :3] - pose[0, :3],
                    "q_delta(xyzw)=",
                    qd0,
                    flush=True,
                )
            if not args.no_go_first_absolute and n:
                print(f"Would publish row0 absolute xyz={pose[0,:3]} quat={pose[0,3:7]}", flush=True)
            return
    else:
        raise SystemExit(f"Unsupported --ee-format {args.ee_format}")

    if not args.yes:
        raise SystemExit("Refusing to move the robot without --yes.")

    verifier = None
    states = None
    ee_refs = None
    if args.verify_state or args.verify_ee:
        import sys

        verify_path = Path(__file__).resolve().parent / "lerobot_parquet_verify.py"
        spec_v = importlib.util.spec_from_file_location("lerobot_parquet_verify", verify_path)
        verify_mod = importlib.util.module_from_spec(spec_v)
        sys.modules[spec_v.name] = verify_mod
        spec_v.loader.exec_module(verify_mod)
        ParquetReplayVerifier = verify_mod.ParquetReplayVerifier
        VerifyThresholds = verify_mod.VerifyThresholds
        load_parquet_column = verify_mod.load_parquet_column

        states = (
            load_parquet_column(
                args.parquet_path, "observation.state", args.start_row, args.max_steps or None
            )
            if args.verify_state
            else None
        )
        ee_refs = (
            load_parquet_column(
                args.parquet_path, "observation.ee_pos_quat", args.start_row, args.max_steps or None
            )
            if args.verify_ee
            else None
        )
        if args.verify_state and states is None:
            raise SystemExit("observation.state not in parquet (cannot --verify-state).")
        if args.verify_ee and ee_refs is None:
            raise SystemExit("observation.ee_pos_quat not in parquet (cannot --verify-ee).")

    replay_mod = _load_replay_module()
    CsvActionReplayer = replay_mod.CsvActionReplayer
    replayer = CsvActionReplayer(
        args.tcp_delta_topic,
        args.gripper_topic,
        args.cmd_topic,
        args.status_topic,
        publish_gripper=not args.no_gripper,
    )
    if (args.verify_state or args.verify_ee) and not args.dry_run:
        verifier = ParquetReplayVerifier(
            replayer.node,
            states=states,
            ee_pos_quats=ee_refs,
            thresholds=VerifyThresholds(
                joint_rad=args.verify_tol_joint,
                gripper=args.verify_tol_gripper,
                xyz_m=args.verify_tol_xyz,
                quat_rad=args.verify_tol_quat,
            ),
        )
        print("[INFO] Verification enabled (live ROS vs parquet observation columns).", flush=True)

    def _verify_after_step(row_idx: int):
        if verifier is None:
            return
        replayer.spin_for(0.25)
        result = verifier.verify_row(row_idx)
        print(f"[VERIFY] {verifier.format_result(result)}", flush=True)

    pub_abs = None
    try:
        if not args.no_go_first_absolute:
            pub_abs = replayer.node.create_publisher(replayer.PoseStamped, args.tcp_abs_topic, 10)

        if not _wait_for_subscriber(replayer, replayer.pub_tcp, args.tcp_delta_topic, args.ros_connect_wait_s):
            print(
                f"[WARN] No subscriber on {args.tcp_delta_topic} after {args.ros_connect_wait_s}s. "
                "Is ur5_bridge running? Delta commands may be dropped.",
                flush=True,
            )
        else:
            print(
                f"[INFO] Subscriber matched on {args.tcp_delta_topic} "
                f"(count={replayer.pub_tcp.get_subscription_count()})",
                flush=True,
            )

        if pub_abs is not None:
            if not _wait_for_subscriber(replayer, pub_abs, args.tcp_abs_topic, args.ros_connect_wait_s):
                print(
                    f"[WARN] No subscriber on {args.tcp_abs_topic} after {args.ros_connect_wait_s}s. "
                    "First absolute goal may be dropped.",
                    flush=True,
                )
            else:
                print(
                    f"[INFO] Subscriber matched on {args.tcp_abs_topic} "
                    f"(count={pub_abs.get_subscription_count()})",
                    flush=True,
                )

        if args.go_pose_on_start:
            command = f"go {args.start_pose}"
            print(f"{args.cmd_topic}: {command}", flush=True)
            replayer.send_cmd(command)
            if not args.no_wait_motion:
                replayer.wait_for_motion_done(args.start_motion_timeout_s)

        published_abs = 0
        published_delta = 0

        if args.ee_format == "euler_xyz":
            if pub_abs is not None and n:
                row0 = np.concatenate([pose[0], np.zeros(1)])  # 7 elems; publish_absolute_row uses [:6]
                print(
                    f"[INFO] Absolute goal (row 0) -> {args.tcp_abs_topic} xyz={pose[0,:3]} "
                    f"euler_xyz={pose[0,3:6]}",
                    flush=True,
                )
                publish_absolute_row(replayer, replay_mod, pub_abs, row0)
                _publish_gripper_if_any(
                    replayer, float(grip[0]), args.gripper_mode, args.gripper_threshold
                )
                published_abs = 1
                if not args.no_wait_motion:
                    replayer.wait_for_motion_done(args.motion_timeout_s)
                time.sleep(max(0.0, args.step_s))
                _verify_after_step(0)

            delta_start = 1 if (pub_abs is not None and n) else 0
            for i in range(delta_start, n):
                act6 = deltas6[i]
                if np.allclose(act6, 0.0, atol=1e-12):
                    continue
                act = np.concatenate([act6, np.array([grip[i]], dtype=np.float64)])
                if args.verbose:
                    print(
                        f"[euler step {i}] dxyz={act[:3]} deuler={act[3:6]} grip_abs={act[6]}",
                        flush=True,
                    )
                replayer.publish_action(
                    act,
                    scale_xyz=args.scale_xyz,
                    scale_rot=args.scale_rot,
                    max_xyz=args.max_xyz_step,
                    max_rot=args.max_rot_step,
                    gripper_mode=args.gripper_mode,
                    gripper_threshold=args.gripper_threshold,
                )
                published_delta += 1
                if not args.no_wait_motion:
                    replayer.wait_for_motion_done(args.motion_timeout_s)
                time.sleep(max(0.0, args.step_s))
                _verify_after_step(i)

        else:
            # pos_quat
            if pub_abs is not None and n:
                print(
                    f"[INFO] Absolute goal (row 0) -> {args.tcp_abs_topic} "
                    f"xyz={pose[0,:3]} quat={pose[0,3:7]}",
                    flush=True,
                )
                publish_absolute_row_pos_quat(replayer, pub_abs, pose[0])
                _publish_gripper_if_any(
                    replayer, float(grip[0]), args.gripper_mode, args.gripper_threshold
                )
                published_abs = 1
                if not args.no_wait_motion:
                    replayer.wait_for_motion_done(args.motion_timeout_s)
                time.sleep(max(0.0, args.step_s))
                _verify_after_step(0)

            for i in range(1, n):
                dxyz = pose[i, :3] - pose[i - 1, :3]
                qd = relative_quat_delta_tool_frame(pose[i - 1, 3:7], pose[i, 3:7])
                qn = qd / (np.linalg.norm(qd) + 1e-12)
                rv_norm = float(np.linalg.norm(_np_mat_to_rotvec(_np_quat_to_mat(qn))))
                if np.linalg.norm(dxyz) < 1e-12 and rv_norm < 1e-9:
                    continue
                if args.verbose:
                    print(
                        f"[pos_quat step {i-1}→{i}] dxyz={dxyz} q_delta={qd} grip_abs={grip[i]}",
                        flush=True,
                    )
                publish_tcp_delta_xyz_quat(
                    replayer,
                    dxyz,
                    qd,
                    scale_xyz=args.scale_xyz,
                    scale_rot=args.scale_rot,
                    max_xyz=args.max_xyz_step,
                    max_rot=args.max_rot_step,
                )
                _publish_gripper_if_any(
                    replayer, float(grip[i]), args.gripper_mode, args.gripper_threshold
                )
                published_delta += 1
                if not args.no_wait_motion:
                    replayer.wait_for_motion_done(args.motion_timeout_s)
                time.sleep(max(0.0, args.step_s))
                _verify_after_step(i)

        print(
            f"[INFO] Published absolute steps={published_abs}, delta steps={published_delta}.",
            flush=True,
        )
        if verifier is not None:
            print(f"[VERIFY] {verifier.summary()}", flush=True)
            if args.verify_report is not None:
                verifier.write_report(args.verify_report)
                print(f"[VERIFY] Wrote {args.verify_report}", flush=True)
    finally:
        replayer.close()


if __name__ == "__main__":
    main()
