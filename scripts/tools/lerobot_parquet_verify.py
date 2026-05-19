#!/usr/bin/env python3
"""Compare live UR5 ROS feedback to LeRobot parquet observation columns during replay."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = np.asarray(q1, dtype=np.float64).reshape(4)
    q2 = np.asarray(q2, dtype=np.float64).reshape(4)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    q2 = q2 / (np.linalg.norm(q2) + 1e-12)
    dot = float(np.clip(abs(np.dot(q1, q2)), -1.0, 1.0))
    return float(2.0 * np.arccos(dot))


@dataclass
class VerifyThresholds:
    joint_rad: float = 0.08
    gripper: float = 0.15
    xyz_m: float = 0.025
    quat_rad: float = 0.12


@dataclass
class StepVerifyResult:
    row: int
    joint_max_err: Optional[float] = None
    gripper_err: Optional[float] = None
    xyz_max_err: Optional[float] = None
    quat_err_rad: Optional[float] = None
    ok_joint: Optional[bool] = None
    ok_ee: Optional[bool] = None
    note: str = ""


class ParquetReplayVerifier:
  """Subscribe to /ur5/joint_state, /ur5/gripper_state, /ur5/tcp_pose and compare to parquet rows."""

  def __init__(
      self,
      node,
      *,
      states: Optional[np.ndarray] = None,
      ee_pos_quats: Optional[np.ndarray] = None,
      thresholds: Optional[VerifyThresholds] = None,
      joint_state_topic: str = "/ur5/joint_state",
      gripper_state_topic: str = "/ur5/gripper_state",
      tcp_pose_topic: str = "/ur5/tcp_pose",
  ):
      from sensor_msgs.msg import JointState
      from geometry_msgs.msg import PoseStamped
      from std_msgs.msg import Float64

      self._JointState = JointState
      self._thresholds = thresholds or VerifyThresholds()
      self.states = None if states is None else np.asarray(states, dtype=np.float64)
      self.ee_pos_quats = None if ee_pos_quats is None else np.asarray(ee_pos_quats, dtype=np.float64)
      self._joints: Optional[np.ndarray] = None
      self._gripper: Optional[float] = None
      self._tcp_xyz: Optional[np.ndarray] = None
      self._tcp_quat: Optional[np.ndarray] = None
      self.results: list[StepVerifyResult] = []

      node.create_subscription(JointState, joint_state_topic, self._on_joint, 10)
      node.create_subscription(Float64, gripper_state_topic, self._on_gripper, 10)
      node.create_subscription(PoseStamped, tcp_pose_topic, self._on_tcp, 10)

  def _on_joint(self, msg):
      if msg.position and len(msg.position) >= 6:
          self._joints = np.array([float(v) for v in msg.position[:6]], dtype=np.float64)

  def _on_gripper(self, msg):
      self._gripper = float(msg.data)

  def _on_tcp(self, msg):
      p = msg.pose.position
      o = msg.pose.orientation
      self._tcp_xyz = np.array([p.x, p.y, p.z], dtype=np.float64)
      self._tcp_quat = np.array([o.x, o.y, o.z, o.w], dtype=np.float64)

  def spin_once(self, replayer, timeout_s: float = 0.2):
      end = __import__("time").time() + max(0.0, timeout_s)
      while __import__("time").time() < end:
          replayer.spin_for(0.05)

  def verify_row(self, row: int, *, spin_s: float = 0.25) -> StepVerifyResult:
      out = StepVerifyResult(row=int(row))
      if spin_s > 0:
          pass  # caller should spin before verify

      if self.states is not None and 0 <= row < len(self.states):
          if self._joints is None:
              out.note = "no /ur5/joint_state yet"
              out.ok_joint = False
          else:
              exp = self.states[row]
              j_err = np.abs(self._joints - exp[:6])
              out.joint_max_err = float(np.max(j_err))
              g_err = None
              if exp.size >= 7:
                  if self._gripper is None:
                      out.note = (out.note + "; no gripper_state").strip("; ")
                      out.ok_joint = False
                  else:
                      g_err = abs(float(self._gripper) - float(exp[6]))
                      out.gripper_err = g_err
              tol = self._thresholds
              ok_g = g_err is None or g_err <= tol.gripper
              out.ok_joint = out.joint_max_err <= tol.joint_rad and ok_g

      if self.ee_pos_quats is not None and 0 <= row < len(self.ee_pos_quats):
          if self._tcp_xyz is None or self._tcp_quat is None:
              out.note = (out.note + "; no /ur5/tcp_pose").strip("; ")
              out.ok_ee = False
          else:
              exp = self.ee_pos_quats[row]
              xyz_err = np.abs(self._tcp_xyz - exp[:3])
              out.xyz_max_err = float(np.max(xyz_err))
              out.quat_err_rad = _quat_angle_rad(self._tcp_quat, exp[3:7])
              tol = self._thresholds
              out.ok_ee = out.xyz_max_err <= tol.xyz_m and out.quat_err_rad <= tol.quat_rad

      self.results.append(out)
      return out

  def format_result(self, r: StepVerifyResult) -> str:
      parts = [f"row={r.row}"]
      if r.joint_max_err is not None:
          parts.append(f"joint_max_err={r.joint_max_err:.4f} rad ({'OK' if r.ok_joint else 'FAIL'})")
      if r.gripper_err is not None:
          parts.append(f"gripper_err={r.gripper_err:.4f}")
      if r.xyz_max_err is not None:
          parts.append(
              f"xyz_max_err={r.xyz_max_err:.4f} m quat_err={r.quat_err_rad:.4f} rad "
              f"({'OK' if r.ok_ee else 'FAIL'})"
          )
      if r.note:
          parts.append(f"note={r.note}")
      return " | ".join(parts)

  def summary(self) -> str:
      if not self.results:
          return "No verification samples."
      n = len(self.results)
      j_ok = sum(1 for r in self.results if r.ok_joint is True)
      j_fail = sum(1 for r in self.results if r.ok_joint is False)
      e_ok = sum(1 for r in self.results if r.ok_ee is True)
      e_fail = sum(1 for r in self.results if r.ok_ee is False)
      j_max = max((r.joint_max_err for r in self.results if r.joint_max_err is not None), default=0.0)
      xyz_max = max((r.xyz_max_err for r in self.results if r.xyz_max_err is not None), default=0.0)
      return (
          f"verify n={n} joint OK={j_ok} FAIL={j_fail} max_joint_err={j_max:.4f} rad | "
          f"ee OK={e_ok} FAIL={e_fail} max_xyz_err={xyz_max:.4f} m"
      )

  def write_report(self, path: Path):
      path.parent.mkdir(parents=True, exist_ok=True)
      with path.open("w", newline="") as f:
          w = csv.writer(f)
          w.writerow(
              [
                  "row",
                  "joint_max_err_rad",
                  "gripper_err",
                  "ok_joint",
                  "xyz_max_err_m",
                  "quat_err_rad",
                  "ok_ee",
                  "note",
              ]
          )
          for r in self.results:
              w.writerow(
                  [
                      r.row,
                      "" if r.joint_max_err is None else f"{r.joint_max_err:.6f}",
                      "" if r.gripper_err is None else f"{r.gripper_err:.6f}",
                      "" if r.ok_joint is None else int(r.ok_joint),
                      "" if r.xyz_max_err is None else f"{r.xyz_max_err:.6f}",
                      "" if r.quat_err_rad is None else f"{r.quat_err_rad:.6f}",
                      "" if r.ok_ee is None else int(r.ok_ee),
                      r.note,
                  ]
              )


def import_verify_module():
    """Load this file via importlib (dataclasses requires sys.modules registration)."""
    import importlib.util
    import sys

    mod_name = "lerobot_parquet_verify"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    path = Path(__file__).resolve()
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_parquet_column(path: Path, column: str, start: int, max_steps: int | None) -> Optional[np.ndarray]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("Install pyarrow to load parquet for verification.") from exc
    table = pq.ParquetFile(path).read()
    if column not in table.column_names:
        return None
    rows = table[column].to_pylist()
    arr = np.asarray(rows, dtype=np.float64)
    if start:
        arr = arr[start:]
    if max_steps is not None and max_steps > 0:
        arr = arr[:max_steps]
    return arr
