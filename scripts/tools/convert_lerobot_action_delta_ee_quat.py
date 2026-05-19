#!/usr/bin/env python3
"""Rewrite LeRobot parquet ``action`` as delta EE pose (option B, 7D).

Layout per row: ``[dx, dy, dz, q_delta_x, q_delta_y, q_delta_z, gripper]``

Indexing (LeRobot-style): ``eef_pose[t] + action[t] ≈ eef_pose[t+1]`` for ``t < N-1``.

- Translation delta in base frame: ``pos[t+1] - pos[t]``.
- Rotation delta in tool frame: ``q_delta = q_t^{-1} * q_{t+1}`` (xyzw).
- Stores only the xyz components of ``q_delta``; ``qw >= 0`` is assumed at replay.
- Gripper is absolute at the **target** frame ``t+1`` (not differenced).
- Last row ``t = N-1``: zero motion, identity rotation, gripper at final frame.

Source columns: ``observation.ee_pos_quat``, ``observation.gripper_position`` (fallback:
last component of existing ``action``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ACTION_LAYOUT = (
    "delta_ee_pose_quat: ee[t]+action[t]->ee[t+1]; "
    "dxyz(3)+q_delta_xyz(3)+gripper_target(1), qw>=0 implied"
)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = (float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3]))
    x2, y2, z2, w2 = (float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3]))
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out = np.array([x, y, z, w], dtype=np.float64)
    return out / (np.linalg.norm(out) + 1e-12)


def _quat_inv_unit(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    qc = np.array([-x, -y, -z, w], dtype=np.float64)
    return qc / (np.linalg.norm(qc) + 1e-12)


def relative_quat_delta_tool_frame(q_prev: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    qp = np.asarray(q_prev, dtype=np.float64).reshape(4)
    qc = np.asarray(q_curr, dtype=np.float64).reshape(4)
    qp = qp / (np.linalg.norm(qp) + 1e-12)
    qc = qc / (np.linalg.norm(qc) + 1e-12)
    return _quat_multiply(_quat_inv_unit(qp), qc)


def delta_row_b(dxyz: np.ndarray, q_delta_xyzw: np.ndarray, gripper: float) -> np.ndarray:
    q = np.asarray(q_delta_xyzw, dtype=np.float64).reshape(4)
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[3] < 0.0:
        q = -q
    return np.array(
        [
            float(dxyz[0]),
            float(dxyz[1]),
            float(dxyz[2]),
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(gripper),
        ],
        dtype=np.float32,
    )


def poses_to_delta_actions_b(
    ee_pos_quat: np.ndarray, gripper: np.ndarray
) -> np.ndarray:
    """``ee_pos_quat`` (N,7) xyz+quat, ``gripper`` (N,) -> actions (N,7).

    ``action[t]`` is the delta from ``ee[t]`` to ``ee[t+1]`` (``t < N-1``).
    """
    n = len(ee_pos_quat)
    out = np.zeros((n, 7), dtype=np.float32)
    identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for t in range(n - 1):
        dxyz = ee_pos_quat[t + 1, :3] - ee_pos_quat[t, :3]
        qd = relative_quat_delta_tool_frame(ee_pos_quat[t, 3:7], ee_pos_quat[t + 1, 3:7])
        out[t] = delta_row_b(dxyz, qd, float(gripper[t + 1]))
    if n > 0:
        out[n - 1] = delta_row_b(np.zeros(3), identity, float(gripper[n - 1]))
    return out


def _import_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("Install pyarrow: pip install pyarrow") from exc
    return pa, pq


def convert_parquet(path: Path, *, dry_run: bool) -> int:
    pa, pq = _import_pyarrow()
    table = pq.read_table(path)
    names = table.column_names
    if "observation.ee_pos_quat" not in names:
        raise SystemExit(f"{path}: missing observation.ee_pos_quat")
    ee = np.asarray(table["observation.ee_pos_quat"].to_pylist(), dtype=np.float64)
    if ee.ndim != 2 or ee.shape[1] != 7:
        raise SystemExit(f"{path}: expected observation.ee_pos_quat (N, 7), got {ee.shape}")

    if "observation.gripper_position" in names:
        grip = np.asarray(table["observation.gripper_position"].to_pylist(), dtype=np.float64).reshape(
            -1
        )
    elif "action" in names:
        old = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        grip = old[:, 6]
    else:
        raise SystemExit(f"{path}: need observation.gripper_position or action gripper slot")

    actions = poses_to_delta_actions_b(ee, grip)
    if dry_run:
        return len(actions)

    col = pa.array(actions.tolist(), type=pa.list_(pa.float32()))
    idx = names.index("action")
    table = table.set_column(idx, "action", col)
    pq.write_table(table, path)
    return len(actions)


def update_info_json(dataset_root: Path, *, dry_run: bool) -> None:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        return
    data = json.loads(info_path.read_text(encoding="utf-8"))
    conv = data.setdefault("conversion", {})
    conv["action_layout"] = ACTION_LAYOUT
    conv["action_delta_frame"] = (
        "ee[t]+action[t]->ee[t+1]; translation: base; rotation: tool (q_t^-1 * q_{t+1})"
    )
    if not dry_run:
        info_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def iter_data_parquets(root: Path):
    for p in sorted(root.rglob("data/**/*.parquet")):
        if p.is_file():
            yield p


def discover_dataset_roots(path: Path) -> list[Path]:
    """One LeRobot root, or a parent directory containing several (e.g. ``tmp/``)."""
    path = path.resolve()
    if (path / "meta" / "info.json").is_file() and (path / "data").is_dir():
        return [path]
    children = sorted(
        p for p in path.iterdir() if p.is_dir() and (p / "meta" / "info.json").is_file()
    )
    if children:
        return children
    return [path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots",
        nargs="+",
        type=Path,
        help="LeRobot dataset root(s), or a parent folder of several datasets.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Count files only; do not write.")
    args = parser.parse_args()

    total_files = 0
    total_rows = 0
    for arg_root in args.roots:
        for root in discover_dataset_roots(arg_root):
            if not root.is_dir():
                raise SystemExit(f"Not a directory: {root}")
            files = list(iter_data_parquets(root))
            if not files:
                print(f"[WARN] No data parquet under {root}", flush=True)
                continue
            print(f"{root}: {len(files)} parquet file(s)", flush=True)
            for path in files:
                n = convert_parquet(path, dry_run=args.dry_run)
                total_files += 1
                total_rows += n
            update_info_json(root, dry_run=args.dry_run)

    verb = "Would convert" if args.dry_run else "Converted"
    print(f"{verb} {total_files} file(s), {total_rows} row(s).", flush=True)


if __name__ == "__main__":
    main()
