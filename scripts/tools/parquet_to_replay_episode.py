#!/usr/bin/env python3
"""Convert a LeRobot-style parquet episode into replay_episode pkl frames."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def _import_pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "pyarrow is required to read parquet. Run this converter with a Python "
            "environment that has pyarrow installed, for example: python3 ..."
        ) from exc
    return pq


def _as_array(value, dtype=np.float64):
    return np.asarray(value, dtype=dtype).reshape(-1)


def _timestamp_to_name(timestamp: float) -> str:
    sec = int(timestamp)
    nsec = int(round((float(timestamp) - sec) * 1_000_000_000))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    return f"{sec}.{nsec:09d}.pkl"


def convert(parquet_path: Path, output_dir: Path, overwrite: bool) -> int:
    pq = _import_pyarrow_parquet()
    table = pq.ParquetFile(parquet_path).read()

    required = {"action", "observation.state"}
    missing = sorted(required.difference(table.column_names))
    if missing:
        raise SystemExit(f"{parquet_path} is missing required columns: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("*.pkl"))
    if existing and not overwrite:
        raise SystemExit(f"{output_dir} already has {len(existing)} pkl files. Use --overwrite.")
    if overwrite:
        for p in existing:
            p.unlink()

    timestamps = (
        table["timestamp"].to_pylist()
        if "timestamp" in table.column_names
        else [i / 15.0 for i in range(table.num_rows)]
    )
    actions = table["action"].to_pylist()
    states = table["observation.state"].to_pylist()
    velocities = (
        table["observation.velocity"].to_pylist()
        if "observation.velocity" in table.column_names
        else [np.zeros_like(_as_array(states[0])).tolist() for _ in range(table.num_rows)]
    )
    ee_pos_quats = (
        table["observation.ee_pos_quat"].to_pylist()
        if "observation.ee_pos_quat" in table.column_names
        else [np.zeros(7, dtype=np.float64).tolist() for _ in range(table.num_rows)]
    )
    grippers = (
        table["observation.gripper_position"].to_pylist()
        if "observation.gripper_position" in table.column_names
        else [None for _ in range(table.num_rows)]
    )

    for i in range(table.num_rows):
        state = _as_array(states[i])
        action = _as_array(actions[i])
        gripper = grippers[i]
        if gripper is None:
            gripper_arr = np.asarray([state[6] if state.size >= 7 else action[6]], dtype=np.float64)
        else:
            gripper_arr = np.asarray([float(gripper)], dtype=np.float64)

        frame = {
            "joint_positions": state,
            "joint_velocities": _as_array(velocities[i]),
            "ee_pos_quat": _as_array(ee_pos_quats[i]),
            "gripper_position": gripper_arr,
            "control": action,
        }
        name = _timestamp_to_name(float(timestamps[i]))
        with (output_dir / name).open("wb") as f:
            pickle.dump(frame, f)

    return table.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Input parquet episode.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for replay pkl frames.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing *.pkl files in output-dir.")
    args = parser.parse_args()

    count = convert(args.parquet, args.output_dir, args.overwrite)
    print(f"Wrote {count} replay frames to {args.output_dir}")


if __name__ == "__main__":
    main()
