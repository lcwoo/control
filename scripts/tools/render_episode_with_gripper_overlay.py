#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Render an episode pkl sequence to mp4 with gripper command overlay.")
    p.add_argument("--episode-dir", required=True, help="Episode directory containing *.pkl frames.")
    p.add_argument("--output", default=None, help="Output mp4 path. Defaults to <episode-dir>/episode_overlay.mp4")
    p.add_argument("--fps", type=float, default=15.0, help="Video FPS.")
    p.add_argument("--cols", type=int, default=4, help="Grid columns.")
    p.add_argument("--cell-width", type=int, default=480, help="Per-camera cell width.")
    p.add_argument("--label-scale", type=float, default=0.8, help="Text scale.")
    return p.parse_args()


def gripper_label(control6: float) -> tuple[str, tuple[int, int, int]]:
    if control6 > 0:
        return "OPEN CMD", (60, 200, 60)
    if control6 < 0:
        return "CLOSE CMD", (40, 80, 220)
    return "IDLE CMD", (180, 180, 180)


def find_rgb_keys(sample: dict) -> list[str]:
    keys = []
    for key, value in sample.items():
        if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[2] == 3 and key.endswith("_rgb"):
            keys.append(str(key))
    return sorted(keys)


def to_bgr(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame[:, :, ::-1])


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == width:
        return frame
    scale = float(width) / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def annotate(frame: np.ndarray, camera_name: str, command_text: str, color: tuple[int, int, int], scale: float) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 70), (0, 0, 0), thickness=-1)
    cv2.putText(out, camera_name, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, command_text, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return out


def build_grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    if not tiles:
        raise ValueError("No tiles to render.")
    tile_h = max(tile.shape[0] for tile in tiles)
    tile_w = max(tile.shape[1] for tile in tiles)
    normalized = []
    for tile in tiles:
        canvas = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        canvas[: tile.shape[0], : tile.shape[1]] = tile
        normalized.append(canvas)

    rows = int(math.ceil(len(normalized) / float(cols)))
    while len(normalized) < rows * cols:
        normalized.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    row_imgs = []
    for row_idx in range(rows):
        row = normalized[row_idx * cols : (row_idx + 1) * cols]
        row_imgs.append(np.concatenate(row, axis=1))
    return np.concatenate(row_imgs, axis=0)


def main():
    args = parse_args()
    episode_dir = Path(args.episode_dir)
    files = sorted(episode_dir.glob("*.pkl"))
    if not files:
        raise SystemExit(f"No pkl files found in {episode_dir}")

    output_path = Path(args.output) if args.output else episode_dir / "episode_overlay.mp4"

    with open(files[0], "rb") as f:
        sample = pickle.load(f)
    rgb_keys = find_rgb_keys(sample)
    if not rgb_keys:
        raise SystemExit("No *_rgb arrays found in episode frames.")

    writer = None
    try:
        for frame_path in files:
            with open(frame_path, "rb") as f:
                data = pickle.load(f)

            ctrl = np.asarray(data.get("control", np.zeros(7, dtype=np.float64))).reshape(-1)
            control6 = float(ctrl[6]) if ctrl.size >= 7 else 0.0
            cmd_text, color = gripper_label(control6)

            tiles = []
            for key in rgb_keys:
                rgb = np.asarray(data[key])
                bgr = to_bgr(rgb)
                bgr = resize_to_width(bgr, int(args.cell_width))
                tiles.append(annotate(bgr, key.replace("_rgb", ""), cmd_text, color, float(args.label_scale)))

            grid = build_grid(tiles, int(args.cols))
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, float(args.fps), (grid.shape[1], grid.shape[0]))
                if not writer.isOpened():
                    raise SystemExit(f"Failed to open video writer for {output_path}")
            writer.write(grid)
    finally:
        if writer is not None:
            writer.release()

    print(output_path)


if __name__ == "__main__":
    main()
