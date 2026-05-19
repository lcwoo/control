#!/usr/bin/env python3
"""Apply a fixed colored smudge/noise overlay to an mp4."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


PRESETS = {
    "bright": {
        "rgb": (255, 255, 255),
        "alpha": 0.90,
        "mix": 0.95,
        "grain_sigma": 10.0,
    },
    "dark": {
        "rgb": (0, 0, 0),
        "alpha": 0.88,
        "mix": 1.00,
        "grain_sigma": 7.0,
    },
    "orange": {
        "rgb": (255, 120, 0),
        "alpha": 0.88,
        "mix": 0.92,
        "grain_sigma": 9.0,
    },
}


def generate_smudge_mask(
    h: int,
    w: int,
    *,
    n_patches: int = 5,
    seed: int = 12345,
) -> np.ndarray:
    """Generate a static smooth blob mask in the range [0, 1]."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_patches):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        axes_x = int(rng.integers(max(1, w // 10), max(2, w // 3)))
        axes_y = int(rng.integers(max(1, h // 10), max(2, h // 3)))
        angle = float(rng.uniform(0, 360))
        intensity = float(rng.uniform(0.35, 1.0))
        cv2.ellipse(mask, (cx, cy), (axes_x, axes_y), angle, 0, 360, intensity, -1)

    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(w, h) * 0.08)
    if mask.max() > 0:
        mask /= mask.max()
    return mask


def parse_rgb(text: str) -> tuple[int, int, int]:
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Use RGB as 'R,G,B', for example '255,120,0'.")
    try:
        rgb = tuple(int(p.strip()) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("RGB values must be integers.") from exc
    if any(v < 0 or v > 255 for v in rgb):
        raise argparse.ArgumentTypeError("RGB values must be in the 0-255 range.")
    return rgb  # type: ignore[return-value]


def colored_smudge_frame(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    rgb: tuple[int, int, int],
    alpha: float,
    mix: float,
    grain_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    frame = frame_bgr.astype(np.float32)
    h, w = frame.shape[:2]
    ksize = max(15, int(min(h, w) * 0.06) | 1)
    blurred = cv2.GaussianBlur(frame, (ksize, ksize), 0)

    bgr = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)
    color_layer = np.broadcast_to(bgr, frame.shape).astype(np.float32)
    colored = blurred * (1.0 - mix) + color_layer * mix

    if grain_sigma > 0:
        grain = rng.normal(0.0, grain_sigma, size=frame.shape).astype(np.float32)
        colored = colored + grain

    alpha_map = (mask * alpha)[:, :, np.newaxis].astype(np.float32)
    out = frame * (1.0 - alpha_map) + colored * alpha_map
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="orange")
    parser.add_argument("--rgb", type=parse_rgb, default=None, help="Override preset color as R,G,B.")
    parser.add_argument("--alpha", type=float, default=None, help="Smudge opacity, usually 0.0-1.0.")
    parser.add_argument("--mix", type=float, default=None, help="How strongly to mix toward the color.")
    parser.add_argument("--grain-sigma", type=float, default=None, help="Per-frame color grain strength.")
    parser.add_argument("--n-patches", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    rgb = args.rgb if args.rgb is not None else preset["rgb"]
    alpha = float(args.alpha if args.alpha is not None else preset["alpha"])
    mix = float(args.mix if args.mix is not None else preset["mix"])
    grain_sigma = float(args.grain_sigma if args.grain_sigma is not None else preset["grain_sigma"])

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask = generate_smudge_mask(height, width, n_patches=args.n_patches, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {args.output}")

    rng = np.random.default_rng(args.seed + 1)
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(
                colored_smudge_frame(
                    frame,
                    mask,
                    rgb=rgb,
                    alpha=alpha,
                    mix=mix,
                    grain_sigma=grain_sigma,
                    rng=rng,
                )
            )
            frames += 1
    finally:
        cap.release()
        writer.release()

    print(
        f"wrote {args.output} frames={frames} fps={fps:.3f} "
        f"preset={args.preset} rgb={rgb} alpha={alpha} mix={mix} grain_sigma={grain_sigma}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
