#!/usr/bin/env python3
"""Apply global lighting/color changes to an mp4."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


PRESETS = {
    "bright": {
        "exposure_ev": 0.65,
        "gamma": 0.92,
        "contrast": 0.96,
        "saturation": 0.98,
        "rgb_gain": (1.03, 1.03, 1.02),
        "lift": 0.035,
    },
    "dark": {
        "exposure_ev": -1.05,
        "gamma": 1.08,
        "contrast": 0.98,
        "saturation": 0.92,
        "rgb_gain": (0.96, 0.98, 1.00),
        "lift": -0.015,
    },
    "orange": {
        "exposure_ev": 0.18,
        "gamma": 0.97,
        "contrast": 0.98,
        "saturation": 1.06,
        "rgb_gain": (1.24, 1.06, 0.78),
        "lift": 0.010,
    },
}


def apply_lighting(
    frame_bgr: np.ndarray,
    *,
    exposure_ev: float,
    gamma: float,
    contrast: float,
    saturation: float,
    rgb_gain: tuple[float, float, float],
    lift: float,
) -> np.ndarray:
    """Apply whole-frame exposure, white-balance, contrast, saturation, and gamma."""
    image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    image *= 2.0**exposure_ev
    image *= np.array(rgb_gain, dtype=np.float32).reshape(1, 1, 3)
    image += lift

    image = (image - 0.5) * contrast + 0.5
    luma = (
        image[:, :, 0:1] * 0.2126
        + image[:, :, 1:2] * 0.7152
        + image[:, :, 2:3] * 0.0722
    )
    image = luma + (image - luma) * saturation

    image = np.clip(image, 0.0, 1.0)
    image = image ** gamma
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--exposure-ev", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--contrast", type=float, default=None)
    parser.add_argument("--saturation", type=float, default=None)
    parser.add_argument("--rgb-gain", default=None, help="Override RGB gain as R,G,B floats.")
    parser.add_argument("--lift", type=float, default=None)
    args = parser.parse_args()

    settings = dict(PRESETS[args.preset])
    for key in ("exposure_ev", "gamma", "contrast", "saturation", "lift"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.rgb_gain is not None:
        parts = tuple(float(part.strip()) for part in args.rgb_gain.split(","))
        if len(parts) != 3:
            raise ValueError("--rgb-gain must be three comma-separated floats, e.g. 1.2,1.05,0.8")
        settings["rgb_gain"] = parts

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {args.output}")

    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(apply_lighting(frame, **settings))
            frames += 1
    finally:
        cap.release()
        writer.release()

    print(f"wrote {args.output} frames={frames} fps={fps:.3f} preset={args.preset} settings={settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
