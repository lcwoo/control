#!/usr/bin/env python3
"""Query an OpenVLA-OFT /act server with one local image or recorded pkl frame."""

import argparse
import base64
import json
import pickle
from pathlib import Path

import numpy as np
import requests
from PIL import Image


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return {
            "__numpy__": base64.b64encode(arr.tobytes()).decode("ascii"),
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _load_rgb(args) -> np.ndarray:
    if args.pkl:
        with args.pkl.open("rb") as f:
            frame = pickle.load(f)
        if args.image_key not in frame:
            raise SystemExit(f"{args.pkl} has no image key '{args.image_key}'. Keys: {sorted(frame.keys())}")
        image = frame[args.image_key]
    elif args.image:
        image = np.asarray(Image.open(args.image).convert("RGB"))
    else:
        raise SystemExit("Provide either --pkl or --image.")

    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise SystemExit(f"Expected RGB image with shape (H, W, 3), got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8777/act")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--pkl", type=Path, help="Recorded frame pkl containing an RGB image array.")
    parser.add_argument("--image", type=Path, help="Standalone RGB image file.")
    parser.add_argument("--image-key", default="front_center_rgb")
    parser.add_argument("--state-dim", type=int, default=7)
    args = parser.parse_args()

    image = _load_rgb(args)
    observation = {
        "instruction": args.instruction,
        "task_description": args.instruction,
        "full_image": image,
        # The provided checkpoint appears to be single-image/no-proprio, but
        # keeping this field makes the payload compatible with proprio configs.
        "state": np.zeros(args.state_dim, dtype=np.float32),
    }
    payload = {"encoded": json.dumps(_to_jsonable(observation))}
    response = requests.post(args.server, json=payload, timeout=120)
    print(response.text)
    response.raise_for_status()


if __name__ == "__main__":
    main()
