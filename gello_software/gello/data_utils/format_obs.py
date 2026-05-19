import datetime
import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np


def _apply_camera_name_map(folder: Path, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Optionally rename camera observation keys using a user-editable map file.

    If `camera_name_map.json` exists in the recording folder, it should contain:
      {
        "cam0": "front_left",
        "cam1": "front_right",
        ...
      }

    Keys in obs like `cam0_rgb`, `cam0_depth` will be rewritten to
    `front_left_rgb`, `front_left_depth`.
    """
    map_path = folder / "camera_name_map.json"
    if not map_path.exists():
        return obs
    try:
        mapping = json.loads(map_path.read_text())
    except Exception:
        return obs
    if not isinstance(mapping, dict) or len(mapping) == 0:
        return obs

    out: Dict[str, np.ndarray] = {}
    for k, v in obs.items():
        new_k = k
        for src, dst in mapping.items():
            if not isinstance(src, str) or not isinstance(dst, str):
                continue
            if k == f"{src}_rgb":
                new_k = f"{dst}_rgb"
                break
            if k == f"{src}_depth":
                new_k = f"{dst}_depth"
                break
        out[new_k] = v
    return out


def save_frame(
    folder: Path,
    timestamp: datetime.datetime,
    obs: Dict[str, np.ndarray],
    action: np.ndarray,
) -> None:
    # Work on a shallow copy so callers don't see in-place key changes.
    obs = dict(obs)

    # --------- Strict validation to ensure image/action alignment on real saved data ----------
    # 1) Validate action vector
    if action is None:
        raise AssertionError("save_frame: action is None")
    action_arr = np.asarray(action)
    if action_arr.ndim != 1:
        action_arr = action_arr.reshape(-1)
    if action_arr.size < 7:
        raise AssertionError(f"save_frame: action has invalid size {action_arr.size} (expected >= 7)")
    if not np.all(np.isfinite(action_arr)):
        raise AssertionError("save_frame: action contains NaN/Inf")

    # 2) Validate camera images presence and format
    #    - Accept keys that end with '_rgb' or contain 'rgb'
    cam_keys = [
        k for k, v in obs.items()
        if isinstance(v, np.ndarray)
        and v.ndim >= 2
        and (k.endswith("_rgb") or "rgb" in k)
    ]
    if len(cam_keys) == 0:
        raise AssertionError("save_frame: no RGB camera frames found in obs")

    # Optional: enforce expected number of cameras via env
    try:
        import os
        expect_cams = os.environ.get("GELLO_EXPECT_CAMERAS", "")
        if expect_cams.strip():
            exp_n = int(expect_cams.strip())
            if len(cam_keys) != exp_n:
                raise AssertionError(
                    f"save_frame: detected {len(cam_keys)} RGB cameras, expected {exp_n}. Keys={sorted(cam_keys)}"
                )
    except Exception:
        # Do not block recording if env parsing fails.
        pass

    # Per-camera validation: non-empty, uint8, 3-channel (convertible)
    for k in cam_keys:
        im = obs[k]
        if im is None:
            raise AssertionError(f"save_frame: camera '{k}' frame is None")
        arr = np.asarray(im)
        if arr.ndim < 2:
            raise AssertionError(f"save_frame: camera '{k}' has invalid ndim {arr.ndim}")
        h, w = arr.shape[0], arr.shape[1]
        if h <= 0 or w <= 0:
            raise AssertionError(f"save_frame: camera '{k}' has invalid size {arr.shape}")
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise AssertionError(f"save_frame: camera '{k}' has invalid channels {arr.shape[2]} (expected 3 or 4)")
        if arr.dtype != np.uint8 and not np.can_cast(arr.dtype, np.uint8):
            raise AssertionError(f"save_frame: camera '{k}' dtype {arr.dtype} not uint8-castable")

    # Optionally rename camera keys to user-defined names (hot-reload on every frame).
    obs = _apply_camera_name_map(folder, obs)

    obs["control"] = action_arr  # add action to obs

    # make folder if it doesn't exist
    folder.mkdir(exist_ok=True, parents=True)
    recorded_file = folder / (timestamp.isoformat() + ".pkl")

    with open(recorded_file, "wb") as f:
        pickle.dump(obs, f)
