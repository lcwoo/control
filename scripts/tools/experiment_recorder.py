"""Lightweight experiment recorder: collects RGB frames into mp4 + metadata json.

Usage as a context manager::

    metadata = {"instruction": "...", "camera": "front_left15", ...}
    with ExperimentRecorder("/path/to/output", metadata, fps=10) as rec:
        for frame in frames:
            rec.add_frame(frame)
    # mp4 + json saved automatically on exit
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class ExperimentRecorder:
    """Records RGB frames to mp4 and saves run metadata as json.

    Files are named ``{prefix}_{NNNN}.mp4 / .json`` with auto-incrementing index.
    The output directory is created automatically if it does not exist.
    """

    def __init__(
        self,
        output_dir: str | Path,
        metadata: dict[str, Any] | None = None,
        fps: float = 10.0,
        codec: str = "mp4v",
        prefix: str = "exp",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.codec = codec
        self.prefix = prefix
        self.metadata: dict[str, Any] = dict(metadata or {})

        self.run_id = self._next_run_id()
        self.metadata["run_id"] = self.run_id
        self.metadata["timestamp"] = datetime.now(timezone.utc).isoformat()

        self._mp4_path = self.output_dir / f"{prefix}_{self.run_id:04d}.mp4"
        self._json_path = self.output_dir / f"{prefix}_{self.run_id:04d}.json"

        self._writer = None  # lazily created on first frame
        self._frame_count = 0
        self._t_start = time.time()
        self._t_end: float | None = None
        self._finalized = False

        print(
            f"[Recorder] run_id={self.run_id} "
            f"output={self._mp4_path}  fps={self.fps}",
            flush=True,
        )

    # ------------------------------------------------------------------

    def _next_run_id(self) -> int:
        """Scan existing files and return the next available run index (1-based)."""
        max_id = 0
        for p in self.output_dir.glob(f"{self.prefix}_*.mp4"):
            try:
                idx = int(p.stem.rsplit("_", 1)[-1])
                max_id = max(max_id, idx)
            except ValueError:
                continue
        for p in self.output_dir.glob(f"{self.prefix}_*.json"):
            try:
                idx = int(p.stem.rsplit("_", 1)[-1])
                max_id = max(max_id, idx)
            except ValueError:
                continue
        return max_id + 1

    # ------------------------------------------------------------------

    def add_frame(self, rgb: np.ndarray) -> None:
        """Append one RGB (H, W, 3) uint8 frame."""
        import cv2

        if self._finalized:
            return

        frame = np.asarray(rgb, dtype=np.uint8)
        if self._writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self._writer = cv2.VideoWriter(
                str(self._mp4_path), fourcc, self.fps, (w, h)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter: {self._mp4_path}")

        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self._frame_count += 1

    # ------------------------------------------------------------------

    def finalize(self) -> None:
        """Flush video, write metadata json.  Safe to call multiple times."""
        if self._finalized:
            return
        self._finalized = True
        self._t_end = time.time()

        if self._writer is not None:
            self._writer.release()
            self._writer = None

        if self._frame_count == 0:
            print("[Recorder] No frames recorded — skipping file write.", flush=True)
            self._mp4_path.unlink(missing_ok=True)
            return

        duration = round(self._t_end - self._t_start, 3)
        self.metadata.update(
            {
                "frame_count": self._frame_count,
                "fps": self.fps,
                "duration_s": duration,
                "mp4_file": self._mp4_path.name,
            },
        )

        with open(self._json_path, "w") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

        print(
            f"[Recorder] Saved run {self.run_id}: "
            f"{self._mp4_path.name} ({self._frame_count} frames, {duration:.1f}s) "
            f"+ {self._json_path.name}",
            flush=True,
        )

    # ------------------------------------------------------------------

    def __enter__(self) -> "ExperimentRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self.finalize()
        except Exception as e:
            print(f"[Recorder] Error during finalize: {e}", flush=True)
