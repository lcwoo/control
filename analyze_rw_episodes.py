#!/usr/bin/env python3
import argparse
import os
import re
import sys
import json
import pickle
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any

import numpy as np


def parse_ts_from_stem(stem: str) -> Optional[datetime]:
	"""
	Parse timestamp from filename stem.
	Supports ISO-8601 and 'sec.nsec'. Returns UTC-aware datetime or None.
	"""
	# ISO-8601
	try:
		dt = datetime.fromisoformat(stem)
		if dt.tzinfo is None:
			dt = dt.replace(tzinfo=timezone.utc)
		else:
			dt = dt.astimezone(timezone.utc)
		return dt
	except Exception:
		pass
	# 'sec.nsec'
	try:
		sec, nsec = stem.split(".")
		# avoid float precision issues by constructing microseconds directly
		base = datetime.fromtimestamp(int(sec), tz=timezone.utc)
		micro = int(nsec[:6].ljust(6, "0"))
		return base.replace(microsecond=micro)
	except Exception:
		return None


def detect_cam_keys(sample: Dict[str, Any]) -> List[str]:
	"""
	Heuristically detect RGB camera keys from a sample frame dictionary.
	Preference: *_rgb, contains 'rgb', *_color, contains 'color' with shape (H,W,3|4)
	Fallback: any np.ndarray with ndim==3 and last dim==3.
	"""
	keys: List[str] = []
	for k, v in sample.items():
		if isinstance(v, np.ndarray):
			if v.ndim == 3 and v.shape[2] in (3, 4):
				name = str(k)
				if name.endswith("_rgb") or ("rgb" in name) or name.endswith("_color") or ("color" in name):
					keys.append(name)
	if not keys:
		for k, v in sample.items():
			if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[2] == 3:
				keys.append(str(k))
	return sorted(set(keys))


def analyze_episode(ep: Path) -> Dict[str, Any]:
	"""
	Analyze a single episode directory for action-image synchronization and timing stats.
	"""
	pkls = sorted(ep.glob("*.pkl"))
	n = len(pkls)
	if n == 0:
		return {
			"frames": 0,
			"fps_est": 0.0,
			"duration_s": 0.0,
			"missing_control_frames": 0,
			"missing_image_frames": 0,
			"frames_both_present": 0,
			"frames_only_control": 0,
			"frames_only_image": 0,
			"frames_mismatch": 0,
			"cam_keys": [],
			"img_shapes_seen": [],
			"gap_stats": {},
		}

	timestamps: List[datetime] = []
	missing_ctrl = 0
	missing_img = 0
	frames_both = 0
	frames_only_ctrl = 0
	frames_only_img = 0
	frames_mismatch = 0
	cam_keys: Optional[List[str]] = None
	img_shapes: List[Tuple[str, Tuple[int, ...]]] = []
	seen_shapes: set = set()

	for p in pkls:
		t = parse_ts_from_stem(p.stem)
		if t is not None:
			timestamps.append(t)
		try:
			with open(p, "rb") as f:
				d = pickle.load(f)
		except Exception:
			# corrupted frame counts as missing both
			missing_ctrl += 1
			missing_img += 1
			frames_mismatch += 1
			continue

		action = d.get("control", None)
		if action is None:
			missing_ctrl += 1

		if cam_keys is None:
			cam_keys = detect_cam_keys(d)

		ok_img = bool(cam_keys)
		if ok_img:
			for k in cam_keys:
				v = d.get(k, None)
				if v is None:
					ok_img = False
					break
				shape = getattr(v, "shape", None)
				if shape is not None:
					key_shape = (k, tuple(shape))
					if key_shape not in seen_shapes:
						seen_shapes.add(key_shape)
						img_shapes.append(key_shape)

		if not ok_img:
			missing_img += 1

		# concurrency breakdown
		if (action is not None) and ok_img:
			frames_both += 1
		elif (action is not None) and (not ok_img):
			frames_only_ctrl += 1
			frames_mismatch += 1
		elif (action is None) and ok_img:
			frames_only_img += 1
			frames_mismatch += 1
		else:
			# both missing: already counted in missing_* counters
			pass

	fps = 0.0
	duration = 0.0
	gap_stats: Dict[str, float] = {}
	if len(timestamps) >= 2:
		timestamps.sort()
		duration = (timestamps[-1] - timestamps[0]).total_seconds()
		deltas = np.diff([t.timestamp() for t in timestamps])
		if duration > 0:
			fps = (len(timestamps) - 1) / duration
		if len(deltas) > 0:
			gap_stats = {
				"dt_mean_s": float(np.mean(deltas)),
				"dt_std_s": float(np.std(deltas)),
				"dt_p95_s": float(np.percentile(deltas, 95)),
				"dt_max_s": float(np.max(deltas)),
			}

	return {
		"frames": n,
		"fps_est": fps,
		"duration_s": duration,
		"missing_control_frames": missing_ctrl,
		"missing_image_frames": missing_img,
		"frames_both_present": frames_both,
		"frames_only_control": frames_only_ctrl,
		"frames_only_image": frames_only_img,
		"frames_mismatch": frames_mismatch,
		"cam_keys": cam_keys or [],
		"img_shapes_seen": img_shapes,
		"gap_stats": gap_stats,
	}


def analyze_tasks(base: Path, exclude: set) -> Dict[str, Any]:
	"""
	Analyze all tasks (subdirectories) under base, aggregating episode stats.
	"""
	summary: Dict[str, Any] = {}
	task_dirs = [d for d in base.iterdir() if d.is_dir() and d.name not in exclude]
	for task_dir in sorted(task_dirs, key=lambda p: p.name):
		task = task_dir.name
		episodes = [p for p in task_dir.iterdir() if p.is_dir() and re.match(r"episode_\d+$", p.name)]
		episodes.sort(key=lambda p: p.name)
		task_res: List[Tuple[str, Dict[str, Any]]] = []
		for ep in episodes:
			r = analyze_episode(ep)
			task_res.append((ep.name, r))
		if not task_res:
			continue

		fps_vals = [r["fps_est"] for _, r in task_res if r.get("frames", 0) >= 2 and r["fps_est"] > 0]
		miss_ctrl_eps = sum(1 for _, r in task_res if r.get("missing_control_frames", 0) > 0)
		miss_img_eps = sum(1 for _, r in task_res if r.get("missing_image_frames", 0) > 0)
		mismatch_eps = sum(1 for _, r in task_res if r.get("frames_mismatch", 0) > 0)

		example_cam_keys = next((r["cam_keys"] for _, r in task_res if r.get("cam_keys")), [])
		summary[task] = {
			"episodes": len(task_res),
			"fps_min": float(np.min(fps_vals)) if fps_vals else 0.0,
			"fps_median": float(np.median(fps_vals)) if fps_vals else 0.0,
			"fps_max": float(np.max(fps_vals)) if fps_vals else 0.0,
			"episodes_with_missing_control": int(miss_ctrl_eps),
			"episodes_with_missing_image": int(miss_img_eps),
			"episodes_with_mismatch": int(mismatch_eps),
			"example_cam_keys": example_cam_keys,
		}
	return summary


def print_human_readable(summary: Dict[str, Any]) -> None:
	for task, info in summary.items():
		print(f"=== {task} ===")
		print(f"episodes: {info['episodes']}")
		print(f"fps (min/med/max): {info['fps_min']:.2f} / {info['fps_median']:.2f} / {info['fps_max']:.2f}")
		print(f"episodes with missing control: {info['episodes_with_missing_control']}")
		print(f"episodes with missing image  : {info['episodes_with_missing_image']}")
		if "episodes_with_mismatch" in info:
			print(f"episodes with mismatch      : {info['episodes_with_mismatch']}")
		print(f"example cams: {info['example_cam_keys']}")


def main(argv: Optional[List[str]] = None) -> int:
	parser = argparse.ArgumentParser(description="Analyze action-image sync and timing across episodes.")
	parser.add_argument(
		"--base",
		type=Path,
		default=Path("/media/bi/DATA/rw"),
		help="Base directory containing task subdirectories (default: /media/bi/DATA/rw)",
	)
	parser.add_argument(
		"--exclude",
		type=str,
		default="trash",
		help="Comma-separated list of task directories to exclude (default: trash)",
	)
	parser.add_argument(
		"--json-out",
		type=Path,
		default=None,
		help="Optional path to write JSON summary",
	)
	args = parser.parse_args(argv)

	base: Path = args.base
	if not base.exists():
		print(f"[ERROR] Base not found: {base}", file=sys.stderr)
		return 1

	exclude = set([x for x in args.exclude.split(",") if x])
	summary = analyze_tasks(base, exclude)
	print_human_readable(summary)
	if args.json_out is not None:
		try:
			args.json_out.parent.mkdir(parents=True, exist_ok=True)
			with open(args.json_out, "w", encoding="utf-8") as f:
				json.dump(summary, f, ensure_ascii=False, indent=2)
		except Exception as e:
			print(f"[WARN] Failed to write JSON to {args.json_out}: {e}", file=sys.stderr)
	return 0


if __name__ == "__main__":
	sys.exit(main())

