#!/usr/bin/env python3
"""Live RealSense -> Disentangled-VLA /predict -> UR5 execution.

API contract matches ~/scripts/api_client_example.py (multipart POST).
Default: 7D action = absolute EEF pose (xyz + rotvec + gripper) on /ur5/goal_tcp_pose.
Use --action-space joint for legacy absolute joint execution on /ur5/goal_joint.

Example:
    # Terminal A: ur5_bridge already running
    # Terminal B:
    source /opt/ros/jazzy/setup.bash
    cd /home/lcw/ur5_lerobot && source gello_software/.venv/bin/activate
    python3 scripts/tools/query_disentangled_vla_live_realsense.py \\
        --server http://BI-RTX5000:8000/predict \\
        --camera front_left45 \\
        --instruction "Point at the yellow cup." \\
        --rotate-image 180 \\
        --loop --period-s 0.5 \\
        --execute-ros --execute-chunk --chunk-step-s 0.1 \\
        --go-pose-on-start --start-pose observe

    # Optional image jitter (same flags as query_openvla_oft_live_realsense.py):
    python3 scripts/tools/query_disentangled_vla_live_realsense.py \\
        ... \\
        --jitter-noise-sigma 50 --jitter-shift-px 10 \\
        --jitter-smudge 0.9 --jitter-lighting dark
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import requests
from PIL import Image

UR_ROBOT_MODE_NAMES = {
    -1: "NO_CONTROLLER",
    0: "DISCONNECTED",
    1: "CONFIRM_SAFETY",
    2: "BOOTING",
    3: "POWER_OFF",
    4: "POWER_ON",
    5: "IDLE",
    6: "BACKDRIVE",
    7: "RUNNING",
}


def preflight_ur5_rtde(robot_ip: str) -> None:
    """Fail fast when the arm cannot accept RTDE control (e.g. POWER_OFF)."""
    try:
        import rtde_receive
    except ImportError:
        return

    try:
        receiver = rtde_receive.RTDEReceiveInterface(robot_ip)
    except Exception as exc:
        raise SystemExit(
            f"UR5 RTDE 연결 실패 ({robot_ip}): {exc}\n"
            "로봇 IP/네트워크와 External Control 설정을 확인하세요."
        ) from exc

    robot_mode = int(receiver.getRobotMode())
    mode_label = UR_ROBOT_MODE_NAMES.get(robot_mode, str(robot_mode))
    if robot_mode == 3:
        raise SystemExit(
            f"UR5가 POWER_OFF 상태입니다 (robot_mode=3).\n"
            "티치펜던트에서 전원 ON → 브레이크 해제 → Remote/External Control 후\n"
            "다른 터미널에서 ur5_bridge를 먼저 실행하세요:\n"
            "  python -m ur5.robots.ur5_bridge --ros-args -p robot_ip:="
            f"{robot_ip} -p use_rtde_io:=false -p force_robotiq_gripper:=true"
        )
    if robot_mode not in {5, 7}:
        raise SystemExit(
            f"UR5가 외부 제어 준비 상태가 아닙니다 (robot_mode={robot_mode} {mode_label}).\n"
            "PolyScope에서 실행 중인 프로그램을 중지하고 Remote 모드로 전환한 뒤 ur5_bridge를 실행하세요."
        )


DEFAULT_CAMERA_SERIALS = {
    "wrist": "218622271492",
    "front_right45": "033422070567",
    "front_right15": "317622072917",
    "front_right30": "843112073636",
    "front_left15": "943222070382",
    "front_left30": "944622074342",
    "front_center": "327122077410",
    "front_left45": "327122079081",
}

LIGHTING_PRESETS = {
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
        "rgb_gain": (0.96, 0.98, 1.0),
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


def _parse_rgb_gain(text: str) -> tuple[float, float, float]:
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Use RGB gain as 'R,G,B', for example '1.24,1.06,0.78'.")
    try:
        values = tuple(float(part.strip()) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("RGB gain values must be floats.") from exc
    if any(v < 0.0 for v in values):
        raise argparse.ArgumentTypeError("RGB gain values must be non-negative.")
    return values  # type: ignore[return-value]


def rotate_rgb_image(image: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 0:
        return image
    if degrees == 90:
        return np.rot90(image, k=1).copy()
    if degrees == 180:
        return np.rot90(image, k=2).copy()
    if degrees == 270:
        return np.rot90(image, k=3).copy()
    raise ValueError(f"Unsupported rotation: {degrees}")


def _generate_smudge_mask(
    h: int,
    w: int,
    n_patches: int = 5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    import cv2

    rng = rng or np.random.default_rng()
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_patches):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        axes_x = int(rng.integers(w // 10, w // 3))
        axes_y = int(rng.integers(h // 10, h // 3))
        angle = float(rng.uniform(0, 360))
        intensity = float(rng.uniform(0.3, 1.0))
        cv2.ellipse(mask, (cx, cy), (axes_x, axes_y), angle, 0, 360, intensity, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(w, h) * 0.08)
    if mask.max() > 0:
        mask /= mask.max()
    return mask


def _build_lighting_settings(args) -> dict | None:
    if args.jitter_lighting == "none":
        return None
    settings = dict(LIGHTING_PRESETS[args.jitter_lighting])
    overrides = {
        "exposure_ev": args.jitter_exposure_ev,
        "gamma": args.jitter_gamma,
        "contrast": args.jitter_contrast,
        "saturation": args.jitter_saturation,
        "rgb_gain": args.jitter_rgb_gain,
        "lift": args.jitter_lift,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value
    return settings


def apply_lighting(image: np.ndarray, settings: dict | None) -> np.ndarray:
    if settings is None:
        return image

    out = image.astype(np.float32) / 255.0
    out *= 2.0 ** float(settings["exposure_ev"])
    out *= np.array(settings["rgb_gain"], dtype=np.float32).reshape(1, 1, 3)
    out += float(settings["lift"])

    out = (out - 0.5) * float(settings["contrast"]) + 0.5
    luma = out[:, :, 0:1] * 0.2126 + out[:, :, 1:2] * 0.7152 + out[:, :, 2:3] * 0.0722
    out = luma + (out - luma) * float(settings["saturation"])

    out = np.clip(out, 0.0, 1.0)
    out = out ** float(settings["gamma"])
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_jitter(
    image: np.ndarray,
    noise_sigma: float = 0.0,
    shift_px: int = 0,
    smudge_alpha: float = 0.0,
    smudge_mask: np.ndarray | None = None,
    lighting_settings: dict | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply lighting, gaussian noise, random shift, and/or lens smudge before /predict."""
    if noise_sigma <= 0.0 and shift_px <= 0 and smudge_alpha <= 0.0 and lighting_settings is None:
        return image
    import cv2

    rng = rng or np.random.default_rng()
    out = apply_lighting(image, lighting_settings).astype(np.float32)

    if noise_sigma > 0.0:
        out += rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)

    if shift_px > 0:
        dx = int(rng.integers(-shift_px, shift_px + 1))
        dy = int(rng.integers(-shift_px, shift_px + 1))
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        h, w = out.shape[:2]
        out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if smudge_alpha > 0.0 and smudge_mask is not None:
        ksize = max(15, int(min(out.shape[0], out.shape[1]) * 0.06) | 1)
        blurred = cv2.GaussianBlur(out, (ksize, ksize), 0)
        bright = blurred + 30.0
        alpha = (smudge_mask * smudge_alpha)[:, :, np.newaxis]
        out = out * (1.0 - alpha) + bright * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


class RealSenseRGB:
    def __init__(self, serial: str, width: int, height: int, fps: int, warmup_frames: int):
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.pipeline.start(config)
        for _ in range(max(0, warmup_frames)):
            self.pipeline.wait_for_frames()

    def capture(self) -> np.ndarray:
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("No color frame received from RealSense")
        return np.asanyarray(color.get_data()).copy()

    def stop(self):
        self.pipeline.stop()


class LiveImageMonitor:
    """Browser monitor for the last frame sent to /predict (http://127.0.0.1:PORT/)."""

    def __init__(self, host: str, port: int, upstream: str):
        self._lock = threading.Lock()
        self._state = {
            "count": 0,
            "updated_at": None,
            "instruction": "",
            "state7": "",
            "image_shape": "",
            "image_sha1": "",
            "image_b64": "",
            "action_text": "",
            "predict_s": "",
            "upstream": upstream,
            "error": "",
        }
        self._jpeg_bytes = b""
        upstream_ref = upstream

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/last.jpg":
                    with monitor._lock:
                        body = bytes(monitor._jpeg_bytes)
                    if not body:
                        self._send(404, b"No image yet", "text/plain; charset=utf-8")
                        return
                    self._send(200, body, "image/jpeg")
                    return
                if path == "/state.json":
                    with monitor._lock:
                        public = dict(monitor._state)
                        public["has_image"] = bool(monitor._jpeg_bytes)
                    body = json.dumps(public).encode("utf-8")
                    self._send(200, body, "application/json")
                    return
                if path not in {"/", "/index.html"}:
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                    return
                with monitor._lock:
                    state = dict(monitor._state)
                body = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Disentangled-VLA Monitor</title>
<style>
  body {{ margin:0; font-family:system-ui,sans-serif; background:#101216; color:#f2f4f8; }}
  main {{ display:grid; grid-template-columns:minmax(420px,1.1fr) minmax(360px,.9fr); gap:16px; padding:16px; }}
  section {{ background:#181c23; border:1px solid #313744; border-radius:6px; padding:16px; }}
  img {{ width:100%; height:auto; background:#000; border:1px solid #313744; }}
  .empty {{ aspect-ratio:4/3; display:grid; place-items:center; color:#9aa4b2; background:#0b0d11; }}
  dl {{ display:grid; grid-template-columns:120px 1fr; gap:8px 12px; }}
  dt {{ color:#9aa4b2; }} dd {{ margin:0; overflow-wrap:anywhere; }}
  pre {{ white-space:pre-wrap; background:#0b0d11; padding:12px; border-radius:6px; }}
  .error {{ color:#ffb4a8; }}
</style></head><body>
<main>
  <section>
    <h1>Image sent to server</h1>
    <img id="frame" style="display:none" alt="last frame"/>
    <div id="ph" class="empty">Waiting for first request…</div>
  </section>
  <section>
    <h1>Request / response</h1>
    <dl>
      <dt>Requests</dt><dd id="count">{state["count"]}</dd>
      <dt>Updated</dt><dd id="updated">{html.escape(str(state["updated_at"]))}</dd>
      <dt>Upstream</dt><dd>{html.escape(upstream_ref)}</dd>
      <dt>Instruction</dt><dd id="instruction"></dd>
      <dt>state7</dt><dd id="state7" class="mono"></dd>
      <dt>Shape</dt><dd id="shape"></dd>
      <dt>sha1</dt><dd id="sha1"></dd>
      <dt>predict</dt><dd id="predict_s"></dd>
    </dl>
    <h2>Action chunk</h2>
    <pre id="actions"></pre>
    <pre id="error" class="error"></pre>
  </section>
</main>
<script>
async function tick() {{
  const s = await (await fetch("/state.json?t="+Date.now())).json();
  const set = (id,v) => {{ const e=document.getElementById(id); if(e) e.textContent=v??""; }};
  set("count", s.count); set("updated", s.updated_at);
  set("instruction", s.instruction); set("state7", s.state7);
  set("shape", s.image_shape); set("sha1", s.image_sha1);
  set("predict_s", s.predict_s); set("actions", s.action_text); set("error", s.error);
  const img=document.getElementById("frame"), ph=document.getElementById("ph");
  if (s.has_image) {{ ph.style.display="none"; img.style.display="block";
    img.src="/last.jpg?c="+s.count+"&t="+Date.now(); }}
  else {{ ph.style.display="grid"; img.style.display="none"; }}
}}
tick(); setInterval(tick, 400);
</script></body></html>""".encode("utf-8")
                self._send(200, body, "text/html; charset=utf-8")

        monitor = self
        self._server = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"Monitor: http://{host}:{port}/  (last frame sent to server)", flush=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def update(
        self,
        image: np.ndarray,
        state7: list[float] | None,
        instruction: str,
        actions: np.ndarray | None,
        predict_s: float,
        error: str = "",
    ):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        digest = hashlib.sha1(arr.tobytes()).hexdigest()[:12]
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
        jpeg = buf.getvalue()
        action_text = ""
        if actions is not None:
            lines = []
            for t, row in enumerate(actions):
                lines.append("t+{0:2d}: ".format(t) + "  ".join(f"{x:+.4f}" for x in row))
            action_text = "\n".join(lines)
        with self._lock:
            self._state["count"] += 1
            self._state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._state["instruction"] = instruction
            if state7 is None:
                self._state["state7"] = "(omitted)"
            else:
                self._state["state7"] = "[" + ", ".join(f"{v:.4f}" for v in state7) + "]"
            self._state["image_shape"] = str(tuple(arr.shape))
            self._state["image_sha1"] = digest
            self._state["action_text"] = action_text
            self._state["predict_s"] = f"{predict_s:.3f}s"
            self._state["error"] = error
            self._jpeg_bytes = jpeg

    def close(self):
        self._server.shutdown()


def _rotvec_to_quat(rv: np.ndarray) -> tuple[float, float, float, float]:
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    axis = rv / theta
    half = 0.5 * theta
    s = math.sin(half)
    return float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(math.cos(half))


def _quat_to_rotvec(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qn < 1e-12:
        return np.zeros(3, dtype=np.float64)
    qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
    qw = float(np.clip(qw, -1.0, 1.0))
    angle = 2.0 * math.acos(qw)
    s = math.sqrt(max(0.0, 1.0 - qw * qw))
    if s < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return np.array([qx / s * angle, qy / s * angle, qz / s * angle], dtype=np.float64)


def _euler_to_quat(angles: np.ndarray, order: str) -> tuple[float, float, float, float]:
    def axis_quat(axis: str, angle: float):
        half = 0.5 * float(angle)
        s = math.sin(half)
        c = math.cos(half)
        if axis == "x":
            return s, 0.0, 0.0, c
        if axis == "y":
            return 0.0, s, 0.0, c
        if axis == "z":
            return 0.0, 0.0, s, c
        raise ValueError(f"Unknown axis: {axis}")

    def quat_multiply(q1, q2):
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )

    q = (0.0, 0.0, 0.0, 1.0)
    for axis, angle in zip(order, angles):
        q = quat_multiply(q, axis_quat(axis, float(angle)))
    norm = math.sqrt(sum(float(v) * float(v) for v in q))
    if norm < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return tuple(float(v) / norm for v in q)


def predict_action_chunk(
    server: str,
    image: np.ndarray,
    state7: list[float] | None,
    task: str,
    timeout_s: float,
    extra_data: dict[str, str] | None = None,
) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(buf, format="PNG")
    buf.seek(0)
    data: dict[str, str] = {"task": task}
    if state7 is not None:
        data["state"] = ",".join(f"{x:.6f}" for x in state7)
    if extra_data:
        data.update(extra_data)
    resp = requests.post(
        server,
        files={"image": ("frame.png", buf, "image/png")},
        data=data,
        timeout=timeout_s,
    )
    resp.raise_for_status()
    out = resp.json()
    actions = np.asarray(out["action"], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise ValueError(f"Unexpected action shape from server: {actions.shape}")
    return actions


class RosUr5Interface:
    def __init__(
        self,
        action_space: str,
        state_space: str,
        joint_goal_topic: str,
        tcp_abs_topic: str,
        tcp_delta_topic: str,
        tcp_pose_topic: str,
        gripper_topic: str,
        cmd_topic: str,
        status_topic: str,
        joint_state_topic: str,
        gripper_state_topic: str,
        publish_gripper: bool,
        connect_wait_s: float,
        state_wait_s: float,
    ):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64, String

        self.rclpy = rclpy
        self.action_space = action_space
        self.state_space = state_space
        self.JointState = JointState
        self.PoseStamped = PoseStamped
        self.Float64 = Float64
        self.String = String
        self._status = None
        self._joints: list[float] | None = None
        self._tcp_pose: list[float] | None = None
        self._gripper: float = 0.0

        rclpy.init()
        self.node = rclpy.create_node("disentangled_vla_realsense_executor")
        self.pub_joint = (
            self.node.create_publisher(JointState, joint_goal_topic, 10)
            if action_space == "joint"
            else None
        )
        self.pub_tcp_abs = (
            self.node.create_publisher(PoseStamped, tcp_abs_topic, 10)
            if action_space == "eef_abs"
            else None
        )
        self.pub_tcp_delta = (
            self.node.create_publisher(PoseStamped, tcp_delta_topic, 10)
            if action_space == "eef_delta"
            else None
        )
        self.pub_gripper = (
            self.node.create_publisher(Float64, gripper_topic, 10) if publish_gripper else None
        )
        self.pub_cmd = self.node.create_publisher(String, cmd_topic, 10)
        self.node.create_subscription(String, status_topic, self._on_status, 10)
        self.node.create_subscription(JointState, joint_state_topic, self._on_joint_state, 10)
        self.node.create_subscription(Float64, gripper_state_topic, self._on_gripper_state, 10)
        if state_space == "eef":
            self.node.create_subscription(PoseStamped, tcp_pose_topic, self._on_tcp_pose, 10)

        deadline = time.time() + max(0.5, connect_wait_s)
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            pub = self.pub_joint or self.pub_tcp_abs or self.pub_tcp_delta
            if pub is not None and pub.get_subscription_count() > 0:
                break

        if self.state_space in {"joint", "eef"}:
            state_deadline = time.time() + max(0.5, state_wait_s)
            while time.time() < state_deadline:
                self.rclpy.spin_once(self.node, timeout_sec=0.05)
                if self.state_space == "eef" and self._tcp_pose is not None:
                    break
                if self.state_space == "joint" and self._joints is not None:
                    break

        self._goal_pub = pub
        self._status_topic = status_topic
        self._cmd_topic = cmd_topic

    def ensure_bridge_ready(
        self,
        *,
        require_status: bool,
        wait_s: float,
    ) -> None:
        """Abort when ur5_bridge is not listening or not publishing /ur5/status."""
        deadline = time.time() + max(0.5, wait_s)
        goal_pub = getattr(self, "_goal_pub", None)
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if goal_pub is not None and goal_pub.get_subscription_count() > 0:
                if not require_status or self._status is not None:
                    return
        goal_subs = goal_pub.get_subscription_count() if goal_pub is not None else 0
        status_hint = (
            f" /ur5/status 수신 없음 (last_status={self._status!r})."
            if require_status and self._status is None
            else ""
        )
        raise SystemExit(
            "ur5_bridge가 실행 중이 아닙니다 "
            f"(goal subscribers={goal_subs}{status_hint}).\n"
            "터미널 A에서 먼저 실행하세요:\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  cd /home/lcw/ur5_lerobot\n"
            "  export PYTHONPATH=/home/lcw/ur5_lerobot/ur5:$PYTHONPATH\n"
            "  python -m ur5.robots.ur5_bridge --ros-args \\\n"
            "    -p robot_ip:=192.168.0.44 -p use_rtde_io:=false \\\n"
            "    -p force_robotiq_gripper:=true -p tcp_rel_rotation_frame:=tool\n"
            "확인: ros2 topic info /ur5/status  (Publisher count >= 1)"
        )

    def _on_status(self, msg):
        self._status = (msg.data or "").strip().upper()

    def _on_joint_state(self, msg):
        if msg.position and len(msg.position) >= 6:
            self._joints = [float(v) for v in msg.position[:6]]

    def _on_gripper_state(self, msg):
        self._gripper = float(msg.data)

    def _on_tcp_pose(self, msg):
        p = msg.pose.position
        o = msg.pose.orientation
        rv = _quat_to_rotvec(float(o.x), float(o.y), float(o.z), float(o.w))
        self._tcp_pose = [float(p.x), float(p.y), float(p.z), float(rv[0]), float(rv[1]), float(rv[2])]

    def read_state7(self) -> list[float]:
        for _ in range(50):
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            if self.state_space == "eef" and self._tcp_pose is not None:
                return self._tcp_pose + [self._gripper]
            if self.state_space == "joint" and self._joints is not None:
                return self._joints + [self._gripper]
        if self.state_space == "eef":
            raise RuntimeError(
                "Could not read TCP pose from /ur5/tcp_pose. Is ur5_bridge running?"
            )
        raise RuntimeError(
            "Could not read /ur5/joint_state (6 joints). Is ur5_bridge running?"
        )

    def send_cmd(self, command: str, settle_s: float):
        msg = self.String()
        msg.data = command
        self.pub_cmd.publish(msg)
        end = time.time() + 0.2
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
        if settle_s > 0:
            time.sleep(settle_s)

    def wait_for_motion_done(self, timeout_s: float, moving_grace_s: float = 1.0) -> bool:
        deadline = time.time() + max(0.0, timeout_s)
        moving_deadline = time.time() + max(0.0, moving_grace_s)
        saw_moving = False
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if self._status == "MOVING":
                saw_moving = True
            if saw_moving and self._status == "IDLE":
                return True
            if not saw_moving and self._status == "IDLE" and time.time() >= moving_deadline:
                return True
        self.node.get_logger().warn(
            f"Timed out waiting for IDLE (last_status={self._status!r}, timeout_s={timeout_s})."
        )
        return False

    def publish_joint_action(
        self,
        action: np.ndarray,
        gripper_mode: str,
        gripper_threshold: float,
    ):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size < 7:
            raise ValueError(f"Expected action dim >= 7, got {a.size}")

        jmsg = self.JointState()
        jmsg.header.stamp = self.node.get_clock().now().to_msg()
        jmsg.position = [float(v) for v in a[:6]]
        if self.pub_joint is None:
            raise RuntimeError("joint publisher is not initialized")
        self.pub_joint.publish(jmsg)

        gripper_raw = float(a[6])
        gripper_cmd = gripper_raw
        if gripper_mode == "clamp":
            gripper_cmd = float(np.clip(gripper_raw, 0.0, 1.0))
        elif gripper_mode == "binary":
            gripper_cmd = 1.0 if gripper_raw >= gripper_threshold else 0.0

        if self.pub_gripper is not None:
            g = self.Float64()
            g.data = gripper_cmd
            self.pub_gripper.publish(g)

        end = time.time() + 0.05
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
        return jmsg.position, gripper_raw, gripper_cmd

    def _publish_gripper(self, gripper_raw: float, gripper_mode: str, gripper_threshold: float) -> float:
        gripper_cmd = gripper_raw
        if gripper_mode == "clamp":
            gripper_cmd = float(np.clip(gripper_raw, 0.0, 1.0))
        elif gripper_mode == "binary":
            gripper_cmd = 1.0 if gripper_raw >= gripper_threshold else 0.0
        if self.pub_gripper is not None:
            g = self.Float64()
            g.data = gripper_cmd
            self.pub_gripper.publish(g)
        end = time.time() + 0.05
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
        return gripper_cmd

    def publish_action(
        self,
        action: np.ndarray,
        gripper_mode: str,
        gripper_threshold: float,
        max_xyz: float,
        max_rot: float,
        scale_xyz: float,
        scale_rot: float,
        rotation_mode: str,
    ):
        if self.action_space == "joint":
            return self.publish_joint_action(action, gripper_mode, gripper_threshold)

        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size < 7:
            raise ValueError(f"Expected action dim >= 7, got {a.size}")

        rot_out: list[float]
        if self.action_space == "eef_delta":
            xyz = np.clip(a[:3] * scale_xyz, -max_xyz, max_xyz)
            drot = np.clip(a[3:6] * scale_rot, -max_rot, max_rot)
            rot_out = [float(v) for v in drot]
            if rotation_mode == "none":
                qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
            elif rotation_mode == "euler_xyz":
                qx, qy, qz, qw = _euler_to_quat(drot, "xyz")
            elif rotation_mode == "euler_zyx":
                qx, qy, qz, qw = _euler_to_quat(drot[::-1], "zyx")
            else:
                qx, qy, qz, qw = _rotvec_to_quat(drot)
            pub = self.pub_tcp_delta
        elif self.action_space == "eef_abs":
            xyz = a[:3] * scale_xyz
            rv = a[3:6] * scale_rot
            rot_out = [float(v) for v in rv]
            qx, qy, qz, qw = _rotvec_to_quat(rv)
            pub = self.pub_tcp_abs
        else:
            raise ValueError(f"Unknown action_space: {self.action_space}")

        msg = self.PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base"
        msg.pose.position.x = float(xyz[0])
        msg.pose.position.y = float(xyz[1])
        msg.pose.position.z = float(xyz[2])
        msg.pose.orientation.x = float(qx)
        msg.pose.orientation.y = float(qy)
        msg.pose.orientation.z = float(qz)
        msg.pose.orientation.w = float(qw)
        pub.publish(msg)

        gripper_raw = float(a[6])
        gripper_cmd = self._publish_gripper(gripper_raw, gripper_mode, gripper_threshold)
        return [float(x) for x in xyz], rot_out, gripper_raw, gripper_cmd

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def build_predict_state(state_space: str, ros: RosUr5Interface | None) -> list[float] | None:
    """Build proprio for /predict. None = omit state field entirely."""
    if state_space == "none":
        return None
    if state_space in {"zero", "mask"}:
        return [0.0] * 7
    if ros is None:
        return [0.0] * 7
    return ros.read_state7()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://BI-RTX5000:8000/predict")
    parser.add_argument("--camera", default="front_left45", choices=sorted(DEFAULT_CAMERA_SERIALS))
    parser.add_argument("--serial", default="")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--rotate-image", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--period-s", type=float, default=0.5)
    parser.add_argument("--once", action="store_true", help="Single predict (default if --loop not set).")
    parser.add_argument("--execute-ros", action="store_true")
    parser.add_argument("--execute-chunk", action="store_true")
    parser.add_argument("--action-index", type=int, default=0)
    parser.add_argument("--chunk-step-s", type=float, default=0.1)
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--no-wait-motion", action="store_true")
    parser.add_argument("--motion-timeout-s", type=float, default=20.0)
    parser.add_argument("--gripper-mode", choices=["raw", "clamp", "binary"], default="clamp")
    parser.add_argument("--gripper-threshold", type=float, default=0.5)
    parser.add_argument(
        "--action-space",
        choices=["eef_delta", "eef_abs", "joint"],
        default="eef_delta",
        help="How to interpret server action (7D). Default: delta EEF on /ur5/goal_tcp_pose_r.",
    )
    parser.add_argument(
        "--state-space",
        choices=["none", "zero", "mask", "joint", "eef"],
        default="none",
        help="Proprio for /predict: none=omit state field, zero=[0]*7, mask=zeros+state_mask=1.",
    )
    parser.add_argument(
        "--state-mask-field",
        default="state_mask",
        help="Extra form field name when --state-space mask (value=1).",
    )
    parser.add_argument("--tcp-delta-topic", default="/ur5/goal_tcp_pose_r")
    parser.add_argument("--tcp-abs-topic", default="/ur5/goal_tcp_pose")
    parser.add_argument("--tcp-pose-topic", default="/ur5/tcp_pose")
    parser.add_argument("--rotation-mode", choices=["rotvec", "euler_xyz", "euler_zyx", "none"], default="rotvec")
    parser.add_argument("--max-xyz-step", type=float, default=0.06, help="Clip delta translation (m).")
    parser.add_argument("--max-rot-step", type=float, default=0.5, help="Clip delta rotation (rad).")
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    parser.add_argument("--joint-goal-topic", default="/ur5/goal_joint")
    parser.add_argument("--gripper-topic", default="/ur5/gripper_cmd")
    parser.add_argument("--joint-state-topic", default="/ur5/joint_state")
    parser.add_argument("--gripper-state-topic", default="/ur5/gripper_state")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument("--cmd-topic", default="/ur5/cmd")
    parser.add_argument("--go-pose-on-start", action="store_true")
    parser.add_argument("--start-pose", default="observe")
    parser.add_argument("--start-wait-s", type=float, default=5.0)
    parser.add_argument("--start-motion-timeout-s", type=float, default=60.0)
    parser.add_argument("--ros-connect-wait-s", type=float, default=5.0)
    parser.add_argument("--state-wait-s", type=float, default=3.0)
    parser.add_argument(
        "--robot-ip",
        default="192.168.0.44",
        help="UR5 IP for RTDE preflight when --execute-ros (default: 192.168.0.44).",
    )
    parser.add_argument(
        "--skip-bridge-check",
        action="store_true",
        help="Do not require ur5_bridge subscribers/status before running.",
    )
    parser.add_argument(
        "--monitor-port",
        type=int,
        default=8790,
        help="Serve last sent frame at http://127.0.0.1:PORT/ (0 = disable).",
    )
    parser.add_argument("--monitor-host", default="127.0.0.1")
    parser.add_argument(
        "--debug-image-dir",
        default="",
        help="Save each frame sent to the server as loop_XXXXXX.jpg",
    )
    parser.add_argument(
        "--jitter-noise-sigma",
        type=float,
        default=0.0,
        help="Gaussian noise std-dev (pixel scale 0-255). 0 = off. Try 5~15.",
    )
    parser.add_argument(
        "--jitter-shift-px",
        type=int,
        default=0,
        help="Max random translation per frame in pixels. 0 = off. Try 3~10.",
    )
    parser.add_argument(
        "--jitter-smudge",
        type=float,
        default=0.0,
        help="Lens smudge intensity (0.0~1.0). 0 = off. Try 0.3~0.7.",
    )
    parser.add_argument(
        "--jitter-lighting",
        choices=["none", *sorted(LIGHTING_PRESETS)],
        default="none",
        help="Whole-frame lighting preset: bright, dark, or orange.",
    )
    parser.add_argument("--jitter-exposure-ev", type=float, default=None)
    parser.add_argument("--jitter-gamma", type=float, default=None)
    parser.add_argument("--jitter-contrast", type=float, default=None)
    parser.add_argument("--jitter-saturation", type=float, default=None)
    parser.add_argument(
        "--jitter-rgb-gain",
        type=_parse_rgb_gain,
        default=None,
        help="Override lighting RGB gains, e.g. 1.24,1.06,0.78.",
    )
    parser.add_argument("--jitter-lift", type=float, default=None)
    args = parser.parse_args()

    if args.execute_ros and not args.skip_bridge_check:
        preflight_ur5_rtde(args.robot_ip)

    serial = args.serial or DEFAULT_CAMERA_SERIALS[args.camera]
    camera = RealSenseRGB(serial, args.width, args.height, args.fps, args.warmup_frames)

    monitor = None
    if args.monitor_port > 0:
        monitor = LiveImageMonitor(args.monitor_host, args.monitor_port, args.server)

    debug_dir = Path(args.debug_image_dir).expanduser() if args.debug_image_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        print(f"Debug images: {debug_dir}", flush=True)

    ros = None
    if args.execute_ros:
        ros = RosUr5Interface(
            action_space=args.action_space,
            state_space=args.state_space,
            joint_goal_topic=args.joint_goal_topic,
            tcp_abs_topic=args.tcp_abs_topic,
            tcp_delta_topic=args.tcp_delta_topic,
            tcp_pose_topic=args.tcp_pose_topic,
            gripper_topic=args.gripper_topic,
            cmd_topic=args.cmd_topic,
            status_topic=args.status_topic,
            joint_state_topic=args.joint_state_topic,
            gripper_state_topic=args.gripper_state_topic,
            publish_gripper=not args.no_gripper,
            connect_wait_s=args.ros_connect_wait_s,
            state_wait_s=args.state_wait_s,
        )
        goal_topic = {
            "joint": args.joint_goal_topic,
            "eef_abs": args.tcp_abs_topic,
            "eef_delta": args.tcp_delta_topic,
        }[args.action_space]
        pub = ros.pub_joint or ros.pub_tcp_abs or ros.pub_tcp_delta
        print(
            f"ROS execution: action_space={args.action_space} state_space={args.state_space} "
            f"goal={goal_topic} subscribers={pub.get_subscription_count() if pub else 0}",
            flush=True,
        )
        if not args.skip_bridge_check:
            ros.ensure_bridge_ready(
                require_status=not args.no_wait_motion,
                wait_s=args.ros_connect_wait_s,
            )
            print(
                f"ur5_bridge OK: goal subscribers={pub.get_subscription_count() if pub else 0} "
                f"status={ros._status!r}",
                flush=True,
            )
        if args.go_pose_on_start:
            cmd = f"go {args.start_pose}"
            print(f"Start pose: {args.cmd_topic}: {cmd}", flush=True)
            ros.send_cmd(cmd, args.start_wait_s)
            if not args.no_wait_motion:
                ros.wait_for_motion_done(args.start_motion_timeout_s)

    lighting_settings = _build_lighting_settings(args)
    jitter_active = (
        args.jitter_noise_sigma > 0
        or args.jitter_shift_px > 0
        or args.jitter_smudge > 0
        or lighting_settings is not None
    )
    jitter_rng = np.random.default_rng() if jitter_active else None
    smudge_mask = None
    if args.jitter_smudge > 0:
        smudge_mask = _generate_smudge_mask(
            args.height, args.width, n_patches=5, rng=np.random.default_rng(12345)
        )
    if jitter_active:
        print(
            "Jitter: "
            f"noise_sigma={args.jitter_noise_sigma} "
            f"shift_px={args.jitter_shift_px} "
            f"smudge={args.jitter_smudge} "
            f"lighting={args.jitter_lighting}",
            flush=True,
        )

    loop = args.loop and not args.once
    try:
        print(f"RealSense: {args.camera} serial={serial} -> {args.server}", flush=True)
        idx = 0
        while True:
            image = rotate_rgb_image(camera.capture(), args.rotate_image)
            server_image = image
            if jitter_active:
                server_image = apply_jitter(
                    image,
                    noise_sigma=args.jitter_noise_sigma,
                    shift_px=args.jitter_shift_px,
                    smudge_alpha=args.jitter_smudge,
                    smudge_mask=smudge_mask,
                    lighting_settings=lighting_settings,
                    rng=jitter_rng,
                )
            state7 = build_predict_state(args.state_space, ros)
            predict_extra: dict[str, str] = {}
            if args.state_space == "mask":
                predict_extra[args.state_mask_field] = "1"

            if debug_dir is not None:
                out = debug_dir / f"loop_{idx:06d}.jpg"
                Image.fromarray(server_image, mode="RGB").save(out)

            t0 = time.time()
            err = ""
            try:
                actions = predict_action_chunk(
                    args.server,
                    server_image,
                    state7,
                    args.instruction,
                    args.request_timeout_s,
                    extra_data=predict_extra or None,
                )
            except Exception as exc:
                err = str(exc)
                if monitor is not None:
                    monitor.update(server_image, state7, args.instruction, None, 0.0, error=err)
                raise
            elapsed = time.time() - t0

            if monitor is not None:
                monitor.update(server_image, state7, args.instruction, actions, elapsed, error=err)
            state_log = "(omitted)" if state7 is None else [round(v, 3) for v in state7]
            print(
                f"[{idx}] predict={elapsed:.2f}s state_space={args.state_space} "
                f"state7={state_log} chunk_shape={actions.shape}",
                flush=True,
            )
            for t, row in enumerate(actions):
                print("  t+{0:2d}: ".format(t) + "  ".join(f"{x:+.4f}" for x in row), flush=True)

            if ros is not None:
                indices = range(len(actions)) if args.execute_chunk else [
                    int(np.clip(args.action_index, 0, len(actions) - 1))
                ]
                for i in indices:
                    ros.publish_action(
                        actions[i],
                        args.gripper_mode,
                        args.gripper_threshold,
                        args.max_xyz_step,
                        args.max_rot_step,
                        args.scale_xyz,
                        args.scale_rot,
                        args.rotation_mode,
                    )
                    if not args.no_wait_motion:
                        ros.wait_for_motion_done(args.motion_timeout_s)
                    if args.execute_chunk and i != len(actions) - 1:
                        time.sleep(max(0.0, args.chunk_step_s))

            if not loop:
                break
            idx += 1
            time.sleep(max(0.0, args.period_s))
    finally:
        camera.stop()
        if monitor is not None:
            monitor.close()
        if ros is not None:
            ros.close()


if __name__ == "__main__":
    main()
