#!/usr/bin/env python3
"""Small OpenVLA /act proxy with a browser monitor page.

Point the robot client at this proxy instead of the real OpenVLA server:

    --server http://127.0.0.1:8788/act

The proxy forwards every request to the upstream server, while keeping the last
image, instruction, and action visible at http://127.0.0.1:8788/.
"""

import argparse
import base64
import html
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import request as urlrequest

import numpy as np
from PIL import Image


STATE = {
    "count": 0,
    "updated_at": None,
    "instruction": "",
    "image_b64": "",
    "image_shape": "",
    "image_sha1": "",
    "action_text": "",
    "pred_first": "",
    "expected_delta": "",
    "tcp_at_request": "",
    "tcp_current": "",
    "tcp_delta_from_request": "",
    "status": "",
    "error": "",
}
STATE_LOCK = threading.Lock()


def _from_jsonable(value):
    if isinstance(value, str):
        try:
            return _from_jsonable(json.loads(value))
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        if {"__numpy__", "dtype", "shape"}.issubset(value):
            raw = base64.b64decode(value["__numpy__"])
            return np.frombuffer(raw, dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        return {k: _from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(v) for v in value]
    return value


def _decode_payload(body: bytes):
    payload = json.loads(body.decode("utf-8"))
    if "encoded" in payload:
        payload = json.loads(payload["encoded"])
    return _from_jsonable(payload)


def _response_action_text(body: bytes) -> str:
    try:
        decoded = _from_jsonable(body.decode("utf-8"))
        if isinstance(decoded, list) and decoded and all(isinstance(x, np.ndarray) for x in decoded):
            arr = np.stack(decoded)
            return np.array2string(arr, precision=4, suppress_small=True)
        if isinstance(decoded, np.ndarray):
            return np.array2string(decoded, precision=4, suppress_small=True)
        return str(decoded)
    except Exception:
        return body.decode("utf-8", errors="replace")


def _response_action_array(body: bytes) -> np.ndarray | None:
    try:
        decoded = _from_jsonable(body.decode("utf-8"))
        if isinstance(decoded, list) and decoded and all(isinstance(x, np.ndarray) for x in decoded):
            return np.stack(decoded).astype(np.float64)
        if isinstance(decoded, np.ndarray):
            arr = decoded.astype(np.float64)
            return arr[None] if arr.ndim == 1 else arr
    except Exception:
        return None
    return None


def _fmt_vec(values, precision: int = 4) -> str:
    if values is None:
        return ""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{v:+.{precision}f}" for v in arr) + "]"


def _image_to_b64(image: np.ndarray) -> tuple[str, str, str]:
    import hashlib

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB image shape (H, W, 3), got {arr.shape}")
    digest = hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii"), str(tuple(arr.shape)), digest


class RosStateMonitor:
    def __init__(self, tcp_pose_topic: str, status_topic: str):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.latest_tcp = None
        self.latest_status = ""
        self.lock = threading.Lock()
        rclpy.init(args=None)
        self.node = rclpy.create_node("openvla_monitor_proxy_ros_state")
        self.node.create_subscription(PoseStamped, tcp_pose_topic, self._on_tcp_pose, 10)
        self.node.create_subscription(String, status_topic, self._on_status, 10)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _on_tcp_pose(self, msg):
        pose = msg.pose
        tcp = np.array(
            [
                pose.position.x,
                pose.position.y,
                pose.position.z,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ],
            dtype=np.float64,
        )
        with self.lock:
            self.latest_tcp = tcp

    def _on_status(self, msg):
        with self.lock:
            self.latest_status = (msg.data or "").strip()

    def snapshot(self):
        with self.lock:
            tcp = None if self.latest_tcp is None else self.latest_tcp.copy()
            return tcp, self.latest_status

    def _spin(self):
        while self.rclpy.ok():
            self.rclpy.spin_once(self.node, timeout_sec=0.1)


def make_handler(
    upstream: str,
    save_dir: Path | None,
    ros_monitor: RosStateMonitor | None,
    scale_xyz: float,
    scale_rot: float,
    max_xyz_step: float,
    max_rot_step: float,
):
    class Handler(BaseHTTPRequestHandler):
        server_version = "OpenVLAMonitorProxy/0.1"

        def log_message(self, fmt, *args):
            return

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/last.jpg":
                with STATE_LOCK:
                    image_b64 = STATE["image_b64"]
                if not image_b64:
                    self._send(404, b"No image yet", "text/plain; charset=utf-8")
                    return
                self._send(200, base64.b64decode(image_b64), "image/jpeg")
                return
            if path == "/state.json":
                with STATE_LOCK:
                    state = dict(STATE)
                public = {k: v for k, v in state.items() if k != "image_b64"}
                public["has_image"] = bool(state.get("image_b64"))
                body = json.dumps(public).encode("utf-8")
                self._send(200, body, "application/json")
                return
            if path not in {"/", "/index.html"}:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            with STATE_LOCK:
                state = dict(STATE)
            # Always include <img> so polling JS can show the first frame without a full page reload.
            image_html = """
      <img id="monitor-frame" alt="OpenVLA input image" style="width:100%;height:auto;background:#000;border:1px solid #313744;display:none" />
      <div id="monitor-placeholder" class="empty">No request yet</div>
"""
            help_banner = ""
            if state["count"] == 0:
                help_banner = (
                    "<p class='help'>"
                    "클라이언트 <code>--server</code> → "
                    f"<code>http://127.0.0.1:{self.server.server_address[1]}/act</code> . "
                    "SSH 로컬 포트가 <code>9877</code> 이면 프록시 실행 시 "
                    "<code>--upstream http://127.0.0.1:9877/act</code> 로 맞추세요 "
                    "(로컬 <code>8777</code> 은 Cursor 등에 잡혀 있을 수 있음)."
                    "</p>"
                )
            body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>OpenVLA Action Monitor</title>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #101216; color: #f2f4f8; }}
    .help {{ background: #2a2f3a; border: 1px solid #3d4a5c; border-radius: 6px; padding: 12px 16px; margin: 0 16px 12px; line-height: 1.5; }}
    .help code {{ color: #8fbcbb; }}
    main {{ display: grid; grid-template-columns: minmax(420px, 1.15fr) minmax(420px, 0.85fr); gap: 16px; padding: 16px; }}
    img {{ width: 100%; height: auto; background: #000; border: 1px solid #313744; }}
    section {{ background: #181c23; border: 1px solid #313744; border-radius: 6px; padding: 16px; }}
    h1 {{ font-size: 20px; margin: 0 0 12px; }}
    h2 {{ font-size: 15px; margin: 16px 0 8px; color: #d8dee9; }}
    dl {{ display: grid; grid-template-columns: 128px 1fr; gap: 8px 12px; margin: 0 0 12px; }}
    dt {{ color: #9aa4b2; }}
    dd {{ margin: 0; overflow-wrap: anywhere; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #0b0d11; padding: 12px; border-radius: 6px; }}
    .empty {{ aspect-ratio: 4 / 3; display: grid; place-items: center; color: #9aa4b2; background: #0b0d11; }}
    .error {{ color: #ffb4a8; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  </style>
</head>
<body>
  {help_banner}
  <main>
    <section>
      <h1>Image Sent To OpenVLA</h1>
      {image_html}
    </section>
    <section>
      <h1>OpenVLA Action Monitor</h1>
      <dl>
        <dt>Requests</dt><dd id="count">{state["count"]}</dd>
        <dt>Updated</dt><dd id="updated">{html.escape(str(state["updated_at"]))}</dd>
        <dt>Status</dt><dd id="status">{html.escape(state["status"])}</dd>
        <dt>Instruction</dt><dd id="instruction">{html.escape(state["instruction"])}</dd>
        <dt>Image shape</dt><dd id="shape">{html.escape(state["image_shape"])}</dd>
        <dt>Image sha1</dt><dd id="sha1">{html.escape(state["image_sha1"])}</dd>
        <dt>Upstream</dt><dd>{html.escape(upstream)}</dd>
      </dl>
      <h2>Predicted First Action</h2>
      <pre id="pred">{html.escape(state["pred_first"])}</pre>
      <h2>Expected Published Delta</h2>
      <pre id="expected">{html.escape(state["expected_delta"])}</pre>
      <h2>Actual TCP Pose</h2>
      <pre id="tcp">{html.escape(state["tcp_current"])}</pre>
      <h2>Actual Delta Since Request</h2>
      <pre id="actual">{html.escape(state["tcp_delta_from_request"])}</pre>
      <h2>Raw Server Response</h2>
      <pre id="raw">{html.escape(state["action_text"])}</pre>
      <pre id="error" class="error">{html.escape(state["error"])}</pre>
    </section>
  </main>
  <script>
    async function refreshState() {{
      try {{
        const res = await fetch("/state.json?t=" + Date.now());
        const s = await res.json();
        const set = (id, v) => {{
          const el = document.getElementById(id);
          if (el) el.textContent = (v === null || v === undefined) ? "" : String(v);
        }};
        set("count", s.count);
        set("updated", s.updated_at);
        set("status", s.status);
        set("instruction", s.instruction);
        set("shape", s.image_shape);
        set("sha1", s.image_sha1);
        set("pred", s.pred_first);
        set("expected", s.expected_delta);
        set("tcp", s.tcp_current);
        set("actual", s.tcp_delta_from_request);
        set("raw", s.action_text);
        set("error", s.error);
        const img = document.getElementById("monitor-frame");
        const ph = document.getElementById("monitor-placeholder");
        const showImg = s.count > 0 && s.has_image === true;
        if (img && ph) {{
          if (showImg) {{
            ph.style.display = "none";
            img.style.display = "block";
            img.src = "/last.jpg?count=" + s.count + "&t=" + Date.now();
          }} else {{
            ph.style.display = "grid";
            img.style.display = "none";
            if (s.count > 0 && !s.has_image) ph.textContent = "Request ok but image decode failed — see error below";
          }}
        }}
      }} catch (e) {{
        console.error("refreshState failed", e);
      }}
    }}
    refreshState();
    setInterval(refreshState, 500);
  </script>
</body>
</html>""".encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")

        def do_POST(self):
            if self.path != "/act":
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            instruction = ""
            image_b64 = ""
            image_shape = ""
            image_sha1 = ""
            error = ""
            tcp_at_request = None
            status_text = ""
            if ros_monitor is not None:
                tcp_at_request, status_text = ros_monitor.snapshot()
            try:
                observation = _decode_payload(body)
                instruction = str(observation.get("instruction", ""))
                image_b64, image_shape, image_sha1 = _image_to_b64(observation["full_image"])
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    count = STATE["count"] + 1
                    out = save_dir / f"request_{count:06d}_{image_sha1}.jpg"
                    Image.open(io.BytesIO(base64.b64decode(image_b64))).save(out)
            except Exception as exc:
                error = f"request decode failed: {exc}"

            req = urlrequest.Request(
                upstream,
                data=body,
                headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                method="POST",
            )
            try:
                with urlrequest.urlopen(req, timeout=self.server.upstream_timeout_s) as resp:
                    resp_body = resp.read()
                    status = resp.status
                    content_type = resp.headers.get("Content-Type", "application/json")
                action_text = _response_action_text(resp_body)
                actions = _response_action_array(resp_body)
            except Exception as exc:
                resp_body = str(exc).encode("utf-8")
                status = 502
                content_type = "text/plain; charset=utf-8"
                action_text = ""
                actions = None
                error = f"{error}\nupstream failed: {exc}".strip()

            pred_first = ""
            expected_delta = ""
            if actions is not None and len(actions) > 0:
                first = np.asarray(actions[0], dtype=np.float64).reshape(-1)
                xyz_all = np.clip(actions[:, :3] * scale_xyz, -max_xyz_step, max_xyz_step)
                rpy_all = np.clip(actions[:, 3:6] * scale_rot, -max_rot_step, max_rot_step)
                pred_first = (
                    f"chunk_count {len(actions)}\n"
                    f"raw xyz      {_fmt_vec(first[:3], 5)} m\n"
                    f"raw rpy      {_fmt_vec(first[3:6], 5)} rad\n"
                    f"raw gripper  {first[6]:+.5f}"
                )
                xyz = np.clip(first[:3] * scale_xyz, -max_xyz_step, max_xyz_step)
                rpy = np.clip(first[3:6] * scale_rot, -max_rot_step, max_rot_step)
                expected_delta = (
                    f"scale_xyz={scale_xyz} max_xyz_step={max_xyz_step}\n"
                    f"first xyz    {_fmt_vec(xyz, 5)} m\n"
                    f"chunk sum xyz {_fmt_vec(np.sum(xyz_all, axis=0), 5)} m\n"
                    f"chunk max xyz {_fmt_vec(np.max(np.abs(xyz_all), axis=0), 5)} m\n"
                    f"scale_rot={scale_rot} max_rot_step={max_rot_step}\n"
                    f"first rpy    {_fmt_vec(rpy, 5)} rad\n"
                    f"chunk sum rpy {_fmt_vec(np.sum(rpy_all, axis=0), 5)} rad\n"
                    f"chunk max rpy {_fmt_vec(np.max(np.abs(rpy_all), axis=0), 5)} rad"
                )

            tcp_current = None
            if ros_monitor is not None:
                time.sleep(0.05)
                tcp_current, status_text = ros_monitor.snapshot()
            tcp_current_text = ""
            tcp_at_request_text = ""
            tcp_delta_text = ""
            if tcp_current is not None:
                tcp_current_text = (
                    f"pos xy z     {_fmt_vec(tcp_current[:3], 5)} m\n"
                    f"quat xyzw    {_fmt_vec(tcp_current[3:], 5)}"
                )
            if tcp_at_request is not None:
                tcp_at_request_text = (
                    f"pos xyz      {_fmt_vec(tcp_at_request[:3], 5)} m\n"
                    f"quat xyzw    {_fmt_vec(tcp_at_request[3:], 5)}"
                )
            if tcp_at_request is not None and tcp_current is not None:
                tcp_delta_text = (
                    f"request TCP:\n{tcp_at_request_text}\n\n"
                    f"current - request pos:\n{_fmt_vec(tcp_current[:3] - tcp_at_request[:3], 5)} m"
                )

            with STATE_LOCK:
                STATE["count"] += 1
                STATE["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                STATE["instruction"] = instruction
                STATE["image_b64"] = image_b64
                STATE["image_shape"] = image_shape
                STATE["image_sha1"] = image_sha1
                STATE["action_text"] = action_text
                STATE["pred_first"] = pred_first
                STATE["expected_delta"] = expected_delta
                STATE["tcp_at_request"] = tcp_at_request_text
                STATE["tcp_current"] = tcp_current_text
                STATE["tcp_delta_from_request"] = tcp_delta_text
                STATE["status"] = status_text
                STATE["error"] = error

            self._send(status, resp_body, content_type)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8788)
    parser.add_argument("--upstream", default="http://127.0.0.1:8777/act")
    parser.add_argument("--upstream-timeout-s", type=float, default=120.0)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--no-ros", action="store_true", help="Disable /ur5/tcp_pose and /ur5/status monitoring.")
    parser.add_argument("--tcp-pose-topic", default="/ur5/tcp_pose")
    parser.add_argument("--status-topic", default="/ur5/status")
    parser.add_argument("--scale-xyz", type=float, default=1.0)
    parser.add_argument("--scale-rot", type=float, default=1.0)
    parser.add_argument("--max-xyz-step", type=float, default=0.03)
    parser.add_argument("--max-rot-step", type=float, default=0.3)
    args = parser.parse_args()

    ros_monitor = None
    if not args.no_ros:
        try:
            ros_monitor = RosStateMonitor(args.tcp_pose_topic, args.status_topic)
            print(f"ROS monitor enabled: {args.tcp_pose_topic}, {args.status_topic}", flush=True)
        except Exception as exc:
            print(f"ROS monitor disabled: {exc}", flush=True)

    handler = make_handler(
        args.upstream,
        args.save_dir,
        ros_monitor,
        scale_xyz=args.scale_xyz,
        scale_rot=args.scale_rot,
        max_xyz_step=args.max_xyz_step,
        max_rot_step=args.max_rot_step,
    )
    server = ThreadingHTTPServer((args.listen_host, args.listen_port), handler)
    server.upstream_timeout_s = args.upstream_timeout_s
    print(
        f"OpenVLA monitor proxy listening on http://{args.listen_host}:{args.listen_port}/ "
        f"and forwarding /act to {args.upstream}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
