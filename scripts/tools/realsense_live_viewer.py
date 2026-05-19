#!/usr/bin/env python3
"""Browser viewer for a RealSense RGB stream."""

import argparse
import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image


class RealSenseRGB:
    def __init__(self, serial: str, width: int, height: int, fps: int, warmup_frames: int):
        import pyrealsense2 as rs

        self.rs = rs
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


class FrameStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None
        self.count = 0
        self.error = ""

    def set_frame(self, image: np.ndarray):
        buf = io.BytesIO()
        Image.fromarray(image, mode="RGB").save(buf, format="JPEG", quality=90)
        with self.lock:
            self.jpeg = buf.getvalue()
            self.count += 1
            self.error = ""

    def set_error(self, error: str):
        with self.lock:
            self.error = error

    def snapshot(self):
        with self.lock:
            return self.jpeg, self.count, self.error


def capture_loop(store: FrameStore, camera: RealSenseRGB, rotate_image: int, period_s: float):
    while True:
        try:
            image = rotate_rgb_image(camera.capture(), rotate_image)
            store.set_frame(image)
        except Exception as exc:
            store.set_error(str(exc))
            time.sleep(0.5)
        time.sleep(max(0.0, period_s))


def make_handler(store: FrameStore, title: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RealSenseLiveViewer/0.1"

        def log_message(self, fmt, *args):
            return

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/frame.jpg"):
                jpeg, _, error = store.snapshot()
                if jpeg is None:
                    self._send(503, (error or "No frame yet").encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send(200, jpeg, "image/jpeg")
                return
            if self.path not in {"/", "/index.html"}:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            _, count, error = store.snapshot()
            body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ margin: 0; background: #101216; color: #f2f4f8; font-family: system-ui, sans-serif; }}
    main {{ padding: 16px; }}
    img {{ max-width: 100%; height: auto; background: #000; border: 1px solid #313744; }}
    .bar {{ margin-bottom: 12px; color: #aab3c2; }}
    .error {{ color: #ffb4a8; }}
  </style>
</head>
<body>
  <main>
    <div class="bar">{title} | frame={count} | refresh=0.5s</div>
    <img id="frame" src="/frame.jpg?count={count}" alt="RealSense RGB frame">
    <pre class="error">{error}</pre>
  </main>
  <script>
    const frame = document.getElementById("frame");
    setInterval(() => {{
      frame.src = "/frame.jpg?t=" + Date.now();
    }}, 500);
  </script>
</body>
</html>""".encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8790)
    parser.add_argument("--serial", default="317622072917")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--rotate-image", type=int, choices=[0, 90, 180, 270], default=180)
    parser.add_argument("--period-s", type=float, default=0.1)
    args = parser.parse_args()

    store = FrameStore()
    camera = RealSenseRGB(args.serial, args.width, args.height, args.fps, args.warmup_frames)
    thread = threading.Thread(target=capture_loop, args=(store, camera, args.rotate_image, args.period_s), daemon=True)
    thread.start()
    title = f"RealSense serial={args.serial} rotate={args.rotate_image}"
    server = ThreadingHTTPServer((args.listen_host, args.listen_port), make_handler(store, title))
    print(f"RealSense viewer listening on http://{args.listen_host}:{args.listen_port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
