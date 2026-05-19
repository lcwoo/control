#!/usr/bin/env python3
"""Query OpenVLA-OFT with live RGB frames from a ROS2 Image topic."""

import argparse
import base64
import json
import threading
import time

import numpy as np
import requests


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


class RosImageBuffer:
    def __init__(self, node, topic: str):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self.node = node
        self.topic = topic
        self._lock = threading.Lock()
        self._image = None
        self._stamp = None
        self._sub = node.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data)

    def _on_image(self, msg):
        try:
            image = self._msg_to_rgb(msg)
        except Exception as exc:
            self.node.get_logger().warn(f"Failed to convert image from {self.topic}: {exc}")
            return
        with self._lock:
            self._image = image
            self._stamp = time.time()

    @staticmethod
    def _msg_to_rgb(msg):
        encoding = str(msg.encoding).lower()
        if encoding in {"rgb8", "bgr8"}:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            if encoding == "bgr8":
                arr = arr[:, :, ::-1]
            return arr.copy()
        if encoding == "mono8":
            gray = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width))
            return np.repeat(gray[:, :, None], 3, axis=2)

        try:
            from cv_bridge import CvBridge

            return CvBridge().imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as exc:
            raise RuntimeError(f"unsupported encoding '{msg.encoding}' and cv_bridge failed: {exc}") from exc

    def wait_for_image(self, timeout_s: float):
        import rclpy

        deadline = time.time() + timeout_s
        while rclpy.ok() and time.time() < deadline:
            with self._lock:
                if self._image is not None:
                    return self._image.copy()
            rclpy.spin_once(self.node, timeout_sec=0.05)
        raise TimeoutError(f"Timed out waiting for image on {self.topic}")

    def latest(self):
        with self._lock:
            if self._image is None:
                return None, None
            return self._image.copy(), self._stamp


def query_server(server: str, instruction: str, image: np.ndarray, state_dim: int, timeout_s: float):
    observation = {
        "instruction": instruction,
        "task_description": instruction,
        "full_image": image,
        "state": np.zeros(state_dim, dtype=np.float32),
    }
    payload = {"encoded": json.dumps(_to_jsonable(observation))}
    response = requests.post(server, json=payload, timeout=timeout_s)
    response.raise_for_status()
    return response.text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8777/act")
    parser.add_argument("--topic", default="/rs/front_right15/color/image_raw")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--state-dim", type=int, default=7)
    parser.add_argument("--wait-timeout-s", type=float, default=10.0)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--loop", action="store_true", help="Query repeatedly instead of once.")
    parser.add_argument("--period-s", type=float, default=1.0, help="Loop period when --loop is set.")
    args = parser.parse_args()

    import rclpy

    rclpy.init()
    node = rclpy.create_node("openvla_live_ros_image_query")
    buffer = RosImageBuffer(node, args.topic)
    try:
        node.get_logger().info(f"Waiting for camera image: {args.topic}")
        image = buffer.wait_for_image(args.wait_timeout_s)
        node.get_logger().info(f"Camera ready: shape={image.shape}, server={args.server}")

        while rclpy.ok():
            image, stamp = buffer.latest()
            if image is None:
                rclpy.spin_once(node, timeout_sec=0.05)
                continue
            age = time.time() - stamp if stamp is not None else float("nan")
            started = time.time()
            result = query_server(args.server, args.instruction, image, args.state_dim, args.request_timeout_s)
            elapsed = time.time() - started
            print(f"[OpenVLA] image_age={age:.3f}s request={elapsed:.3f}s action={result}", flush=True)

            if not args.loop:
                break
            end_time = time.time() + max(0.0, args.period_s)
            while rclpy.ok() and time.time() < end_time:
                rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
