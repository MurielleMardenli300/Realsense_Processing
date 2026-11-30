"""
pcio.py - shared readers for the point-cloud assessment pipeline.

  * PLY point clouds        read_ply / write_ply  (keeps every vertex property,
                                                   e.g. colours, when filtering)
  * ROS 2 .db3 bags         Db3Video: list topics, read image frames and the
                                      camera intrinsics (CameraInfo)
  * projection              project(points, K) -> pixel coordinates

Needs:  pip install numpy plyfile rosbags opencv-python
(rosbags reads ROS 2 bags in pure Python, no ROS installation needed.)
"""

from __future__ import annotations

import os
import re
import sqlite3

import numpy as np


# ---------------------------------------------------------------------------
# Files and folders
# ---------------------------------------------------------------------------
def natural_key(name: str):
    """point_cloud2.ply before point_cloud10.ply."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_ply(folder: str) -> list[str]:
    return [os.path.join(folder, f)
            for f in sorted(os.listdir(folder), key=natural_key)
            if f.lower().endswith(".ply")]


def find_sequences(root: str, suffix: str = "") -> list[tuple[str, str, str]]:
    """(patient, sequence, folder) for every root/<patient>/<sequence> holding .ply files.

    suffix="" lists the original folders (skipping *_filtered ones);
    suffix="_filtered" lists only the filtered ones.
    """
    out = []
    for patient in sorted(os.listdir(root), key=natural_key):
        pdir = os.path.join(root, patient)
        if not os.path.isdir(pdir):
            continue
        for seq in sorted(os.listdir(pdir), key=natural_key):
            sdir = os.path.join(pdir, seq)
            if not os.path.isdir(sdir):
                continue
            is_filtered = seq.endswith("_filtered")
            if (suffix == "_filtered") != is_filtered:
                continue
            if any(f.lower().endswith(".ply") for f in os.listdir(sdir)):
                out.append((patient, seq, sdir))
    return out


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------
def read_ply(path: str):
    """-> (xyz [N,3] float64, vertex element) ; the element is kept for write_ply."""
    from plyfile import PlyData
    ply = PlyData.read(path)
    v = ply["vertex"]
    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], 1).astype(np.float64)
    return xyz, v


def read_xyz(path: str) -> np.ndarray:
    xyz, _ = read_ply(path)
    return xyz[np.isfinite(xyz).all(1)]


def write_ply(path: str, vertex, keep: np.ndarray, binary: bool = True):
    """Write the kept vertices with all their original properties."""
    from plyfile import PlyData, PlyElement
    data = vertex.data[keep]
    PlyData([PlyElement.describe(data, "vertex")], text=not binary).write(path)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------
def project(xyz: np.ndarray, K: np.ndarray | None):
    """Pixel coordinates (u, v) of camera-frame points.

    K = 3x3 intrinsics: u = fx*x/z + cx, v = fy*y/z + cy (pinhole, the
    RealSense / ROS optical frame: x right, y down, z forward).
    K = None: orthographic fallback, u = x, v = y (for clouds that are not
    in camera coordinates).
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if K is None:
        return x.copy(), y.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * x / z + K[0, 2]
        v = K[1, 1] * y / z + K[1, 2]
    bad = ~(z > 0)
    u[bad] = np.nan
    v[bad] = np.nan
    return u, v


def guess_scale(xyz: np.ndarray) -> float:
    """Factor to millimetres: 1000 if the cloud looks like metres, 1 if already mm.

    Decided from the typical distance to the camera (|z|): a camera-to-abdomen
    distance is well under 20 m but well over 20 mm.
    """
    dist = np.nanpercentile(np.abs(xyz[:, 2]), 50) if len(xyz) else 1.0
    return 1.0 if dist > 20 else 1000.0


# ---------------------------------------------------------------------------
# ROS 2 .db3 bag
# ---------------------------------------------------------------------------
_IMAGE_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")
_INFO_TYPE = "sensor_msgs/msg/CameraInfo"


def _deserializer():
    try:                                   # rosbags >= 0.9.16
        from rosbags.typesys import Stores, get_typestore
        ts = get_typestore(Stores.ROS2_HUMBLE)
        return ts.deserialize_cdr
    except ImportError:                    # older rosbags
        from rosbags.serde import deserialize_cdr
        return deserialize_cdr


class Db3Video:
    """Random access to the image frames of one ROS 2 .db3 bag.

    Reads the sqlite file directly, so a lone .db3 works without metadata.yaml.
    (Zstd-compressed bags are not supported.)
    """

    def __init__(self, path: str):
        if os.path.isdir(path):
            dbs = [f for f in os.listdir(path) if f.endswith(".db3")]
            if not dbs:
                raise FileNotFoundError(f"No .db3 in {path}")
            path = os.path.join(path, sorted(dbs)[0])
        self.path = path
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.topics = {name: (tid, typ) for tid, name, typ in
                       self.con.execute("SELECT id, name, type FROM topics")}
        self._deser = _deserializer()
        self._stamps: dict[str, list[int]] = {}

    # -- topics --------------------------------------------------------------
    def count(self, topic: str) -> int:
        tid = self.topics[topic][0]
        return self.con.execute("SELECT COUNT(*) FROM messages WHERE topic_id=?", (tid,)).fetchone()[0]

    def describe(self) -> str:
        lines = [f"{self.path}"]
        for name, (_, typ) in sorted(self.topics.items()):
            lines.append(f"  {name:55s} {typ:35s} {self.count(name):7d} msgs")
        return "\n".join(lines)

    def image_topics(self) -> list[str]:
        return [n for n, (_, t) in self.topics.items() if t in _IMAGE_TYPES]

    def default_image_topic(self) -> str:
        imgs = self.image_topics()
        if not imgs:
            raise ValueError("The bag has no sensor_msgs Image / CompressedImage topic:\n" + self.describe())
        # prefer a colour stream, then infra, then depth
        for key in ("color", "rgb", "infra", "ir", "depth"):
            for t in imgs:
                if key in t.lower():
                    return t
        return imgs[0]

    def info_topic_for(self, image_topic: str) -> str | None:
        infos = [n for n, (_, t) in self.topics.items() if t == _INFO_TYPE]
        if not infos:
            return None
        parent = image_topic.rsplit("/", 1)[0]
        for t in infos:                      # same namespace, e.g. /camera/color/camera_info
            if t.rsplit("/", 1)[0] == parent:
                return t
        for t in infos:
            if parent.split("/")[-1] in t:
                return t
        return infos[0]

    # -- messages ------------------------------------------------------------
    def _raw(self, topic: str, index: int):
        tid, typ = self.topics[topic]
        row = self.con.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp LIMIT 1 OFFSET ?",
            (tid, int(index))).fetchone()
        if row is None:
            raise IndexError(f"{topic}: no message {index}")
        return row[0], self._deser(row[1], typ), typ

    def intrinsics(self, info_topic: str | None) -> np.ndarray | None:
        if not info_topic:
            return None
        _, msg, _ = self._raw(info_topic, 0)
        return np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def frame(self, topic: str, index: int) -> np.ndarray:
        """Frame `index` of `topic` as uint8 RGB [H,W,3] (depth is colour-mapped)."""
        _, msg, typ = self._raw(topic, index)
        return to_rgb(msg, typ)

    def depth(self, topic: str, index: int) -> np.ndarray | None:
        """Raw depth frame (uint16 / float) or None if the topic is not depth."""
        _, msg, typ = self._raw(topic, index)
        if typ != "sensor_msgs/msg/Image" or msg.encoding not in ("16UC1", "mono16", "32FC1"):
            return None
        return _image_array(msg)


def _image_array(msg) -> np.ndarray:
    dtype = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}.get(msg.encoding, np.uint8)
    buf = np.frombuffer(bytes(msg.data), dtype=dtype)
    if msg.is_bigendian and buf.dtype.itemsize > 1:
        buf = buf.byteswap()
    ch = (msg.step // msg.width) // np.dtype(dtype).itemsize if msg.width else 1
    return buf[: msg.height * msg.width * ch].reshape(msg.height, msg.width, ch).squeeze()


def to_rgb(msg, typ: str) -> np.ndarray:
    import cv2
    if typ == "sensor_msgs/msg/CompressedImage":
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_UNCHANGED)
        if img.ndim == 2:
            return colorize(img) if img.dtype != np.uint8 else np.repeat(img[..., None], 3, 2)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    enc = msg.encoding.lower()
    img = _image_array(msg)
    if enc in ("rgb8",):
        return img
    if enc in ("bgr8",):
        return img[..., ::-1].copy()
    if enc in ("rgba8",):
        return img[..., :3].copy()
    if enc in ("bgra8",):
        return img[..., 2::-1].copy()
    if enc in ("mono8", "8uc1"):
        return np.repeat(img[..., None], 3, 2)
    if enc in ("16uc1", "mono16", "32fc1"):
        return colorize(img)
    if enc in ("yuv422", "yuyv", "uyvy", "yuv422_yuy2"):
        code = cv2.COLOR_YUV2RGB_YUYV if enc in ("yuyv", "yuv422_yuy2") else cv2.COLOR_YUV2RGB_UYVY
        return cv2.cvtColor(img.reshape(msg.height, msg.width, 2), code)
    raise ValueError(f"Unsupported image encoding '{msg.encoding}'")


def colorize(depth: np.ndarray) -> np.ndarray:
    """Depth / 16-bit image -> RGB with a colour map (0 = black)."""
    import cv2
    d = depth.astype(np.float32)
    valid = d > 0
    if valid.any():
        lo, hi = np.percentile(d[valid], [2, 98])
        d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    out = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
    out[~valid] = 0
    return out