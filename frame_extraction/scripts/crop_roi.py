"""
crop_rect.py - draw a rectangle on frame 100 of the .db3 video, then keep only
the points inside that rectangle in every point cloud of the same participant.

    python crop_rect.py --db3 /data/Patient1.db3 --patient /data/clouds/Patient1

    # options
    --frame 100                  video frame shown (0-based index)
    --image_topic /camera/...    image stream to show (default: colour stream)
    --rect 210 150 240 180       skip the window and reuse a rectangle (x y w h)
    --list_topics                print the bag's streams and exit

In the window: drag a rectangle, press ENTER or SPACE to confirm, C to cancel.

For every subfolder of --patient that holds .ply files (1_Sagittal-coronal,
2_Sagittal, ...) it writes <subfolder>_filtered/ with the same file names and
all point properties kept, plus rect.json (rectangle, frame, camera intrinsics).
It also saves <patient>/rect_check.png: the video frame with the rectangle and
the first cloud of each subfolder drawn on top - check that they line up.

How the rectangle is applied: each 3D point is projected into the video image
with the camera intrinsics stored in the bag (u = fx*x/z + cx, v = fy*y/z + cy,
i.e. the clouds are assumed to be in the camera's own coordinates, as
librealsense writes them). Points whose (u, v) fall inside the rectangle are kept.

Needs: numpy plyfile rosbags opencv-python, and pcio.py in the same folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_extraction.scripts.pc_helpers import Db3Video, list_ply, natural_key, project, read_ply, write_ply  # noqa: E402

MAX_WINDOW = 1400          # larger frames are shrunk for display only


def select_rectangle(rgb: np.ndarray, title: str) -> tuple[int, int, int, int]:
    """Let the user drag a rectangle; returns (x, y, w, h) in full-image pixels."""
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    s = min(1.0, MAX_WINDOW / max(bgr.shape[:2]))
    shown = cv2.resize(bgr, None, fx=s, fy=s) if s < 1 else bgr
    if s < 1:
        shown = np.ascontiguousarray(shown)
    win = f"{title}  -  drag a rectangle, ENTER to confirm, C to cancel"
    x, y, w, h = cv2.selectROI(win, shown, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("No rectangle selected.")
    return tuple(int(round(v / s)) for v in (x, y, w, h))


def in_rect(xyz: np.ndarray, K: np.ndarray, rect) -> np.ndarray:
    x, y, w, h = rect
    u, v = project(xyz, K)
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(xyz).all(1)
    return ok & (u >= x) & (u < x + w) & (v >= y) & (v < y + h)


def sequences_of(patient_dir: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(patient_dir), key=natural_key):
        d = os.path.join(patient_dir, name)
        if os.path.isdir(d) and not name.endswith("_filtered") and list_ply(d):
            out.append(d)
    return out


def crop_folder(folder: str, K: np.ndarray, rect, meta: dict) -> tuple[str, float]:
    out_dir = folder.rstrip("/\\") + "_filtered"
    os.makedirs(out_dir, exist_ok=True)
    kept = []
    for p in list_ply(folder):
        xyz, vertex = read_ply(p)
        keep = in_rect(xyz, K, rect)
        write_ply(os.path.join(out_dir, os.path.basename(p)), vertex, keep)
        kept.append(keep.mean() if len(keep) else 0.0)
    frac = float(np.mean(kept)) if kept else 0.0
    with open(os.path.join(out_dir, "rect.json"), "w") as fh:
        json.dump(dict(meta, source_folder=os.path.abspath(folder), mean_kept_fraction=frac), fh, indent=2)
    return out_dir, frac


def save_check(rgb, K, rect, folders, path):
    """Video frame + rectangle + first cloud of each folder (green inside, red outside)."""
    import cv2
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    colours_out = [(0, 0, 255), (0, 128, 255), (255, 0, 255), (255, 255, 0)]
    for i, folder in enumerate(folders):
        xyz, _ = read_ply(list_ply(folder)[0])
        xyz = xyz[np.isfinite(xyz).all(1)]
        if len(xyz) > 30000:
            xyz = xyz[np.random.default_rng(0).choice(len(xyz), 30000, replace=False)]
        u, v = project(xyz, K)
        inside = in_rect(xyz, K, rect)
        ok = np.isfinite(u) & np.isfinite(v)
        for uu, vv, ins in zip(u[ok], v[ok], inside[ok]):
            c = (0, 255, 0) if ins else colours_out[i % len(colours_out)]
            cv2.circle(img, (int(uu), int(vv)), 1, c, -1)
    x, y, w, h = rect
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(img, "green = kept", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db3", required=True, help=".db3 file (or the bag folder)")
    ap.add_argument("--patient", help="Participant folder holding the point-cloud subfolders")
    ap.add_argument("--frame", type=int, default=100, help="Video frame to show (0-based, default 100)")
    ap.add_argument("--image_topic", default=None)
    ap.add_argument("--info_topic", default=None, help="CameraInfo topic (default: next to the image topic)")
    ap.add_argument("--rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"), default=None)
    ap.add_argument("--list_topics", action="store_true")
    args = ap.parse_args()

    video = Db3Video(args.db3)
    if args.list_topics:
        print(video.describe())
        return
    if not args.patient:
        raise SystemExit("--patient is required")

    topic = args.image_topic or video.default_image_topic()
    info = args.info_topic or video.info_topic_for(topic)
    K = video.intrinsics(info)
    if K is None:
        raise SystemExit("The bag has no CameraInfo, so the rectangle cannot be mapped to 3D.\n"
                         + video.describe())
    n = video.count(topic)
    frame_idx = min(args.frame, n - 1)
    rgb = video.frame(topic, frame_idx)
    print(f"image topic {topic} ({n} frames), showing frame {frame_idx}\ncamera_info {info}\nK =\n{K}")

    folders = sequences_of(args.patient)
    if not folders:
        raise SystemExit(f"No subfolders with .ply files in {args.patient}")

    rect = tuple(args.rect) if args.rect else select_rectangle(
        rgb, f"{os.path.basename(os.path.normpath(args.patient))} frame {frame_idx}")
    print(f"rectangle x={rect[0]} y={rect[1]} w={rect[2]} h={rect[3]}   (reuse with --rect {' '.join(map(str, rect))})")

    meta = {"rect_xywh": list(rect), "db3": os.path.abspath(video.path), "image_topic": topic,
            "info_topic": info, "frame": frame_idx, "K": K.tolist(),
            "image_size_hw": list(rgb.shape[:2])}
    for folder in folders:
        out_dir, frac = crop_folder(folder, K, rect, meta)
        print(f"[saved] {out_dir}   ({len(list_ply(folder))} clouds, {100 * frac:.1f}% of points kept)")
        if frac == 0:
            print("        nothing kept - the clouds do not project into the rectangle; see rect_check.png")

    check = os.path.join(args.patient, "rect_check.png")
    save_check(rgb, K, rect, folders, check)
    print(f"check image -> {check}")


if __name__ == "__main__":
    main()