"""
average_clouds_temporal_batch_fast.py — Faster version of
average_clouds_temporal_batch.py (same inputs, same windows, same outputs).

What was slow, and what changed
-------------------------------
Timing one window of the original (9 frames x 10k points):
  ~980 ms  compute_smoothness_metrics (x2) -> a Python loop doing ~16k tiny
           KD-tree queries + 3x3 eigen-decompositions per cloud
  ~165 ms  save_ply -> orient_normals_consistent_tangent_plane (MST)
   ~75 ms  loading + the NN averaging itself

1. Smoothness metrics are vectorised: all local PCAs are done in one batched
   np.linalg.eigh call, and each neighbour's normal is computed once instead of
   once per query. Same formula, same numbers (to float precision), ~15x faster.
2. Normal orientation is selectable with --normals:
     consistent : original behaviour (slow; MST-based, can still flip regions)
     camera     : orient all normals toward the camera at the origin. Very fast,
                  and correct for depth-camera clouds still in camera
                  coordinates. Not correct if the clouds were moved to a
                  world/MRI frame (use --camera_pos then, or 'consistent').
     none       : estimate normals but don't orient them (fastest with normals)
     skip       : write points only, no normals at all
   Default is 'consistent' so output files match the original exactly.
3. Windows run in parallel worker processes (--workers, default: all cores).
   Each window gets its own random seed derived from (--seed, folder, window
   index), so results are identical whatever the number of workers or the
   order windows finish in. (They differ slightly from the original script,
   which drew all random numbers for a folder from one stream.)
4. --skip_existing now works per window, so an interrupted run resumes where
   it stopped.

Usage
-----
python average_clouds_temporal_batch_fast.py \\
    --input  /path/to/root_folder \\
    --output /path/to/output_root \\
    --pc_fps 15 --mri_interval_ms 440 \\
    --workers 8 --normals camera
"""

import argparse
import csv
import os
import re
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# I/O helpers
# ══════════════════════════════════════════════════════════════════════════════


def load_ply(path: str, n_points: int, rng: np.random.Generator) -> np.ndarray:
    """Load a PLY, subsample/upsample to exactly n_points, return [N,3]."""
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError(f"Empty point cloud: {path}")
    N = len(pts)
    if N >= n_points:
        idx = rng.choice(N, n_points, replace=False)
    else:
        idx = np.concatenate([np.arange(N), rng.choice(N, n_points - N, replace=True)])
    return pts[idx]


def save_ply(pts: np.ndarray, path: str, normals: str, camera_pos: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    if normals != "skip":
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamKNN(knn=7),
            fast_normal_computation=True,
        )
        if normals == "consistent":
            pcd.orient_normals_consistent_tangent_plane(7)
        elif normals == "camera":
            pcd.orient_normals_towards_camera_location(camera_pos)
    o3d.io.write_point_cloud(path, pcd)


def natural_key(path: Path):
    """Sort key so that 'frame_2.ply' comes before 'frame_10.ply'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def find_sequence_folders(root: Path, max_depth: int | None) -> list[Path]:
    """Every folder under `root` (root included) that directly contains .ply files."""
    folders = set()
    for ply in root.rglob("*.ply"):
        if not ply.is_file():
            continue
        depth = len(ply.parent.relative_to(root).parts)
        if max_depth is not None and depth > max_depth:
            continue
        folders.add(ply.parent)
    return sorted(folders, key=lambda p: [s.lower() for s in p.relative_to(root).parts])


# ══════════════════════════════════════════════════════════════════════════════
# Time-aligned windowing  (unchanged)
# ══════════════════════════════════════════════════════════════════════════════


def compute_time_aligned_windows(
    n_total_frames: int, pc_fps: float, mri_interval_ms: float
) -> tuple[list[tuple[int, int]], float]:
    """
    Split n_total_frames (constant pc_fps) into windows of mri_interval_ms.
    Edges come from a real-valued cumulative position rounded only at each
    edge, so there is no drift. A final window cut short by the end of the
    recording is dropped.
    """
    frame_duration_ms = 1000.0 / pc_fps
    frames_per_window = mri_interval_ms / frame_duration_ms

    if frames_per_window < 1:
        raise ValueError(
            f"mri_interval_ms ({mri_interval_ms} ms) is shorter than a single "
            f"point cloud frame ({frame_duration_ms:.2f} ms at {pc_fps} fps). "
            f"Check --pc_fps / --mri_interval_ms."
        )

    windows = []
    cumulative = 0.0
    start_idx = 0
    while start_idx < n_total_frames:
        cumulative += frames_per_window
        ideal_end = round(cumulative)
        if ideal_end > n_total_frames:
            break
        if ideal_end <= start_idx:
            continue
        windows.append((start_idx, ideal_end))
        start_idx = ideal_end
    return windows, frames_per_window


# ══════════════════════════════════════════════════════════════════════════════
# Averaging  (unchanged)
# ══════════════════════════════════════════════════════════════════════════════


def average_nn(frames: list[np.ndarray], kd_workers: int = -1) -> np.ndarray:
    """For each point of frame 0, average it with its nearest neighbour in every other frame."""
    reference = frames[0].astype(np.float64)
    accumulated = reference.copy()
    for frame in frames[1:]:
        _, idx = cKDTree(frame).query(reference, k=1, workers=kd_workers)
        accumulated += frame[idx]
    return (accumulated / len(frames)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Smoothness metrics  (vectorised; same definitions as the original)
# ══════════════════════════════════════════════════════════════════════════════

METRIC_KEYS = ["mean_nn_dist", "mean_surf_variation", "mean_normal_angle"]
METRIC_LABELS = ["mean NN dist (m)   ", "surface variation  ", "normal deviation°  "]


def _local_pca(pts: np.ndarray, neigh_idx: np.ndarray, k: int):
    """Batched local PCA. neigh_idx: [M,k] -> (eigvals [M,3], normals [M,3])."""
    nb = pts[neigh_idx]                                   # [M,k,3]
    centred = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", centred, centred) / k  # [M,3,3]
    eigvals, eigvecs = np.linalg.eigh(cov)
    return eigvals, eigvecs[:, :, 0]


def compute_smoothness_metrics(
    pts: np.ndarray, rng: np.random.Generator, k: int = 7, n_sample: int = 2000,
    kd_workers: int = -1,
) -> dict:
    """
    mean_nn_dist        — mean nearest-neighbour distance (spacing)
    mean_surf_variation — mean λ0/(λ0+λ1+λ2) of the k-NN covariance
    mean_normal_angle   — mean angle (deg) between a point's PCA normal and
                          its k neighbours' PCA normals (sign-agnostic)
    """
    N = len(pts)
    if N < k + 1:
        return dict(mean_nn_dist=np.nan, mean_surf_variation=np.nan, mean_normal_angle=np.nan)

    sample_idx = rng.choice(N, n_sample, replace=False) if N > n_sample else np.arange(N)

    tree = cKDTree(pts)
    dists, neigh = tree.query(pts[sample_idx], k=k + 1, workers=kd_workers)
    nb_idx = neigh[:, 1:]                                     # [S,k]

    eigvals, normal_i = _local_pca(pts, nb_idx, k)
    surf_var = eigvals[:, 0] / (eigvals.sum(axis=1) + 1e-12)

    # Normal of every distinct neighbour, computed once.
    uniq, inv = np.unique(nb_idx, return_inverse=True)
    _, neigh2 = tree.query(pts[uniq], k=k + 1, workers=kd_workers)
    _, normal_u = _local_pca(pts, neigh2[:, 1:], k)
    nb_normals = normal_u[inv.reshape(nb_idx.shape)]          # [S,k,3]

    cos_sim = np.clip(np.einsum("skd,sd->sk", nb_normals, normal_i), -1.0, 1.0)
    angles = np.degrees(np.arccos(np.abs(cos_sim)))

    return dict(
        mean_nn_dist=float(dists[:, 1].mean()),
        mean_surf_variation=float(surf_var.mean()),
        mean_normal_angle=float(angles.mean(axis=1).mean()),
    )


def agg(metric_list: list[dict], key: str) -> tuple[float, float]:
    vals = [m[key] for m in metric_list if not np.isnan(m[key])]
    if not vals:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals))


def print_summary(title: str, orig_all: list[dict], avg_all: list[dict]):
    print(f"\n{'═'*72}\n  {title}\n{'═'*72}")
    print(f"  {'Metric':<24}  {'Original':>18}  {'Averaged':>18}  {'Improvement':>12}")
    print(f"  {'-'*24}  {'-'*18}  {'-'*18}  {'-'*12}")
    for k, lab in zip(METRIC_KEYS, METRIC_LABELS):
        o_mu, o_sd = agg(orig_all, k)
        a_mu, a_sd = agg(avg_all, k)
        pct = 100 * (o_mu - a_mu) / (o_mu + 1e-12)
        print(f"  {lab:<24}  {o_mu:>9.5f}±{o_sd:<8.5f}  "
              f"{a_mu:>9.5f}±{a_sd:<8.5f}  {pct:>+11.1f}%")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# One window = one job (runs in a worker process)
# ══════════════════════════════════════════════════════════════════════════════


def process_window(job: dict) -> dict:
    """Load, average, (optionally) score and save one window. Returns a result dict."""
    a = job["args"]
    rng = np.random.default_rng([a["seed"], job["folder_hash"], job["win_idx"]])
    res = dict(folder=job["label"], win_idx=job["win_idx"], status="ok",
               orig=None, avg=None, warnings=[])

    frames = []
    for fp in job["files"]:
        try:
            frames.append(load_ply(fp, a["n_points"], rng))
        except Exception as e:
            res["warnings"].append(f"skipping {Path(fp).name}: {e}")

    if len(frames) < 2:
        res["status"] = "skipped (<2 valid frames)"
        return res

    avg_pts = average_nn(frames, a["kd_workers"])
    save_ply(avg_pts, job["out_path"], a["normals"], np.asarray(a["camera_pos"]))

    if not a["no_metrics"]:
        res["orig"] = compute_smoothness_metrics(
            frames[len(frames) // 2], rng, a["metric_k"], a["metric_samples"], a["kd_workers"])
        res["avg"] = compute_smoothness_metrics(
            avg_pts, rng, a["metric_k"], a["metric_samples"], a["kd_workers"])
    return res


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════


def parse_args():
    p = argparse.ArgumentParser(
        description="Fast batch time-aligned NN-averaging of point cloud windows "
        "over every subfolder of a root folder, + smoothness metrics")
    p.add_argument("--input", "-i", required=True,
                   help="Root folder whose subfolders contain .ply sequences")
    p.add_argument("--output", "-o", required=True,
                   help="Root output folder (input subfolder layout is mirrored)")
    p.add_argument("--pc_fps", type=float, required=True,
                   help="Point cloud acquisition rate in fps (e.g. 15)")
    p.add_argument("--mri_interval_ms", type=float, required=True,
                   help="Target window duration in ms (MRI acquisition period)")
    p.add_argument("--n_points", type=int, default=10000,
                   help="Resample each input cloud to this many points (default: 10000)")
    p.add_argument("--max_depth", type=int, default=None,
                   help="How deep to look for .ply folders (1 = direct subfolders only)")
    p.add_argument("--workers", "-j", type=int, default=os.cpu_count(),
                   help="Parallel worker processes (default: all cores; 1 = no parallelism)")
    p.add_argument("--normals", choices=["consistent", "camera", "none", "skip"],
                   default="consistent",
                   help="Normal orientation in saved clouds (default: consistent = "
                   "original, slow; 'camera' is much faster, see header)")
    p.add_argument("--camera_pos", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("X", "Y", "Z"),
                   help="Camera position for --normals camera (default: origin)")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip windows whose averaged_*.ply already exists (resume)")
    p.add_argument("--metric_samples", type=int, default=2000,
                   help="Points used for smoothness metrics (default: 2000)")
    p.add_argument("--metric_k", type=int, default=7,
                   help="Neighbourhood size k for local PCA metrics (default: 7)")
    p.add_argument("--no_metrics", action="store_true",
                   help="Skip metric computation")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    in_root, out_root = Path(args.input), Path(args.output)
    if not in_root.is_dir():
        sys.exit(f"Input folder not found: {in_root}")
    if out_root.resolve().is_relative_to(in_root.resolve()):
        sys.exit("--output must not be inside --input.")

    _, frames_per_window = compute_time_aligned_windows(0, args.pc_fps, args.mri_interval_ms)
    folders = find_sequence_folders(in_root, args.max_depth)
    if not folders:
        sys.exit(f"No folders with .ply files found under {in_root}")

    workers = max(1, args.workers or 1)
    shared = dict(
        n_points=args.n_points, normals=args.normals, camera_pos=list(args.camera_pos),
        no_metrics=args.no_metrics, metric_k=args.metric_k,
        metric_samples=args.metric_samples, seed=args.seed,
        # With several processes, keep each one single-threaded to avoid
        # oversubscribing the CPU.
        kd_workers=1 if workers > 1 else -1,
    )

    # ── build the job list ───────────────────────────────────────────────────
    jobs, rows = [], {}
    for folder in folders:
        rel = folder.relative_to(in_root)
        label = str(rel) if rel.parts else "."
        ply_files = sorted((p for p in folder.glob("*.ply") if p.is_file()), key=natural_key)
        windows, _ = compute_time_aligned_windows(len(ply_files), args.pc_fps, args.mri_interval_ms)
        rows[label] = dict(folder=label, n_files=len(ply_files), n_windows_planned=len(windows),
                           n_windows_written=0, n_windows_skipped=0, n_windows_existing=0,
                           status="ok" if windows else
                           f"too few files (need ≥ {frames_per_window:.2f})")
        out_dir = out_root / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        fhash = zlib.crc32(label.encode())
        for win_idx, (s, e) in enumerate(windows):
            out_path = out_dir / f"averaged_{win_idx:05d}.ply"
            if args.skip_existing and out_path.exists():
                rows[label]["n_windows_existing"] += 1
                continue
            jobs.append(dict(label=label, folder_hash=fhash, win_idx=win_idx,
                             files=[str(p) for p in ply_files[s:e]],
                             out_path=str(out_path), args=shared))

    print(f"Found {len(folders)} sequence folder(s) under {in_root}")
    print(f"{args.pc_fps} fps, target window {args.mri_interval_ms} ms => "
          f"{frames_per_window:.3f} frames/window")
    print(f"{len(jobs)} windows to process on {workers} worker(s), "
          f"normals: {args.normals}, output: {out_root}\n")

    # ── run ──────────────────────────────────────────────────────────────────
    orig_by_folder, avg_by_folder = defaultdict(list), defaultdict(list)

    def collect(res):
        row = rows[res["folder"]]
        for w in res["warnings"]:
            tqdm.write(f"  [warn] {res['folder']} window {res['win_idx']}: {w}")
        if res["status"] != "ok":
            row["n_windows_skipped"] += 1
            tqdm.write(f"  [warn] {res['folder']} window {res['win_idx']}: {res['status']}")
            return
        row["n_windows_written"] += 1
        if res["orig"]:
            orig_by_folder[res["folder"]].append(res["orig"])
            avg_by_folder[res["folder"]].append(res["avg"])

    if workers == 1:
        for job in tqdm(jobs, desc="Windows"):
            try:
                collect(process_window(job))
            except Exception as e:
                rows[job["label"]]["n_windows_skipped"] += 1
                tqdm.write(f"[error] {job['label']} window {job['win_idx']}: {e}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(process_window, j): j for j in jobs}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Windows"):
                job = futures[fut]
                try:
                    collect(fut.result())
                except Exception as e:
                    rows[job["label"]]["n_windows_skipped"] += 1
                    tqdm.write(f"[error] {job['label']} window {job['win_idx']}: {e}")

    # ── report ───────────────────────────────────────────────────────────────
    for label, row in rows.items():
        if row["status"] == "ok" and row["n_windows_skipped"]:
            row["status"] = f"{row['n_windows_skipped']} window(s) failed"
        for k in METRIC_KEYS:
            o, a = orig_by_folder[label], avg_by_folder[label]
            row[f"orig_{k}"] = agg(o, k)[0] if o else np.nan
            row[f"avg_{k}"] = agg(a, k)[0] if a else np.nan

    csv_path = out_root / "metrics_summary.csv"
    rows_list = list(rows.values())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_list[0].keys()))
        w.writeheader()
        w.writerows(rows_list)

    all_orig = [m for v in orig_by_folder.values() for m in v]
    all_avg = [m for v in avg_by_folder.values() for m in v]
    if all_orig:
        print_summary(f"OVERALL  ({len(all_avg)} windows, target {args.mri_interval_ms} ms)",
                      all_orig, all_avg)

    problems = [r for r in rows_list if r["status"] != "ok"]
    if problems:
        print("Folders not fully processed:")
        for r in problems:
            print(f"  {r['folder']}: {r['status']}")
        print()

    n_written = sum(r["n_windows_written"] for r in rows_list)
    n_existing = sum(r["n_windows_existing"] for r in rows_list)
    print(f"Done. {n_written} averaged clouds written"
          + (f" ({n_existing} already existed)" if n_existing else "")
          + f" under {out_root}")
    print(f"Per-folder summary: {csv_path}")


if __name__ == "__main__":
    main()