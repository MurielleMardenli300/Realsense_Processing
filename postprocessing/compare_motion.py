"""
compare_ply_mri_reliability.py

Standalone frame_to_frame + compare, extended for assessing whether PLY is a
reliable surrogate for breathing motion relative to MRI -- not just a single
correlation number, but how well PLY predicts MRI amplitude, whether that
prediction is systematically biased, and how reliability evolves over time.

Subcommands
-----------
frame_to_frame   Same as before: per-modality amplitude, PLY and MRI merged
                 by frame index. --comparison_mode reference (vs. a fixed
                 baseline frame) or consecutive (vs. the previous frame).

compare          Extended analysis of two columns (typically ply_rms_mm and
                 mri_rms_mm from the SAME frame_to_frame CSV):
                   - pearson_r, best_lag_ms, xcorr_at_best_lag (as before)
                   - linear regression B ~= slope*A + intercept: slope,
                     intercept, r_squared, rmse_mm -- "how well does PLY
                     predict MRI amplitude, and by how much is it off in mm"
                   - Bland-Altman: bias_mm (mean difference -- systematic
                     over/under-estimation) and limits_of_agreement_mm
                     (+/-1.96 SD of the difference -- expected scatter
                     around that bias for any single frame)
                   - writes compare_summary.csv (one row, the numbers above)
                   - writes compare_over_time.csv (per resampled timestep:
                     actual A, actual B, B predicted from A, residual) --
                     the fine-grained "where do they agree/disagree" trace
                   - writes compare_rolling.csv (per rolling window:
                     windowed pearson_r and rmse_mm) -- shows whether
                     reliability is stable, or drifts/degrades over the
                     recording

Usage
-----
python compare_ply_mri_reliability.py frame_to_frame \\
    --ply_dir /path/to/ply_folder --mri_dir /path/to/mri_volumes_only \\
    --output_csv ./output/ply_mri_vs_reference.csv \\
    --unit_scale 1000.0 --max_frames 200 \\
    --comparison_mode reference --reference_index 0

python compare_ply_mri_reliability.py compare \\
    --csv_a ./output/ply_mri_vs_reference.csv --column_a ply_rms_mm \\
    --csv_b ./output/ply_mri_vs_reference.csv --column_b mri_rms_mm \\
    --output_dir ./output --rolling_window_frames 20 --rolling_step_frames 5
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import open3d as o3d
import pydicom
import SimpleITK as sitk
from scipy.ndimage import center_of_mass
from scipy.spatial import cKDTree
from scipy.signal import correlate


# ══════════════════════════════════════════════════════════════════════════
# DICOM discovery and loading (InstanceNumber-based ordering -- NOT
# AcquisitionTime, which can repeat across genuinely different frames)
# ══════════════════════════════════════════════════════════════════════════

def looks_like_dicom(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name.upper() == "DICOMDIR":
        return False
    try:
        with open(path, "rb") as f:
            preamble = f.read(132)
    except OSError:
        return False
    return len(preamble) == 132 and preamble[128:132] == b"DICM"


def looks_like_image_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name.lower().endswith((".nii", ".nii.gz")):
        return True
    return looks_like_dicom(path)


def get_instance_number(path: Path) -> int | None:
    target = path
    if path.is_dir():
        candidates = sorted(p for p in path.iterdir() if looks_like_dicom(p))
        if not candidates:
            return None
        target = candidates[0]
    try:
        ds = pydicom.dcmread(str(target), stop_before_pixels=True, force=True)
    except Exception:
        return None
    value = getattr(ds, "InstanceNumber", None)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def find_frame_paths(input_dir: Path) -> list[Path]:
    subdirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if subdirs:
        return subdirs
    files = sorted(p for p in input_dir.iterdir() if looks_like_image_file(p))
    if not files:
        raise ValueError(f"No DICOM or NIfTI files, or per-frame subdirectories, found in {input_dir}")
    return files


def sort_frames_temporally(frame_paths: list[Path]) -> tuple[list[Path], list[int | None]]:
    instance_numbers = [get_instance_number(p) for p in frame_paths]
    if all(n is not None for n in instance_numbers):
        order = sorted(range(len(frame_paths)), key=lambda i: instance_numbers[i])
        return [frame_paths[i] for i in order], [instance_numbers[i] for i in order]
    print("    [warn] InstanceNumber missing for at least one frame -- "
          "falling back to filename order.")
    return frame_paths, [None] * len(frame_paths)


def compute_time_ms(n_frames: int, frame_interval_ms: float | None) -> list[float | str]:
    if frame_interval_ms is not None:
        return [i * frame_interval_ms for i in range(n_frames)]
    return ["" for _ in range(n_frames)]


def strip_out_of_plane_geometry(image: sitk.Image) -> sitk.Image:
    """Resets Origin to zero and Direction to identity, keeping Spacing.

    Without this, sitk.Resample(moving_image, reference_image) maps physical
    coordinates using each image's OWN Origin/Direction (from DICOM
    ImagePositionPatient/ImageOrientationPatient). If two frames sit at
    different out-of-plane positions (e.g. different SliceLocation), the
    resampled output can land almost entirely outside the moving image's
    actual coverage, filled with the default blank (0) pixel value --
    Demons then registers the reference against a near-blank image, which
    produces a large, spuriously CONSTANT "junk" deformation field for every
    such pair. That shows up as a flat, high, fake amplitude plateau -- not
    real motion. Since we only care about in-plane 2D content here (all
    frames share the same pixel grid), zeroing out the out-of-plane
    position before registering avoids this entirely.
    """
    dim = image.GetDimension()
    image.SetOrigin((0.0,) * dim)
    image.SetDirection(np.identity(dim).flatten().tolist())
    return image


def read_dicom_as_image(path: Path) -> sitk.Image:
    if path.is_dir():
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        if not series_ids:
            raise RuntimeError(f"No readable DICOM series in {path}")
        possible_series = []
        for series_id in series_ids:
            filenames = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), series_id)
            possible_series.append((series_id, list(filenames)))
        _, filenames = max(possible_series, key=lambda item: len(item[1]))
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(filenames)
        return reader.Execute()
    return sitk.ReadImage(str(path))


def load_ply_points(path: Path, unit_scale: float) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float64) * unit_scale
    if len(pts) == 0:
        raise ValueError(f"Empty point cloud: {path}")
    return pts


# ══════════════════════════════════════════════════════════════════════════
# Per-frame amplitude (raw, no rigid decomposition -- total displacement)
# ══════════════════════════════════════════════════════════════════════════

def whole_surface_stats(magnitudes: np.ndarray) -> dict:
    return {
        "mean": float(magnitudes.mean()),
        "rms": float(np.sqrt((magnitudes ** 2).mean())),
        "max": float(magnitudes.max()),
    }


def pointcloud_pair_amplitude(pts_a: np.ndarray, pts_b: np.ndarray) -> dict:
    tree_b = cKDTree(pts_b)
    d_a_to_b, _ = tree_b.query(pts_a, k=1, workers=-1)
    tree_a = cKDTree(pts_a)
    d_b_to_a, _ = tree_a.query(pts_b, k=1, workers=-1)
    d = np.concatenate([d_a_to_b, d_b_to_a])
    return whole_surface_stats(d)


def mri_pair_amplitude(image_a: sitk.Image, image_b: sitk.Image) -> dict:
    a = sitk.Cast(image_a, sitk.sitkFloat32)
    b = sitk.Cast(image_b, sitk.sitkFloat32)
    b_resampled = sitk.Resample(b, a)

    demons = sitk.DemonsRegistrationFilter()
    demons.SetNumberOfIterations(50)
    demons.SetStandardDeviations(1.5)
    field = demons.Execute(a, b_resampled)

    field_array = sitk.GetArrayFromImage(field)
    magnitude = np.linalg.norm(field_array, axis=-1).ravel()
    return whole_surface_stats(magnitude)


def normalize01(array: np.ndarray) -> np.ndarray:
    vmin, vmax = float(array.min()), float(array.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(array)
    return (array - vmin) / (vmax - vmin)


def centroid_of_array(array: np.ndarray, threshold_pct: float) -> np.ndarray | None:
    nonzero = array[array > 0]
    if nonzero.size == 0:
        return None
    thresh = np.percentile(nonzero, threshold_pct)
    mask = array > thresh
    if not mask.any():
        return None
    return np.array(center_of_mass(mask), dtype=np.float64)


def mri_pair_amplitude_simple(image_a: sitk.Image, image_b: sitk.Image,
                               threshold_pct: float = 50.0) -> dict:
    """Registration-free alternative to mri_pair_amplitude: no optimization
    to converge or fail, so it can't saturate the way Demons does for large
    displacements from a fixed reference. Two independent signals:
      centroid_displacement_mm -- threshold both frames, take center of mass
        of each, report the distance between them (mm, via pixel spacing).
        Bulk positional motion; cheap and robust.
      intensity_diff -- normalize both frames to [0,1], mean absolute
        per-pixel difference. Sensitive to genuine local deformation.
    """
    array_a = sitk.GetArrayFromImage(image_a).astype(np.float32)
    array_b = sitk.GetArrayFromImage(image_b).astype(np.float32)
    spacing = np.array(image_a.GetSpacing()[::-1])  # matches array axis order

    centroid_a = centroid_of_array(array_a, threshold_pct)
    centroid_b = centroid_of_array(array_b, threshold_pct)
    if centroid_a is not None and centroid_b is not None:
        centroid_displacement_mm = float(np.linalg.norm((centroid_b - centroid_a) * spacing))
    else:
        centroid_displacement_mm = None

    norm_a, norm_b = normalize01(array_a), normalize01(array_b)
    if norm_a.shape == norm_b.shape:
        intensity_diff = float(np.mean(np.abs(norm_a - norm_b)))
    else:
        intensity_diff = None

    return {"centroid_displacement_mm": centroid_displacement_mm, "intensity_diff": intensity_diff}


# ══════════════════════════════════════════════════════════════════════════
# CSV 3: cross-modal per-frame amplitude, merged
# ══════════════════════════════════════════════════════════════════════════

def analyze_frame_to_frame(ply_dir: Path, mri_dir: Path,
                            frame_interval_ms: float | None,
                            unit_scale: float,
                            max_frames: int | None = None,
                            comparison_mode: str = "consecutive",
                            reference_index: int = 0,
                            mri_method: str = "simple",
                            threshold_pct: float = 50.0) -> list[dict]:
    if comparison_mode not in ("consecutive", "reference"):
        raise ValueError(f"comparison_mode must be 'consecutive' or 'reference', "
                          f"got {comparison_mode!r}")
    if mri_method not in ("simple", "demons"):
        raise ValueError(f"mri_method must be 'simple' or 'demons', got {mri_method!r}")

    ply_files = sorted(ply_dir.glob("*.ply"))
    if len(ply_files) < 2:
        raise ValueError(f"Need at least 2 .ply files in {ply_dir}")

    mri_files = find_frame_paths(mri_dir)
    mri_files, mri_instance_numbers = sort_frames_temporally(mri_files)
    if len(mri_files) < 2:
        raise ValueError(f"Need at least 2 MRI frames in {mri_dir}")

    n_ply, n_mri = len(ply_files), len(mri_files)
    n_sync = min(n_ply, n_mri)
    if n_ply != n_mri:
        print(f"[note] PLY has {n_ply} frames, MRI has {n_mri} -- using the "
              f"first {n_sync} of each.")
    if max_frames is not None and n_sync > max_frames:
        print(f"[note] Limiting to the first {max_frames} frames (of {n_sync} "
              f"available) per --max_frames.")
        n_sync = max_frames

    ply_time_ms = [i * frame_interval_ms if frame_interval_ms else "" for i in range(n_sync)]
    mri_time_ms = compute_time_ms(n_sync, frame_interval_ms)

    def mri_amplitude(img_a, img_b):
        if mri_method == "demons":
            amp = mri_pair_amplitude(img_a, img_b)
            return {"mri_mean_mm": amp["mean"], "mri_rms_mm": amp["rms"], "mri_max_mm": amp["max"]}
        amp = mri_pair_amplitude_simple(img_a, img_b, threshold_pct)
        return {"mri_centroid_displacement_mm": amp["centroid_displacement_mm"],
                "mri_intensity_diff": amp["intensity_diff"]}

    def zero_mri_amplitude():
        if mri_method == "demons":
            return {"mri_mean_mm": 0.0, "mri_rms_mm": 0.0, "mri_max_mm": 0.0}
        return {"mri_centroid_displacement_mm": 0.0, "mri_intensity_diff": 0.0}

    def empty_mri_amplitude():
        if mri_method == "demons":
            return {"mri_mean_mm": "", "mri_rms_mm": "", "mri_max_mm": ""}
        return {"mri_centroid_displacement_mm": "", "mri_intensity_diff": ""}

    rows = []

    if comparison_mode == "reference":
        reference_ply_pts = load_ply_points(ply_files[reference_index], unit_scale)
        reference_mri_img = strip_out_of_plane_geometry(read_dicom_as_image(mri_files[reference_index]))
        reference_mri_hash = hashlib.md5(
            sitk.GetArrayFromImage(reference_mri_img).tobytes()).hexdigest()[:12]
        print(f"[reference mode, mri_method={mri_method}] comparing every frame to "
              f"reference_index={reference_index}")

        for i in range(n_sync):
            ply_pts = load_ply_points(ply_files[i], unit_scale)
            mri_img = strip_out_of_plane_geometry(read_dicom_as_image(mri_files[i]))
            mri_array = sitk.GetArrayFromImage(mri_img)
            mri_hash = hashlib.md5(mri_array.tobytes()).hexdigest()[:12]
            identical_to_reference = (mri_hash == reference_mri_hash) and i != reference_index
            if identical_to_reference:
                print(f"    [warn] frame {i} ({mri_files[i].name}) IDENTICAL to reference.")

            row = {"frame_index": i, "time_ms": ply_time_ms[i], "mri_time_ms": mri_time_ms[i],
                   "ply_source_file": str(ply_files[i]), "mri_source_file": str(mri_files[i]),
                   "mri_instance_number": mri_instance_numbers[i],
                   "mri_pixel_hash": mri_hash, "mri_identical_to_reference": identical_to_reference}

            if i == reference_index:
                row.update({"ply_mean_mm": 0.0, "ply_rms_mm": 0.0, "ply_max_mm": 0.0})
                row.update(zero_mri_amplitude())
            else:
                ply_amp = pointcloud_pair_amplitude(reference_ply_pts, ply_pts)
                row.update({"ply_mean_mm": ply_amp["mean"], "ply_rms_mm": ply_amp["rms"],
                            "ply_max_mm": ply_amp["max"]})
                row.update(mri_amplitude(reference_mri_img, mri_img))

            rows.append(row)
            if i % 20 == 0:
                print(f"  processed {i + 1}/{n_sync}")

    else:  # consecutive
        prev_ply_pts, prev_mri_img, prev_mri_hash = None, None, None
        for i in range(n_sync):
            ply_pts = load_ply_points(ply_files[i], unit_scale)
            mri_img = strip_out_of_plane_geometry(read_dicom_as_image(mri_files[i]))
            mri_array = sitk.GetArrayFromImage(mri_img)
            mri_hash = hashlib.md5(mri_array.tobytes()).hexdigest()[:12]
            identical_to_previous = (mri_hash == prev_mri_hash)
            if identical_to_previous:
                print(f"    [warn] frame {i} ({mri_files[i].name}) IDENTICAL to previous.")

            row = {"frame_index": i, "time_ms": ply_time_ms[i], "mri_time_ms": mri_time_ms[i],
                   "ply_source_file": str(ply_files[i]), "mri_source_file": str(mri_files[i]),
                   "mri_instance_number": mri_instance_numbers[i],
                   "mri_pixel_hash": mri_hash, "mri_identical_to_previous": identical_to_previous}

            if i == 0:
                row.update({"ply_mean_mm": "", "ply_rms_mm": "", "ply_max_mm": ""})
                row.update(empty_mri_amplitude())
            else:
                ply_amp = pointcloud_pair_amplitude(prev_ply_pts, ply_pts)
                row.update({"ply_mean_mm": ply_amp["mean"], "ply_rms_mm": ply_amp["rms"],
                            "ply_max_mm": ply_amp["max"]})
                row.update(mri_amplitude(prev_mri_img, mri_img))

            rows.append(row)
            prev_ply_pts, prev_mri_img, prev_mri_hash = ply_pts, mri_img, mri_hash
            if i % 20 == 0:
                print(f"  processed {i + 1}/{n_sync}")

    return rows


# ══════════════════════════════════════════════════════════════════════════
# Extended compare: regression, Bland-Altman, time-resolved reliability
# ══════════════════════════════════════════════════════════════════════════

def load_csv_series(path: Path, value_column: str, frame_interval_ms: float = None) -> tuple[np.ndarray, np.ndarray]:
    times, values = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            
            if row.get(value_column) in (None, ""):
                continue  # e.g. frame 0 in consecutive mode has no value
            if frame_interval_ms is None:
                times.append(float(row["time_ms"]))
            else:
                times.append(float(row["frame_index"]) * frame_interval_ms)
            values.append(float(row[value_column]))
    return np.array(times), np.array(values)


def linear_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """y ~= slope*x + intercept. Returns slope, intercept, r_squared, rmse_mm
    (rmse of y vs. the fitted prediction, in the same units as y -- mm)."""
    slope, intercept = np.polyfit(x, y, deg=1)
    y_pred = slope * x + intercept
    residuals = y - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return {"slope": float(slope), "intercept": float(intercept),
            "r_squared": r_squared, "rmse_mm": rmse}


def bland_altman(x: np.ndarray, y: np.ndarray) -> dict:
    """Agreement between two measurement methods x and y (SAME units, e.g.
    both already in mm). bias_mm = mean(y - x) (systematic over/under-
    estimation of y relative to x). limits_of_agreement_mm = +/-1.96 * SD of
    the difference -- the range within which ~95% of individual differences
    are expected to fall."""
    diff = y - x
    bias = float(diff.mean())
    std_diff = float(diff.std())
    return {"bias_mm": bias, "std_diff_mm": std_diff,
            "loa_lower_mm": bias - 1.96 * std_diff, "loa_upper_mm": bias + 1.96 * std_diff}


def rolling_reliability(common_t: np.ndarray, a: np.ndarray, b: np.ndarray,
                         window_frames: int, step_frames: int) -> list[dict]:
    """Slides a window over the resampled (common_t, a, b) arrays, computing
    Pearson r and RMSE (of a linear fit within that window) per window --
    shows whether PLY-vs-MRI reliability is stable or drifts over time."""
    rows = []
    n = len(common_t)
    for start in range(0, max(1, n - window_frames + 1), step_frames):
        end = start + window_frames
        if end > n:
            break
        window_a, window_b = a[start:end], b[start:end]
        if window_a.std() < 1e-9 or window_b.std() < 1e-9:
            pearson_r = float("nan")
        else:
            pearson_r = float(np.corrcoef(window_a, window_b)[0, 1])
        fit = linear_fit(window_a, window_b)
        rows.append({
            "window_start_ms": float(common_t[start]),
            "window_end_ms": float(common_t[end - 1]),
            "window_center_ms": float((common_t[start] + common_t[end - 1]) / 2),
            "n_samples": end - start,
            "pearson_r": pearson_r,
            "rmse_mm": fit["rmse_mm"],
        })
    return rows


def compare_series(times_a, values_a, times_b, values_b,
                    max_lag_ms: float = 2000, resample_ms: float = 50):
    t_start = max(times_a.min(), times_b.min())
    t_end = min(times_a.max(), times_b.max())
    if t_end <= t_start:
        raise ValueError("The two series don't overlap in time.")

    common_t = np.arange(t_start, t_end, resample_ms)
    a_interp = np.interp(common_t, times_a, values_a)
    b_interp = np.interp(common_t, times_b, values_b)

    a_norm = (a_interp - a_interp.mean()) / (a_interp.std() + 1e-12)
    b_norm = (b_interp - b_interp.mean()) / (b_interp.std() + 1e-12)
    pearson_r = float(np.corrcoef(a_norm, b_norm)[0, 1])

    max_lag_samples = int(max_lag_ms / resample_ms)
    xcorr = correlate(a_norm, b_norm, mode="full") / len(a_norm)
    lags = np.arange(-len(a_norm) + 1, len(a_norm))
    valid = np.abs(lags) <= max_lag_samples
    best_idx = np.argmax(np.abs(xcorr[valid]))
    best_lag_ms = float(lags[valid][best_idx] * resample_ms)

    fit = linear_fit(a_interp, b_interp)
    agreement = bland_altman(a_interp, b_interp)

    summary = {
        "pearson_r": pearson_r,
        "best_lag_ms": best_lag_ms,
        "xcorr_at_best_lag": float(xcorr[valid][best_idx]),
        "n_samples_compared": len(common_t),
        "amplitude_a_p2p": float(values_a.max() - values_a.min()),
        "amplitude_b_p2p": float(values_b.max() - values_b.min()),
        "amplitude_a_std": float(values_a.std()),
        "amplitude_b_std": float(values_b.std()),
        **{f"regression_{k}": v for k, v in fit.items()},
        **agreement,
    }
    return summary, common_t, a_interp, b_interp


def write_csv_rows(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_f2f = sub.add_parser("frame_to_frame")
    p_f2f.add_argument("--ply_dir", required=True)
    p_f2f.add_argument("--mri_dir", required=True)
    p_f2f.add_argument("--output_csv", required=True)
    p_f2f.add_argument("--frame_interval_ms", type=float, default=None)
    p_f2f.add_argument("--unit_scale", type=float, default=1.0)
    p_f2f.add_argument("--max_frames", type=int, default=None)
    p_f2f.add_argument("--comparison_mode", choices=["consecutive", "reference"], default="consecutive")
    p_f2f.add_argument("--reference_index", type=int, default=0)
    p_f2f.add_argument("--mri_method", choices=["simple", "demons"], default="simple",
                        help="'simple' (default): registration-free centroid + intensity "
                             "difference -- can't fail to converge like Demons can for large "
                             "displacements. 'demons': deformable registration (more detailed "
                             "when it works, but saturates/produces junk output for frames far "
                             "from the reference).")
    p_f2f.add_argument("--threshold_pct", type=float, default=50.0,
                        help="Only used with --mri_method simple: percentile threshold for "
                             "the centroid mask")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--csv_a", required=True)
    p_cmp.add_argument("--column_a", required=True)
    p_cmp.add_argument("--csv_b", required=True)
    p_cmp.add_argument("--column_b", required=True)
    p_cmp.add_argument("--output_dir", required=True)
    p_cmp.add_argument("--max_lag_ms", type=float, default=2000)
    p_cmp.add_argument("--resample_ms", type=float, default=50)
    p_cmp.add_argument("--rolling_window_frames", type=int, default=20,
                        help="Rolling window size, in resampled (--resample_ms) samples")
    p_cmp.add_argument("--rolling_step_frames", type=int, default=5)
    p_cmp.add_argument("--frame_interval_ms", type=float, default=None)
    

    args = parser.parse_args()

    if args.command == "frame_to_frame":
        rows = analyze_frame_to_frame(
            Path(args.ply_dir), Path(args.mri_dir), args.frame_interval_ms,
            args.unit_scale, args.max_frames, args.comparison_mode, args.reference_index,
            args.mri_method, args.threshold_pct)
        write_csv_rows(rows, Path(args.output_csv))

    elif args.command == "compare":
        times_a, values_a = load_csv_series(Path(args.csv_a), args.column_a, args.frame_interval_ms)
        times_b, values_b = load_csv_series(Path(args.csv_b), args.column_b, args.frame_interval_ms)
        summary, common_t, a_interp, b_interp = compare_series(
            times_a, values_a, times_b, values_b, args.max_lag_ms, args.resample_ms)

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}\nSummary: {args.csv_a} [{args.column_a}]  vs.  "
              f"{args.csv_b} [{args.column_b}]\n{'=' * 60}")
        for k, v in summary.items():
            print(f"  {k:24s} {v}")
        write_csv_rows([summary], output_dir / "compare_summary.csv")

        fit = {k.replace("regression_", ""): v for k, v in summary.items() if k.startswith("regression_")}
        predicted_b = fit["slope"] * a_interp + fit["intercept"]
        over_time_rows = [
            {"time_ms": float(t), "value_a": float(a), "value_b": float(b),
             "value_b_predicted": float(pb), "residual_mm": float(b - pb)}
            for t, a, b, pb in zip(common_t, a_interp, b_interp, predicted_b)
        ]
        write_csv_rows(over_time_rows, output_dir / "compare_over_time.csv")

        rolling_rows = rolling_reliability(
            common_t, a_interp, b_interp, args.rolling_window_frames, args.rolling_step_frames)
        if rolling_rows:
            write_csv_rows(rolling_rows, output_dir / "compare_rolling.csv")
        else:
            print("[warn] Not enough samples for even one rolling window -- "
                  "lower --rolling_window_frames or check --resample_ms.")


if __name__ == "__main__":
    main()