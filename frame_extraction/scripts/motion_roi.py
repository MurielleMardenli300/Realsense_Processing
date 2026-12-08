"""
motion_roi.py - find the breathing region automatically from a sequence of
point clouds (no video needed) and keep only those points.

Adapts the motion-based mask of Goldstein, Schaetz & Avigal, "Chest Area
Segmentation in Depth Images of Sleeping Patients" (arXiv:2008.09773):
per-pixel Fourier analysis of depth -> keep what oscillates in the breathing
band -> morphological clean-up -> confidence accumulated over time segments.
Here the "pixels" are cells of a fixed grid laid over the clouds, so the
already-cropped .ply files are enough.

    python motion_roi.py --root /data/clouds --fps 30              # every <patient>/<sequence>
    python motion_roi.py /data/clouds/Patient1/2_Sagittal --fps 30  # one sequence
    python motion_roi.py --participant /data/11_22/raphael --fps 15  # every *_sag_nav_* subfolder
    python motion_roi.py --participant .../data/11_14/raphael --fps 15 --results_root .../motion_results
        -> .../motion_results/11_14/raphael/<sequence>_motion/
    python motion_roi.py ... --core 0.4     # tighten to where motion >= 40% of the maximum

Trigger: if a <sequence>.trigger.json is found (next to the folder, inside it,
or given with --trigger), only the clouds from "first_frame_index_after_trigger"
on are analysed and written. --no_trigger uses every cloud.

Steps, per sequence
  1. Grid      each cloud -> height map on a fixed grid in the plane of the two
               other axes (height = coordinate along --axis, the breathing
               direction; "auto" picks the axis with the most breathing motion).
  2. Clean     3x3 spatial median per frame; cells with steep height edges
               (flying pixels at body / bore borders) are masked out.
  3. Windows   sliding windows (--win_s, 50 % overlap). Per cell and window:
                 band ratio  R = power in --band (Hz) / power above 0.05 Hz
                 amplitude   A = 5-95th percentile range of the band-passed height
                 SNR         A / (noise std above 1.5 Hz)
                 agreement   |correlation| with the common breathing signal
                             (first principal component of the candidate cells)
               A cell passes a window if R, SNR and agreement are all above threshold.
               Windows with a sudden whole-body movement are skipped.
  4. Confidence  fraction of windows each cell passes (0..1).
  5. Mask      confidence >= --conf, opening/closing, holes filled, connected
               region with the most breathing amplitude kept, optionally
               tightened by --core, then dilated by --margin cells.
  6. Crop      points whose grid cell is in the mask -> <sequence><--suffix>/

Outputs in <sequence><suffix>/: the cropped .ply files (same names, all vertex
properties kept), motion_roi.png (maps + mask + breathing signal) and
motion_roi.npz / motion_roi.json (mask, grid, settings) to re-use or inspect.

Needs: numpy scipy matplotlib plyfile, and pcio.py in the same folder.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import re
import os
import sys
import time
import warnings

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from pcio import find_sequences, guess_scale, list_ply, natural_key, read_ply, read_xyz, write_ply  # noqa: E402
except ImportError:                     # same helpers saved under another name
    from pc_helpers import find_sequences, guess_scale, list_ply, natural_key, read_ply, read_xyz, write_ply  # noqa: E402

AXES = "xyz"


# ---------------------------------------------------------------------------
# 1. Height grid
# ---------------------------------------------------------------------------
def grid_setup(clouds, axis, cell):
    plane = [a for a in range(3) if a != axis]
    sample = np.concatenate([c[:: max(1, len(c) // 5000), plane] for c in clouds[:: max(1, len(clouds) // 50)]])
    lo = np.percentile(sample, 0.2, axis=0)
    hi = np.percentile(sample, 99.8, axis=0)
    if cell is None:
        cell = max((hi - lo).max() / 60.0, 1e-6)          # ~60 cells across the ROI
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    return plane, lo, float(cell), n


def cell_index(xy, lo, cell, n):
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    return ij, ok


def height_grid(clouds, axis, plane, lo, cell, n, min_pts=1):
    H = np.full((len(clouds), n[0], n[1]), np.nan, np.float32)
    for t, c in enumerate(clouds):
        ij, ok = cell_index(c[:, plane], lo, cell, n)
        flat = ij[ok, 0] * n[1] + ij[ok, 1]
        cnt = np.bincount(flat, minlength=n[0] * n[1])
        s = np.bincount(flat, weights=c[ok, axis], minlength=n[0] * n[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            h = s / cnt
        h[cnt < min_pts] = np.nan
        H[t] = h.reshape(n)
    return H


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------
def nan_median3(frame):
    """3x3 median ignoring NaN (NaN stays NaN where the centre is NaN)."""
    pad = np.pad(frame, 1, constant_values=np.nan)
    stack = np.stack([pad[i:i + frame.shape[0], j:j + frame.shape[1]] for i in range(3) for j in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(stack, 0)
    out[np.isnan(frame)] = np.nan
    return out


def fill_time(H, min_valid):
    """Interpolate short gaps in time; cells valid in < min_valid of frames -> all NaN."""
    T = H.shape[0]
    frac = np.isfinite(H).mean(0)
    keep = frac >= min_valid
    t = np.arange(T)
    out = np.full_like(H, np.nan)
    for i, j in zip(*np.nonzero(keep)):
        h = H[:, i, j]
        ok = np.isfinite(h)
        out[:, i, j] = h if ok.all() else np.interp(t, t[ok], h[ok])
    return out, keep


def edge_mask(mean_h, cell, max_slope):
    """Cells where the surface is steeper than max_slope (mm per mm): borders, flying pixels."""
    gy, gx = np.gradient(np.where(np.isfinite(mean_h), mean_h, np.nanmedian(mean_h)), cell)
    slope = np.hypot(gx, gy)
    edge = slope > max_slope
    # also the 1-cell rim of the valid area (partial cells are noisy)
    valid = np.isfinite(mean_h)
    rim = valid & ~ndimage.binary_erosion(valid)
    return ndimage.binary_dilation(edge, iterations=1) | rim


# ---------------------------------------------------------------------------
# 3. Per-window features
# ---------------------------------------------------------------------------
def window_features(X, fps, band, hf_cut=1.5):
    """X [T, C] heights of C cells in one window -> R, A, SNR, band-passed signals."""
    T = X.shape[0]
    t = np.arange(T)
    # remove linear trend per cell (slow drift, patient sinking into the table)
    A_ = np.vstack([t, np.ones(T)]).T
    coef, *_ = np.linalg.lstsq(A_, X, rcond=None)
    Xd = X - A_ @ coef
    F = np.fft.rfft(Xd * np.hanning(T)[:, None], axis=0)
    f = np.fft.rfftfreq(T, 1.0 / fps)
    P = np.abs(F) ** 2
    inband = (f >= band[0]) & (f <= band[1])
    above = f >= 0.05
    R = P[inband].sum(0) / np.maximum(P[above].sum(0), 1e-12)

    Fb = np.fft.rfft(Xd, axis=0)
    Fb[~inband] = 0
    Xb = np.fft.irfft(Fb, n=T, axis=0)                     # band-passed heights
    A = np.percentile(Xb, 95, 0) - np.percentile(Xb, 5, 0)

    Fh = np.fft.rfft(Xd, axis=0)
    hf = f >= min(hf_cut, 0.8 * f.max())
    Fh[~hf] = 0
    noise = np.fft.irfft(Fh, n=T, axis=0).std(0)
    return R, A, A / np.maximum(noise, 1e-6), Xb


def reference_signal(Xb, cand):
    """Common breathing signal: first principal component of the candidate cells."""
    Y = Xb[:, cand]
    if Y.shape[1] < 3:
        Y = Xb
    Y = Y - Y.mean(0)
    u, s, vt = np.linalg.svd(Y, full_matrices=False)
    ref = u[:, 0] * s[0]
    if np.median(vt[0]) < 0:          # orient like the majority of cells
        ref = -ref
    return ref


def correlation(Xb, ref):
    Xc = Xb - Xb.mean(0)
    r = ref - ref.mean()
    return (r @ Xc) / np.maximum(np.linalg.norm(r) * np.linalg.norm(Xc, axis=0), 1e-12)


# ---------------------------------------------------------------------------
# 5. Mask clean-up
# ---------------------------------------------------------------------------
def clean_mask(conf, amp, conf_thr, core, margin):
    m = conf >= conf_thr
    m = ndimage.binary_opening(m, iterations=1)
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n == 0:
        return m, m
    score = ndimage.sum(np.nan_to_num(amp), lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(score)))                # region with the most breathing motion
    resp = m.copy()
    if core > 0:
        a = np.where(m, np.nan_to_num(amp), 0)
        c = a >= core * a.max()
        lab, n = ndimage.label(c)
        if n:
            peak = np.unravel_index(np.argmax(a), a.shape)
            c = lab == lab[peak]
            m = ndimage.binary_fill_holes(ndimage.binary_closing(c, iterations=1)) & resp
    if margin > 0:
        m = ndimage.binary_dilation(m, iterations=margin)
    return m, resp


# ---------------------------------------------------------------------------
# Trigger: keep only the clouds recorded after the TTL trigger
# ---------------------------------------------------------------------------
def find_trigger_json(folder, explicit=None):
    if explicit:
        return explicit
    name = os.path.basename(os.path.normpath(folder))
    parent = os.path.dirname(os.path.normpath(folder))
    for cand in (os.path.join(parent, f"{name}.trigger.json"),
                 os.path.join(folder, f"{name}.trigger.json")):
        if os.path.isfile(cand):
            return cand
    inside = sorted(glob.glob(os.path.join(folder, "*.trigger.json")))
    if len(inside) == 1:
        return inside[0]
    # any .json next to the folder whose name starts with the folder name
    # (e.g. 2_sag_nav_1.json, 2_sag_nav_1_trigger.json) or whose "file" field
    # points at the recording of that name (data/.../2_sag_nav_1.db3)
    for cand in sorted(glob.glob(os.path.join(parent, "*.json"))):
        base = os.path.basename(cand)
        if base.split(".")[0] == name or base.startswith(name + "_") or base.startswith(name + "."):
            return cand
    for cand in sorted(glob.glob(os.path.join(parent, "*.json"))):
        try:
            with open(cand) as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            continue
        f = rec.get("file") if isinstance(rec, dict) else None
        if f and os.path.splitext(os.path.basename(f))[0] == name and "trigger" in rec:
            return cand
    return None


def frame_index(path, mode, offset):
    """Recording frame index of one .ply: the last number in its name (mode 'number')."""
    nums = re.findall(r"\d+", os.path.splitext(os.path.basename(path))[0])
    if not nums:
        raise ValueError(f"no frame number in file name {os.path.basename(path)}; use --frame_from position")
    return int(nums[-1]) + offset


def select_after_trigger(files, folder, args):
    """-> (files kept, info dict). Unchanged if no trigger file is found or --no_trigger."""
    if args.no_trigger:
        return files, None
    path = find_trigger_json(folder, args.trigger)
    if path is None:
        print("   no .trigger.json found -> using every cloud")
        return files, None
    with open(path) as fh:
        trig = json.load(fh)
    first = int(trig["trigger"]["first_frame_index_after_trigger"])
    if args.frame_from == "position":
        idx = [k + args.index_offset for k in range(len(files))]
    else:
        idx = [frame_index(f, "number", args.index_offset) for f in files]
    keep = [f for f, i in zip(files, idx) if i >= first]
    if args.use_trigger_length:
        dur = trig.get("summary", {}).get("length_after_trigger_s")
        fps = trig.get("stream", {}).get("fps") or args.fps
        if dur:
            last = first + int(round(dur * fps)) - 1
            keep = [f for f, i in zip(files, idx) if first <= i <= last]
    if not keep:
        raise ValueError(f"no cloud has frame index >= {first} ({path}); check --frame_from / --index_offset")
    print(f"   trigger file {os.path.basename(path)}: first frame after trigger = {first} -> "
          f"{len(keep)}/{len(files)} clouds kept, starting at {os.path.basename(keep[0])}")
    return keep, {"trigger_file": os.path.abspath(path), "first_frame_index_after_trigger": first,
                  "first_file_kept": os.path.basename(keep[0]), "clouds_before_trigger_skipped":
                  len(files) - len(keep)}


# ---------------------------------------------------------------------------
# One sequence
# ---------------------------------------------------------------------------
def choose_axis(clouds, fps, band, cell):
    """Axis along which the surface shows the most breathing-band motion."""
    best, scores = 1, {}
    sub = clouds[: min(len(clouds), int(60 * fps))]
    for ax in range(3):
        plane, lo, c, n = grid_setup(sub, ax, cell)
        H, keep = fill_time(height_grid(sub, ax, plane, lo, c, n), 0.9)
        if keep.sum() < 10:
            scores[AXES[ax]] = 0.0
            continue
        R, A, snr, _ = window_features(H[:, keep], fps, band)
        scores[AXES[ax]] = float(np.median(A[R > 0.5])) if (R > 0.5).any() else 0.0
    best = max(scores, key=scores.get)
    return AXES.index(best), scores


def output_dir(folder, args):
    """<sequence><suffix> next to the data, or with --results_root:
    <results_root>/<date>/<participant>/<sequence><suffix>, where date and
    participant are the two folder names above the sequence folder
    (data/11_14/raphael/2_sag_nav_reg -> results_root/11_14/raphael/2_sag_nav_reg_motion)."""
    folder = os.path.normpath(os.path.abspath(folder))
    seq = os.path.basename(folder)
    if not args.results_root:
        return folder + args.suffix
    participant = os.path.basename(os.path.dirname(folder))
    date = os.path.basename(os.path.dirname(os.path.dirname(folder)))
    return os.path.join(args.results_root, date, participant, seq + args.suffix)


def motion_roi(folder, args):
    files = list_ply(folder)
    files, trig_info = select_after_trigger(files, folder, args)
    print(f"   {len(files)} .ply files, reading...")
    # Keep only a random subset of points per cloud (float32): enough for a
    # height grid, and thousands of full clouds would not fit in memory.
    rng = np.random.default_rng(0)
    clouds, scale, t0 = [], None, time.time()
    for k, f in enumerate(files):
        xyz = read_xyz(f)
        if scale is None:
            scale = guess_scale(xyz)
        if len(xyz) > args.max_points:
            xyz = xyz[rng.choice(len(xyz), args.max_points, replace=False)]
        clouds.append((xyz * scale).astype(np.float32))
        if (k + 1) % 500 == 0 or k + 1 == len(files):
            el = time.time() - t0
            print(f"   read {k + 1}/{len(files)}  ({el:.0f} s, ~{el / (k + 1) * (len(files) - k - 1):.0f} s left)")
    T, fps = len(clouds), args.fps
    if T < 2 * fps * args.win_s / 2:
        print(f"   note: only {T / fps:.1f} s of data; window shortened")
    band = tuple(args.band)

    if args.axis == "auto":
        axis, scores = choose_axis(clouds, fps, band, args.cell)
        print(f"   breathing axis: {AXES[axis]}   (median band amplitude per axis, mm: "
              + ", ".join(f"{k}={v:.2f}" for k, v in scores.items()) + ")")
    else:
        axis = AXES.index(args.axis)

    plane, lo, cell, n = grid_setup(clouds, axis, args.cell)
    H = height_grid(clouds, axis, plane, lo, cell, n)
    del clouds                                              # free memory; files are re-read to crop
    H = np.stack([nan_median3(h) for h in H])
    H, keep = fill_time(H, args.min_valid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # never-seen cells -> NaN
        mean_h = np.nanmean(H, 0)
    edges = edge_mask(mean_h, cell, args.max_slope) & keep
    usable = keep & ~edges
    cells = np.nonzero(usable.ravel())[0]
    if cells.size < 10:
        raise ValueError("fewer than 10 usable grid cells - check --cell / --min_valid")
    X = H.reshape(T, -1)[:, cells].astype(np.float64)

    # sudden whole-body movement: median absolute frame-to-frame jump
    jump = np.r_[0, np.median(np.abs(np.diff(X, axis=0)), 1)]
    jump_thr = np.median(jump) + 8 * 1.4826 * np.median(np.abs(jump - np.median(jump))) + 1e-9

    win = int(round(min(args.win_s * fps, T)))
    step = max(1, win // 2)
    starts = list(range(0, max(T - win, 0) + 1, step))
    passes = np.zeros(cells.size)
    amp_sum = np.zeros(cells.size)
    R_sum = np.zeros(cells.size)
    used = 0
    for s in starts:
        if (jump[s + 1: s + win] > jump_thr).any():
            continue                                        # body moved: skip window
        R, A, snr, Xb = window_features(X[s: s + win], fps, band)
        cand = (R > args.min_ratio) & (snr > args.min_snr)
        ref = reference_signal(Xb, cand)
        rho = np.abs(correlation(Xb, ref))
        ok = cand & (rho > args.min_corr)
        passes += ok
        amp_sum += A
        R_sum += R
        used += 1
    if used == 0:
        raise ValueError("every window contained a large movement; try a larger --win_s")

    def to_map(v):
        m = np.full(n[0] * n[1], np.nan)
        m[cells] = v
        return m.reshape(n)

    conf = to_map(passes / used)
    amp = to_map(amp_sum / used)
    ratio = to_map(R_sum / used)
    mask, resp = clean_mask(np.nan_to_num(conf), amp, args.conf, args.core, args.margin)

    # breathing signal of the final mask
    in_mask = mask.ravel()[cells]
    sig = X[:, in_mask].mean(1) if in_mask.any() else np.zeros(T)

    # ---- crop the clouds ------------------------------------------------------
    out_dir = output_dir(folder, args)
    os.makedirs(out_dir, exist_ok=True)
    kept = []
    print(f"   writing cropped clouds to {out_dir} ...")
    written = {os.path.basename(f) for f in files}
    stale = [f for f in os.listdir(out_dir) if f.lower().endswith(".ply") and f not in written]
    if stale:
        print(f"   warning: {out_dir} already holds {len(stale)} other .ply files from an earlier run "
              "(e.g. clouds before the trigger); delete them or use another --suffix")
    for k, f in enumerate(files):
        xyz_raw, vertex = read_ply(f)
        p = xyz_raw * scale
        ij, ok = cell_index(p[:, plane], lo, cell, n)
        ok &= np.isfinite(p).all(1)
        keep_pts = np.zeros(len(p), bool)
        keep_pts[ok] = mask[ij[ok, 0], ij[ok, 1]]
        write_ply(os.path.join(out_dir, os.path.basename(f)), vertex, keep_pts)
        kept.append(keep_pts.mean() if len(p) else 0.0)
        if (k + 1) % 1000 == 0:
            print(f"   wrote {k + 1}/{len(files)}")

    meta = {
        "source_folder": os.path.abspath(folder), "n_clouds": T, "fps": fps,
        "trigger": trig_info,
        "axis": AXES[axis], "grid_plane": AXES[plane[0]] + AXES[plane[1]],
        "grid_origin_mm": lo.tolist(), "grid_cell_mm": cell, "grid_shape": n.tolist(),
        "units_scale_to_mm": scale, "windows_used": used, "windows_total": len(starts),
        "mask_cells": int(mask.sum()), "mask_area_cm2": float(mask.sum() * cell ** 2 / 100),
        "mean_kept_fraction": float(np.mean(kept)),
        "mask_amp_mean_mm": float(np.nanmean(np.where(mask, amp, np.nan))) if mask.any() else None,
        "mask_amp_max_mm": float(np.nanmax(np.where(mask, amp, np.nan))) if mask.any() else None,
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()
                     if k not in ("paths", "root")},
    }
    with open(os.path.join(out_dir, "motion_roi.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    np.savez_compressed(os.path.join(out_dir, "motion_roi.npz"), mask=mask, respiratory_mask=resp,
                        confidence=conf, amplitude=amp, band_ratio=ratio, mean_height=mean_h,
                        origin=lo, cell=cell, plane=np.array(plane), axis=axis)
    _figure(out_dir, folder, meta, mean_h, ratio, amp, conf, mask, resp, lo, cell, plane, axis, sig, fps)
    return meta


def _figure(out_dir, folder, meta, mean_h, ratio, amp, conf, mask, resp, lo, cell, plane, axis, sig, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n0, n1 = mask.shape
    ext = [lo[0], lo[0] + n0 * cell, lo[1], lo[1] + n1 * cell]
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.45])
    panels = [(mean_h, "mean height (mm)", "viridis"), (ratio, "breathing-band power ratio", "magma"),
              (amp, "breathing amplitude (mm)", "magma"), (conf, "confidence (fraction of windows)", "magma")]
    for k, (img, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(img.T, origin="lower", extent=ext, cmap=cmap)
        ax.contour(np.linspace(ext[0], ext[1], n0), np.linspace(ext[2], ext[3], n1), mask.T.astype(float),
                   levels=[0.5], colors="cyan", linewidths=1.5)
        if resp is not None and (resp != mask).any():
            ax.contour(np.linspace(ext[0], ext[1], n0), np.linspace(ext[2], ext[3], n1),
                       resp.T.astype(float), levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{AXES[plane[0]]} (mm)")
        if k == 0:
            ax.set_ylabel(f"{AXES[plane[1]]} (mm)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[1, :])
    t = np.arange(len(sig)) / fps
    ax.plot(t, sig - np.median(sig), lw=1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"mean {AXES[axis]} in mask (mm)")
    name = "/".join(os.path.normpath(folder).replace("\\", "/").split("/")[-2:])
    fig.suptitle(f"{name}  -  mask {meta['mask_area_cm2']:.0f} cm², {100 * meta['mean_kept_fraction']:.0f}% of "
                 f"points kept, mean amplitude {meta['mask_amp_mean_mm'] or 0:.2f} mm   "
                 "(cyan = final mask, dashed = full breathing region)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "motion_roi.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Sequence folders of .ply files")
    ap.add_argument("--root", help="Or: process every <root>/<patient>/<sequence>")
    ap.add_argument("--participant", nargs="+", default=None,
                    help="Or: participant folder(s); every sub-folder matching --seq_pattern is "
                         "processed, with its trigger .json taken from the participant folder")
    ap.add_argument("--seq_pattern", default="*_sag_nav_*",
                    help="Sub-folders processed with --participant (default *_sag_nav_*)")
    ap.add_argument("--fps", type=float, required=True, help="Frame rate of the clouds")
    ap.add_argument("--axis", default="auto", choices=["auto", "x", "y", "z"],
                    help="Breathing direction (default: auto-detect)")
    ap.add_argument("--band", type=float, nargs=2, default=[0.1, 0.7], metavar=("LO", "HI"),
                    help="Breathing band in Hz (default 0.1-0.7 = 6-42 breaths/min)")
    ap.add_argument("--win_s", type=float, default=20.0, help="Window length in s (default 20)")
    ap.add_argument("--cell", type=float, default=None, help="Grid cell in mm (default: ROI/60)")
    ap.add_argument("--min_valid", type=float, default=0.7, help="Cell must have points in this share of frames")
    ap.add_argument("--max_slope", type=float, default=2.0, help="Steeper cells are treated as edges (mm/mm)")
    ap.add_argument("--min_ratio", type=float, default=0.5, help="Min breathing-band power ratio")
    ap.add_argument("--min_snr", type=float, default=3.0, help="Min amplitude / high-frequency noise")
    ap.add_argument("--min_corr", type=float, default=0.5, help="Min |correlation| with the breathing signal")
    ap.add_argument("--conf", type=float, default=0.6, help="Min fraction of windows a cell must pass")
    ap.add_argument("--core", type=float, default=0.0,
                    help="Keep only where amplitude >= core x max (e.g. 0.4); 0 = whole breathing region")
    ap.add_argument("--margin", type=int, default=0, help="Grow the final mask by this many cells")
    ap.add_argument("--max_points", type=int, default=12000,
                    help="Points kept per cloud for the analysis (cropping uses all points)")
    ap.add_argument("--suffix", default="_motion", help="Output folder suffix (default _motion)")
    ap.add_argument("--results_root", default="/home/rayan/Desktop/MOTION_PROJECT/camera/Realsense_Processing/frame_extraction/motion_results",
                    help="Save to <results_root>/<date>/<participant>/<sequence><suffix> instead of "
                         "next to the data (date and participant = the folders above the sequence)")
    ap.add_argument("--trigger", default=None, help="Trigger .json (default: <sequence>.trigger.json "
                    "next to or inside the sequence folder)")
    ap.add_argument("--no_trigger", action="store_true", help="Ignore the trigger file, use every cloud")
    ap.add_argument("--frame_from", choices=["number", "position"], default="number",
                    help="Frame index of a cloud = the number in its file name (default) "
                         "or its position in the sorted list")
    ap.add_argument("--index_offset", type=int, default=0,
                    help="Added to that index, e.g. -1 if point_cloud1.ply is frame 0")
    ap.add_argument("--use_trigger_length", action="store_true",
                    help="Also stop after summary.length_after_trigger_s seconds")
    args = ap.parse_args()

    folders = list(args.paths)
    if args.root:
        folders += [f for _, _, f in find_sequences(args.root)
                    if not f.rstrip("/\\").endswith(args.suffix)]
    for part in args.participant or []:
        subs = sorted((os.path.join(part, d) for d in os.listdir(part)
                       if os.path.isdir(os.path.join(part, d)) and fnmatch.fnmatch(d, args.seq_pattern)
                       and not d.endswith(args.suffix) and list_ply(os.path.join(part, d))),
                      key=lambda f: natural_key(os.path.basename(f)))
        print(f"{part}: {len(subs)} sequence folders matching {args.seq_pattern}"
              + (": " + ", ".join(os.path.basename(f) for f in subs) if subs else ""))
        folders += subs
    if not folders:
        raise SystemExit("Give sequence folders, --participant or --root")
    if args.trigger and len(folders) > 1:
        raise SystemExit("--trigger names one file: use it with a single sequence folder only")

    for folder in folders:
        print(f"[{folder}]")
        try:
            m = motion_roi(folder, args)
        except Exception as exc:
            print(f"   failed: {exc}")
            continue
        print(f"   mask {m['mask_area_cm2']:.0f} cm² ({m['mask_cells']} cells of {m['grid_cell_mm']:.1f} mm), "
              f"{100 * m['mean_kept_fraction']:.0f}% of points kept, amplitude mean "
              f"{m['mask_amp_mean_mm'] or 0:.2f} / max {m['mask_amp_max_mm'] or 0:.2f} mm, "
              f"{m['windows_used']}/{m['windows_total']} windows used")


if __name__ == "__main__":
    main()