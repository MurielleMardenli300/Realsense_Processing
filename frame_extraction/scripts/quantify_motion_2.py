"""
quantify_motion.py - breathing-motion amplitude of the motion-extracted point
clouds (output of motion_roi.py), in units that can be compared across participants.

    python quantify_motion.py --root /data/clouds                 # every <participant>/<sequence>_motion
    python quantify_motion.py /data/clouds/raphael/3_sag_dyn_reg_motion --fps 15
    python quantify_motion.py --root /data/clouds --suffix _motion_wide

fps, breathing axis and grid cell are taken from motion_roi.json when present.

Metrics (per sequence; per-cycle values are summarised as mean / SD / CV)
 Breathing signal = mean surface height over the cells seen in >= 90 % of the
 clouds, oriented so that inhalation is positive.

 1. Per-cycle displacement (Imano et al. 2020; SGRT practice)
    amp_mm             end-inhale minus end-exhale mean surface displacement
    top_amp_mm         same, but over the --top_area_cm2 most-moving surface only
                       (independent of how large each participant's ROI is)
    vol_ml             swept volume = displacement integrated over the ROI area
                       (Sharp et al. 2017 integrate the surface the same way; an
                       uncalibrated proxy of tidal volume, depends on ROI size)
    Ti, Te, Ttot, Ti/Ttot, rate_bpm   inspiratory / expiratory timing (inspiration
                       starts when the signal rises 10 % of the breath above end-exhale)
 2. Regional map (Aliverti et al. 2022: displacement magnitude maps)
    region_amp_max_mm  largest end-inhale - end-exhale displacement of a 3x3-cell patch
    region_amp_p95_mm  95th percentile over the cells
 3. Surface-to-surface 3D distances between the phase-averaged end-exhale and
    end-inhale clouds (points of all frames within +-10 % of a cycle around
    each trough / peak, so they are dense even if each frame is sparse)
    m3c2_*             M3C2 distance along local surface normals (Lague, Brodu &
                       Leroux 2013) at core points every --core_spacing mm:
                       mean, median, p95, max, and the share of core points whose
                       change exceeds the 95 % level of detection (LoD95)
    c2c_*              cloud-to-cloud nearest-neighbour distance end-inhale ->
                       end-exhale (CloudCompare's C2C): mean, p95, Hausdorff
                       (C2C underestimates motion along the surface normal; M3C2 does not)
 4. Stability
    drift_ee_mm_per_min  baseline drift: slope of the end-exhale level over time
    amp_cv, period_cv    breath-to-breath variability

Outputs
  <sequence>/motion_metrics/metrics.json, cycles.csv, signal.png, maps.png,
                            m3c2.ply (core points + distance + LoD, open in CloudCompare)
  <root>/motion_amplitude_summary.csv          one row per sequence
  <root>/motion_amplitude_per_participant.csv  mean over each participant's sequences
  <root>/motion_amplitude_comparison.png       per-cycle amplitude per participant

Grid cells are sized so each holds ~--pts_per_cell points per cloud (sparse clouds
get larger cells). Compare participants with similar cell sizes: very coarse cells
smooth the peak and slightly lower region_amp_max_mm and top_amp_mm.

Needs: numpy scipy matplotlib plyfile (pandas optional), pcio.py + motion_roi.py in this folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings

import numpy as np
from scipy import ndimage
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from pcio import guess_scale, list_ply, natural_key, read_xyz  # noqa: E402
except ImportError:
    from pc_helpers import guess_scale, list_ply, natural_key, read_xyz  # noqa: E402
from motion_roi import fill_time, grid_setup, height_grid, nan_median3  # noqa: E402

AXES = "xyz"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load(folder, max_points, rng):
    files = list_ply(folder)
    clouds, scale = [], None
    for k, f in enumerate(files):
        xyz = read_xyz(f)
        if scale is None:
            scale = guess_scale(xyz) if len(xyz) else 1000.0
        if len(xyz) > max_points:
            xyz = xyz[rng.choice(len(xyz), max_points, replace=False)]
        clouds.append((xyz * scale).astype(np.float32))
        if (k + 1) % 1000 == 0:
            print(f"   read {k + 1}/{len(files)}")
    return files, clouds, scale


def density_cell(clouds, axis, cell, pts_per_cell, explicit=False):
    """Grid cell (mm) large enough to hold ~pts_per_cell points per cloud on average.

    Sparse clouds (a few hundred points) need larger cells than motion_roi used;
    an explicit --cell is kept as given.
    """
    if explicit:
        return cell
    plane = [a for a in range(3) if a != axis]
    sample = [c for c in clouds[:: max(1, len(clouds) // 100)] if len(c)]
    pooled = np.concatenate(sample)[:, plane]
    fine = 2.0                                                        # mm
    occ = np.unique(np.floor(pooled / fine).astype(np.int64), axis=0)
    area = len(occ) * fine ** 2                                       # surface footprint, mm^2
    n_med = np.median([len(c) for c in sample])
    needed = np.sqrt(area * pts_per_cell / max(n_med, 1))
    return float(max(cell or 0.0, needed))


def roi_settings(folder):
    p = os.path.join(folder, "motion_roi.json")
    if os.path.isfile(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


# ---------------------------------------------------------------------------
# Breathing signal and cycles
# ---------------------------------------------------------------------------
def lowpass(x, fps, hi):
    sos = butter(2, min(hi / (fps / 2), 0.99), "low", output="sos")
    return sosfiltfilt(sos, x)


def bandpass(x, fps, lo, hi):
    sos = butter(2, [lo / (fps / 2), min(hi / (fps / 2), 0.99)], "band", output="sos")
    return sosfiltfilt(sos, x)


def dominant_period(x, fps, lo, hi):
    n = 8 * len(x)
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fps)
    band = (f >= lo) & (f <= hi)
    return 1.0 / f[band][np.argmax(p[band])]


def inhale_sign(sig_b):
    """+1 if inhalation increases the height. End-exhale is the longer, flatter
    plateau of quiet breathing, so the extreme where the signal dwells longer is
    taken as end-exhale."""
    lo, hi = np.percentile(sig_b, [5, 95])
    rng = hi - lo
    top = (sig_b > hi - 0.25 * rng).mean()
    bot = (sig_b < lo + 0.25 * rng).mean()
    return 1 if bot >= top else -1


def detect_cycles(sig_b, period_frames):
    """Troughs (end-exhale) and peaks (end-inhale) of the oriented signal; returns
    a list of (trough, peak, next_trough) frame triplets."""
    rng = np.percentile(sig_b, 95) - np.percentile(sig_b, 5)
    dist = max(int(0.5 * period_frames), 1)
    pk, _ = find_peaks(sig_b, distance=dist, prominence=0.3 * rng)
    tr, _ = find_peaks(-sig_b, distance=dist, prominence=0.3 * rng)
    cycles = []
    for a, b in zip(tr[:-1], tr[1:]):
        inside = pk[(pk > a) & (pk < b)]
        if len(inside) == 1:
            cycles.append((int(a), int(inside[0]), int(b)))
        elif len(inside) > 1:                       # keep the highest peak
            cycles.append((int(a), int(inside[np.argmax(sig_b[inside])]), int(b)))
    return cycles, pk, tr


def around(i, w, T):
    return slice(max(i - w, 0), min(i + w + 1, T))


def nan_box3(a):
    ok = np.isfinite(a)
    num = ndimage.uniform_filter(np.where(ok, a, 0.0), 3, mode="constant")
    den = ndimage.uniform_filter(ok.astype(float), 3, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


# ---------------------------------------------------------------------------
# 3D surface distances
# ---------------------------------------------------------------------------
def voxel_down(p, voxel):
    key = np.floor(p / voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return p[np.sort(idx)]


def m3c2(cloud1, cloud2, core, normal_scale, proj_diam, max_depth, orient, reg=0.0):
    """M3C2 (Lague et al. 2013): distance cloud1 -> cloud2 along normals at core points.

    normals: PCA of cloud1 within normal_scale/2, oriented with `orient` (unit vector);
    projection: points within a cylinder of diameter proj_diam and half-length
    max_depth around the normal; distance = mean(cloud2 proj) - mean(cloud1 proj);
    LoD95 = 1.96 * sqrt(s1^2/n1 + s2^2/n2 + reg^2).
    """
    t1, t2 = cKDTree(cloud1), cKDTree(cloud2)
    r_n = normal_scale / 2
    r_q = np.hypot(proj_diam / 2, max_depth)
    n_core = len(core)
    dist = np.full(n_core, np.nan)
    lod = np.full(n_core, np.nan)
    normals = np.full((n_core, 3), np.nan)
    for k in range(n_core):                       # neighbours queried per core point: low memory
        nb_n = t1.query_ball_point(core[k], r_n)
        if len(nb_n) < 10:
            continue
        q = cloud1[nb_n]
        w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T))
        n = v[:, 0]
        if n @ orient < 0:
            n = -n
        normals[k] = n
        proj = []
        for cloud, tree in ((cloud1, t1), (cloud2, t2)):
            nb = tree.query_ball_point(core[k], r_q)
            if len(nb) < 4:
                proj.append(None)
                continue
            d = cloud[nb] - core[k]
            along = d @ n
            radial = np.linalg.norm(d - np.outer(along, n), axis=1)
            sel = along[(radial <= proj_diam / 2) & (np.abs(along) <= max_depth)]
            proj.append(sel if len(sel) >= 4 else None)
        if proj[0] is None or proj[1] is None:
            continue
        dist[k] = proj[1].mean() - proj[0].mean()
        lod[k] = 1.96 * np.sqrt(proj[0].var() / len(proj[0]) + proj[1].var() / len(proj[1]) + reg ** 2)
    return dist, lod, normals


def c2c(a, b):
    """Nearest-neighbour distances a -> b and b -> a."""
    return cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]


def write_m3c2_ply(path, core, dist, lod):
    from plyfile import PlyData, PlyElement
    ok = np.isfinite(dist)
    v = np.zeros(ok.sum(), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                  ("m3c2_mm", "f4"), ("lod95_mm", "f4"), ("significant", "u1")])
    v["x"], v["y"], v["z"] = core[ok].T
    v["m3c2_mm"], v["lod95_mm"] = dist[ok], lod[ok]
    v["significant"] = np.abs(dist[ok]) > lod[ok]
    PlyData([PlyElement.describe(v, "vertex")]).write(path)


# ---------------------------------------------------------------------------
# One sequence
# ---------------------------------------------------------------------------
def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"mean": np.nan, "sd": np.nan, "cv": np.nan, "median": np.nan, "n": 0}
    m = v.mean()
    sd = v.std(ddof=1) if v.size > 1 else np.nan
    return {"mean": float(m), "sd": float(sd), "cv": float(sd / m) if v.size > 1 and m else np.nan,
            "median": float(np.median(v)), "n": int(v.size)}


def analyse(folder, args):
    meta = roi_settings(folder)
    fps = args.fps or meta.get("fps")
    if not fps:
        raise ValueError("no fps: pass --fps (or keep motion_roi.json in the folder)")
    axis = AXES.index(args.axis or meta.get("axis", "y"))
    cell_arg = args.cell or meta.get("grid_cell_mm")
    rng = np.random.default_rng(0)

    files, clouds, scale = load(folder, args.max_points, rng)
    T = len(clouds)
    n_pts = np.array([len(c) for c in clouds])
    if T < 3 * fps * 2:
        raise ValueError(f"only {T} clouds ({T / fps:.1f} s): too short")

    # ---- height grid and breathing signal -------------------------------------
    cell_arg = density_cell(clouds, axis, cell_arg, args.pts_per_cell, explicit=args.cell is not None)
    plane, lo, cell, n = grid_setup([c for c in clouds if len(c)], axis, cell_arg)
    H = height_grid(clouds, axis, plane, lo, cell, n)
    H0 = np.stack([nan_median3(h) for h in H])
    H, stable = fill_time(H0, 0.9)
    if stable.sum() < 5:
        H, stable = fill_time(H0, 0.6)
    if stable.sum() < 5:
        raise ValueError("fewer than 5 grid cells are seen in most clouds")
    cell_area = cell ** 2                                           # mm^2
    area_cm2 = stable.sum() * cell_area / 100
    X = H[:, stable].astype(np.float64)                             # [T, cells]
    sig = X.mean(1)

    band = tuple(args.band)
    sig_b = bandpass(sig, fps, *band)
    sign = {"auto": None, "+1": 1, "-1": -1}[args.inhale_sign] or inhale_sign(sig_b)
    sig_b, sig_l = sign * sig_b, sign * lowpass(sig, fps, band[1] * 1.5)
    Xs = sign * X

    period = dominant_period(sig_b, fps, *band) * fps                # frames
    cycles, pk, tr = detect_cycles(sig_b, period)
    if len(cycles) < 2:
        raise ValueError(f"only {len(cycles)} complete breathing cycles detected")
    w = max(1, int(round(0.1 * period)))                             # +-10 % of a cycle

    # ---- per-cycle metrics -----------------------------------------------------
    rows, disp_maps = [], []
    n_top = max(1, int(round(args.top_area_cm2 * 100 / cell_area)))
    def onset(trough, peak):
        """Start of inspiration: last frame before the peak still within 10 % of the
        amplitude above the end-exhale level (a trough sits mid-plateau otherwise)."""
        seg = sig_l[trough: peak + 1]
        lvl = seg.min() + 0.1 * (sig_l[peak] - seg.min())
        below = np.nonzero(seg <= lvl)[0]
        return trough + (int(below[-1]) if below.size else 0)

    for a, p, b in cycles:
        p = int(a + np.argmax(sig_l[a: b + 1]))                      # refine peak on the unfiltered signal
        nxt = int(b + np.argmax(sig_l[b: max(min(b + int(period), T), b + 1)]))   # next end-inhale
        on_a, on_b = onset(a, p), onset(b, nxt)
        ee = 0.5 * (Xs[around(a, w, T)].mean(0) + Xs[around(b, w, T)].mean(0))   # per cell
        ei = Xs[around(p, w, T)].mean(0)
        d = ei - ee                                                   # per-cell displacement (mm)
        disp_maps.append(d)
        top = np.sort(d)[::-1][:n_top]
        Ti, Te = (p - on_a) / fps, (on_b - p) / fps
        rows.append({
            "start_s": a / fps, "amp_mm": float(d.mean()), "top_amp_mm": float(top.mean()),
            "vol_ml": float(d.sum() * cell_area / 1000.0),
            "signal_amp_mm": float(sig_l[p] - 0.5 * (sig_l[a] + sig_l[b])),
            "Ti_s": Ti, "Te_s": Te, "Ttot_s": Ti + Te, "Ti_Ttot": Ti / (Ti + Te),
            "rate_bpm": 60.0 / (Ti + Te)})

    D = np.mean(disp_maps, 0)
    dmap = np.full(n, np.nan)
    dmap[stable] = D
    dmap_s = nan_box3(dmap)

    # baseline drift of end-exhale (and end-inhale) levels, mm/min
    t_ee = np.array([c[0] for c in cycles] + [cycles[-1][2]]) / fps
    y_ee = np.array([sig_l[c[0]] for c in cycles] + [sig_l[cycles[-1][2]]])
    t_ei = np.array([c[1] for c in cycles]) / fps
    y_ei = np.array([sig_l[c[1]] for c in cycles])
    drift_ee = np.polyfit(t_ee, y_ee, 1)[0] * 60 if len(t_ee) > 2 else np.nan
    drift_ei = np.polyfit(t_ei, y_ei, 1)[0] * 60 if len(t_ei) > 2 else np.nan

    # ---- dense phase-averaged clouds -> M3C2 / C2C -----------------------------
    ee_frames = sorted({f for c in cycles for i in (c[0], c[2]) for f in range(max(i - w, 0), min(i + w + 1, T))})
    ei_frames = sorted({f for c in cycles for f in range(max(c[1] - w, 0), min(c[1] + w + 1, T))})

    def dense(frames):
        frames = frames if len(frames) <= args.max_phase_frames else \
            list(np.array(frames)[np.linspace(0, len(frames) - 1, args.max_phase_frames).astype(int)])
        pts = np.concatenate([read_xyz(files[f]) * scale for f in frames])
        if len(pts) > args.max_phase_points:
            pts = pts[rng.choice(len(pts), args.max_phase_points, replace=False)]
        return pts, len(frames)

    cloud_ee, n_ee = dense(ee_frames)
    cloud_ei, n_ei = dense(ei_frames)
    core = voxel_down(cloud_ee, args.core_spacing)
    orient = np.zeros(3)
    orient[axis] = sign                                               # inhale direction
    md, lod, _ = m3c2(cloud_ee, cloud_ei, core, args.normal_scale, args.proj_diam, args.max_depth, orient)
    ok = np.isfinite(md)
    d12, d21 = c2c(subsample(cloud_ei, 200000, rng), subsample(cloud_ee, 200000, rng))

    out = os.path.join(folder, "motion_metrics")
    os.makedirs(out, exist_ok=True)
    write_m3c2_ply(os.path.join(out, "m3c2.ply"), core, md, lod)

    s = {k: stats([r[k] for r in rows]) for k in rows[0] if k != "start_s"}
    res = {
        "folder": os.path.abspath(folder), "n_clouds": T, "duration_s": T / fps, "fps": fps,
        "axis": AXES[axis], "inhale_sign": sign, "grid_cell_mm": cell, "roi_area_cm2": float(area_cm2),
        "points_per_cloud_mean": float(n_pts.mean()), "n_cycles": len(cycles),
        # per-cycle displacement / volume / timing
        "amp_mm": s["amp_mm"]["mean"], "amp_sd_mm": s["amp_mm"]["sd"], "amp_cv": s["amp_mm"]["cv"],
        "top_amp_mm": s["top_amp_mm"]["mean"], "top_amp_sd_mm": s["top_amp_mm"]["sd"],
        "top_area_cm2": n_top * cell_area / 100,
        "vol_ml": s["vol_ml"]["mean"], "vol_sd_ml": s["vol_ml"]["sd"],
        "rate_bpm": s["rate_bpm"]["mean"], "period_s": s["Ttot_s"]["mean"], "period_cv": s["Ttot_s"]["cv"],
        "Ti_s": s["Ti_s"]["mean"], "Te_s": s["Te_s"]["mean"], "Ti_Ttot": s["Ti_Ttot"]["mean"],
        # regional
        "region_amp_max_mm": float(np.nanmax(dmap_s)), "region_amp_p95_mm": float(np.nanpercentile(D, 95)),
        "region_amp_median_mm": float(np.median(D)),
        # surface-to-surface
        "m3c2_mean_mm": float(np.mean(md[ok])) if ok.any() else np.nan,
        "m3c2_median_mm": float(np.median(md[ok])) if ok.any() else np.nan,
        "m3c2_p95_mm": float(np.percentile(md[ok], 95)) if ok.any() else np.nan,
        "m3c2_max_mm": float(np.max(md[ok])) if ok.any() else np.nan,
        "m3c2_significant_fraction": float(np.mean(np.abs(md[ok]) > lod[ok])) if ok.any() else np.nan,
        "m3c2_lod95_median_mm": float(np.median(lod[ok])) if ok.any() else np.nan,
        "m3c2_core_points": int(ok.sum()),
        "c2c_mean_mm": float(np.mean(d12)), "c2c_p95_mm": float(np.percentile(d12, 95)),
        "c2c_hausdorff_mm": float(max(d12.max(), d21.max())),
        "phase_frames_ee_ei": [n_ee, n_ei],
        # stability
        "drift_ee_mm_per_min": float(drift_ee), "drift_ei_mm_per_min": float(drift_ei),
        "settings": {k: v for k, v in vars(args).items() if k not in ("paths", "root")},
    }
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    with open(os.path.join(out, "cycles.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    if not args.no_plots:
        plots(out, res, sig_l, sig_b, cycles, fps, dmap, lo, cell, plane, core, md, ok, axis)
    return res, rows


def subsample(x, n, rng):
    return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]


def plots(out, res, sig_l, sig_b, cycles, fps, dmap, lo, cell, plane, core, md, ok, axis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(sig_l)) / fps
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(t, sig_l - np.median(sig_l), lw=1, color="C0")
    for a, p, b in cycles:
        ax.plot(t[p], sig_l[p] - np.median(sig_l), "v", color="C3", ms=5)
        ax.plot(t[a], sig_l[a] - np.median(sig_l), "^", color="C2", ms=5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean displacement (mm)\ninhale = up")
    name = "/".join(os.path.normpath(res["folder"]).replace("\\", "/").split("/")[-2:])
    ax.set_title(f"{name}: {res['n_cycles']} cycles, amplitude {res['amp_mm']:.2f} ± {res['amp_sd_mm']:.2f} mm, "
                 f"{res['rate_bpm']:.1f} breaths/min, drift {res['drift_ee_mm_per_min']:.2f} mm/min", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "signal.png"), dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    n0, n1 = dmap.shape
    im = axs[0].imshow(dmap.T, origin="lower", cmap="magma",
                       extent=[lo[0], lo[0] + n0 * cell, lo[1], lo[1] + n1 * cell])
    axs[0].set_title(f"end-inhale - end-exhale displacement (mm)\nmax patch {res['region_amp_max_mm']:.2f} mm")
    fig.colorbar(im, ax=axs[0])
    sc = axs[1].scatter(core[ok, plane[0]], core[ok, plane[1]], c=md[ok], s=6, cmap="magma")
    axs[1].set_aspect("equal")
    axs[1].set_title(f"M3C2 distance along normals (mm)\np95 {res['m3c2_p95_mm']:.2f} mm, "
                     f"{100 * res['m3c2_significant_fraction']:.0f}% above LoD95")
    fig.colorbar(sc, ax=axs[1])
    for a in axs:
        a.set_xlabel(f"{AXES[plane[0]]} (mm)")
        a.set_ylabel(f"{AXES[plane[1]]} (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "maps.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
SUMMARY = ["n_cycles", "duration_s", "roi_area_cm2", "points_per_cloud_mean",
           "amp_mm", "amp_sd_mm", "amp_cv", "top_amp_mm", "top_amp_sd_mm", "vol_ml", "vol_sd_ml",
           "region_amp_max_mm", "region_amp_p95_mm", "region_amp_median_mm",
           "m3c2_mean_mm", "m3c2_median_mm", "m3c2_p95_mm", "m3c2_max_mm", "m3c2_significant_fraction",
           "m3c2_lod95_median_mm", "c2c_mean_mm", "c2c_p95_mm", "c2c_hausdorff_mm",
           "rate_bpm", "period_s", "period_cv", "Ti_s", "Te_s", "Ti_Ttot",
           "drift_ee_mm_per_min", "drift_ei_mm_per_min", "inhale_sign", "axis", "fps"]
PER_PARTICIPANT = ["amp_mm", "top_amp_mm", "vol_ml", "region_amp_max_mm", "m3c2_p95_mm",
                   "rate_bpm", "Ti_Ttot", "amp_cv", "drift_ee_mm_per_min", "roi_area_cm2"]


def find_motion_folders(root, suffix):
    out = []
    for part in sorted(os.listdir(root), key=natural_key):
        pdir = os.path.join(root, part)
        if not os.path.isdir(pdir):
            continue
        for seq in sorted(os.listdir(pdir), key=natural_key):
            sdir = os.path.join(pdir, seq)
            if os.path.isdir(sdir) and seq.endswith(suffix) and list_ply(sdir):
                out.append(sdir)
    return out


def comparison_plot(path, cycles_by_part):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = list(cycles_by_part)
    fig, axs = plt.subplots(1, 3, figsize=(4 + 2.2 * len(parts), 4.5))
    for ax, key, lab in zip(axs, ["amp_mm", "top_amp_mm", "vol_ml"],
                            ["mean displacement (mm)", "top-area displacement (mm)", "swept volume (mL)"]):
        data = [[r[key] for r in cycles_by_part[p]] for p in parts]
        ax.boxplot(data, showfliers=False)
        for i, d in enumerate(data, 1):
            ax.plot(np.random.default_rng(i).normal(i, 0.06, len(d)), d, ".", alpha=0.4, ms=4)
        ax.set_xticks(range(1, len(parts) + 1), parts, rotation=30, ha="right")
        ax.set_title(f"per-cycle {lab}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Motion-extracted sequence folders")
    ap.add_argument("--root", help="Or: every <root>/<participant>/<sequence><suffix>")
    ap.add_argument("--suffix", default="_motion", help="Folder suffix to look for with --root")
    ap.add_argument("--fps", type=float, default=None, help="Default: from motion_roi.json")
    ap.add_argument("--axis", default=None, choices=list(AXES), help="Default: from motion_roi.json, else y")
    ap.add_argument("--cell", type=float, default=None, help="Grid cell mm (default: from motion_roi.json)")
    ap.add_argument("--band", type=float, nargs=2, default=[0.08, 0.8], help="Breathing band in Hz")
    ap.add_argument("--inhale_sign", default="auto", choices=["auto", "+1", "-1"],
                    help="+1 if inhaling increases the coordinate along --axis (default: auto)")
    ap.add_argument("--top_area_cm2", type=float, default=50.0,
                    help="Area of most-moving surface used for top_amp_mm (default 50 cm²)")
    ap.add_argument("--pts_per_cell", type=float, default=4.0,
                    help="Average points per grid cell per cloud; sets the cell size for sparse clouds")
    ap.add_argument("--max_points", type=int, default=20000, help="Points per cloud kept for the grid")
    ap.add_argument("--core_spacing", type=float, default=5.0, help="M3C2 core point spacing (mm)")
    ap.add_argument("--normal_scale", type=float, default=30.0, help="M3C2 normal scale D (mm)")
    ap.add_argument("--proj_diam", type=float, default=10.0, help="M3C2 projection diameter d (mm)")
    ap.add_argument("--max_depth", type=float, default=30.0, help="M3C2 cylinder half-length (mm)")
    ap.add_argument("--max_phase_frames", type=int, default=400, help="Frames pooled per phase cloud")
    ap.add_argument("--max_phase_points", type=int, default=150000, help="Points kept per phase cloud")
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    folders = list(args.paths) + (find_motion_folders(args.root, args.suffix) if args.root else [])
    if not folders:
        raise SystemExit("Give motion-extracted folders or --root")

    summary, cycles_by_part = [], {}
    for folder in folders:
        part = os.path.basename(os.path.dirname(os.path.normpath(folder)))
        seq = os.path.basename(os.path.normpath(folder))
        print(f"[{part}/{seq}]")
        try:
            r, rows = analyse(folder, args)
        except Exception as exc:
            print(f"   failed: {exc}")
            continue
        summary.append({"participant": part, "sequence": seq, **{k: r[k] for k in SUMMARY}})
        cycles_by_part.setdefault(part, []).extend(rows)
        print(f"   {r['n_cycles']} cycles | amplitude {r['amp_mm']:.2f} ± {r['amp_sd_mm']:.2f} mm | "
              f"top {r['top_area_cm2']:.0f} cm² {r['top_amp_mm']:.2f} mm | "
              f"volume {r['vol_ml']:.0f} mL | M3C2 p95 {r['m3c2_p95_mm']:.2f} mm | "
              f"{r['rate_bpm']:.1f} breaths/min")

    if not summary:
        raise SystemExit("Nothing analysed.")
    base = args.root or os.path.dirname(os.path.dirname(os.path.normpath(folders[0])))
    path = os.path.join(base, "motion_amplitude_summary.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    print(f"\nper sequence    -> {path}")

    path = os.path.join(base, "motion_amplitude_per_participant.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["participant", "n_sequences", "n_cycles"] + [f"{k}_{s}" for k in PER_PARTICIPANT
                                                                   for s in ("mean", "sd")])
        for part in dict.fromkeys(r["participant"] for r in summary):
            rs = [r for r in summary if r["participant"] == part]
            line = [part, len(rs), sum(r["n_cycles"] for r in rs)]
            for k in PER_PARTICIPANT:
                v = np.array([r[k] for r in rs], float)
                line += [f"{np.nanmean(v):.4g}", f"{np.nanstd(v, ddof=1):.4g}" if len(v) > 1 else "nan"]
            wr.writerow(line)
    print(f"per participant -> {path}")
    if not args.no_plots and cycles_by_part:
        path = os.path.join(base, "motion_amplitude_comparison.png")
        comparison_plot(path, cycles_by_part)
        print(f"comparison plot -> {path}")


if __name__ == "__main__":
    main()