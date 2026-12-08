"""
collect_first_frames.py - copy the first reconstructed frame of every
participant's first bTFE_2Dnav series into one folder.

    python collect_first_frames.py --recon_dir /path/to/recon --out_dir /path/to/first_frames

Reads the output of reconstruct_4d.py --root:
    <recon_dir>/<patient>/<series>/native/frame_0000.nii.gz
For each patient, "first series" = the bTFE_2Dnav* folder that sorts first
(bTFE_2Dnav_1 before bTFE_2Dnav_2 ... before bTFE_2Dnav_10). If that series has
no reconstructed frames (e.g. it failed), the next one is used and reported;
--strict skips the patient instead.

Output: <out_dir>/<patient>_<series>_frame_0000.nii.gz (one per patient) and
<out_dir>/first_frames.csv listing which file was taken for whom.

Options
  --frames native|train   which reconstruction to take (default native = full resolution)
  --series_pattern        default "bTFE_2Dnav*"
"""

import argparse
import csv
import fnmatch
import os
import re
import shutil


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def frame_files(folder):
    """Frame volumes of one series folder, in frame order."""
    if not os.path.isdir(folder):
        return []
    return sorted((f for f in os.listdir(folder) if f.endswith(".nii.gz") or f.endswith(".nii")),
                  key=natural_key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recon_dir", required=True, help="Output folder of reconstruct_4d.py --root")
    ap.add_argument("--out_dir", required=True, help="Folder that receives one file per patient")
    ap.add_argument("--frames", choices=["native", "train"], default="native")
    ap.add_argument("--series_pattern", default="bTFE_2Dnav*")
    ap.add_argument("--strict", action="store_true",
                    help="Only use the first series; skip the patient if it has no frames")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    patients = sorted((p for p in os.listdir(args.recon_dir)
                       if os.path.isdir(os.path.join(args.recon_dir, p))), key=natural_key)
    log, missing = [], []
    for patient in patients:
        pdir = os.path.join(args.recon_dir, patient)
        series = sorted((s for s in os.listdir(pdir)
                         if os.path.isdir(os.path.join(pdir, s)) and fnmatch.fnmatch(s, args.series_pattern)),
                        key=natural_key)
        if not series:
            continue
        chosen = None
        for k, s in enumerate(series[:1] if args.strict else series):
            files = frame_files(os.path.join(pdir, s, args.frames))
            if files:
                chosen = (s, files[0], k)
                break
        if chosen is None:
            missing.append(patient)
            print(f"{patient}: no {args.frames} frames in {', '.join(series[:1] if args.strict else series)}")
            continue
        s, f, k = chosen
        src = os.path.join(pdir, s, args.frames, f)
        dst = os.path.join(args.out_dir, f"{patient}_{s}_{f}")
        shutil.copy2(src, dst)
        note = "" if k == 0 else f"first series {series[0]} had no frames"
        log.append({"patient": patient, "series": s, "frame_file": f, "source": src, "copied_to": dst,
                    "note": note})
        print(f"{patient}: {s}/{args.frames}/{f}" + (f"   ({note})" if note else ""))

    with open(os.path.join(args.out_dir, "first_frames.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["patient", "series", "frame_file", "source", "copied_to", "note"])
        w.writeheader()
        w.writerows(log)
    print(f"\n{len(log)} files copied to {args.out_dir} ({len(patients)} patient folders found)")
    if missing:
        print(f"no frame for: {', '.join(missing)}")


if __name__ == "__main__":
    main()