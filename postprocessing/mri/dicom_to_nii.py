"""
dicom_each_to_nifti.py - convert EVERY DICOM file into its own .nii.gz
(dicom2nifti groups files into series; this keeps one file per image).

    python dicom_each_to_nifti.py /path/to/dicom_folder /path/to/nifti_out
    python dicom_each_to_nifti.py in out --name instance     # name by InstanceNumber
    python dicom_each_to_nifti.py in out --recursive         # also look in subfolders

Output names: same as the DICOM file (default), e.g. Mag_0001 -> Mag_0001.nii.gz,
or im0001.nii.gz from the InstanceNumber with --name instance.

Each NIfTI keeps the real position/orientation/spacing of the image (affine
built from ImagePositionPatient, ImageOrientationPatient, PixelSpacing and
SliceThickness, converted to the RAS convention used by nibabel / ITK-SNAP),
and the intensities are rescaled with RescaleSlope / RescaleIntercept.
A single 2D image becomes a volume of shape [cols, rows, 1]; a multi-frame
file becomes [cols, rows, frames].

Needs: pip install pydicom nibabel numpy
"""

from __future__ import annotations

import argparse
import os
import re

import nibabel as nib
import numpy as np
import pydicom


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def affine_of(ds) -> np.ndarray:
    """4x4 RAS affine for voxel index (column, row, slice)."""
    iop = np.array(ds.ImageOrientationPatient, float)      # row direction, column direction
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = (float(v) for v in ds.PixelSpacing)          # between rows, between columns
    normal = np.cross(row_dir, col_dir)
    dz = float(getattr(ds, "SpacingBetweenSlices", 0) or getattr(ds, "SliceThickness", 1) or 1)
    A = np.eye(4)
    A[:3, 0] = row_dir * dc        # moving along a row  = next column
    A[:3, 1] = col_dir * dr        # moving down a column = next row
    A[:3, 2] = normal * dz
    A[:3, 3] = np.array(ds.ImagePositionPatient, float)
    return np.diag([-1, -1, 1, 1]) @ A                    # DICOM LPS -> NIfTI RAS


def convert(path: str, out_path: str) -> tuple[int, ...]:
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
    img = img * slope + inter

    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    if img.ndim == 3 and frames > 1:          # [frames, rows, cols] -> [cols, rows, frames]
        data = np.transpose(img, (2, 1, 0))
    elif img.ndim == 2:                       # [rows, cols] -> [cols, rows, 1]
        data = img.T[..., None]
    else:
        raise ValueError(f"unsupported pixel array shape {img.shape} (colour image?)")

    try:
        aff = affine_of(ds)
    except AttributeError:                    # no geometry tags: keep pixel spacing only
        sp = [float(v) for v in getattr(ds, "PixelSpacing", [1, 1])]
        aff = np.diag([sp[1], sp[0], 1.0, 1.0])

    if np.allclose(data, np.round(data)) and data.min() >= -32768 and data.max() <= 32767:
        data = data.astype(np.int16)
    nii = nib.Nifti1Image(data, aff)
    nii.header.set_xyzt_units("mm")
    nib.save(nii, out_path)
    return data.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dicom_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--name", choices=["file", "instance"], default="file",
                    help="Name outputs after the DICOM file name (default) or InstanceNumber")
    ap.add_argument("--recursive", action="store_true", help="Also convert files in subfolders")
    args = ap.parse_args()

    files = []
    for root, _, names in os.walk(args.dicom_dir):
        files += [os.path.join(root, n) for n in names]
        if not args.recursive:
            break
    files.sort(key=natural_key)

    n_ok = n_skip = 0
    for f in files:
        rel = os.path.relpath(f, args.dicom_dir)
        try:
            if args.name == "instance":
                ds = pydicom.dcmread(f, stop_before_pixels=True)
                stem = f"im{int(ds.InstanceNumber):04d}"
            else:
                stem = re.sub(r"\.(dcm|ima|dicom)$", "", os.path.basename(f), flags=re.I)
            sub = os.path.dirname(rel)
            out_dir = os.path.join(args.out_dir, sub)
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, stem + ".nii.gz")
            shape = convert(f, out)
            n_ok += 1
            if n_ok <= 3 or n_ok % 200 == 0:
                print(f"{rel} -> {out}  {shape}")
        except pydicom.errors.InvalidDicomError:
            n_skip += 1                         # not a DICOM file (e.g. DICOMDIR, txt)
        except Exception as exc:
            n_skip += 1
            print(f"skipped {rel}: {exc}")
    print(f"\n{n_ok} files converted, {n_skip} skipped -> {args.out_dir}")


if __name__ == "__main__":
    main()