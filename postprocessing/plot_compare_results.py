"""
plot_compare_results.py

Turns the CSVs from compare_ply_mri_reliability.py's `compare` command into
plots aimed at answering one question: is PLY a reliable surrogate for
breathing motion relative to MRI, and if not, where/how does it break down.

Reads (from --compare_dir, matching the filenames compare_ply_mri_reliability.py
writes):
  compare_summary.csv     -- one row of overall stats
  compare_over_time.csv   -- per-timestep actual/predicted/residual
  compare_rolling.csv     -- per-window pearson_r / rmse_mm

Writes 4 PNGs to --output_dir:
  overview.png            -- PLY & MRI amplitude over time (dual axis) +
                              residual over time, stacked
  scatter_regression.png  -- PLY vs MRI scatter, with the fitted regression
                              line and R2/slope/intercept annotated
  bland_altman.png        -- classic Bland-Altman agreement plot
  rolling_reliability.png -- windowed pearson_r and rmse_mm over time

Usage
-----
python plot_compare_results.py --compare_dir ./output --output_dir ./output/plots
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def read_csv_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def read_summary(path: Path) -> dict:
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    row = rows[0]
    return {k: (float(v) if v not in ("", None) else None) for k, v in row.items()}


def read_over_time(path: Path) -> dict:
    rows = read_csv_rows(path)
    return {
        "time_ms": np.array([float(r["time_ms"]) for r in rows]),
        "value_a": np.array([float(r["value_a"]) for r in rows]),
        "value_b": np.array([float(r["value_b"]) for r in rows]),
        "value_b_predicted": np.array([float(r["value_b_predicted"]) for r in rows]),
        "residual_mm": np.array([float(r["residual_mm"]) for r in rows]),
    }


def read_rolling(path: Path) -> dict:
    rows = read_csv_rows(path)
    return {
        "window_center_ms": np.array([float(r["window_center_ms"]) for r in rows]),
        "pearson_r": np.array([float(r["pearson_r"]) for r in rows]),
        "rmse_mm": np.array([float(r["rmse_mm"]) for r in rows]),
    }


def plot_overview(over_time: dict, label_a: str, label_b: str, output_path: Path):
    fig, ax_top = plt.subplots(figsize=(12, 7))

    t_s = over_time["time_ms"]  # ms -> s, matches the "time (s)" label below

    ax_top.plot(t_s, over_time["value_a"], color="tab:blue", label=label_a)
    ax_top.set_ylabel(f"{label_a} (mm)", color="tab:blue")
    ax_top.tick_params(axis="y", labelcolor="tab:blue")
    ax_top.set_title("Amplitude over time according to reference frame 0 (separate y-axes)")

    ax_top2 = ax_top.twinx()
    ax_top2.plot(t_s, over_time["value_b"], color="tab:orange", label=label_b)
    ax_top2.set_ylabel(f"{label_b} (mm)", color="tab:orange")
    ax_top2.tick_params(axis="y", labelcolor="tab:orange")

    lines1, labels1 = ax_top.get_legend_handles_labels()
    lines2, labels2 = ax_top2.get_legend_handles_labels()
    ax_top.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    # ax_bottom.axhline(0, color="gray", linewidth=1, linestyle="--")
    # ax_bottom.plot(t_s, over_time["residual_mm"], color="tab:red")
    # ax_bottom.set_xlabel("time (s)")
    # ax_bottom.set_ylabel("residual (mm)\nactual B - predicted B")
    # ax_bottom.set_title("Where PLY's prediction of MRI amplitude diverges over time")

    # force both subplots to actually draw x tick labels, regardless of sharex defaults
    # ax_bottom.tick_params(axis="x", labelbottom=True)
    ax_top.tick_params(axis="x", labelbottom=False)  # top stays clean on purpose

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_scatter_regression(over_time: dict, summary: dict, label_a: str, label_b: str,
                             output_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))

    a, b = over_time["value_a"], over_time["value_b"]
    ax.scatter(a, b, s=8, alpha=0.4, color="tab:blue")

    x_line = np.linspace(a.min(), a.max(), 100)
    slope = summary["regression_slope"]
    intercept = summary["regression_intercept"]
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color="tab:red",
             label=f"fit: {label_b} = {slope:.3f}*{label_a} + {intercept:.3f}")

    ax.set_xlabel(f"{label_a} (mm)")
    ax.set_ylabel(f"{label_b} (mm)")
    ax.set_title("Does PLY amplitude predict MRI amplitude?")

    r2 = summary["regression_r_squared"]
    rmse = summary["regression_rmse_mm"]
    pearson_r = summary["pearson_r"]
    textstr = (f"R\u00b2 = {r2:.4f}\n"
               f"RMSE = {rmse:.3f} mm\n"
               f"Pearson r = {pearson_r:.4f}")
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_bland_altman(over_time: dict, summary: dict, label_a: str, label_b: str,
                       output_path: Path):
    fig, ax = plt.subplots(figsize=(8, 6))

    a, b = over_time["value_a"], over_time["value_b"]
    mean_ab = (a + b) / 2
    diff_ab = b - a

    ax.scatter(mean_ab, diff_ab, s=8, alpha=0.4, color="tab:blue")

    bias = summary["bias_mm"]
    loa_lower = summary["loa_lower_mm"]
    loa_upper = summary["loa_upper_mm"]

    ax.axhline(bias, color="tab:red", linestyle="-", label=f"bias = {bias:.3f} mm")
    ax.axhline(loa_upper, color="tab:red", linestyle="--",
               label=f"+1.96 SD = {loa_upper:.3f} mm")
    ax.axhline(loa_lower, color="tab:red", linestyle="--",
               label=f"-1.96 SD = {loa_lower:.3f} mm")

    ax.set_xlabel(f"mean of {label_a} and {label_b} (mm)")
    ax.set_ylabel(f"{label_b} - {label_a} (mm)")
    ax.set_title("Bland-Altman agreement: is MRI systematically higher/lower than PLY?")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_rolling_reliability(rolling: dict, output_path: Path):
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    t_s = rolling["window_center_ms"] / 1000.0

    ax_top.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax_top.plot(t_s, rolling["pearson_r"], color="tab:green", marker="o", markersize=3)
    ax_top.set_ylabel("windowed Pearson r")
    ax_top.set_ylim(-1.05, 1.05)
    ax_top.set_title("Does PLY-vs-MRI reliability change over the recording?")

    ax_bottom.plot(t_s, rolling["rmse_mm"], color="tab:purple", marker="o", markersize=3)
    ax_bottom.set_xlabel("time (s)")
    ax_bottom.set_ylabel("windowed RMSE (mm)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare_dir", required=True,
                         help="Folder containing compare_summary.csv, compare_over_time.csv, "
                              "compare_rolling.csv (as written by compare_ply_mri_reliability.py)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--label_a", default="Point cloud",
                         help="Display name for column_a in plot titles/axes")
    parser.add_argument("--label_b", default="MRI",
                         help="Display name for column_b in plot titles/axes")
    args = parser.parse_args()

    compare_dir = Path(args.compare_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = read_summary(compare_dir / "compare_summary.csv")
    over_time = read_over_time(compare_dir / "compare_over_time.csv")
    print(f"over time is {over_time}")

    plot_overview(over_time, args.label_a, args.label_b, output_dir / "overview.png")
    plot_scatter_regression(over_time, summary, args.label_a, args.label_b,
                             output_dir / "scatter_regression.png")
    plot_bland_altman(over_time, summary, args.label_a, args.label_b,
                       output_dir / "bland_altman.png")

    rolling_path = compare_dir / "compare_rolling.csv"
    if rolling_path.exists():
        rolling = read_rolling(rolling_path)
        plot_rolling_reliability(rolling, output_dir / "rolling_reliability.png")
    else:
        print(f"[note] {rolling_path} not found -- skipping rolling_reliability.png")

    print(f"\nDone. Plots saved to {output_dir}")


if __name__ == "__main__":
    main()