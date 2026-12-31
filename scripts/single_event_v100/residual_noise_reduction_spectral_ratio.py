#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate only the H1 ASD comparison and residual/original ASD ratio PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_jobs(value: str) -> list[int]:
    jobs = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            jobs.extend(range(start, end + 1))
        else:
            jobs.append(int(part))
    if not jobs or min(jobs) < 1:
        raise ValueError("--jobs must contain positive job numbers")
    return jobs


def find_h1_frame(directory: str, job: int, duration: int) -> Path:
    """Use the H1 naming patterns and priority from the original script."""
    d = Path(directory)
    st = (job - 1) * duration
    et = st + duration
    candidates = [
        d / f"H1-STRAIN-{st}-{duration}.gwf",
        d / f"H-STRAIN-{st}-{et}.gwf",
        d / f"H1-STRAIN-{st}-{et}.gwf",
        d / f"H-STRAIN-{st}-{duration}.gwf",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing H1 frame for job={job} in {directory}")


def read_h1(directory: str, job: int, duration: int, channel: str,
            expected_n: int) -> np.ndarray:
    from gwpy.timeseries import TimeSeries

    path = find_h1_frame(directory, job, duration)
    arr = np.asarray(TimeSeries.read(str(path), channel).value, dtype=np.float64)
    if arr.size < expected_n:
        raise ValueError(f"{path} has {arr.size} samples; expected {expected_n}")
    return arr[:expected_n]


def load_prediction(template: str, job: int, fs_default: int,
                    expected_n: int) -> tuple[np.ndarray, float]:
    path = Path(template.format(job=job))
    with np.load(path) as z:
        pred = np.asarray(z["H1"], dtype=np.float64)
        fs = float(z["fs"]) if "fs" in z.files else float(fs_default)
    if pred.ndim != 1 or pred.size < expected_n:
        raise ValueError(f"Invalid H1 prediction shape: {pred.shape}; expected at least {expected_n} samples")
    return pred[:expected_n], fs


def bandpass_np(x: np.ndarray, fs: float, fmin: float, fmax: float,
                order: int = 4) -> np.ndarray:
    """Same zero-phase Butterworth bandpass as the original script."""
    nyq = 0.5 * fs
    lo = max(float(fmin) / nyq, 1e-6)
    hi = min(float(fmax) / nyq, 0.999999)
    if not (0 < lo < hi < 1):
        raise ValueError(f"Invalid bandpass: {fmin}-{fmax} Hz at fs={fs}")
    sos = signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def plot_asd(out_dir: Path, job: int, fs: float, noise: np.ndarray,
             residual: np.ndarray, fmin: float, fmax: float,
             reference_ratio: float = 0.70) -> Path:
    """Use the complete arrays for the same Welch ASD as the original script."""
    nperseg = int(min(8 * fs, noise.size, residual.size))
    if nperseg < 256:
        raise ValueError("Not enough samples for Welch ASD.")

    f1, pxx_noise = signal.welch(noise, fs=fs, nperseg=nperseg)
    f2, pxx_res = signal.welch(residual, fs=fs, nperseg=nperseg)
    if not np.array_equal(f1, f2):
        raise ValueError("Noise and residual Welch frequency grids differ")

    asd_noise = np.sqrt(pxx_noise)
    asd_res = np.sqrt(pxx_res)
    valid = np.isfinite(asd_noise) & np.isfinite(asd_res) & (asd_noise > 0)
    asd_ratio = np.divide(
        asd_res, asd_noise,
        out=np.full_like(asd_res, np.nan),
        where=valid,
    )

    mask = (f1 > 10) & (f1 >= fmin) & (f1 <= min(fmax, fs / 2))
    if not np.any(mask):
        raise ValueError("No positive Welch frequencies in evaluation band")

    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=150)

    ax1.loglog(
        f1[mask], asd_noise[mask],
        color="tab:blue", linewidth=1.2, label="Original noise ASD"
    )
    ax1.loglog(
        f2[mask], asd_res[mask],
        color="tab:orange", linewidth=1.2, label="Residual ASD"
    )
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel(r"ASD (strain/$\sqrt{\mathrm{Hz}}$)")
    ax1.set_xlim(fmin if fmin > 10 else f1[mask][0], min(fmax, fs / 2))
    ax1.set_ylim(1e-25, 1e-20)
    ax1.grid(True, which="both", alpha=0.2)

    ax2 = ax1.twinx()
    ax2.plot(
        f1[mask], asd_ratio[mask],
        color="tab:red", linewidth=1.0, alpha=0.9, zorder=5,
        label="Residual / Original noise"
    )
    ax2.set_ylabel("Residual / Original noise (ASD ratio)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.axhline(
        reference_ratio, color="green", linestyle="--", linewidth=1.0,
        label=f"Expected ratio ({reference_ratio:.2f})"
    )
    ax2.set_ylim(0.698, 0.708)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=9)
    ax1.set_title(f"Job {job} H1: Spectral noise reduction")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"job{job:06d}_H1_asd_compare.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True, help="Job number(s), e.g. 2651 or 2651-2660")
    ap.add_argument("--pred-template", required=True,
                    help="Prediction NPZ path or template with {job:06d}")
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--noise-dir", default=None,
                    help="Pure-noise directory, preferred over mixed-clean.")
    ap.add_argument("--mixed-dir", default=None,
                    help="Fallback source of original noise if pure-noise is unavailable.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fs", type=int, default=2048)
    ap.add_argument("--duration", type=int, default=2048)
    ap.add_argument("--fmin", type=float, default=20.0)
    ap.add_argument("--fmax", type=float, default=512.0)
    ap.add_argument("--h-channel", default="H1:TEST_INJ")
    ap.add_argument("--reference-ratio", type=float, default=0.70)
    args = ap.parse_args()
    if not args.noise_dir and not args.mixed_dir:
        ap.error("Provide --noise-dir or --mixed-dir.")
    if args.fs <= 0 or args.duration <= 0:
        ap.error("--fs and --duration must be positive.")
    expected_n = args.fs * args.duration

    for job in parse_jobs(args.jobs):
        pred, fs = load_prediction(args.pred_template, job, args.fs, expected_n)
        clean = read_h1(args.clean_dir, job, args.duration, args.h_channel, expected_n)
        clean = bandpass_np(clean, fs, args.fmin, args.fmax)
        pred = bandpass_np(pred, fs, args.fmin, args.fmax)
        residual = pred - clean

        # Prefer the pure-noise frame, as in the original script.
        noise = None
        if args.noise_dir:
            try:
                noise = read_h1(args.noise_dir, job, args.duration, args.h_channel, expected_n)
                noise = bandpass_np(noise, fs, args.fmin, args.fmax)
            except Exception as exc:
                if not args.mixed_dir:
                    raise
                noise = None
                print(f"WARNING job={job}: pure-noise read failed ({exc}); using mixed-clean.", flush=True)

        if noise is None:
            mixed = read_h1(args.mixed_dir, job, args.duration, args.h_channel, expected_n)
            mixed = bandpass_np(mixed, fs, args.fmin, args.fmax)
            noise = mixed - clean

        path = plot_asd(
            Path(args.out_dir), job, fs, noise, residual,
            args.fmin, args.fmax, args.reference_ratio
        )
        print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
