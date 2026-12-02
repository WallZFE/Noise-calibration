#!/usr/bin/env python3
"""PQ Tools V1.3.11 BayerNR RAW-to-K/B calculation. Requires NumPy.

Run: python bayernr_calibrate.py [data_dir]

By default, the script reads the data folder beside this file:
  data/light/*.raw
  data/dark/*.raw
  data/black/*.raw
Each RAW name contains dimensions, bit depth, Bayer pattern, and ISO,
for example capture_1920x1080_12bits_BGGR_iso100.raw.

Use headerless, unpacked little-endian uint16 samples with no row padding.
Frame counts come from RAW file sizes. Set BLACK_LEVEL below to the
calibrated value in RAW digital numbers for the current dataset.
ROI.txt files may accompany the light and dark captures. This calculation
uses full frames.

The script writes nr_kb.csv and nr_equations.json in data_dir.
Coarse extrapolation is enabled by default to reproduce PQ Tools curves.

Binary locations (RVAs relative to each module's image base):
  PQISPCalib.dll +0x29bd0 is the Calibrate handler; +0x2c390 prepares inputs;
  +0x2caae calls libNRCalib.dll!NrCalibMainCall2Raw_wrap.
  libNRCalib.dll +0x2480 combines the coefficients, +0x1cd0 fits a
  slope from full-frame RAW pixels, and +0x2330 measures black-frame power.
  +0x2a22 selects the ISO ranges and +0x1b70 fits their polynomials.
  The plugin checks the color chart ROIs and forwards them, but this
  DLL path does not use the ROI coordinates in its K/B calculations.

每个iso下得到的k,b值是在8bit
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np


BLACK_LEVEL = 272
MAX_ISO_ROWS = 16
ISO_SPLIT = 6400
MAX_FIT_ISO = 204800
BIN_CENTERS = np.arange(3, 803, 10, dtype=np.float64)


@dataclass(frozen=True)
class RawSequence:
    path: Path
    frames: int


@dataclass(frozen=True)
class Dataset:
    iso: int
    bright: RawSequence
    dark: RawSequence | None
    black: Path


@dataclass(frozen=True)
class RawFormat:
    width: int
    height: int
    bit_depth: int
    bayer: str


def parse_raw_name(path):
    name = path.stem
    size = re.search(r"(?<!\d)(\d+)\s*[x×]\s*(\d+)(?!\d)", name, re.IGNORECASE)
    depth = re.search(r"(?<![a-z0-9])(\d+)[ _-]*bits?(?![a-z0-9])", name, re.IGNORECASE)
    bayer = re.search(r"(?<![a-z0-9])(BGGR|GBRG|GRBG|RGGB)(?![a-z0-9])", name, re.IGNORECASE)
    iso = re.search(r"(?<![a-z0-9])iso[ _-]*(\d+)(?![a-z0-9])", name, re.IGNORECASE)
    if not (size and depth and bayer and iso):
        raise ValueError(
            f"{path}: expected dimensions, bit depth, Bayer pattern and ISO in the filename "
            "(for example 1920x1080_12bits_BGGR_iso100.raw)"
        )
    width, height = map(int, size.groups())
    bit_depth = int(depth[1])
    iso_value = int(iso[1])
    if width < 1 or height < 1 or iso_value < 1 or not 10 <= bit_depth <= 16:
        raise ValueError(f"{path}: invalid dimensions, ISO or bit depth (expected 10 to 16 bits)")
    return RawFormat(width, height, bit_depth, bayer[1].upper()), iso_value


def read_data_directory(directory):
    by_kind = {}
    raw_format = None
    for kind in ("light", "dark", "black"):
        folder = directory / kind
        sequences = {}
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() != ".raw" or not path.is_file():
                continue

            # 根据文件名得到RAW格式
            file_format, iso = parse_raw_name(path)
            if raw_format is None:
                raw_format = file_format
            if file_format != raw_format:
                raise ValueError(f"{path}: RAW format {file_format} differs from {raw_format}")
            if iso in sequences:
                raise ValueError(f"{folder}: multiple RAW files for ISO {iso}")
            
            # 得到一帧raw图所占的字节数
            frame_bytes = file_format.width * file_format.height * 2
            frames, leftover = divmod(path.stat().st_size, frame_bytes)
            if frames == 0 or leftover:
                raise ValueError(f"{path}: file size must be a multiple of {frame_bytes} bytes per frame")
            if kind != "black" and not 2 <= frames <= 500:
                raise ValueError(f"{path}: expected 2 to 500 frames, found {frames}")
            
            sequences[iso] = RawSequence(path, frames)
        if kind != "dark" and not sequences:
            raise ValueError(f"{folder}: no RAW files found")
        by_kind[kind] = sequences

    if not 2 <= len(by_kind["light"]) <= MAX_ISO_ROWS:
        raise ValueError(f"{directory / 'light'}: expected 2 to 16 ISO datasets")
    if type(BLACK_LEVEL) is not int or not 0 <= BLACK_LEVEL < 2**raw_format.bit_depth:
        raise ValueError("BLACK_LEVEL must be an integer within the RAW bit depth")

    datasets = []
    for iso, light in sorted(by_kind["light"].items()):
        black = by_kind["black"].get(iso)
        if black is None:
            raise ValueError(f"{directory / 'black'}: missing the RAW file for ISO {iso}")
        datasets.append(Dataset(iso, light, by_kind["dark"].get(iso), black.path))
    return raw_format.width, raw_format.height, raw_format.bit_depth, BLACK_LEVEL, datasets


def raw_frames(path, frames, pixels):
    expected_bytes = frames * pixels * 2
    actual_bytes = path.stat().st_size
    if actual_bytes < expected_bytes:
        raise ValueError(
            f"{path}: need {expected_bytes} bytes for {frames} uint16 frames, "
            f"found {actual_bytes}"
        )
    return np.memmap(path, mode="r", dtype="<u2", shape=(frames, pixels))


def normalize(pixels, black_level, scale):
    return (pixels.astype(np.float32) - black_level) * np.float32(scale)


def fit_slope(path, frames, pixels, black_level, scale):
    """Fit y = m*x + c to the DLL's populated brightness bins."""
    raw = raw_frames(path, frames, pixels)

    mean = np.zeros(pixels, dtype=np.float32)
    for frame in raw:
        mean += normalize(frame, black_level, scale)
    mean /= np.float32(frames)

    bin_count = len(BIN_CENTERS)

    # 按每 10 个码值计算候选桶编号，例如 [0, 10) 对应 0，[10, 20) 对应 1。
    candidate = np.floor(mean / 10).astype(np.int32)

    # 将候选桶编号限制在 0 到 bin_count - 1，保证查找桶中心时索引有效。
    bins = np.clip(candidate, 0, bin_count - 1)

    # 按桶编号查出每个像素位置对应的桶中心亮度。
    centers = BIN_CENTERS[bins]

    # 保留平均亮度与对应桶中心的距离不超过 2 的像素位置。
    selected = np.abs(mean - centers) <= 2
    bins = bins[selected]
    centers = centers[selected]

    # 统计各桶保留的像素位置数，空桶记为 0。
    counts = np.bincount(bins, minlength=bin_count)

    squared_errors = np.empty((bin_count, frames), dtype=np.float64)
    for index, frame in enumerate(raw):
        residual = normalize(frame[selected], black_level, scale) - centers
        squared_errors[:, index] = np.bincount(bins, weights=residual * residual, minlength=bin_count)

    # The DLL zeros the frame accumulators once. An accepted bin divides
    # them in place; a rejected bin leaves the accumulated sums in place.
    carry = np.zeros(frames, dtype=np.float64)
    x_values = []
    y_values = []
    for center, count, errors in zip(BIN_CENTERS, counts, squared_errors):
        carry += errors
        if count * frames > 100:
            carry /= count
            x_values.append(center)
            y_values.append(carry.mean())

    if len(x_values) < 2:
        raise ValueError(f"{path}: fewer than two brightness bins have over 100 samples")
    x = np.array(x_values)
    y = np.array(y_values)
    centered = x - x.mean()
    return float(np.dot(centered, y) / np.dot(centered, centered))


def black_power(path, frames, width, height, black_level, scale):
    """Mean squared deviation from the supplied black level (no recentering)."""
    raw = raw_frames(path, frames, width * height)
    power = 0.0
    for frame in raw:
        normalized = normalize(frame, black_level, scale)
        power += np.square(normalized).sum(dtype=np.float64) / width / height
    return float(power / frames)


def calibrate(width, height, bit_depth, black_level, datasets, coarse=False):
    scale = 2.0 ** (10 - bit_depth)
    rows = []
    for dataset in datasets:
        bright = dataset.bright
        dark = dataset.dark or bright
        frames = min(bright.frames, dark.frames)

        # 求亮帧的斜率k
        bright_slope = fit_slope(bright.path, frames, width * height, black_level, scale)
        
        dark_slope = bright_slope
        if dark.path != bright.path:
            # 求暗帧的斜率k
            dark_slope = fit_slope(dark.path, frames, width * height, black_level, scale)

        # 求平均斜率k，并从10bit映射到8bit
        k = (0.3 * bright_slope + 0.7 * dark_slope) / 4.0

        # 求截距b，并从10bit映射到8bit，除于16.0
        b = black_power(dataset.black, frames, width, height, black_level, scale) / 16.0
        rows.append((dataset.iso, k, b))

    if coarse:
        iso, k, b = rows[-1]
        for step in range(1, MAX_ISO_ROWS - len(rows) + 1):
            rows.append((iso * 2**step, k * 2**step, b * 4**step))
    return rows


def fit_polynomial(iso, values, degree):
    """Reproduce the DLL's float32 normal equations and row elimination."""
    x, y = np.asarray(iso, dtype=np.float32), np.asarray(values, dtype=np.float32)
    x2 = x * x
    powers = [np.ones_like(x), x, x2]
    if degree == 2:
        powers.extend((x * x2, x2 * x2))

    moments = [np.cumsum(power, dtype=np.float32)[-1] for power in powers]
    size = degree + 1
    matrix = np.empty((size, size + 1), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            matrix[i, j] = moments[2 * degree - i - j]
        matrix[i, -1] = np.cumsum(y * powers[degree - i], dtype=np.float32)[-1]

    def scale_row(row):
        absolute = np.abs(row)
        factor = np.float32(float(absolute.max() + absolute.min()) * 5e-6)
        if not np.isfinite(factor) or factor == 0:
            raise ValueError("ISO fit produced a singular polynomial")
        row /= factor

    for row in matrix:
        scale_row(row)

    for pivot in range(size - 1, 0, -1):
        source = matrix[pivot]
        for row in matrix[:pivot]:
            row[:] = row * source[pivot] - source * row[pivot]
            row[pivot] = 0
            scale_row(row)

    for pivot in range(size - 1):
        source = matrix[pivot]
        for row in matrix[pivot + 1:]:
            row[:] = row * source[pivot] - source * row[pivot]
            row[pivot] = 0
            scale_row(row)

    diagonal = np.diag(matrix)
    if np.any(diagonal == 0):
        raise ValueError("ISO fit produced a singular polynomial")
    return (matrix[:, -1] / diagonal).astype(float).tolist()


def fit_iso_equations(rows):
    """Fit K = k1*ISO+k0 and B = b2*ISO^2+b1*ISO+b0 in each ISO range."""
    low = [row for row in rows if row[0] <= ISO_SPLIT]
    high = [row for row in rows if ISO_SPLIT < row[0] <= MAX_FIT_ISO]
    segments = {}
    for name, segment in (("low", low or high), ("high", high or low)):
        if len(segment) < 3:
            raise ValueError(
                f"the {name} ISO fit needs at least 3 distinct points for B. "
                "Use --coarse if the extrapolated ISO points are needed."
            )
        iso, k, b = zip(*segment)
        segments[name] = {
            "fit_iso": iso,
            "K_k1_k0": fit_polynomial(iso, k, 1),
            "B_b2_b1_b0": fit_polynomial(iso, b, 2),
        }
    return {"iso_split": ISO_SPLIT, "max_fit_iso": MAX_FIT_ISO, **segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent / "data/2210", help="directory containing light, dark and black (default: data beside this script)",)
    parser.add_argument("--coarse", action=argparse.BooleanOptionalAction, default=True, help="extend the last ISO to 16 rows for curve fitting",)
    args = parser.parse_args()

    try:
        input_data = read_data_directory(args.data_dir)

        # 得到每个iso下的k，b值
        rows = calibrate(*input_data, coarse=args.coarse)

        # 得到ISO-K一次方程，ISO-B两元一次方程
        model = fit_iso_equations(rows)

        csv_path = args.data_dir / "nr_kb.csv"
        equations_path = args.data_dir / "nr_equations.json"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("ISO", "K", "B"))
            writer.writerows(rows)
        equations_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(rows)} ISO rows to {csv_path}")
        print(f"Saved equation coefficients to {equations_path}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
