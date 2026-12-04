#!/usr/bin/env python3
"""PQ Tools V1.3.11 BayerNR RAW-to-K/B calculation. Requires NumPy.

Run: python bayernr_calibrate.py [data_dir]

By default, read calibration/data/<ISO>ISO/ in the project root.
Each ISO folder has numbered light, dark and black RAW files. When there
are multiple black captures, use 0_black_*.raw.
Each RAW name contains dimensions, bit depth, Bayer pattern, and ISO,
for example 0_light_3840x2160_12bits_BGGR_iso100.raw.

Use headerless, unpacked little-endian uint16 samples with no row padding.
Frame counts come from RAW file sizes. Set BLACK_LEVEL in input RAW DN.
12-bit inputs are X8B PWL RAW. Exclude pixel positions that exceed 2176 in
any frame. Use the HiSilicon curve to expand the remaining pixels and the
black level, then scale from the linear 16-bit range to 10-bit.
ROI.txt files may accompany the light and dark captures. This calculation
uses full frames.

The script writes nr_kb.csv and nr_equations.json in data_dir.
When needed, the script extrapolates from the highest ISO to reach
COARSE_ISO_ROWS rows.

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


BLACK_LEVEL = 16
COARSE_ISO_ROWS = 16
ISO_SPLIT = 6400
MAX_FIT_ISO = 204800
BIN_CENTERS = np.arange(3, 803, 10, dtype=np.float64)
HISI_X8B_PWL12_LINEAR16_MAX = 2176
HISI_X8B_PWL12 = (0, 512, 640, 896, 1408, 1664, 2176, 2304, 2560, 3072, 4096)
HISI_X8B_LINEAR20 = (
    0, 2047, 4095, 8191, 16383, 32767, 65535, 131071, 262143, 524287, 1048575
)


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
    iso_folders = {}
    for folder in directory.iterdir():
        match = re.fullmatch(r"(\d+)ISO", folder.name, re.IGNORECASE)
        if not match or not folder.is_dir():
            continue
        iso = int(match[1])
        if iso in iso_folders:
            raise ValueError(f"{directory}: multiple folders for ISO {iso}")
        iso_folders[iso] = folder

    if len(iso_folders) < 2:
        raise ValueError(f"{directory}: expected at least 2 <ISO>ISO subdirectories")

    datasets = []
    raw_format = None
    for folder_iso, folder in sorted(iso_folders.items()):
        paths = [
            path for path in folder.iterdir()
            if path.suffix.lower() == ".raw" and path.is_file()
        ]
        sequences = {}
        for kind in ("light", "dark", "black"):
            matches = [
                path for path in paths
                if re.match(rf"\d+_{kind}_", path.name, re.IGNORECASE)
            ]
            if kind == "black" and len(matches) > 1:
                matches = [path for path in matches if path.name.lower().startswith("0_black_")]
            if not matches:
                if kind != "dark":
                    raise ValueError(f"{folder}: no matching {kind} RAW files")
                continue
            if len(matches) > 1:
                raise ValueError(f"{folder}: multiple {kind} RAW files for ISO {folder_iso}")
            path = matches[0]

            # 根据文件名得到RAW格式
            file_format, iso = parse_raw_name(path)
            if iso != folder_iso:
                raise ValueError(f"{path}: filename ISO {iso} differs from folder ISO {folder_iso}")
            if raw_format is None:
                raw_format = file_format
            if file_format != raw_format:
                raise ValueError(f"{path}: RAW format {file_format} differs from {raw_format}")
            # 得到一帧raw图所占的字节数
            frame_bytes = file_format.width * file_format.height * 2
            frames, leftover = divmod(path.stat().st_size, frame_bytes)
            if frames == 0 or leftover:
                raise ValueError(f"{path}: file size must be a multiple of {frame_bytes} bytes per frame")
            if kind != "black" and not 2 <= frames <= 500:
                raise ValueError(f"{path}: expected 2 to 500 frames, found {frames}")

            sequences[kind] = RawSequence(path, frames)
        datasets.append(Dataset(
            folder_iso, sequences["light"], sequences.get("dark"), sequences["black"].path
        ))

    if type(BLACK_LEVEL) is not int or not 0 <= BLACK_LEVEL < 2**raw_format.bit_depth:
        raise ValueError("Black level must be an integer within the RAW bit depth")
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


def normalize(pixels, black_level, scale, depwl_lut=None):
    if depwl_lut is not None:
        try:
            pixels = depwl_lut[pixels]
        except IndexError as error:
            raise ValueError("RAW sample exceeds the 12-bit input code range") from error
    return (pixels.astype(np.float32, copy=False) - black_level) * np.float32(scale)


def unsaturated_positions(path, raw, max_raw):
    if max_raw is None:
        return None
    valid = raw.max(axis=0) <= max_raw
    if valid.all():
        return None
    positions = np.flatnonzero(valid)
    if positions.size == 0:
        raise ValueError(f"{path}: no pixel positions stay at or below RAW code {max_raw}")
    return positions


def fit_slope(path, frames, pixels, black_level, scale, depwl_lut=None, *, max_raw=None):
    """Fit y = m*x + c to the DLL's populated brightness bins."""
    raw = raw_frames(path, frames, pixels)
    positions = unsaturated_positions(path, raw, max_raw)

    mean = np.zeros(pixels if positions is None else positions.size, dtype=np.float32)
    for frame in raw:
        samples = frame if positions is None else frame[positions]
        mean += normalize(samples, black_level, scale, depwl_lut)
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
    if positions is not None:
        selected = positions[selected]

    # 统计各桶保留的像素位置数，空桶记为 0。
    counts = np.bincount(bins, minlength=bin_count)

    squared_errors = np.empty((bin_count, frames), dtype=np.float64)
    for index, frame in enumerate(raw):
        residual = normalize(frame[selected], black_level, scale, depwl_lut) - centers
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
    return float(np.polyfit(x_values, y_values, 1)[0])


def black_power(path, frames, width, height, black_level, scale, depwl_lut=None, *, max_raw=None):
    """Mean squared deviation from the supplied black level (no recentering)."""
    raw = raw_frames(path, frames, width * height)
    positions = unsaturated_positions(path, raw, max_raw)
    pixels = width * height if positions is None else positions.size
    power = 0.0
    for frame in raw:
        samples = frame if positions is None else frame[positions]
        normalized = normalize(samples, black_level, scale, depwl_lut)
        power += np.square(normalized).sum(dtype=np.float64) / pixels
    return float(power / frames)


def calibrate(width, height, bit_depth, black_level, datasets):
    depwl_lut = None
    max_raw = None
    if bit_depth == 12:
        depwl_lut = np.interp(
            np.arange(1 << bit_depth), HISI_X8B_PWL12, HISI_X8B_LINEAR20
        ).astype(np.float32)
        black_level = depwl_lut[black_level]
        # 海思曲线上 PWL12 的 2176 对应线性 DN 65535。
        max_raw = HISI_X8B_PWL12_LINEAR16_MAX
        bit_depth = 16

    scale = 2.0 ** (10 - bit_depth)
    rows = []
    for dataset in datasets:
        bright = dataset.bright
        dark = dataset.dark or bright
        frames = min(bright.frames, dark.frames)

        # 求亮帧的斜率k
        bright_slope = fit_slope(
            bright.path, frames, width * height, black_level, scale, depwl_lut, max_raw=max_raw
        )

        dark_slope = bright_slope
        if dark.path != bright.path:
            # 求暗帧的斜率k
            dark_slope = fit_slope(
                dark.path, frames, width * height, black_level, scale, depwl_lut, max_raw=max_raw
            )

        # 求平均斜率k，并从10bit映射到8bit
        k = (0.3 * bright_slope + 0.7 * dark_slope) / 4.0

        # 求截距b，并从10bit映射到8bit，除于16.0
        b = black_power(
            dataset.black, frames, width, height, black_level, scale, depwl_lut, max_raw=max_raw
        ) / 16.0
        rows.append((dataset.iso, k, b))

    if len(rows) < COARSE_ISO_ROWS:
        iso, k, b = rows[-1]
        for step in range(1, COARSE_ISO_ROWS - len(rows) + 1):
            rows.append((iso * 2**step, k * 2**step, b * 4**step))
    return rows


def fit_polynomial(iso, values, degree):
    """Fit polynomial coefficients in descending degree order."""
    x = np.asarray(iso, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    coefficients, _, rank, _, _ = np.polyfit(x, y, degree, full=True)
    if rank < degree + 1:
        raise ValueError("ISO fit produced a singular polynomial")
    return coefficients.tolist()


def fit_iso_equations(rows):
    """Fit K = k1*ISO+k0 and B = b2*ISO^2+b1*ISO+b0 in each ISO range."""
    low = [row for row in rows if row[0] <= ISO_SPLIT]
    high = [row for row in rows if ISO_SPLIT < row[0] <= MAX_FIT_ISO]
    segments = {}
    for name, segment in (("low", low or high), ("high", high or low)):
        if len(segment) < 3:
            raise ValueError(f"the {name} ISO fit needs at least 3 distinct points for B")
        iso, k, b = zip(*segment)
        segments[name] = {
            "fit_iso": iso,
            "K_k1_k0": fit_polynomial(iso, k, 1),
            "B_b2_b1_b0": fit_polynomial(iso, b, 2),
        }
    return {"iso_split": ISO_SPLIT, "max_fit_iso": MAX_FIT_ISO, **segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path(__file__).resolve().parents[3] / "calibration" / "data", help="directory containing <ISO>ISO subdirectories (default: calibration/data in the project root)")
    args = parser.parse_args()

    try:
        input_data = read_data_directory(args.data_dir)

        # 得到每个iso下的k，b值
        rows = calibrate(*input_data)

        # 分段拟合 K 关于 ISO 的一次式和 B 关于 ISO 的二次式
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
