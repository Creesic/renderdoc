"""Pixel-wise texture comparison and compact spatial-alignment hints."""

from __future__ import annotations

import binascii
import math
import struct
import zlib
from typing import Any


Pixel = tuple[float, float, float, float]


def _difference(a: float, b: float) -> tuple[float, float, bool]:
    if math.isnan(a) and math.isnan(b):
        return 0.0, 0.0, False
    if math.isnan(a) or math.isnan(b):
        return math.inf, 0.0, True
    return abs(b - a), b - a, False


def _png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"".join(b"\0" + rgba[y * width * 4 : (y + 1) * width * 4] for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def _gray(pixel: Pixel) -> float:
    values = [v for v in pixel[:3] if not math.isnan(v)]
    return sum(values) / len(values) if values else 0.0


def _alignment_hint(
    a: list[Pixel],
    width_a: int,
    height_a: int,
    b: list[Pixel],
    width_b: int,
    height_b: int,
) -> dict[str, Any]:
    grid_w = min(24, width_a, width_b)
    grid_h = min(24, height_a, height_b)
    if grid_w < 2 or grid_h < 2:
        return {"available": False, "reason": "textures_too_small"}

    def sample_grid(pixels: list[Pixel], width: int, height: int) -> list[float]:
        return [
            _gray(pixels[min(height - 1, y * height // grid_h) * width + min(width - 1, x * width // grid_w)])
            for y in range(grid_h)
            for x in range(grid_w)
        ]

    ga = sample_grid(a, width_a, height_a)
    gb = sample_grid(b, width_b, height_b)
    lo = min(ga + gb)
    hi = max(ga + gb)
    span = hi - lo
    if span <= 1e-12:
        return {"available": False, "reason": "uniform_textures"}
    ga = [(v - lo) / span for v in ga]
    gb = [(v - lo) / span for v in gb]

    shifts_x = sorted(range(-min(6, grid_w // 4), min(6, grid_w // 4) + 1), key=lambda v: (abs(v), v))
    shifts_y = sorted(range(-min(6, grid_h // 4), min(6, grid_h // 4) + 1), key=lambda v: (abs(v), v))
    scales = (1.0, 0.75, 1.25, 0.5, 1.5, 2.0)
    orientations = ((False, False), (True, False), (False, True), (True, True))
    center_x = (grid_w - 1) / 2.0
    center_y = (grid_h - 1) / 2.0

    def score(flip_x: bool, flip_y: bool, scale: float, shift_x: int, shift_y: int) -> float:
        total = 0.0
        for y in range(grid_h):
            sy = round(center_y + (y - center_y) * scale + shift_y)
            if flip_y:
                sy = grid_h - 1 - sy
            for x in range(grid_w):
                sx = round(center_x + (x - center_x) * scale + shift_x)
                if flip_x:
                    sx = grid_w - 1 - sx
                bv = gb[sy * grid_w + sx] if 0 <= sx < grid_w and 0 <= sy < grid_h else 0.0
                total += abs(ga[y * grid_w + x] - bv)
        return total / float(grid_w * grid_h)

    direct_score = score(False, False, 1.0, 0, 0)
    best = (direct_score, False, False, 1.0, 0, 0)
    for flip_x, flip_y in orientations:
        for scale in scales:
            for shift_y in shifts_y:
                for shift_x in shifts_x:
                    candidate = score(flip_x, flip_y, scale, shift_x, shift_y)
                    if candidate < best[0]:
                        best = (candidate, flip_x, flip_y, scale, shift_x, shift_y)

    best_score, flip_x, flip_y, content_scale, shift_x, shift_y = best
    improvement = max(0.0, (direct_score - best_score) / max(direct_score, 1e-12))
    return {
        "available": True,
        "method": "bounded_low_resolution_search",
        "flip_horizontal": flip_x,
        "flip_vertical": flip_y,
        "scale": {
            "x": width_b / float(width_a) * content_scale,
            "y": height_b / float(height_a) * content_scale,
            "dimension_ratio_x": width_b / float(width_a),
            "dimension_ratio_y": height_b / float(height_a),
        },
        "translation_pixels": {
            "x": shift_x * width_b / float(grid_w),
            "y": shift_y * height_b / float(grid_h),
        },
        "score": best_score,
        "direct_score": direct_score,
        "confidence": improvement,
        "mapping": "good coordinates to bad coordinates",
    }


def spatial_texture_diff(
    a: list[Pixel],
    width_a: int,
    height_a: int,
    b: list[Pixel],
    width_b: int,
    height_b: int,
    *,
    tolerance: float = 1e-5,
    heatmap_max_dimension: int = 512,
) -> dict[str, Any]:
    """Compare in A's pixel grid, nearest-resampling B when dimensions differ."""
    if len(a) != width_a * height_a or len(b) != width_b * height_b:
        raise ValueError("pixel arrays do not match their dimensions")
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be a finite non-negative number")
    if heatmap_max_dimension < 1 or heatmap_max_dimension > 4096:
        raise ValueError("heatmap_max_dimension must be between 1 and 4096")

    sums = [0.0] * 4
    signed_sums = [0.0] * 4
    maxima = [0.0] * 4
    finite_counts = [0] * 4
    channel_mismatches = [0] * 4
    nan_mismatches = [0] * 4
    magnitudes: list[float] = []
    mismatch_count = 0
    min_x, min_y = width_a, height_a
    max_x = max_y = -1

    for y in range(height_a):
        by = min(height_b - 1, (2 * y + 1) * height_b // (2 * height_a))
        for x in range(width_a):
            bx = min(width_b - 1, (2 * x + 1) * width_b // (2 * width_a))
            pa = a[y * width_a + x]
            pb = b[by * width_b + bx]
            pixel_mismatch = False
            magnitude = 0.0
            for channel in range(4):
                absolute, signed, nan_mismatch = _difference(pa[channel], pb[channel])
                if nan_mismatch:
                    nan_mismatches[channel] += 1
                else:
                    finite_counts[channel] += 1
                    sums[channel] += absolute
                    signed_sums[channel] += signed
                    maxima[channel] = max(maxima[channel], absolute)
                if nan_mismatch or absolute > tolerance:
                    channel_mismatches[channel] += 1
                    pixel_mismatch = True
                magnitude = max(magnitude, 1.0 if nan_mismatch else absolute)
            magnitudes.append(magnitude)
            if pixel_mismatch:
                mismatch_count += 1
                min_x, min_y = min(min_x, x), min(min_y, y)
                max_x, max_y = max(max_x, x), max(max_y, y)

    pixel_count = width_a * height_a
    max_magnitude = max(magnitudes, default=0.0)
    heat_step = max(1, math.ceil(max(width_a, height_a) / heatmap_max_dimension))
    heat_width = math.ceil(width_a / heat_step)
    heat_height = math.ceil(height_a / heat_step)
    heatmap = bytearray()
    for heat_y in range(heat_height):
        for heat_x in range(heat_width):
            magnitude = max(
                magnitudes[y * width_a + x]
                for y in range(heat_y * heat_step, min(height_a, (heat_y + 1) * heat_step))
                for x in range(heat_x * heat_step, min(width_a, (heat_x + 1) * heat_step))
            )
            intensity = 0 if magnitude == 0 else max(32, min(255, round(255 * magnitude / max(max_magnitude, 1e-30))))
            heatmap.extend((intensity, intensity // 5, 0, intensity))

    return {
        "comparison_dimensions": {"width": width_a, "height": height_a},
        "resampled_bad_to_good_dimensions": (width_a, height_a) != (width_b, height_b),
        "mismatch_pixel_count": mismatch_count,
        "mismatch_ratio": mismatch_count / float(pixel_count),
        "mismatch_bounds": None if mismatch_count == 0 else {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y},
        "channels": [
            {
                "channel": name,
                "mean_absolute_difference": sums[i] / max(1, finite_counts[i]),
                "mean_signed_difference": signed_sums[i] / max(1, finite_counts[i]),
                "max_absolute_difference": maxima[i],
                "mismatch_pixel_count": channel_mismatches[i],
                "nan_mismatch_count": nan_mismatches[i],
                "finite_comparison_count": finite_counts[i],
            }
            for i, name in enumerate(("r", "g", "b", "a"))
        ],
        "likely_transform": _alignment_hint(a, width_a, height_a, b, width_b, height_b),
        "heatmap_dimensions": {"width": heat_width, "height": heat_height, "source_pixel_step": heat_step},
        "heatmap_png": _png_rgba(heat_width, heat_height, bytes(heatmap)),
    }
