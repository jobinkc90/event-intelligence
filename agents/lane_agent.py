"""Conservative OpenCV lane-marking cues for sampled road-video frames.

The module estimates visible lane boundaries only. Its lane-departure output is
an inferred image-geometry candidate, never confirmation of an ECU alert.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _line_x_at_y(line: np.ndarray, target_y: float) -> tuple[float, float] | None:
    x1, y1, x2, y2 = (float(value) for value in line.reshape(-1))
    dy = y2 - y1
    if abs(dy) < 1.0:
        return None
    dx_dy = (x2 - x1) / dy
    if not math.isfinite(dx_dy):
        return None
    x = x1 + (target_y - y1) * dx_dy
    return x, dx_dy


def _boundary_estimates(frame: np.ndarray) -> dict[str, float] | None:
    height, width = frame.shape[:2]
    if width < 64 or height < 64:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    roi_top = int(height * 0.55)
    roi = np.zeros_like(edges)
    polygon = np.asarray([[(0, height - 1), (int(width * 0.42), roi_top), (int(width * 0.58), roi_top), (width - 1, height - 1)]])
    cv2.fillPoly(roi, polygon, 255)
    edges = cv2.bitwise_and(edges, roi)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, int(width * 0.04)),
        minLineLength=max(20, int(height * 0.08)),
        maxLineGap=max(15, int(height * 0.04)),
    )
    if lines is None:
        return None

    left_lines: list[tuple[float, float, float]] = []
    right_lines: list[tuple[float, float, float]] = []
    y_top = float(roi_top)
    y_bottom = float(height - 1)
    for line in lines:
        values = line.reshape(-1)
        segment_length = float(np.hypot(values[2] - values[0], values[3] - values[1]))
        top_point = _line_x_at_y(line, y_top)
        bottom_point = _line_x_at_y(line, y_bottom)
        if top_point is None or bottom_point is None:
            continue
        dx_dy = top_point[1]
        midpoint = (top_point[0] + bottom_point[0]) / 2
        if dx_dy < -0.08 and midpoint < width * 0.55:
            left_lines.append((top_point[0], bottom_point[0], segment_length))
        elif dx_dy > 0.08 and midpoint > width * 0.45:
            right_lines.append((top_point[0], bottom_point[0], segment_length))

    if not left_lines or not right_lines:
        return None

    def weighted_mean(lines_for_side: list[tuple[float, float, float]], column: int) -> float:
        total_weight = sum(item[2] for item in lines_for_side)
        return sum(item[column] * item[2] for item in lines_for_side) / max(total_weight, 1.0)

    left_top = weighted_mean(left_lines, 0)
    left_bottom = weighted_mean(left_lines, 1)
    right_top = weighted_mean(right_lines, 0)
    right_bottom = weighted_mean(right_lines, 1)
    lane_width = right_bottom - left_bottom
    if lane_width < width * 0.12 or lane_width > width * 0.95:
        return None
    if not left_bottom < width / 2 < right_bottom:
        return None

    return {
        "left_boundary_top_x": left_top,
        "left_boundary_bottom_x": left_bottom,
        "right_boundary_top_x": right_top,
        "right_boundary_bottom_x": right_bottom,
        "lane_center_bottom_x": (left_bottom + right_bottom) / 2,
        "lane_width_bottom_px": lane_width,
        "image_center_x": width / 2,
        "frame_width": float(width),
        "frame_height": float(height),
        "line_segment_count": float(len(left_lines) + len(right_lines)),
    }


def detect_lane_cues(
    frames: Iterable[Mapping[str, Any]],
    *,
    departure_offset_threshold: float = 0.75,
) -> dict[str, Any]:
    """Estimate lane boundary geometry and possible ego-path edge proximity.

    The offset ratio compares image-center displacement to half the estimated
    lane width. A candidate is emitted only when both left and right markings
    are visible and that ratio crosses ``departure_offset_threshold``.
    """
    if not math.isfinite(departure_offset_threshold) or not 0 < departure_offset_threshold <= 1:
        raise ValueError("departure_offset_threshold must be greater than 0 and at most 1")

    lane_frames: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    records = list(frames)
    for ordinal, record in enumerate(records):
        frame_index = record.get("frame_index", ordinal)
        timestamp = record.get("timestamp_seconds", 0.0)
        frame_result: dict[str, Any] = {
            "frame_index": int(frame_index),
            "timestamp_seconds": float(timestamp),
            "lane_markings_detected": False,
            "lane_departure_candidate": False,
            "lane_offset_ratio": None,
            "lane_geometry": None,
        }
        try:
            image_path = record.get("path") or record.get("frame_path")
            if not image_path:
                raise ValueError("Frame record has no image path.")
            frame = cv2.imread(str(Path(image_path)), cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise ValueError(f"Could not decode frame '{image_path}'.")
            geometry = _boundary_estimates(frame)
            if geometry is not None:
                offset_ratio = abs(geometry["lane_center_bottom_x"] - geometry["image_center_x"]) / max(
                    geometry["lane_width_bottom_px"] / 2, 1.0
                )
                frame_result.update(
                    lane_markings_detected=True,
                    lane_departure_candidate=offset_ratio >= departure_offset_threshold,
                    lane_offset_ratio=float(offset_ratio),
                    lane_geometry=geometry,
                )
        except (cv2.error, OSError, TypeError, ValueError) as exc:
            errors.append({"frame_index": frame_index, "error": str(exc)})
        lane_frames.append(frame_result)

    return {
        "success": not errors,
        "method": "opencv_canny_hough_lane_geometry",
        "departure_offset_threshold": float(departure_offset_threshold),
        "frames": lane_frames,
        "candidate_count": sum(frame["lane_departure_candidate"] for frame in lane_frames),
        "errors": errors,
        "interpretation": "Visual lane-marking heuristic only; no ECU activation is confirmed.",
    }


__all__ = ["detect_lane_cues"]
