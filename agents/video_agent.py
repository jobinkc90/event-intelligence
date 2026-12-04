"""Video validation, metadata extraction, and timestamped frame sampling."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import cv2

from config import FRAMES_DIR


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm without losing the source time value."""
    total_milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _failure(video_path: Path, error: str, *, warnings: list[str] | None = None) -> dict[str, Any]:
    return {
        "success": False,
        "video_path": str(video_path),
        "metadata": None,
        "sampling_interval_seconds": None,
        "frames": [],
        "frames_extracted": 0,
        "warnings": warnings or [],
        "error": error,
    }


def process_video(
    video_path: str | Path,
    sampling_interval_seconds: float = 1.0,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a video, collect metadata, and save sampled frames.

    Sampling defaults to one frame per second. Each frame is selected by its
    nearest source frame index and timestamped as ``frame_index / fps``. A
    unique subdirectory is created for each invocation to avoid overwriting
    frames from another run.

    Invalid videos return a structured failure dictionary rather than raising.
    A non-positive or non-finite sampling interval raises ``ValueError`` because
    it is a caller configuration error.
    """
    path = Path(video_path).expanduser()
    if not math.isfinite(sampling_interval_seconds) or sampling_interval_seconds <= 0:
        raise ValueError("sampling_interval_seconds must be a finite number greater than zero")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        return _failure(
            path,
            f"Unsupported video format '{path.suffix or '(no extension)'}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}.",
        )
    if not path.exists() or not path.is_file():
        return _failure(path, "Video file does not exist or is not a regular file.")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return _failure(path, "Could not open video. The file may be invalid, corrupted, or use an unsupported codec.")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            return _failure(path, "Video metadata is invalid or incomplete (FPS, frame count, width, or height).")

        metadata = {
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": frame_count / fps,
            "width": width,
            "height": height,
            "format": path.suffix.lower().lstrip("."),
        }

        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            return _failure(path, "Video opened, but no valid frame could be decoded; the file may be corrupted.")

        base_output = Path(output_dir) if output_dir is not None else FRAMES_DIR
        run_dir = base_output / f"{path.stem}_{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=False)

        sampled_frames: list[dict[str, Any]] = []
        warnings: list[str] = []
        frame_index = 0
        sample_number = 0
        decoded_frame_count = 0

        while ok and frame is not None and frame.size > 0:
            decoded_frame_count += 1
            target_index = round(sample_number * sampling_interval_seconds * fps)
            if frame_index == target_index:
                timestamp_seconds = frame_index / fps
                frame_file = run_dir / f"frame_{frame_index:08d}_{timestamp_seconds:.3f}s.jpg"
                if not cv2.imwrite(str(frame_file), frame):
                    return _failure(path, f"Could not write sampled frame to '{frame_file}'.", warnings=warnings)

                sampled_frames.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": timestamp_seconds,
                        "timestamp": _format_timestamp(timestamp_seconds),
                        "path": str(frame_file.resolve()),
                    }
                )

                sample_number += 1
                # Multiple sample times can round to the same source frame when
                # the interval is shorter than one frame; advance past duplicates.
                while round(sample_number * sampling_interval_seconds * fps) <= frame_index:
                    sample_number += 1

            frame_index += 1
            ok, frame = capture.read()

        if decoded_frame_count < frame_count:
            warnings.append(
                f"Decoder returned {decoded_frame_count} of {frame_count} frames reported by the container; "
                "the video may be truncated or its frame-count metadata may be approximate."
            )

        return {
            "success": True,
            "video_path": str(path.resolve()),
            "metadata": metadata,
            "sampling_interval_seconds": float(sampling_interval_seconds),
            "frames": sampled_frames,
            "frames_extracted": len(sampled_frames),
            "output_dir": str(run_dir.resolve()),
            "warnings": warnings,
            "error": None,
        }
    except (cv2.error, OSError, ValueError) as exc:
        return _failure(path, f"Video processing failed: {exc}")
    finally:
        capture.release()


__all__ = ["SUPPORTED_VIDEO_EXTENSIONS", "process_video"]
