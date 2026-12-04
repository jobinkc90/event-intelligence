"""Associate visual event evidence with events and extract context clips."""

from __future__ import annotations

import math
import re
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2

from config import EVIDENCE_DIR


def _events_from(data: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(data, Mapping):
        data = data.get("events", [])
    return [dict(event) for event in data if isinstance(event, Mapping)]


def _safe_name(value: Any) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return safe or "event"


def _frame_records(
    detection_result: Mapping[str, Any] | None,
    sampled_frames: Iterable[Mapping[str, Any]] | None,
) -> dict[int, dict[str, Any]]:
    combined: dict[int, dict[str, Any]] = {}
    if detection_result:
        frames = detection_result.get("frames", [])
        if isinstance(frames, list):
            for ordinal, frame in enumerate(frames):
                if isinstance(frame, Mapping):
                    index = int(frame.get("frame_index", ordinal))
                    combined[index] = dict(frame)

        # Older/custom detection results may expose detections only in a flat list.
        for detection in detection_result.get("detections", []) if isinstance(detection_result.get("detections", []), list) else []:
            if not isinstance(detection, Mapping):
                continue
            try:
                index = int(detection.get("frame_index"))
            except (TypeError, ValueError):
                continue
            frame = combined.setdefault(index, {"frame_index": index, "detections": []})
            if not frame.get("detections"):
                frame.setdefault("detections", []).append(dict(detection))

    if sampled_frames:
        for ordinal, frame in enumerate(sampled_frames):
            if not isinstance(frame, Mapping):
                continue
            try:
                index = int(frame.get("frame_index", ordinal))
            except (TypeError, ValueError):
                index = ordinal
            existing = combined.setdefault(index, {})
            for key, value in frame.items():
                existing.setdefault(key, value)
    return combined


def _draw_boxes(image: Any, detections: list[Mapping[str, Any]]) -> Any:
    annotated = image.copy()
    for detection in detections:
        box = detection.get("bounding_box", detection.get("bbox_xyxy", detection.get("bbox")))
        if isinstance(box, Mapping):
            try:
                coords = [float(box[key]) for key in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                coords = [float(value) for value in box]
            except (TypeError, ValueError):
                continue
        else:
            continue
        if not all(math.isfinite(value) for value in coords):
            continue
        x1, y1, x2, y2 = (round(value) for value in coords)
        if x2 <= x1 or y2 <= y1:
            continue
        label = str(detection.get("object_class", detection.get("class_name", "object")))
        if detection.get("confidence") is not None:
            try:
                label += f" {float(detection['confidence']):.2f}"
            except (TypeError, ValueError):
                pass
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(annotated, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    return annotated


def _extract_clip(
    video_path: Path,
    destination: Path,
    start_seconds: float,
    end_seconds: float,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open source video '{video_path}'.")

    writer = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError("Source video has invalid FPS, frame count, or dimensions.")

        duration = frame_count / fps
        actual_start = min(max(0.0, start_seconds), duration)
        actual_end = min(max(actual_start, end_seconds), duration)
        first_frame = max(0, int(math.floor(actual_start * fps)))
        last_frame = min(frame_count - 1, int(math.ceil(actual_end * fps)))
        destination.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(destination),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError("OpenCV could not initialize the MP4 clip writer.")

        capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        written = 0
        current_frame = first_frame
        while current_frame <= last_frame:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                break
            writer.write(frame)
            written += 1
            current_frame += 1
        if written == 0:
            raise ValueError("No frames could be decoded for this event clip.")

        actual_start = first_frame / fps
        actual_end = min(last_frame / fps, duration)
        return {
            "path": str(destination.resolve()),
            "start_timestamp_seconds": actual_start,
            "end_timestamp_seconds": actual_end,
            "duration_seconds": max(0.0, actual_end - actual_start),
            "frame_count": written,
            "fps": fps,
        }
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def extract_event_evidence(
    events: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    video_path: str | Path,
    detection_result: Mapping[str, Any] | None = None,
    sampled_frames: Iterable[Mapping[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    pre_roll_seconds: float = 3.0,
    post_roll_seconds: float = 3.0,
) -> dict[str, Any]:
    """Save event-associated annotated frames and approximately +/-3s clips.

    Detection Agent annotated images are reused when present. If only sampled
    source frames are supplied, this agent draws the corresponding detections
    before saving the event image. Each invocation writes to a unique folder.
    """
    if not math.isfinite(pre_roll_seconds) or pre_roll_seconds < 0:
        raise ValueError("pre_roll_seconds must be finite and non-negative")
    if not math.isfinite(post_roll_seconds) or post_roll_seconds < 0:
        raise ValueError("post_roll_seconds must be finite and non-negative")

    event_records = _events_from(events)
    base_output = Path(output_dir) if output_dir is not None else EVIDENCE_DIR
    run_dir = base_output / f"event_evidence_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    frames_by_index = _frame_records(detection_result, sampled_frames)
    source_video = Path(video_path).expanduser()

    processed_events: list[dict[str, Any]] = []
    evidence_records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for ordinal, event in enumerate(event_records, start=1):
        event_id = str(event.get("event_id") or f"event_{ordinal:04d}")
        event_dir = run_dir / _safe_name(event_id)
        event_dir.mkdir(parents=True, exist_ok=True)
        event_errors: list[str] = []

        try:
            start = float(event.get("start_timestamp_seconds", 0.0))
            end = float(event.get("end_timestamp_seconds", start))
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
                raise ValueError("Event timestamps must be finite, non-negative, and ordered.")
        except (TypeError, ValueError) as exc:
            start, end = 0.0, 0.0
            event_errors.append(str(exc))

        requested_indices = event.get("frame_indices", [])
        try:
            requested_indices = {int(index) for index in requested_indices}
        except (TypeError, ValueError):
            requested_indices = set()

        selected_frames = [
            (index, frame)
            for index, frame in sorted(frames_by_index.items())
            if index in requested_indices
            or (not requested_indices and start <= float(frame.get("timestamp_seconds", -1)) <= end)
        ]
        annotated_paths: list[str] = []
        for image_number, (frame_index, frame_record) in enumerate(selected_frames, start=1):
            source = frame_record.get("annotated_frame_path") or frame_record.get("path") or frame_record.get("frame_path")
            if not source:
                event_errors.append(f"No image path is available for frame {frame_index}.")
                continue
            source_path = Path(source)
            image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                event_errors.append(f"Could not read evidence image '{source_path}'.")
                continue
            if frame_record.get("annotated_frame_path"):
                annotated = image
            else:
                detections = frame_record.get("detections", [])
                annotated = _draw_boxes(image, detections if isinstance(detections, list) else [])

            image_path = event_dir / f"{_safe_name(event_id)}_frame_{frame_index:08d}_{image_number:02d}.jpg"
            if not cv2.imwrite(str(image_path), annotated):
                event_errors.append(f"Could not save annotated image '{image_path}'.")
                continue
            annotated_paths.append(str(image_path.resolve()))

        if not annotated_paths:
            event_errors.append("No annotated frame image could be associated with this event.")

        clip_info = None
        clip_error = None
        if source_video.is_file():
            clip_start = max(0.0, start - pre_roll_seconds)
            clip_end = end + post_roll_seconds
            clip_path = event_dir / f"{_safe_name(event_id)}_context.mp4"
            try:
                clip_info = _extract_clip(source_video, clip_path, clip_start, clip_end)
            except (cv2.error, OSError, ValueError) as exc:
                clip_error = str(exc)
                event_errors.append(f"clip: {exc}")
        else:
            clip_error = f"Source video '{source_video}' does not exist or is not a file."
            event_errors.append(f"clip: {clip_error}")

        evidence = {
            "event_id": event_id,
            "annotated_images": annotated_paths,
            "clip": clip_info,
            "clip_error": clip_error,
            "errors": event_errors,
        }
        updated_event = dict(event)
        updated_event["event_id"] = event_id
        updated_event["evidence_references"] = evidence
        processed_events.append(updated_event)
        evidence_records.append(evidence)
        if event_errors:
            errors.append({"event_id": event_id, "errors": event_errors})

    return {
        "success": not errors,
        "output_dir": str(run_dir.resolve()),
        "events": processed_events,
        "evidence": evidence_records,
        "errors": errors,
    }


__all__ = ["extract_event_evidence"]
