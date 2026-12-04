"""Temporal grouping and conservative visual ADAS-scenario inference.

Events in this module come from detections and optional visual cues. They do
not establish ECU state or prove that AEB, FCW, or another ADAS feature fired.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any


VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "train", "truck"}
SIGN_CLASSES = {"stop sign", "traffic sign", "yield sign", "speed limit sign", "road sign"}


def _timestamp_text(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_part, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}.{milliseconds:03d}"


def _parse_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed >= 0 else None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        try:
            hours, minutes, seconds = value.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        except (ValueError, TypeError):
            return None
    return None


def _bbox_from(record: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    value = record.get("bounding_box", record.get("bbox", record.get("bbox_xyxy")))
    if isinstance(value, Mapping):
        try:
            box = tuple(float(value[key]) for key in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            return None
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            box = tuple(float(coord) for coord in value)
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not all(math.isfinite(coord) for coord in box) or box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box  # type: ignore[return-value]


def _category_and_type(record: Mapping[str, Any]) -> tuple[str, str, str] | None:
    class_name = str(record.get("object_class", record.get("class_name", "unknown"))).strip().lower()
    class_id = record.get("class_id")
    try:
        class_id = int(class_id) if class_id is not None else None
    except (TypeError, ValueError):
        class_id = None
    category = str(record.get("category", "")).strip().lower()

    if category == "pedestrian" or class_name in {"person", "pedestrian"} or class_id == 0:
        return "pedestrian", "pedestrian_detection", class_name if class_name != "unknown" else "person"
    if category == "vehicle" or class_name in VEHICLE_CLASSES or class_id in {1, 2, 3, 5, 6, 7}:
        return "vehicle", "vehicle_detection", class_name
    if category == "traffic_light" or class_name in {"traffic light", "traffic_light"} or class_id == 9:
        return "traffic_light", "traffic_light_detection", class_name if class_name != "unknown" else "traffic light"
    if (
        category == "traffic_sign"
        or class_name in SIGN_CLASSES
        or "traffic sign" in class_name
        or class_id == 11
    ):
        return "traffic_sign", "traffic_sign_detection", class_name if class_name != "unknown" else "stop sign"
    return None


def _lane_cue_value(record: Mapping[str, Any]) -> tuple[bool, float | None]:
    value = record.get("lane_departure_candidate", record.get("lane_departure_score"))
    if isinstance(value, bool):
        return value, None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(score):
        return False, None
    return score >= 0.5, min(1.0, max(0.0, score))


def _flatten_input(
    data: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    frame_width: int | None,
    frame_height: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    raw_records: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []

    if isinstance(data, Mapping):
        global_meta = data.get("metadata", {}) if isinstance(data.get("metadata", {}), Mapping) else {}
        frame_width = frame_width or global_meta.get("width")
        frame_height = frame_height or global_meta.get("height")
        frames = data.get("frames")
        if isinstance(frames, list):
            for ordinal, frame in enumerate(frames):
                if not isinstance(frame, Mapping):
                    warnings.append(f"Frame record {ordinal} was ignored because it is not an object.")
                    continue
                frame_meta = {
                    "frame_index": frame.get("frame_index", ordinal),
                    "timestamp_seconds": frame.get("timestamp_seconds"),
                    "timestamp": frame.get("timestamp"),
                    "frame_width": frame.get("frame_width", frame.get("width", frame_width)),
                    "frame_height": frame.get("frame_height", frame.get("height", frame_height)),
                    "lane_departure_candidate": frame.get("lane_departure_candidate"),
                    "lane_departure_score": frame.get("lane_departure_score"),
                }
                detections = frame.get("detections", [])
                if not isinstance(detections, list):
                    warnings.append(f"Detections for frame {ordinal} were ignored because they are not a list.")
                    continue
                raw_records.extend((detection, frame_meta) for detection in detections if isinstance(detection, Mapping))
        else:
            detections = data.get("detections", [])
            if isinstance(detections, list):
                raw_records.extend((detection, {}) for detection in detections if isinstance(detection, Mapping))
    else:
        for ordinal, item in enumerate(data):
            if not isinstance(item, Mapping):
                continue
            nested = item.get("detections")
            if isinstance(nested, list):
                frame_meta = {
                    "frame_index": item.get("frame_index", ordinal),
                    "timestamp_seconds": item.get("timestamp_seconds"),
                    "timestamp": item.get("timestamp"),
                    "frame_width": item.get("frame_width", item.get("width", frame_width)),
                    "frame_height": item.get("frame_height", item.get("height", frame_height)),
                    "lane_departure_candidate": item.get("lane_departure_candidate"),
                    "lane_departure_score": item.get("lane_departure_score"),
                }
                raw_records.extend((detection, frame_meta) for detection in nested if isinstance(detection, Mapping))
            else:
                raw_records.append((item, {}))

    normalized: list[dict[str, Any]] = []
    for ordinal, (record, frame_meta) in enumerate(raw_records):
        event_info = _category_and_type(record)
        if event_info is None:
            continue
        timestamp = _parse_timestamp(record.get("timestamp_seconds", frame_meta.get("timestamp_seconds")))
        if timestamp is None:
            timestamp = _parse_timestamp(record.get("timestamp", frame_meta.get("timestamp")))
        bbox = _bbox_from(record)
        if timestamp is None or bbox is None:
            warnings.append(f"Detection {ordinal} was ignored because its timestamp or bounding box is invalid.")
            continue
        try:
            confidence = float(record.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0
        confidence = min(1.0, max(0.0, confidence))
        try:
            frame_index = int(record.get("frame_index", frame_meta.get("frame_index", ordinal)))
        except (TypeError, ValueError):
            frame_index = ordinal
        try:
            width = int(record.get("frame_width", frame_meta.get("frame_width", frame_width) or 0))
            height = int(record.get("frame_height", frame_meta.get("frame_height", frame_height) or 0))
        except (TypeError, ValueError):
            width, height = 0, 0

        lane_value = record if ("lane_departure_candidate" in record or "lane_departure_score" in record) else frame_meta
        lane_cue, lane_score = _lane_cue_value(lane_value)
        normalized.append(
            {
                "timestamp_seconds": timestamp,
                "frame_index": frame_index,
                "bbox": bbox,
                "confidence": confidence,
                "class_name": event_info[2],
                "category": event_info[0],
                "event_type": event_info[1],
                "explicit_track_id": record.get("track_id"),
                "frame_width": width,
                "frame_height": height,
                "lane_cue": lane_cue,
                "lane_score": lane_score,
            }
        )

    normalized.sort(key=lambda item: (item["timestamp_seconds"], item["frame_index"], item["category"]))
    return _deduplicate_same_frame(normalized), warnings


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _deduplicate_same_frame(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for current in records:
        duplicate_index = next(
            (
                index
                for index, previous in enumerate(kept)
                if previous["frame_index"] == current["frame_index"]
                and previous["timestamp_seconds"] == current["timestamp_seconds"]
                and previous["category"] == current["category"]
                and previous["class_name"] == current["class_name"]
                and _iou(previous["bbox"], current["bbox"]) >= 0.9
            ),
            None,
        )
        if duplicate_index is None:
            kept.append(current)
        elif current["confidence"] > kept[duplicate_index]["confidence"]:
            kept[duplicate_index] = current
    return kept


def _association_score(previous: dict[str, Any], current: dict[str, Any]) -> float | None:
    if previous["category"] != current["category"] or previous["class_name"] != current["class_name"]:
        return None
    if previous["frame_index"] == current["frame_index"]:
        return None
    explicit = current["explicit_track_id"]
    if explicit is not None or previous["explicit_track_id"] is not None:
        return 2.0 if explicit is not None and previous["explicit_track_id"] == explicit else None

    overlap = _iou(previous["bbox"], current["bbox"])
    ax = (previous["bbox"][0] + previous["bbox"][2]) / 2
    ay = (previous["bbox"][1] + previous["bbox"][3]) / 2
    bx = (current["bbox"][0] + current["bbox"][2]) / 2
    by = (current["bbox"][1] + current["bbox"][3]) / 2
    distance = math.hypot(ax - bx, ay - by)
    diagonal = max(
        math.hypot(previous["bbox"][2] - previous["bbox"][0], previous["bbox"][3] - previous["bbox"][1]),
        math.hypot(current["bbox"][2] - current["bbox"][0], current["bbox"][3] - current["bbox"][1]),
    )
    if overlap < 0.05 and distance > max(30.0, diagonal * 1.5):
        return None
    return overlap + max(0.0, 1.0 - distance / max(diagonal * 1.5, 1.0)) * 0.05


def _build_tracks(records: list[dict[str, Any]], max_track_gap_seconds: float) -> list[dict[str, Any]]:
    tracks: list[dict[str, Any]] = []
    for record in records:
        candidates: list[tuple[float, dict[str, Any]]] = []
        for track in tracks:
            previous = track["observations"][-1]
            gap = record["timestamp_seconds"] - previous["timestamp_seconds"]
            if gap < 0 or gap > max_track_gap_seconds:
                continue
            score = _association_score(previous, record)
            if score is not None:
                candidates.append((score, track))
        if candidates:
            _, selected = max(candidates, key=lambda item: item[0])
            selected["observations"].append(record)
        else:
            tracks.append({"track_id": f"track_{len(tracks) + 1:04d}", "observations": [record]})
    return tracks


def _event_record(
    event_type: str,
    track: dict[str, Any],
    observations: list[dict[str, Any]],
    description: str,
    *,
    interpretation: str = "observed_visual_event",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    start = observations[0]["timestamp_seconds"]
    end = observations[-1]["timestamp_seconds"]
    confidences = [item["confidence"] for item in observations]
    result = {
        "event_id": "",
        "event_type": event_type,
        "track_id": track["track_id"],
        "object_class": observations[0]["class_name"],
        "start_timestamp_seconds": start,
        "end_timestamp_seconds": end,
        "start_timestamp": _timestamp_text(start),
        "end_timestamp": _timestamp_text(end),
        "duration_seconds": max(0.0, end - start),
        "mean_detection_confidence": sum(confidences) / len(confidences),
        "peak_detection_confidence": max(confidences),
        "observation_count": len(observations),
        "frame_indices": [item["frame_index"] for item in observations],
        "description": description,
        "interpretation": interpretation,
        "evidence_basis": "video_object_detections",
        "adas_activation": {"confirmed": False, "status": "not_verified_by_ECU_signals_or_labels"},
    }
    if extra:
        result.update(extra)
    return result


def _presence_description(category: str, class_name: str, count: int, duration: float) -> str:
    label = "Pedestrian" if category == "pedestrian" else class_name.replace("_", " ").title()
    return f"{label} detected in {count} sampled frame(s) over {duration:.2f} seconds."


def _collision_candidate(track: dict[str, Any]) -> dict[str, Any] | None:
    observations = track["observations"]
    if len(observations) < 3 or any(item["frame_width"] <= 0 or item["frame_height"] <= 0 for item in observations):
        return None

    areas = [(item["bbox"][2] - item["bbox"][0]) * (item["bbox"][3] - item["bbox"][1]) for item in observations]
    if areas[0] <= 0 or areas[-1] / areas[0] < 1.5:
        return None
    if any(later < earlier * 0.9 for earlier, later in zip(areas, areas[1:])):
        return None

    centered = []
    for item in observations:
        center_x = (item["bbox"][0] + item["bbox"][2]) / 2
        center_y = (item["bbox"][1] + item["bbox"][3]) / 2
        centered.append(
            0.2 <= center_x / item["frame_width"] <= 0.8
            and 0.15 <= center_y / item["frame_height"] <= 0.95
        )
    if not all(centered):
        return None

    growth_ratio = areas[-1] / areas[0]
    scenario = _event_record(
        "potential_forward_collision_scenario",
        track,
        observations,
        "A tracked vehicle stayed near the forward image center and grew in apparent size over consecutive frames. "
        "This is a visual collision-risk candidate only; distance, speed, braking, ECU signals, and verified labels "
        "were not available.",
        interpretation="inferred_visual_scenario",
        extra={
            "visual_evidence": {
                "bbox_area_growth_ratio": growth_ratio,
                "motion_basis": "increasing_bounding_box_area_with_stable_forward_image_position",
            }
        },
    )
    return scenario


def analyze_events(
    detection_data: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    max_track_gap_seconds: float = 2.5,
    lane_cues: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Group consecutive detections into JSON-compatible event occurrences.

    Accepts Agent 2's result dictionary, a list of frame records containing
    ``detections``, or a flat list of detection dictionaries. Lane departure
    candidates require an explicit upstream visual cue such as
    ``lane_departure_candidate`` or ``lane_departure_score``; object boxes alone
    are not sufficient to infer lane geometry. Forward collision candidates
    require frame dimensions and a centered, growing vehicle track.
    """
    if not math.isfinite(max_track_gap_seconds) or max_track_gap_seconds < 0:
        raise ValueError("max_track_gap_seconds must be a finite non-negative number")
    records, warnings = _flatten_input(detection_data, frame_width, frame_height)
    tracks = _build_tracks(records, max_track_gap_seconds)
    events: list[dict[str, Any]] = []

    for track in tracks:
        observations = track["observations"]
        first = observations[0]
        event_type = first["event_type"]
        duration = observations[-1]["timestamp_seconds"] - first["timestamp_seconds"]
        events.append(
            _event_record(
                event_type,
                track,
                observations,
                _presence_description(first["category"], first["class_name"], len(observations), duration),
            )
        )

        if first["category"] == "vehicle":
            lane_observations = [item for item in observations if item["lane_cue"]]
            if lane_observations:
                lane_confidences = [item["lane_score"] for item in lane_observations if item["lane_score"] is not None]
                events.append(
                    _event_record(
                        "lane_departure_candidate",
                        track,
                        lane_observations,
                        "An upstream visual cue marked a possible lane departure. Lane markings, vehicle signals, "
                        "and ECU activation were not independently verified.",
                        interpretation="inferred_visual_scenario",
                        extra={
                            "cue_confidence": sum(lane_confidences) / len(lane_confidences) if lane_confidences else None,
                            "evidence_basis": "upstream_visual_lane_departure_cue",
                        },
                    )
                )

            if first["category"] == "vehicle":
                collision = _collision_candidate(track)
                if collision:
                    events.append(collision)

    # Ego-lane geometry is independent of detected road users. Keep these
    # visual-only candidates separate instead of attaching them to a vehicle
    # track or fabricating an object detection.
    if lane_cues and isinstance(lane_cues.get("frames"), list):
        candidates = [
            cue for cue in lane_cues["frames"]
            if isinstance(cue, Mapping) and cue.get("lane_departure_candidate")
        ]
        groups: list[list[Mapping[str, Any]]] = []
        for cue in sorted(candidates, key=lambda item: float(item.get("timestamp_seconds", 0.0))):
            timestamp = float(cue.get("timestamp_seconds", 0.0))
            if not math.isfinite(timestamp) or timestamp < 0:
                warnings.append("An invalid lane-cue timestamp was ignored.")
                continue
            if not groups or timestamp - float(groups[-1][-1].get("timestamp_seconds", 0.0)) > max_track_gap_seconds:
                groups.append([cue])
            else:
                groups[-1].append(cue)
        for index, group in enumerate(groups, start=1):
            start = float(group[0].get("timestamp_seconds", 0.0))
            end = float(group[-1].get("timestamp_seconds", start))
            ratios = [float(cue["lane_offset_ratio"]) for cue in group if cue.get("lane_offset_ratio") is not None]
            offset = sum(ratios) / len(ratios) if ratios else None
            events.append({
                "event_id": "",
                "event_type": "lane_departure_candidate",
                "object_class": "ego_lane_geometry",
                "track_id": f"ego_lane_{index:04d}",
                "start_timestamp_seconds": start,
                "end_timestamp_seconds": end,
                "start_timestamp": _timestamp_text(start),
                "end_timestamp": _timestamp_text(end),
                "duration_seconds": max(0.0, end - start),
                "mean_detection_confidence": None,
                "confidence": None,
                "frame_indices": [int(cue.get("frame_index", 0)) for cue in group],
                "description": "Visible lane geometry placed the image center near a lane boundary across consecutive sampled frames. This is an inferred visual lane-departure candidate; vehicle signals and ECU activation were not verified.",
                "interpretation": "inferred_visual_scenario",
                "visual_evidence": {"motion_basis": "opencv_canny_hough_lane_geometry", "mean_lane_offset_ratio": offset},
                "adas_activation": {"status": "not_verified", "evidence": []},
            })

    events.sort(key=lambda event: (event["start_timestamp_seconds"], event["event_type"], event["track_id"]))
    for index, event in enumerate(events, start=1):
        event["event_id"] = f"event_{index:04d}"

    return {
        "success": True,
        "event_count": len(events),
        "events": events,
        "warnings": warnings,
        "ecu_activation_claims": [],
        "message": "Events describe visual detections or inferred visual scenarios; ECU activation was not verified.",
    }


__all__ = ["analyze_events"]
