"""Synthetic temporal detection tests for the ADAS event intelligence agent."""

import json
from typing import Any

import pytest

from agents.event_agent import analyze_events


def _detection(
    object_class: str,
    class_id: int,
    bbox: list[float],
    confidence: float = 0.9,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "object_class": object_class,
        "class_id": class_id,
        "category": {
            0: "pedestrian",
            1: "vehicle",
            2: "vehicle",
            3: "vehicle",
            5: "vehicle",
            6: "vehicle",
            7: "vehicle",
            9: "traffic_light",
            11: "traffic_sign",
        }.get(class_id, "other"),
        "confidence": confidence,
        "bbox_xyxy": bbox,
        **extra,
    }


def _frames(entries: list[list[dict[str, Any]]], *, width: int = 640, height: int = 480) -> dict[str, Any]:
    return {
        "frames": [
            {
                "frame_index": index,
                "timestamp_seconds": float(index),
                "frame_width": width,
                "frame_height": height,
                "detections": detections,
            }
            for index, detections in enumerate(entries)
        ]
    }


def test_groups_consecutive_vehicle_and_pedestrian_detections() -> None:
    data = _frames(
        [
            [
                _detection("car", 2, [280, 220, 340, 300]),
                _detection("person", 0, [40, 180, 70, 270], 0.85),
            ],
            [
                _detection("car", 2, [284, 220, 344, 300]),
                _detection("person", 0, [42, 180, 72, 270], 0.88),
            ],
            [
                _detection("car", 2, [288, 220, 348, 300]),
                _detection("person", 0, [44, 180, 74, 270], 0.90),
            ],
        ]
    )

    result = analyze_events(data)

    assert result["event_count"] == 2
    by_type = {event["event_type"]: event for event in result["events"]}
    car_event = by_type["vehicle_detection"]
    pedestrian_event = by_type["pedestrian_detection"]
    assert car_event["observation_count"] == 3
    assert car_event["start_timestamp_seconds"] == 0.0
    assert car_event["end_timestamp_seconds"] == 2.0
    assert car_event["duration_seconds"] == 2.0
    assert car_event["mean_detection_confidence"] == pytest.approx(0.9)
    assert pedestrian_event["observation_count"] == 3
    assert pedestrian_event["duration_seconds"] == 2.0
    assert car_event["adas_activation"]["confirmed"] is False
    json.dumps(result)


def test_deduplicates_overlapping_same_frame_detections() -> None:
    data = _frames(
        [[
            _detection("car", 2, [280, 220, 340, 300], 0.7),
            _detection("car", 2, [281, 221, 341, 301], 0.95),
        ]]
    )

    result = analyze_events(data)

    assert result["event_count"] == 1
    assert result["events"][0]["observation_count"] == 1
    assert result["events"][0]["mean_detection_confidence"] == pytest.approx(0.95)


def test_groups_traffic_sign_and_traffic_light_when_present() -> None:
    data = _frames(
        [
            [
                _detection("traffic light", 9, [300, 40, 330, 100]),
                _detection("stop sign", 11, [40, 60, 85, 120]),
            ],
            [
                _detection("traffic light", 9, [301, 40, 331, 100]),
                _detection("stop sign", 11, [41, 60, 86, 120]),
            ],
        ]
    )

    result = analyze_events(data)

    assert {event["event_type"] for event in result["events"]} == {
        "traffic_light_detection",
        "traffic_sign_detection",
    }
    assert all(event["observation_count"] == 2 for event in result["events"])


def test_lane_departure_requires_explicit_visual_cue_and_is_inferred() -> None:
    data = _frames(
        [
            [_detection("car", 2, [280, 220, 340, 300], lane_departure_score=0.7)],
            [_detection("car", 2, [284, 220, 344, 300], lane_departure_candidate=True)],
        ]
    )

    result = analyze_events(data)
    lane_event = next(event for event in result["events"] if event["event_type"] == "lane_departure_candidate")

    assert lane_event["interpretation"] == "inferred_visual_scenario"
    assert lane_event["observation_count"] == 2
    assert lane_event["adas_activation"]["confirmed"] is False
    assert "not independently verified" in lane_event["description"]


def test_forward_collision_candidate_uses_centered_growing_vehicle_track() -> None:
    data = _frames(
        [
            [_detection("car", 2, [300, 225, 340, 275])],
            [_detection("car", 2, [290, 215, 350, 285])],
            [_detection("car", 2, [275, 197.5, 365, 302.5])],
        ]
    )

    result = analyze_events(data)
    collision = next(event for event in result["events"] if event["event_type"] == "potential_forward_collision_scenario")

    assert collision["interpretation"] == "inferred_visual_scenario"
    assert collision["visual_evidence"]["bbox_area_growth_ratio"] > 1.5
    assert collision["adas_activation"]["confirmed"] is False
    assert "ECU signals" in collision["description"]


def test_forward_collision_is_not_inferred_without_frame_dimensions() -> None:
    data = [
        {
            "timestamp_seconds": float(index),
            "frame_index": index,
            "detections": [_detection("car", 2, bbox)],
        }
        for index, bbox in enumerate(
            ([300, 225, 340, 275], [290, 215, 350, 285], [275, 197.5, 365, 302.5])
        )
    ]

    result = analyze_events(data)

    assert [event["event_type"] for event in result["events"]] == ["vehicle_detection"]


def test_ignores_invalid_detections_and_reports_warning() -> None:
    result = analyze_events([{"timestamp_seconds": 0, "object_class": "car", "bbox_xyxy": [1, 2, 0, 0]}])

    assert result["events"] == []
    assert result["warnings"]


def test_rejects_negative_tracking_gap() -> None:
    with pytest.raises(ValueError, match="max_track_gap_seconds"):
        analyze_events([], max_track_gap_seconds=-1)
