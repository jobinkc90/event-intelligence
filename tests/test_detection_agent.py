"""Tests for CPU detection output and annotations without downloading weights."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from agents.detection_agent import DetectionAgent
from agents.video_agent import process_video


class FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = np.asarray(
            [
                [5.0, 6.0, 30.0, 34.0],
                [35.0, 8.0, 70.0, 40.0],
                [2.0, 2.0, 10.0, 10.0],
            ],
            dtype=np.float32,
        )
        self.conf = np.asarray([0.95, 0.82, 0.99], dtype=np.float32)
        self.cls = np.asarray([0, 2, 16], dtype=np.float32)  # person, car, dog

    def __len__(self) -> int:
        return len(self.cls)


class FakeModel:
    names = {0: "person", 2: "car", 16: "dog"}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> list[SimpleNamespace]:
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=FakeBoxes(), names=self.names)]


@pytest.fixture
def sampled_frames(tmp_path: Path) -> list[dict[str, Any]]:
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("This OpenCV build does not provide an MP4 writer")
    for index in range(4):
        writer.write(np.full((64, 96, 3), index * 30, dtype=np.uint8))
    writer.release()

    extracted = process_video(video_path, sampling_interval_seconds=1.0, output_dir=tmp_path / "sampled")
    assert extracted["success"] is True
    return extracted["frames"]


def test_detects_only_pedestrians_and_vehicles_and_saves_annotation(
    sampled_frames: list[dict[str, Any]], tmp_path: Path
) -> None:
    model = FakeModel()
    agent = DetectionAgent(model=model, confidence_threshold=0.5)

    result = agent.process_frames(sampled_frames, output_dir=tmp_path / "evidence")

    assert result["success"] is True
    assert result["device"] == "cpu"
    assert result["processed_frames"] == 2
    assert [item["object_class"] for item in result["detections"]] == [
        "person",
        "car",
        "person",
        "car",
    ]
    first_detection = result["detections"][0]
    assert first_detection["category"] == "pedestrian"
    assert first_detection["confidence"] == pytest.approx(0.95)
    assert first_detection["bounding_box"] == {"x1": 5.0, "y1": 6.0, "x2": 30.0, "y2": 34.0}
    assert first_detection["timestamp_seconds"] == pytest.approx(0.0)
    assert len(model.calls) == 2
    assert all(call["device"] == "cpu" and call["half"] is False for call in model.calls)
    assert all(call["conf"] == 0.5 and call["imgsz"] == 640 for call in model.calls)
    assert all(Path(frame["annotated_frame_path"]).is_file() for frame in result["frames"])

    annotated = cv2.imread(result["frames"][0]["annotated_frame_path"])
    original = cv2.imread(sampled_frames[0]["path"])
    assert annotated is not None and original is not None
    assert not np.array_equal(annotated, original)


def test_confidence_threshold_filters_low_confidence_detections(
    sampled_frames: list[dict[str, Any]], tmp_path: Path
) -> None:
    result = DetectionAgent(model=FakeModel(), confidence_threshold=0.9).process_frames(
        sampled_frames[:1], output_dir=tmp_path / "evidence"
    )

    assert result["success"] is True
    assert [item["object_class"] for item in result["detections"]] == ["person"]


def test_detection_agent_keeps_coco_traffic_light_and_stop_sign_classes(
    sampled_frames: list[dict[str, Any]], tmp_path: Path
) -> None:
    boxes = FakeBoxes()
    boxes.xyxy = np.asarray([[10, 10, 30, 50], [40, 15, 70, 55]], dtype=np.float32)
    boxes.conf = np.asarray([0.91, 0.87], dtype=np.float32)
    boxes.cls = np.asarray([9, 11], dtype=np.float32)
    model = SimpleNamespace(
        names={9: "traffic light", 11: "stop sign"},
        predict=lambda **kwargs: [SimpleNamespace(boxes=boxes, names={9: "traffic light", 11: "stop sign"})],
    )

    result = DetectionAgent(model=model).process_frames(sampled_frames[:1], output_dir=tmp_path / "evidence")

    assert result["success"] is True
    assert [(item["object_class"], item["category"]) for item in result["detections"]] == [
        ("traffic light", "traffic_light"),
        ("stop sign", "traffic_sign"),
    ]


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_rejects_invalid_confidence_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        DetectionAgent(model=FakeModel(), confidence_threshold=threshold)


def test_missing_model_is_reported_without_downloading(sampled_frames: list[dict[str, Any]], tmp_path: Path) -> None:
    result = DetectionAgent(model_path=tmp_path / "missing.pt").process_frames(
        sampled_frames, output_dir=tmp_path / "evidence"
    )

    assert result["success"] is False
    assert "allow_download=True" in result["error"]
    assert "6.5 MB" in result["error"]


def test_returns_error_for_unreadable_frame(tmp_path: Path) -> None:
    frame_path = tmp_path / "not_an_image.jpg"
    frame_path.write_bytes(b"not an image")

    result = DetectionAgent(model=FakeModel()).process_frames(
        [{"path": str(frame_path), "timestamp_seconds": 0.0}],
        output_dir=tmp_path / "evidence",
    )

    assert result["success"] is False
    assert result["processed_frames"] == 0
    assert "Could not read frame image" in result["errors"][0]["error"]
