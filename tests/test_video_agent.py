"""Unit tests for the video processing agent, using a generated MP4 fixture."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from agents.video_agent import process_video


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Create a small 2.5-second MP4 locally; no dataset is needed."""
    video_path = tmp_path / "sample.mp4"
    fps = 4.0
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (96, 64),
    )
    if not writer.isOpened():
        pytest.skip("This OpenCV build does not provide an MP4 writer")

    for index in range(10):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        frame[:, :] = (index * 15, 80, 180)
        cv2.putText(frame, str(index), (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return video_path


def test_extracts_metadata_and_one_frame_per_second(sample_video: Path, tmp_path: Path) -> None:
    result = process_video(sample_video, output_dir=tmp_path / "frames")

    assert result["success"] is True
    assert result["error"] is None
    assert result["metadata"]["fps"] == pytest.approx(4.0)
    assert result["metadata"]["frame_count"] == 10
    assert result["metadata"]["duration_seconds"] == pytest.approx(2.5)
    assert (result["metadata"]["width"], result["metadata"]["height"]) == (96, 64)
    assert [item["frame_index"] for item in result["frames"]] == [0, 4, 8]
    assert [item["timestamp_seconds"] for item in result["frames"]] == pytest.approx([0.0, 1.0, 2.0])
    assert [item["timestamp"] for item in result["frames"]] == [
        "00:00:00.000",
        "00:00:01.000",
        "00:00:02.000",
    ]
    assert all(Path(item["path"]).is_file() for item in result["frames"])


def test_supports_configurable_sampling_interval(sample_video: Path, tmp_path: Path) -> None:
    result = process_video(sample_video, sampling_interval_seconds=0.5, output_dir=tmp_path / "frames")

    assert result["success"] is True
    assert result["sampling_interval_seconds"] == 0.5
    assert [item["frame_index"] for item in result["frames"]] == [0, 2, 4, 6, 8]


@pytest.mark.parametrize(
    ("suffix", "codec"),
    [(".avi", "MJPG"), (".mov", "mp4v"), (".mkv", "mp4v")],
)
def test_reads_supported_video_containers(suffix: str, codec: str, tmp_path: Path) -> None:
    video_path = tmp_path / f"container{suffix}"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*codec), 2.0, (64, 48))
    if not writer.isOpened():
        pytest.skip(f"This OpenCV build cannot write {suffix} test files")
    for _ in range(4):
        writer.write(np.full((48, 64, 3), 100, dtype=np.uint8))
    writer.release()

    result = process_video(video_path, output_dir=tmp_path / "frames")

    assert result["success"] is True, result["error"]
    assert result["metadata"]["format"] == suffix.lstrip(".")
    assert result["frames_extracted"] == 2


@pytest.mark.parametrize("interval", [0, -1, float("inf"), float("nan")])
def test_rejects_invalid_sampling_interval(sample_video: Path, interval: float) -> None:
    with pytest.raises(ValueError, match="sampling_interval_seconds"):
        process_video(sample_video, sampling_interval_seconds=interval)


def test_returns_error_for_missing_video(tmp_path: Path) -> None:
    result = process_video(tmp_path / "missing.mp4")

    assert result["success"] is False
    assert result["metadata"] is None
    assert result["frames"] == []
    assert "does not exist" in result["error"]


def test_returns_error_for_unsupported_extension(tmp_path: Path) -> None:
    bad_video = tmp_path / "video.wmv"
    bad_video.write_bytes(b"not a video")

    result = process_video(bad_video)

    assert result["success"] is False
    assert "Unsupported video format" in result["error"]


def test_returns_error_for_corrupted_video(tmp_path: Path) -> None:
    corrupt_video = tmp_path / "corrupt.mp4"
    corrupt_video.write_bytes(b"this is not a valid mp4 container")

    result = process_video(corrupt_video)

    assert result["success"] is False
    assert result["frames"] == []
    assert result["error"]
