"""End-to-end orchestration checks with synthetic video and mocked inference."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from agents.orchestrator import run_adas_pipeline
from utils.database import Database


class _Boxes:
    xyxy = np.asarray([[20, 10, 60, 50]], dtype=np.float32)
    conf = np.asarray([0.91], dtype=np.float32)
    cls = np.asarray([2], dtype=np.float32)

    def __len__(self) -> int:
        return 1


class _FakeModel:
    names = {2: "car"}

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, **kwargs: Any) -> list[Any]:
        self.calls += 1
        assert kwargs["device"] == "cpu"
        assert kwargs["half"] is False
        return [SimpleNamespace(boxes=_Boxes(), names=self.names)]


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    path = tmp_path / "integration.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    for index in range(10):
        frame = np.full((64, 96, 3), index * 12, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _run(sample_video: Path, tmp_path: Path, model: _FakeModel, **extra: Any) -> tuple[dict[str, Any], Database]:
    db = Database(tmp_path / "integration.sqlite3")
    options = {
        "database": db,
        "sampling_interval_seconds": 1.0,
        "confidence_threshold": 0.35,
        "detection_model": model,
        "frames_output_dir": tmp_path / "frames",
        "detection_output_dir": tmp_path / "detections",
        "evidence_output_dir": tmp_path / "evidence",
        "reports_output_dir": tmp_path / "reports",
        **extra,
    }
    return run_adas_pipeline(sample_video, options), db


def test_orchestrator_initialization_and_progress(sample_video: Path, tmp_path: Path) -> None:
    model = _FakeModel()
    updates: list[tuple[str, int]] = []
    result, db = _run(sample_video, tmp_path, model, progress_callback=lambda stage, pct: updates.append((stage, pct)))
    assert result["success"] is True
    assert result["status"] == "complete"
    assert updates[0][0] == "upload_validation"
    assert updates[-1] == ("complete", 100)
    assert db.get_run(result["run_id"])["progress_percent"] == 100


def test_agent_data_transfer_and_cpu_detection(sample_video: Path, tmp_path: Path) -> None:
    model = _FakeModel()
    result, _ = _run(sample_video, tmp_path, model)
    assert model.calls == 3
    assert result["video_result"]["frames_extracted"] == 3
    assert result["detection_result"]["processed_frames"] == 3
    assert result["event_result"]["event_count"] >= 1


def test_events_evidence_and_reports_persist(sample_video: Path, tmp_path: Path) -> None:
    result, db = _run(sample_video, tmp_path, _FakeModel())
    assert result["success"]
    persisted_events = db.get_events(result["run_id"])
    assert len(persisted_events) == len(result["events"])
    assert persisted_events[0]["evidence_references"]["annotated_images"]
    assert set(db.get_reports(result["run_id"])) == {"csv", "json", "pdf"}
    assert all(Path(path).is_file() for path in db.get_reports(result["run_id"]).values())


def test_lane_agent_data_is_grouped_as_inferred_candidate(sample_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agents.orchestrator.detect_lane_cues",
        lambda frames, **kwargs: {"success": True, "errors": [], "candidate_count": 2, "frames": [
            {"frame_index": 0, "timestamp_seconds": 0.0, "lane_departure_candidate": True, "lane_offset_ratio": 0.8},
            {"frame_index": 4, "timestamp_seconds": 1.0, "lane_departure_candidate": True, "lane_offset_ratio": 0.9},
        ]},
    )
    result, _ = _run(sample_video, tmp_path, _FakeModel())
    lane = [event for event in result["events"] if event["event_type"] == "lane_departure_candidate"]
    assert len(lane) == 1
    assert lane[0]["interpretation"] == "inferred_visual_scenario"
    assert lane[0]["mean_detection_confidence"] is None
    assert lane[0]["adas_activation"]["status"] == "not_verified"


def test_invalid_video_is_recorded_as_failed_run(tmp_path: Path) -> None:
    invalid = tmp_path / "broken.mp4"
    invalid.write_bytes(b"not a video")
    db = Database(tmp_path / "failed.sqlite3")
    result = run_adas_pipeline(invalid, {"database": db, "detection_model": _FakeModel()})
    assert result["success"] is False
    assert result["status"] == "failed"
    assert db.get_run(result["run_id"])["status"] == "failed"


def test_missing_weights_failure_does_not_download(sample_video: Path, tmp_path: Path) -> None:
    db = Database(tmp_path / "missing-model.sqlite3")
    result = run_adas_pipeline(sample_video, {
        "database": db,
        "model_path": tmp_path / "missing.pt",
        "allow_model_download": False,
        "frames_output_dir": tmp_path / "frames",
    })
    assert result["success"] is False
    assert "weights were not found" in result["error"]
    assert db.get_run(result["run_id"])["status"] == "failed"


def test_duplicate_completed_request_reuses_database_records(sample_video: Path, tmp_path: Path) -> None:
    model = _FakeModel()
    first, db = _run(sample_video, tmp_path, model)
    second, _ = _run(sample_video, tmp_path, model)
    assert first["run_id"] == second["run_id"]
    assert second["duplicate"] is True
    assert model.calls == 3
    assert len(db.get_recent_runs()) == 1


def test_database_failure_is_returned_without_success_claim(sample_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = Database(tmp_path / "db-error.sqlite3")
    monkeypatch.setattr(db, "persist_analysis_events", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("disk full")))
    result = run_adas_pipeline(sample_video, {
        "database": db,
        "detection_model": _FakeModel(),
        "frames_output_dir": tmp_path / "frames",
        "detection_output_dir": tmp_path / "detection",
        "evidence_output_dir": tmp_path / "evidence",
        "reports_output_dir": tmp_path / "reports",
    })
    assert result["success"] is False
    assert "disk full" in result["error"]
    assert db.get_run(result["run_id"])["status"] == "failed"


def test_keyboard_interrupt_marks_run_interrupted(sample_video: Path, tmp_path: Path) -> None:
    db = Database(tmp_path / "interrupted.sqlite3")

    def interrupt_at_pipeline_start(stage: str, percent: int) -> None:
        if stage == "video_validation_and_frame_extraction":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_adas_pipeline(sample_video, {
            "database": db,
            "detection_model": _FakeModel(),
            "progress_callback": interrupt_at_pipeline_start,
        })
    assert db.get_recent_runs()[0]["status"] == "interrupted"


def test_signal_csv_events_merge_with_video_evidence_and_reports(sample_video: Path, tmp_path: Path) -> None:
    signal_csv = tmp_path / "signals.csv"
    pd.DataFrame({
        "timestamp_seconds": [0, 0.5, 1.0, 1.5, 2.0],
        "vehicle_speed_kph": [0, 0, 0, 0, 0],
        "AEB_enabled": [0, 1, 1, 1, 0],
        "ACC_enabled": [0, 1, 1, 1, 0],
        "ACC_active": [0, 0, 1, 1, 0],
    }).to_csv(signal_csv, index=False)

    result, db = _run(sample_video, tmp_path, _FakeModel(), signal_csv_path=signal_csv)

    assert result["success"]
    assert result["signal_result"]["row_count"] == 5
    assert result["video_metadata"]["vehicle_signal_log"]["source_name"] == "signals.csv"
    signal_events = [event for event in result["events"] if event["evidence_basis"] == "uploaded_vehicle_signal_csv"]
    assert {event["event_type"] for event in signal_events} == {
        "aeb_enabled_at_standstill", "acc_enabled_at_standstill", "acc_active_reported"
    }
    assert all(event["evidence_references"]["annotated_images"] for event in signal_events)
    stored_types = {event["event_type"] for event in db.get_events(result["run_id"])}
    assert "aeb_enabled_at_standstill" in stored_types
    assert set(db.get_reports(result["run_id"])) == {"csv", "json", "pdf"}
