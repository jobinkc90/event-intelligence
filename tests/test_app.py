"""Streamlit frontend smoke tests against a temporary SQLite database."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import _image_captions
from utils.database import Database


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_home_dashboard_loads_and_shows_database_backed_empty_metrics(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADAS_DATABASE_PATH", str(tmp_path / "dashboard.sqlite3"))
    monkeypatch.setenv("ADAS_UPLOAD_DIR", str(tmp_path / "uploads"))

    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    assert not app.exception
    assert any(element.value == "ADAS Event Intelligence" for element in app.title)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics == {
        "Videos analyzed": "0",
        "Event occurrences": "0",
        "Vehicle detections": "0",
        "Pedestrian detections": "0",
        "Lane departure candidates": "0",
    }


def test_home_metrics_reflect_persisted_records(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "dashboard.sqlite3"
    monkeypatch.setenv("ADAS_DATABASE_PATH", str(db_path))
    db = Database(db_path)
    video_id = db.register_video("actual-test-video", "test.mp4", tmp_path / "test.mp4", 100)
    run_id = db.create_analysis_run(video_id, 1.0, 0.35)
    db.complete_analysis(
        run_id,
        {"duration_seconds": 5.0, "fps": 2.0, "width": 96, "height": 64},
        [
            {
                "event_id": "vehicle-1",
                "event_type": "vehicle_detection",
                "object_class": "car",
                "start_timestamp_seconds": 0.0,
                "end_timestamp_seconds": 1.0,
                "start_timestamp": "00:00:00.000",
                "end_timestamp": "00:00:01.000",
                "duration_seconds": 1.0,
                "mean_detection_confidence": 0.9,
                "description": "A car was detected.",
            }
        ],
        {},
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Videos analyzed"] == "1"
    assert metrics["Event occurrences"] == "1"
    assert metrics["Vehicle detections"] == "1"
    assert metrics["Pedestrian detections"] == "0"


def test_all_dashboard_sections_render_without_analysis_data(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADAS_DATABASE_PATH", str(tmp_path / "empty.sqlite3"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    for page in ("Video Analysis", "Event Explorer", "Analytics", "Reports", "Home Dashboard"):
        app.radio[0].set_value(page).run()
        assert not app.exception, f"{page} raised: {app.exception}"


def test_uploaded_video_preview_accepts_streamlit_uploaded_file(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADAS_DATABASE_PATH", str(tmp_path / "upload-preview.sqlite3"))
    monkeypatch.setenv("ADAS_UPLOAD_DIR", str(tmp_path / "uploads"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    app.radio[0].set_value("Video Analysis").run()
    app.file_uploader[0].set_value(("preview.mp4", b"synthetic-video-bytes", "video/mp4")).run()

    assert not app.exception
    assert any(element.value == "Video Analysis" for element in app.title)


def test_each_evidence_image_gets_a_matching_caption() -> None:
    captions = _image_captions("event_0001", 16)

    assert len(captions) == 16
    assert captions[0] == "event_0001 · annotated frame 1"
    assert captions[-1] == "event_0001 · annotated frame 16"


def test_video_analysis_accepts_optional_signal_csv(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ADAS_DATABASE_PATH", str(tmp_path / "signal-ui.sqlite3"))
    monkeypatch.setenv("ADAS_UPLOAD_DIR", str(tmp_path / "uploads"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    app.radio[0].set_value("Video Analysis").run()
    app.file_uploader[0].set_value(("road.mp4", b"synthetic-video-bytes", "video/mp4"))
    app.file_uploader[1].set_value((
        "signals.csv",
        b"timestamp_seconds,vehicle_speed_kph,ACC_enabled\n0,0,1\n1,0,1\n",
        "text/csv",
    )).run()

    assert not app.exception
    assert any(element.label == "Signal-to-video time offset (seconds)" for element in app.number_input)
