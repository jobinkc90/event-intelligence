"""SQLite repository checks using only test records in a temporary database."""

from pathlib import Path

from utils.database import Database


def test_dashboard_metrics_and_events_are_read_from_sqlite(tmp_path: Path) -> None:
    database = Database(tmp_path / "adas.sqlite3")
    video_id = database.register_video("sha-test-1", "road.mp4", tmp_path / "road.mp4", 1024)
    run_id = database.create_analysis_run(video_id, 1.0, 0.35)
    events = [
        {
            "event_id": "event_1",
            "event_type": "vehicle_detection",
            "object_class": "car",
            "start_timestamp_seconds": 2.0,
            "end_timestamp_seconds": 3.0,
            "start_timestamp": "00:00:02.000",
            "end_timestamp": "00:00:03.000",
            "duration_seconds": 1.0,
            "mean_detection_confidence": 0.91,
            "description": "Car seen in sampled frames.",
            "evidence_references": {"annotated_images": ["evidence/frame.jpg"]},
        },
        {
            "event_id": "event_2",
            "event_type": "pedestrian_detection",
            "object_class": "person",
            "start_timestamp_seconds": 4.0,
            "end_timestamp_seconds": 4.0,
            "start_timestamp": "00:00:04.000",
            "end_timestamp": "00:00:04.000",
            "duration_seconds": 0.0,
            "mean_detection_confidence": 0.88,
            "description": "Pedestrian seen.",
        },
        {
            "event_id": "event_3",
            "event_type": "lane_departure_candidate",
            "object_class": "car",
            "start_timestamp_seconds": 5.0,
            "end_timestamp_seconds": 5.0,
            "start_timestamp": "00:00:05.000",
            "end_timestamp": "00:00:05.000",
            "duration_seconds": 0.0,
            "cue_confidence": 0.73,
            "description": "Visual lane departure cue.",
            "interpretation": "inferred_visual_scenario",
        },
    ]
    database.complete_analysis(run_id, {"fps": 30, "duration_seconds": 10}, events, {"csv": tmp_path / "report.csv"})

    assert database.get_dashboard_metrics() == {
        "videos_analyzed": 1,
        "total_events": 3,
        "vehicle_detections": 1,
        "pedestrian_detections": 1,
        "lane_departure_candidates": 1,
        "event_counts_by_type": {
            "vehicle_detection": 1,
            "pedestrian_detection": 1,
            "lane_departure_candidate": 1,
        },
    }
    stored = database.get_events(run_id)
    assert len(stored) == 3
    assert stored[0]["evidence_references"]["annotated_images"] == ["evidence/frame.jpg"]
    assert database.get_reports(run_id) == {"csv": str((tmp_path / "report.csv").resolve())}


def test_failed_run_is_kept_in_history_but_not_dashboard_metrics(tmp_path: Path) -> None:
    database = Database(tmp_path / "adas.sqlite3")
    video_id = database.register_video("sha-test-2", "bad.mp4", tmp_path / "bad.mp4", 20)
    run_id = database.create_analysis_run(video_id, 1.0, 0.35)
    database.fail_analysis(run_id, "Video could not be decoded")

    assert database.get_dashboard_metrics()["videos_analyzed"] == 0
    assert database.get_recent_runs()[0]["status"] == "failed"
    assert database.get_recent_runs()[0]["error"] == "Video could not be decoded"
