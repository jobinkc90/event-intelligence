"""Filesystem and format checks for evidence and reporting agents."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pypdf import PdfReader

from agents.evidence_agent import extract_event_evidence
from agents.report_agent import CSV_COLUMNS, generate_reports


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    path = tmp_path / "evidence_source.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("This OpenCV build does not provide an MP4 writer")
    for index in range(16):  # 8 seconds
        frame = np.full((64, 96, 3), index * 10, dtype=np.uint8)
        cv2.putText(frame, str(index), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def event_frames(tmp_path: Path) -> tuple[dict, dict]:
    raw = tmp_path / "sampled_frame.jpg"
    annotated = tmp_path / "already_annotated.jpg"
    image = np.full((64, 96, 3), 30, dtype=np.uint8)
    assert cv2.imwrite(str(raw), image)
    marked = image.copy()
    cv2.rectangle(marked, (12, 10), (42, 50), (0, 255, 0), 2)
    assert cv2.imwrite(str(annotated), marked)

    sampled = {"frame_index": 6, "timestamp_seconds": 3.0, "path": str(raw)}
    detection = {
        "frames": [
            {
                "frame_index": 6,
                "timestamp_seconds": 3.0,
                "annotated_frame_path": str(annotated),
                "detections": [],
            }
        ],
        "detections": [],
    }
    return sampled, detection


def test_evidence_agent_saves_event_image_and_context_clip(
    sample_video: Path, event_frames: tuple[dict, dict], tmp_path: Path
) -> None:
    sampled, detection = event_frames
    event = {
        "event_id": "event_0007",
        "event_type": "vehicle_detection",
        "start_timestamp_seconds": 3.0,
        "end_timestamp_seconds": 3.5,
        "frame_indices": [6],
    }

    result = extract_event_evidence(
        [event],
        video_path=sample_video,
        detection_result=detection,
        sampled_frames=[sampled],
        output_dir=tmp_path / "evidence",
    )

    assert result["success"] is True
    record = result["evidence"][0]
    assert record["event_id"] == "event_0007"
    assert len(record["annotated_images"]) == 1
    assert Path(record["annotated_images"][0]).is_file()
    clip = record["clip"]
    assert Path(clip["path"]).is_file()
    assert clip["start_timestamp_seconds"] == pytest.approx(0.0)
    assert clip["end_timestamp_seconds"] == pytest.approx(6.5)
    assert clip["duration_seconds"] == pytest.approx(6.5)
    assert result["events"][0]["evidence_references"]["clip"]["path"] == clip["path"]

    reports = generate_reports(result, output_dir=tmp_path / "reports")
    assert reports["success"] is True
    with Path(reports["files"]["csv"]).open(encoding="utf-8-sig", newline="") as stream:
        report_row = next(csv.DictReader(stream))
    assert clip["path"] in report_row["Evidence Reference"]

    capture = cv2.VideoCapture(clip["path"])
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) >= 12
    capture.release()


def test_evidence_agent_draws_boxes_on_raw_sampled_frame(
    sample_video: Path, event_frames: tuple[dict, dict], tmp_path: Path
) -> None:
    sampled, _ = event_frames
    detection = {
        "frames": [
            {
                "frame_index": 6,
                "timestamp_seconds": 3.0,
                "detections": [
                    {
                        "object_class": "car",
                        "confidence": 0.9,
                        "bounding_box": {"x1": 12, "y1": 10, "x2": 42, "y2": 50},
                    }
                ],
            }
        ],
        "detections": [],
    }

    result = extract_event_evidence(
        [{"event_id": "event_raw", "start_timestamp_seconds": 3, "end_timestamp_seconds": 3, "frame_indices": [6]}],
        video_path=sample_video,
        detection_result=detection,
        sampled_frames=[sampled],
        output_dir=tmp_path / "evidence",
    )

    assert result["success"] is True
    output = cv2.imread(result["evidence"][0]["annotated_images"][0])
    original = cv2.imread(sampled["path"])
    assert output is not None and original is not None
    assert not np.array_equal(output, original)


def test_reporting_agent_generates_csv_json_pdf_and_summary(tmp_path: Path) -> None:
    events = [
        {
            "event_id": "event_0001",
            "event_type": "vehicle_detection",
            "start_timestamp": "00:00:01.000",
            "end_timestamp": "00:00:02.500",
            "start_timestamp_seconds": 1,
            "end_timestamp_seconds": 2.5,
            "duration_seconds": 1.5,
            "mean_detection_confidence": 0.91,
            "description": "Car detected across sampled frames.",
            "evidence_references": {
                "annotated_images": ["evidence/event_0001/frame.jpg"],
                "clip": {"path": "evidence/event_0001/clip.mp4"},
            },
        },
        {
            "event_id": "event_0002",
            "event_type": "potential_forward_collision_scenario",
            "start_timestamp_seconds": 4.0,
            "end_timestamp_seconds": 6.0,
            "duration_seconds": 2.0,
            "mean_detection_confidence": 0.84,
            "description": "A centered vehicle grew in apparent size; scenario is visual only.",
            "interpretation": "inferred_visual_scenario",
            "evidence_references": {"annotated_images": [], "clip": {"path": "evidence/event_0002/clip.mp4"}},
        },
    ]

    result = generate_reports(
        events,
        video_metadata={"fps": 30.0, "duration_seconds": 12.0, "width": 1920, "height": 1080},
        output_dir=tmp_path / "reports",
    )

    assert result["success"] is True
    for report_path in result["files"].values():
        assert Path(report_path).is_file()
        assert Path(report_path).stat().st_size > 100

    with Path(result["files"]["csv"]).open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert list(csv_rows[0].keys()) == CSV_COLUMNS
    assert csv_rows[0]["Event Name"] == "Vehicle Detection"
    assert csv_rows[0]["Evidence Reference"].count("evidence/") == 2

    json_report = json.loads(Path(result["files"]["json"]).read_text(encoding="utf-8"))
    assert json_report["summary"]["event_count"] == 2
    assert json_report["summary"]["inferred_visual_scenario_count"] == 1
    assert json_report["summary"]["video_duration_seconds"] == 12.0
    assert len(json_report["events"]) == 2

    pdf = PdfReader(result["files"]["pdf"])
    assert len(pdf.pages) == 1
    pdf_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    normalized_pdf_text = " ".join(pdf_text.split())
    assert "Driving Video Event Summary" in normalized_pdf_text
    assert "Vehicle Detection" in normalized_pdf_text
    assert "Potential Forward Collision Scenario" in normalized_pdf_text
    assert "evidence/event_0001/clip.mp4" in normalized_pdf_text


def test_reporting_agent_handles_empty_event_list(tmp_path: Path) -> None:
    result = generate_reports([], output_dir=tmp_path / "reports")

    assert result["success"] is True
    pdf = PdfReader(result["files"]["pdf"])
    assert len(pdf.pages) == 1
    assert "No grouped visual events" in " ".join((pdf.pages[0].extract_text() or "").split())


def test_pdf_evidence_reference_stays_page_sized_for_long_events(tmp_path: Path) -> None:
    image_paths = [f"outputs/evidence/event_0001/frame_{index:04d}.jpg" for index in range(50)]
    event = {
        "event_id": "event_0001",
        "event_type": "pedestrian_detection",
        "start_timestamp_seconds": 0,
        "end_timestamp_seconds": 52,
        "duration_seconds": 52,
        "description": "Pedestrian detected across many sampled frames.",
        "evidence_references": {
            "annotated_images": image_paths,
            "clip": {"path": "outputs/evidence/event_0001/context.mp4"},
        },
    }

    result = generate_reports([event], output_dir=tmp_path / "long-reports")

    assert result["success"] is True
    pdf_text = " ".join((page.extract_text() or "") for page in PdfReader(result["files"]["pdf"]).pages)
    assert "Annotated images (50)" in pdf_text
    assert "frame_0000.jpg" in pdf_text
    assert "plus 49 more" in pdf_text
    assert "outputs/evidence/event_0001/context.mp4" in pdf_text
    with Path(result["files"]["csv"]).open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert csv_rows[0]["Evidence Reference"].count("frame_") == 50
