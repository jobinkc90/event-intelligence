"""Coordinate the existing ADAS video analysis agents and SQLite repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from agents.detection_agent import DetectionAgent
from agents.event_agent import analyze_events
from agents.evidence_agent import extract_event_evidence
from agents.lane_agent import detect_lane_cues
from agents.report_agent import generate_reports
from agents.signal_agent import analyze_signal_csv
from agents.video_agent import process_video
from config import EVIDENCE_DIR, FRAMES_DIR, MODELS_DIR, REPORTS_DIR, YOLO_CONFIDENCE_THRESHOLD, YOLO_MODEL_NAME
from utils.database import Database


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _completed_result(db: Database, run_id: int, video_id: int) -> dict[str, Any]:
    run = db.get_run(run_id) or {}
    stored = db.get_events(run_id)
    return {
        "success": True,
        "status": run.get("status", "complete"),
        "duplicate": True,
        "video_id": video_id,
        "run_id": run_id,
        "video_metadata": run.get("video_metadata", {}),
        "events": [item.get("event", {}) for item in stored],
        "report_paths": db.get_reports(run_id),
        "message": "An analysis with the same video and configuration already exists.",
    }


def run_adas_pipeline(video_path: str | Path, configuration: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run validation, sampled-frame inference, event/evidence/report, and persistence.

    ``configuration`` accepts sampling_interval_seconds, confidence_threshold,
    allow_model_download, model_path, output directories, a Database instance,
    optional upload metadata, and a Streamlit-friendly ``progress_callback``.
    A test double can be supplied as ``detection_model`` to avoid model weights.
    """
    cfg = dict(configuration or {})
    source = Path(video_path).expanduser()
    sampling = float(cfg.get("sampling_interval_seconds", 1.0))
    confidence = float(cfg.get("confidence_threshold", YOLO_CONFIDENCE_THRESHOLD))
    allow_download = bool(cfg.get("allow_model_download", False))
    database = cfg.get("database") or Database(cfg.get("database_path"))
    progress_callback: Callable[[str, int], None] | None = cfg.get("progress_callback")
    run_id: int | None = None
    video_id: int | None = None
    stage = "upload_validation"
    warnings: list[str] = []

    def progress(name: str, percent: int) -> None:
        nonlocal stage
        stage = name
        if run_id is not None:
            database.update_analysis_progress(run_id, name, percent)
        if progress_callback is not None:
            try:
                progress_callback(name, percent)
            except Exception as exc:
                warnings.append(f"Progress display update failed during {name}: {exc}")

    try:
        if not source.is_file():
            raise FileNotFoundError(f"Video file does not exist: {source}")
        progress("upload_validation", 2)
        video_hash, size_bytes = _file_sha256(source)
        video_hash = str(cfg.get("video_sha256") or video_hash)
        video_id = database.register_video(
            video_hash,
            str(cfg.get("original_name") or source.name),
            source,
            int(cfg.get("size_bytes", size_bytes)),
        )
        request_payload = {
            "sha256": video_hash,
            "sampling_interval_seconds": sampling,
            "confidence_threshold": confidence,
            "model_path": str(cfg.get("model_path") or (MODELS_DIR / YOLO_MODEL_NAME)),
            "lane_detection_enabled": bool(cfg.get("lane_detection_enabled", True)),
            "signal_csv_sha256": (
                cfg.get("signal_csv_sha256") or _file_sha256(Path(cfg["signal_csv_path"]))[0]
                if cfg.get("signal_csv_path") else None
            ),
            "signal_time_offset_seconds": float(cfg.get("signal_time_offset_seconds", 0.0)),
            "signal_max_gap_seconds": float(cfg.get("signal_max_gap_seconds", 1.0)),
            "stopped_threshold_mps": float(cfg.get("stopped_threshold_mps", 0.1)),
        }
        request_key = hashlib.sha256(json.dumps(request_payload, sort_keys=True).encode("utf-8")).hexdigest()
        run_id, is_new = database.create_or_get_analysis_run(video_id, sampling, confidence, request_key)
        if not is_new:
            existing = database.get_run(run_id) or {}
            if existing.get("status") == "complete":
                return _completed_result(database, run_id, video_id)
            return {
                "success": False,
                "status": existing.get("status", "processing"),
                "duplicate": True,
                "video_id": video_id,
                "run_id": run_id,
                "error": "An identical analysis is already processing.",
            }

        progress("video_validation_and_frame_extraction", 5)
        video_result = process_video(
            source,
            sampling_interval_seconds=sampling,
            output_dir=cfg.get("frames_output_dir", FRAMES_DIR),
        )
        if not video_result.get("success"):
            raise ValueError(video_result.get("error") or "Video validation or frame extraction failed.")
        warnings.extend(video_result.get("warnings", []))
        if not video_result.get("frames"):
            raise ValueError("Video contains no decodable sampled frames.")

        progress("object_detection", 28)
        detector = DetectionAgent(
            model_path=cfg.get("model_path"),
            confidence_threshold=confidence,
            allow_download=allow_download,
            model=cfg.get("detection_model"),
        )
        detection_result = detector.process_frames(
            video_result["frames"], output_dir=cfg.get("detection_output_dir", EVIDENCE_DIR)
        )
        if not detection_result.get("success"):
            raise RuntimeError(detection_result.get("error") or "Object detection failed.")
        warnings.extend(
            f"Frame {item.get('frame_index')}: {item.get('error')}"
            for item in detection_result.get("errors", [])
        )

        progress("lane_detection", 58)
        if bool(cfg.get("lane_detection_enabled", True)):
            lane_result = detect_lane_cues(
                video_result["frames"],
                departure_offset_threshold=float(cfg.get("lane_departure_offset_threshold", 0.75)),
            )
        else:
            lane_result = {"success": True, "frames": [], "candidate_count": 0, "errors": []}
        warnings.extend(f"Lane cue frame {item.get('frame_index')}: {item.get('error')}" for item in lane_result.get("errors", []))

        signal_result = None
        signal_events: list[dict[str, Any]] = []
        if cfg.get("signal_csv_path"):
            progress("vehicle_signal_analysis", 63)
            signal_result = analyze_signal_csv(
                cfg["signal_csv_path"],
                video_duration_seconds=float(video_result["metadata"]["duration_seconds"]),
                video_time_offset_seconds=float(cfg.get("signal_time_offset_seconds", 0.0)),
                max_gap_seconds=float(cfg.get("signal_max_gap_seconds", 1.0)),
                stopped_threshold_mps=float(cfg.get("stopped_threshold_mps", 0.1)),
            )
            signal_events = signal_result["events"]
            warnings.extend(signal_result.get("warnings", []))
            sampled_frames = video_result["frames"]
            for event in signal_events:
                start = float(event["start_timestamp_seconds"])
                end = float(event["end_timestamp_seconds"])
                matching = [
                    frame for frame in sampled_frames
                    if start <= float(frame.get("timestamp_seconds", -1)) <= end
                ]
                if not matching:
                    midpoint = (start + end) / 2
                    matching = [min(sampled_frames, key=lambda frame: abs(float(frame["timestamp_seconds"]) - midpoint))]
                event["frame_indices"] = [int(frame["frame_index"]) for frame in matching]

        progress("event_intelligence", 68)
        event_result = analyze_events(
            detection_result,
            frame_width=int(video_result["metadata"]["width"]),
            frame_height=int(video_result["metadata"]["height"]),
            lane_cues=lane_result,
        )
        warnings.extend(event_result.get("warnings", []))
        combined_events = list(event_result["events"]) + signal_events
        combined_events.sort(key=lambda event: (float(event.get("start_timestamp_seconds", 0.0)), str(event.get("event_type", "")), str(event.get("track_id", ""))))
        for event_index, event in enumerate(combined_events, start=1):
            event["event_id"] = f"event_{event_index:04d}"
        signal_claims = [
            {
                "event_id": event["event_id"],
                "event_type": event["event_type"],
                "signal_name": event.get("signal_name"),
                "status": "reported_by_vehicle_signal_unverified",
            }
            for event in signal_events
            if event.get("adas_activation", {}).get("signal_reported")
        ]
        event_result = {
            **event_result,
            "event_count": len(combined_events),
            "events": combined_events,
            "ecu_activation_claims": signal_claims,
            "message": (
                "Signal-reported ADAS states are attributed to the uploaded vehicle signal CSV; "
                "the signal semantics were not independently validated."
                if signal_result else event_result.get("message")
            ),
        }

        stored_video_metadata = dict(video_result["metadata"])
        if signal_result is not None:
            stored_video_metadata["vehicle_signal_log"] = {
                "source_name": str(cfg.get("signal_original_name") or Path(cfg["signal_csv_path"]).name),
                "source_path": str(Path(cfg["signal_csv_path"]).resolve()),
                "row_count": signal_result["row_count"],
                "mapped_signals": signal_result["mapped_signals"],
                "event_count": signal_result["event_count"],
                "video_time_offset_seconds": signal_result["video_time_offset_seconds"],
            }

        progress("evidence_extraction", 76)
        evidence_result = extract_event_evidence(
            event_result,
            video_path=source,
            detection_result=detection_result,
            sampled_frames=video_result["frames"],
            output_dir=cfg.get("evidence_output_dir", EVIDENCE_DIR),
            pre_roll_seconds=float(cfg.get("pre_roll_seconds", 3.0)),
            post_roll_seconds=float(cfg.get("post_roll_seconds", 3.0)),
        )
        if not evidence_result.get("success"):
            warnings.extend(
                f"Event {item.get('event_id')}: {'; '.join(item.get('errors', []))}"
                for item in evidence_result.get("errors", [])
            )
            if evidence_result.get("events"):
                raise RuntimeError("Evidence generation failed for one or more events.")

        progress("database_storage", 86)
        database.persist_analysis_events(run_id, stored_video_metadata, evidence_result["events"])

        progress("report_generation", 92)
        report_result = generate_reports(
            evidence_result,
            video_metadata=stored_video_metadata,
            output_dir=cfg.get("reports_output_dir", REPORTS_DIR),
            base_name=f"adas_run_{run_id}",
        )
        if not report_result.get("success"):
            if report_result.get("files"):
                database.save_report_paths(run_id, report_result["files"])
            raise RuntimeError(report_result.get("error") or "Report generation failed.")

        database.complete_analysis(run_id, stored_video_metadata, evidence_result["events"], report_result["files"])
        if progress_callback is not None:
            try:
                progress_callback("complete", 100)
            except Exception as exc:
                warnings.append(f"Progress display update failed during complete: {exc}")
        return {
            "success": True,
            "status": "complete",
            "duplicate": False,
            "video_id": video_id,
            "run_id": run_id,
            "video_result": video_result,
            "detection_result": detection_result,
            "lane_result": lane_result,
            "event_result": event_result,
            "signal_result": signal_result,
            "evidence_result": evidence_result,
            "report_result": report_result,
            "video_metadata": stored_video_metadata,
            "events": evidence_result["events"],
            "report_paths": report_result["files"],
            "warnings": warnings,
            "error": None,
        }
    except BaseException as exc:
        if run_id is not None:
            try:
                state = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
                database.fail_analysis(run_id, str(exc), status=state)
            except Exception:
                pass
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return {
            "success": False,
            "status": "failed",
            "duplicate": False,
            "video_id": video_id,
            "run_id": run_id,
            "stage": stage,
            "error": f"{type(exc).__name__}: {exc}",
            "warnings": warnings,
        }


__all__ = ["run_adas_pipeline"]
