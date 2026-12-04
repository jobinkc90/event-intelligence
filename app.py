"""Streamlit dashboard for the CPU-first ADAS video analysis pipeline."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.orchestrator import run_adas_pipeline
from agents.video_agent import SUPPORTED_VIDEO_EXTENSIONS
from config import DATABASE_PATH, MAX_UPLOAD_SIZE_MB, MODELS_DIR, REPORTS_DIR, UPLOADS_DIR, YOLO_MODEL_NAME
from utils.database import Database


PAGE_NAMES = ["Home Dashboard", "Video Analysis", "Event Explorer", "Analytics", "Reports"]
MODEL_PATH = MODELS_DIR / YOLO_MODEL_NAME


def _database() -> Database:
    return Database(os.environ.get("ADAS_DATABASE_PATH", str(DATABASE_PATH)))


def _upload_dir() -> Path:
    directory = Path(os.environ.get("ADAS_UPLOAD_DIR", str(UPLOADS_DIR)))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _format_duration(seconds: Any) -> str:
    try:
        seconds_value = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        seconds_value = 0
    hours, remainder = divmod(seconds_value, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_size(size_bytes: Any) -> str:
    try:
        size = float(size_bytes)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def _persist_upload(uploaded_file: Any) -> tuple[str, Path, int]:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("Choose an MP4, AVI, MOV, or MKV file.")
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    directory = _upload_dir()
    temporary = directory / f"upload_{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size_bytes = 0
    uploaded_file.seek(0)
    try:
        with temporary.open("xb") as stream:
            while True:
                chunk = uploaded_file.read(1024 * 1024)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise ValueError(f"The video exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit.")
                digest.update(chunk)
                stream.write(chunk)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        uploaded_file.seek(0)
    if size_bytes == 0:
        temporary.unlink(missing_ok=True)
        raise ValueError("The uploaded file is empty.")

    digest_hex = digest.hexdigest()
    destination = directory / f"{digest_hex}{suffix}"
    if destination.exists():
        temporary.unlink(missing_ok=True)
    else:
        temporary.replace(destination)
    return digest_hex, destination, size_bytes


def _persist_signal_upload(uploaded_file: Any) -> tuple[str, Path, int]:
    """Stream a synchronized signal CSV to the upload cache without copying it whole."""
    if Path(uploaded_file.name).suffix.lower() != ".csv":
        raise ValueError("Vehicle signal data must be uploaded as a CSV file.")
    directory = _upload_dir()
    temporary = directory / f"signals_{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size_bytes = 0
    max_bytes = 100 * 1024 * 1024
    uploaded_file.seek(0)
    try:
        with temporary.open("xb") as stream:
            while True:
                chunk = uploaded_file.read(1024 * 1024)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise ValueError("The signal CSV exceeds the 100 MB limit.")
                digest.update(chunk)
                stream.write(chunk)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        uploaded_file.seek(0)
    if not size_bytes:
        temporary.unlink(missing_ok=True)
        raise ValueError("The uploaded signal CSV is empty.")
    digest_hex = digest.hexdigest()
    destination = directory / f"{digest_hex}.csv"
    if destination.exists():
        temporary.unlink(missing_ok=True)
    else:
        temporary.replace(destination)
    return digest_hex, destination, size_bytes


def _run_pipeline(
    db: Database,
    uploaded_file: Any,
    sampling_interval: float,
    confidence_threshold: float,
    allow_model_download: bool,
    signal_file: Any | None = None,
    signal_time_offset_seconds: float = 0.0,
) -> dict[str, Any]:
    digest, video_path, size_bytes = _persist_upload(uploaded_file)
    signal_digest = None
    signal_path = None
    if signal_file is not None:
        signal_digest, signal_path, _ = _persist_signal_upload(signal_file)
    progress_bar = st.progress(1, text="Preparing video")
    stage_status = st.status("Running video analysis on CPU", expanded=True)
    labels = {
        "upload_validation": "Validating upload",
        "video_validation_and_frame_extraction": "Validating video and sampling frames",
        "object_detection": "Running YOLOv8n object detection on CPU",
        "lane_detection": "Estimating visible lane geometry",
        "event_intelligence": "Grouping visual events",
        "vehicle_signal_analysis": "Aligning uploaded vehicle signals with video time",
        "evidence_extraction": "Saving event evidence and context clips",
        "database_storage": "Saving results to SQLite",
        "report_generation": "Generating CSV, JSON, and PDF reports",
        "complete": "Analysis complete",
    }

    def update_progress(stage: str, percent: int) -> None:
        progress_bar.progress(max(0, min(100, int(percent))), text=labels.get(stage, stage.replace("_", " ").title()))
        stage_status.write(f"{labels.get(stage, stage.replace('_', ' ').title())} — {percent}%")

    result = run_adas_pipeline(
        video_path,
        {
            "database": db,
            "video_sha256": digest,
            "original_name": uploaded_file.name,
            "size_bytes": size_bytes,
            "sampling_interval_seconds": sampling_interval,
            "confidence_threshold": confidence_threshold,
            "allow_model_download": allow_model_download,
            "model_path": MODEL_PATH,
            "signal_csv_path": signal_path,
            "signal_csv_sha256": signal_digest,
            "signal_original_name": signal_file.name if signal_file is not None else None,
            "signal_time_offset_seconds": signal_time_offset_seconds,
            "progress_callback": update_progress,
        },
    )
    if result.get("success"):
        stage_status.update(label="Analysis complete", state="complete", expanded=False)
        st.session_state["last_analysis_run_id"] = result["run_id"]
    else:
        stage_status.update(label="Analysis failed", state="error", expanded=True)
    return result


def _download_button(label: str, path: str, file_name: str, key: str, mime: str) -> None:
    file_path = Path(path)
    if file_path.is_file():
        st.download_button(label, data=file_path.read_bytes(), file_name=file_name, mime=mime, key=key, use_container_width=True)
    else:
        st.caption(f"Report file is unavailable: {file_path}")


def _event_label(event: dict[str, Any]) -> str:
    return (
        f"{event.get('start_timestamp', '00:00:00')} | "
        f"{str(event.get('event_type', 'event')).replace('_', ' ').title()} | "
        f"{event.get('object_class', '')} | {event.get('event_id', '')}"
    )


def _image_captions(event_id: str, image_count: int) -> list[str]:
    """Return one Streamlit caption per evidence image."""
    return [f"{event_id} · annotated frame {index + 1}" for index in range(image_count)]


def render_home(db: Database) -> None:
    st.title("ADAS Event Intelligence")
    st.caption("Video-based road-user events, evidence, and analysis history")
    metrics = db.get_dashboard_metrics()

    columns = st.columns(5)
    metric_items = [
        ("Videos analyzed", metrics["videos_analyzed"]),
        ("Event occurrences", metrics["total_events"]),
        ("Vehicle detections", metrics["vehicle_detections"]),
        ("Pedestrian detections", metrics["pedestrian_detections"]),
        ("Lane departure candidates", metrics["lane_departure_candidates"]),
    ]
    for column, (label, value) in zip(columns, metric_items):
        column.metric(label, f"{value:,}")

    st.markdown("### Event overview")
    if metrics["event_counts_by_type"]:
        chart_data = pd.DataFrame(
            [
                {"Event type": name.replace("_", " ").title(), "Occurrences": count}
                for name, count in sorted(metrics["event_counts_by_type"].items())
            ]
        )
        chart = px.bar(
            chart_data,
            x="Event type",
            y="Occurrences",
            color="Occurrences",
            color_continuous_scale=["#78C8C4", "#155E75"],
            text="Occurrences",
        )
        chart.update_layout(height=330, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(chart, use_container_width=True)
    else:
        st.info("No completed analyses are in the database yet. Upload a video to begin.")

    recent = db.get_recent_runs(limit=5)
    if recent:
        st.markdown("### Recent analyses")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run": f"#{run['id']}",
                        "Video": run["original_name"],
                        "Status": run["status"].title(),
                        "Events": run["event_count"],
                        "Started": run["started_at"],
                    }
                    for run in recent
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    st.caption("Counts are read from completed SQLite analysis records. Visual scenarios do not verify ECU activation.")


def render_video_analysis(db: Database) -> None:
    st.title("Video Analysis")
    st.caption("Upload a road video, review the settings, and run the complete CPU inference pipeline.")
    uploaded = st.file_uploader(
        "Choose a driving video",
        type=[extension.lstrip(".") for extension in sorted(SUPPORTED_VIDEO_EXTENSIONS)],
        help=f"Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}. Maximum size: {MAX_UPLOAD_SIZE_MB} MB.",
    )
    signal_file = st.file_uploader(
        "Optional synchronized vehicle signal CSV",
        type=["csv"],
        key="vehicle_signal_csv",
        help=(
            "Optional. Include a timestamp plus fields such as vehicle_speed_kph or vEgo, AEB_enabled, "
            "ACC_enabled, AEB_active, ACC_active, FCW_active, or controlsState.enabled. Maximum 100 MB."
        ),
    )
    if uploaded:
        file_size = uploaded.size
        preview_col, details_col = st.columns([1.7, 1])
        with preview_col:
            # UploadedFile is a BytesIO-compatible object; passing its
            # memoryview directly is rejected by Streamlit's media serializer.
            uploaded.seek(0)
            st.video(uploaded)
            uploaded.seek(0)
        with details_col:
            st.markdown("#### Selected video")
            st.write(uploaded.name)
            st.write(f"File size: {_format_size(file_size)}")
            st.write(f"Format: {Path(uploaded.name).suffix.upper().lstrip('.')}")

    signal_time_offset = 0.0
    if signal_file is not None:
        st.caption(f"Signal log selected: {signal_file.name} ({_format_size(signal_file.size)}). Active/warning flags are attributed to that uploaded signal log.")
        signal_time_offset = st.number_input(
            "Signal-to-video time offset (seconds)",
            value=0.0,
            step=0.1,
            help="Signal t=0 aligns to this video timestamp. Leave at 0 when both files start together.",
        )

    settings_left, settings_right = st.columns(2)
    with settings_left:
        sampling_interval = st.slider(
            "Frame sampling interval (seconds)",
            min_value=0.25,
            max_value=5.0,
            value=1.0,
            step=0.25,
            help="Sample one frame at each interval. Smaller values increase CPU processing time.",
        )
    with settings_right:
        confidence_threshold = st.slider(
            "Detection confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            help="Detections below this model confidence are filtered out.",
        )

    allow_download = False
    if not MODEL_PATH.is_file():
        st.warning(
            "YOLOv8n weights are not present in models/. The first real inference needs the "
            "approximately 6.5 MB nano checkpoint. No weights will download unless you enable the option below."
        )
        allow_download = st.checkbox(
            "Allow one-time YOLOv8n checkpoint download (~6.5 MB) for this analysis",
            value=False,
            help="Downloads only the model checkpoint. Video frames and detections are then processed locally on CPU.",
        )
    else:
        st.success("YOLOv8n weights found. Inference will run on CPU.")

    if st.button("Start analysis", type="primary", disabled=uploaded is None, use_container_width=True):
        if uploaded is None:
            st.error("Upload a video before starting analysis.")
        elif not MODEL_PATH.is_file() and not allow_download:
            st.error("Enable the one-time model download above or place yolov8n.pt in models/ before running inference.")
        else:
            try:
                result = _run_pipeline(
                    db,
                    uploaded,
                    sampling_interval,
                    confidence_threshold,
                    allow_download,
                    signal_file,
                    float(signal_time_offset),
                )
                if not result.get("success"):
                    raise RuntimeError(result.get("error") or "Analysis failed.")
                run_id = result["run_id"]
                events = result.get("events", [])
                st.success(f"Analysis run #{run_id} completed. Results are stored in SQLite.")
                st.metric("Grouped events", len(events))
                if result.get("duplicate"):
                    st.info("This video and configuration already have a completed analysis; existing results were reused.")
                for warning in result.get("warnings", []):
                    st.warning(warning)
                if events:
                    st.dataframe(
                        pd.DataFrame([
                            {"Event": e.get("event_type", "").replace("_", " ").title(), "Start": e.get("start_timestamp"),
                             "End": e.get("end_timestamp"), "Duration (s)": e.get("duration_seconds"),
                             "Confidence": e.get("mean_detection_confidence", e.get("confidence")), "Description": e.get("description")}
                            for e in events
                        ]), hide_index=True, use_container_width=True
                    )
                    for event in events:
                        refs = event.get("evidence_references", {})
                        images = refs.get("annotated_images", []) if isinstance(refs, dict) else []
                        if images:
                            available_images = [image for image in images if Path(image).is_file()]
                            if available_images:
                                st.image(
                                    available_images,
                                    caption=_image_captions(str(event.get("event_id", "event")), len(available_images)),
                                    use_container_width=True,
                                )
                        clip = refs.get("clip") if isinstance(refs, dict) else None
                        if isinstance(clip, dict) and Path(clip.get("path", "")).is_file():
                            st.video(clip["path"])
                report_columns = st.columns(3)
                report_paths = result.get("report_paths", {})
                for column, kind, label, mime in zip(
                    report_columns,
                    ("csv", "json", "pdf"),
                    ("Download CSV", "Download JSON", "Download PDF"),
                    ("text/csv", "application/json", "application/pdf"),
                ):
                    with column:
                        if kind in report_paths:
                            _download_button(label, report_paths[kind], Path(report_paths[kind]).name, f"analysis_{run_id}_{kind}", mime)
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")

    last_run_id = st.session_state.get("last_analysis_run_id")
    if last_run_id:
        run = db.get_run(int(last_run_id))
        if run and run["status"] == "complete":
            st.info(f"Latest completed run: #{last_run_id} - {run['original_name']}. Explore its events in Event Explorer.")


def render_event_explorer(db: Database) -> None:
    st.title("Event Explorer")
    runs = [run for run in db.get_recent_runs(200) if run["status"] == "complete"]
    if not runs:
        st.info("No completed events are available. Run a video analysis first.")
        return

    run_by_label = {f"#{run['id']} - {run['original_name']}": run for run in runs}
    selected_label = st.selectbox("Analysis run", list(run_by_label))
    selected_run = run_by_label[selected_label]
    events = db.get_events(selected_run["id"])
    if not events:
        st.info("This analysis completed with no supported visual events.")
        return

    table = pd.DataFrame(
        [
            {
                "Event": event["event_type"].replace("_", " ").title(),
                "Object": event["object_class"],
                "Start": event["start_timestamp"],
                "End": event["end_timestamp"],
                "Duration (s)": event["duration_seconds"],
                "Confidence": event["confidence"],
                "Description": event["description"],
            }
            for event in events
        ]
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

    by_event_id = {event["event_id"]: event for event in events}
    selected_event_id = st.selectbox(
        "Inspect event evidence",
        list(by_event_id),
        format_func=lambda event_id: _event_label(by_event_id[event_id]),
    )
    event = by_event_id[selected_event_id]
    st.markdown(f"### {event['event_type'].replace('_', ' ').title()}")
    st.write(event["description"])
    metric_columns = st.columns(4)
    metric_columns[0].metric("Start", event["start_timestamp"])
    metric_columns[1].metric("End", event["end_timestamp"])
    metric_columns[2].metric("Duration", f"{event['duration_seconds']:.2f} s")
    metric_columns[3].metric("Detection confidence", f"{event['confidence']:.3f}" if event["confidence"] is not None else "N/A")

    original_event = event["event"]
    activation = original_event.get("adas_activation", {})
    st.caption(f"Interpretation: {original_event.get('interpretation', 'visual event')}. ECU activation: {activation.get('status', 'not verified')}.")
    evidence = event.get("evidence_references", {})
    image_paths = evidence.get("annotated_images", []) if isinstance(evidence, dict) else []
    if image_paths:
        st.markdown("#### Annotated evidence")
        image_columns = st.columns(min(3, len(image_paths)))
        for index, image_path in enumerate(image_paths):
            if Path(image_path).is_file():
                with image_columns[index % len(image_columns)]:
                    st.image(image_path, caption=Path(image_path).name, use_container_width=True)
    else:
        st.info("No annotated image is recorded for this event.")

    clip = evidence.get("clip") if isinstance(evidence, dict) else None
    if isinstance(clip, dict) and clip.get("path") and Path(clip["path"]).is_file():
        st.markdown("#### Event context clip")
        st.video(Path(clip["path"]).read_bytes())
    elif isinstance(evidence, dict) and evidence.get("clip_error"):
        st.warning(evidence["clip_error"])
    else:
        st.info("No event clip is recorded.")


def render_analytics(db: Database) -> None:
    st.title("Analytics")
    runs = [run for run in db.get_recent_runs(200) if run["status"] == "complete"]
    if not runs:
        st.info("Charts will appear after a video has been analyzed and stored.")
        return

    run_by_label = {f"#{run['id']} - {run['original_name']} ({run['event_count']} events)": run for run in runs}
    label = st.selectbox("Video analysis", list(run_by_label), key="analytics_run")
    run = run_by_label[label]
    events = db.get_events(run["id"])
    if not events:
        st.info("This video has no supported event records to chart.")
        return

    distribution = pd.DataFrame(
        [{"Event type": event_type.replace("_", " ").title(), "Count": count} for event_type, count in _event_counts(events).items()]
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Event distribution")
        st.plotly_chart(px.pie(distribution, names="Event type", values="Count", hole=0.48, color_discrete_sequence=px.colors.qualitative.Safe), use_container_width=True)
    with right:
        st.markdown("#### Event frequency by video minute")
        frequency = pd.DataFrame([{"Video minute": int(float(event["start_timestamp_seconds"]) // 60)} for event in events])
        frequency = frequency.value_counts().rename("Events").reset_index().sort_values("Video minute")
        frequency["Minute label"] = frequency["Video minute"].map(lambda minute: f"{minute:02d}:00 - {minute + 1:02d}:00")
        st.plotly_chart(px.bar(frequency, x="Minute label", y="Events", color="Events", color_continuous_scale=["#78C8C4", "#155E75"]), use_container_width=True)

    st.markdown("#### Interactive event timeline")
    timeline = pd.DataFrame(
        [
            {
                "Event": f"{event['event_type'].replace('_', ' ').title()} | {event['event_id']}",
                "Start": float(event["start_timestamp_seconds"]),
                "End": max(float(event["end_timestamp_seconds"]), float(event["start_timestamp_seconds"]) + 0.05),
                "Type": event["event_type"].replace("_", " ").title(),
                "Description": event["description"],
                "Confidence": event["confidence"],
            }
            for event in events
        ]
    )
    timeline_chart = px.timeline(
        timeline,
        x_start="Start",
        x_end="End",
        y="Event",
        color="Type",
        hover_data=["Description", "Confidence"],
    )
    timeline_chart.update_layout(xaxis_title="Seconds from video start", yaxis_title="", height=max(280, 54 * len(timeline)), showlegend=True)
    st.plotly_chart(timeline_chart, use_container_width=True)


def _event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        event_type = str(event["event_type"])
        counts[event_type] = counts.get(event_type, 0) + 1
    return dict(sorted(counts.items()))


def render_reports(db: Database) -> None:
    st.title("Reports & Analysis History")
    runs = db.get_recent_runs(limit=200)
    history = pd.DataFrame(
        [
            {
                "Run": f"#{run['id']}",
                "Video": run["original_name"],
                "Status": run["status"].title(),
                "Events": run["event_count"],
                "Sampling (s)": run["sampling_interval_seconds"],
                "Confidence threshold": run["confidence_threshold"],
                "Started": run["started_at"],
                "Error": run["error"] or "",
            }
            for run in runs
        ]
    )
    if runs:
        st.dataframe(history, hide_index=True, use_container_width=True)
    else:
        st.info("Analysis history will appear here after your first completed run.")

    completed = [run for run in runs if run["status"] == "complete"]
    if not completed:
        return
    by_label = {f"Run #{run['id']} - {run['original_name']} ({run['event_count']} events)": run for run in completed}
    label = st.selectbox("Reports for analysis", list(by_label), key="report_run")
    run = by_label[label]
    reports = db.get_reports(run["id"])
    report_columns = st.columns(3)
    for column, kind, label, mime in zip(
        report_columns,
        ("csv", "json", "pdf"),
        ("Download CSV", "Download JSON", "Download PDF"),
        ("text/csv", "application/json", "application/pdf"),
    ):
        with column:
            if kind in reports:
                _download_button(label, reports[kind], Path(reports[kind]).name, f"stored_{run['id']}_{kind}", mime)
            else:
                st.caption(f"No {kind.upper()} report for this run.")

    metadata = run.get("video_metadata", {})
    if metadata:
        st.markdown("#### Video summary")
        summary_columns = st.columns(4)
        summary_columns[0].metric("Duration", _format_duration(metadata.get("duration_seconds")))
        summary_columns[1].metric("Frame rate", f"{metadata.get('fps', 0):g} FPS")
        summary_columns[2].metric("Resolution", f"{metadata.get('width', 0)} x {metadata.get('height', 0)}")
        summary_columns[3].metric("Sample interval", f"{run['sampling_interval_seconds']:g} s")


def main() -> None:
    st.set_page_config(
        page_title="ADAS Event Intelligence",
        page_icon="🚘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --adas-navy: #102A43;
            --adas-deep: #0B1F33;
            --adas-teal: #148A8A;
            --adas-mint: #D8F3EF;
            --adas-ink: #18364F;
            --adas-muted: #63798E;
            --adas-border: #DCE6ED;
            --adas-surface: #FFFFFF;
        }
        html, body, [class*="css"], [data-testid="stAppViewContainer"] {
            font-family: "Aptos", "Segoe UI", Inter, system-ui, sans-serif;
            color: var(--adas-ink);
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(145deg, #EDF4F8 0%, #F8FAFC 48%, #EEF6F5 100%);
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1680px;
            padding-top: 2.4rem;
            padding-bottom: 3.5rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(165deg, var(--adas-deep) 0%, #123650 58%, #104B5A 100%);
            border-right: 1px solid rgba(255,255,255,.09);
        }
        [data-testid="stSidebar"] * { color: #EAF3F7; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
            font-size: 1.65rem;
            font-weight: 780;
            letter-spacing: -.045em;
            margin-bottom: .2rem;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
            color: #BDE9E4;
            font-size: 1.04rem;
            font-weight: 650;
            letter-spacing: -.015em;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #A7BBC9; }
        [data-testid="stSidebar"] hr { border-color: rgba(222,241,247,.16); }
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            color: #AFC4D2;
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .1em;
            text-transform: uppercase;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 11px;
            padding: .5rem .65rem;
            margin: .12rem 0;
            transition: background .16s ease, transform .16s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(255,255,255,.08);
            transform: translateX(2px);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: rgba(20,138,138,.26);
            box-shadow: inset 3px 0 #67D3C5;
        }
        h1, h2, h3 {
            color: var(--adas-navy);
            letter-spacing: -.04em;
            font-weight: 720;
        }
        h1 {
            font-size: clamp(2.15rem, 3vw, 2.7rem) !important;
            line-height: 1.08 !important;
            margin-bottom: .45rem !important;
        }
        h1::after {
            content: "";
            display: block;
            width: 3.1rem;
            height: 4px;
            margin-top: .8rem;
            border-radius: 10px;
            background: linear-gradient(90deg, #148A8A, #72D2C4);
        }
        h2 { font-size: 1.55rem !important; margin-top: 1.45rem !important; }
        h3 { font-size: 1.17rem !important; }
        [data-testid="stCaptionContainer"] { color: var(--adas-muted); }
        div[data-testid="stMetric"] {
            background: linear-gradient(155deg, #FFFFFF 0%, #F9FCFD 100%);
            border: 1px solid var(--adas-border);
            border-top: 3px solid #55B8B0;
            padding: 1.05rem 1.2rem;
            border-radius: 16px;
            box-shadow: 0 8px 22px rgba(16,42,67,.055);
            transition: transform .16s ease, box-shadow .16s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 26px rgba(16,42,67,.09);
        }
        div[data-testid="stMetricLabel"] { color: #63798E; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: var(--adas-navy); font-weight: 750; letter-spacing: -.04em; }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
            border: 1px solid var(--adas-border);
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 7px 20px rgba(16,42,67,.045);
        }
        [data-testid="stFileUploader"] section {
            background: rgba(255,255,255,.88);
            border: 1.5px dashed #9AB8C7;
            border-radius: 15px;
        }
        [data-testid="stFileUploader"] section:hover { border-color: var(--adas-teal); background: #F5FBFA; }
        [data-testid="stAlert"] { border-radius: 12px; }
        [data-testid="stExpander"] {
            border: 1px solid var(--adas-border);
            border-radius: 13px;
            background: rgba(255,255,255,.72);
        }
        .stButton > button, [data-testid="stDownloadButton"] button {
            border-radius: 11px;
            font-weight: 650;
            transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(100deg, #117F83, #159A91);
            border: 0;
            box-shadow: 0 6px 16px rgba(20,138,138,.2);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.06);
            transform: translateY(-1px);
            box-shadow: 0 9px 20px rgba(20,138,138,.25);
        }
        .block-container { padding-left: clamp(1.25rem, 4vw, 3.5rem); padding-right: clamp(1.25rem, 4vw, 3.5rem); }
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] { padding-top: 1.4rem; }
            h1 { font-size: 2rem !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    db = _database()
    with st.sidebar:
        st.markdown("# ADAS\n### Event Intelligence")
        st.caption("CPU-first video analytics")
        st.divider()
        page = st.radio("Workspace", PAGE_NAMES, label_visibility="collapsed")
        st.divider()
        st.caption("Visual detection results are not ECU activation records.")

    if page == "Home Dashboard":
        render_home(db)
    elif page == "Video Analysis":
        render_video_analysis(db)
    elif page == "Event Explorer":
        render_event_explorer(db)
    elif page == "Analytics":
        render_analytics(db)
    elif page == "Reports":
        render_reports(db)


if __name__ == "__main__":
    main()
