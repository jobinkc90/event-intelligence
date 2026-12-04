"""Export grouped ADAS visual events to CSV, JSON, and PDF reports."""

from __future__ import annotations

import csv
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Iterable, Mapping

from config import REPORTS_DIR


CSV_COLUMNS = [
    "Event ID",
    "Event Name",
    "Start Time",
    "End Time",
    "Duration (s)",
    "Confidence",
    "Description",
    "Evidence Reference",
]


def _events_from(data: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(data, Mapping):
        data = data.get("events", [])
    return [dict(event) for event in data if isinstance(event, Mapping)]


def _safe_basename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "adas_event_report"


def _timestamp(event: Mapping[str, Any], text_key: str, seconds_key: str) -> str:
    text = event.get(text_key)
    if text:
        return str(text)
    try:
        seconds = max(0.0, float(event.get(seconds_key, 0.0)))
    except (TypeError, ValueError):
        seconds = 0.0
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{millis:03d}"


def _confidence(event: Mapping[str, Any]) -> float | str:
    value = event.get("mean_detection_confidence", event.get("confidence", event.get("cue_confidence")))
    if value is None:
        return ""
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return ""


def _evidence_paths(event: Mapping[str, Any]) -> list[str]:
    evidence = event.get("evidence_references", event.get("evidence", {}))
    if isinstance(evidence, str):
        return [evidence]
    if not isinstance(evidence, Mapping):
        return []
    paths = [str(path) for path in evidence.get("annotated_images", []) if path]
    clip = evidence.get("clip")
    if isinstance(clip, Mapping) and clip.get("path"):
        paths.append(str(clip["path"]))
    elif evidence.get("clip_path"):
        paths.append(str(evidence["clip_path"]))
    return paths


def _pdf_evidence_reference(event: Mapping[str, Any]) -> str:
    """Keep PDF table cells compact while retaining a usable evidence path.

    CSV and JSON keep the complete list. A single event can have dozens of
    sampled images; printing every path in one table cell can make the row
    taller than a PDF page and prevent ReportLab from splitting the table.
    """
    evidence = event.get("evidence_references", event.get("evidence", {}))
    if isinstance(evidence, str):
        return evidence
    if not isinstance(evidence, Mapping):
        return ""
    images = [str(path) for path in evidence.get("annotated_images", []) if path]
    clip = evidence.get("clip")
    clip_path = str(clip.get("path")) if isinstance(clip, Mapping) and clip.get("path") else ""
    references = []
    if images:
        suffix = f"; plus {len(images) - 1} more" if len(images) > 1 else ""
        references.append(f"Annotated images ({len(images)}): {images[0]}{suffix}")
    if clip_path:
        references.append(f"Clip: {clip_path}")
    return "; ".join(references)


def _report_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, event in enumerate(events, start=1):
        name = str(event.get("event_name") or event.get("event_type") or "visual_event")
        rows.append(
            {
                "Event ID": str(event.get("event_id") or f"event_{index:04d}"),
                "Event Name": name.replace("_", " ").title(),
                "Start Time": _timestamp(event, "start_timestamp", "start_timestamp_seconds"),
                "End Time": _timestamp(event, "end_timestamp", "end_timestamp_seconds"),
                "Duration (s)": round(float(event.get("duration_seconds", 0.0) or 0.0), 3),
                "Confidence": _confidence(event),
                "Description": str(event.get("description", "")),
                "Evidence Reference": "; ".join(_evidence_paths(event)),
            }
        )
    return rows


def _driving_summary(events: list[dict[str, Any]], video_metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    counts = Counter(str(event.get("event_type", "unknown")) for event in events)
    visual_scenarios = sum(event.get("interpretation") == "inferred_visual_scenario" for event in events)
    durations = []
    confidences = []
    for event in events:
        try:
            durations.append(max(0.0, float(event.get("duration_seconds", 0.0))))
        except (TypeError, ValueError):
            continue
        value = _confidence(event)
        if isinstance(value, (float, int)):
            confidences.append(float(value))

    summary = {
        "event_count": len(events),
        "event_counts_by_type": dict(sorted(counts.items())),
        "inferred_visual_scenario_count": visual_scenarios,
        "mean_event_duration_seconds": round(sum(durations) / len(durations), 3) if durations else 0.0,
        "mean_detection_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "interpretation_scope": "Visual detections and inferred visual scenarios only; ECU activation was not verified.",
    }
    if video_metadata:
        summary["video_metadata"] = dict(video_metadata)
        if video_metadata.get("duration_seconds") is not None:
            summary["video_duration_seconds"] = video_metadata["duration_seconds"]
    if events:
        starts = [float(event.get("start_timestamp_seconds", 0.0) or 0.0) for event in events]
        ends = [float(event.get("end_timestamp_seconds", 0.0) or 0.0) for event in events]
        summary["event_time_range"] = {
            "start_timestamp_seconds": min(starts),
            "end_timestamp_seconds": max(ends),
            "start_timestamp": _timestamp({"start_timestamp_seconds": min(starts)}, "", "start_timestamp_seconds"),
            "end_timestamp": _timestamp({"end_timestamp_seconds": max(ends)}, "", "end_timestamp_seconds"),
        }
    summary["summary_text"] = (
        "No grouped visual events were reported."
        if not events
        else f"The video produced {len(events)} grouped visual event(s), including {visual_scenarios} inferred visual scenario(s)."
    )
    return summary


def _build_pdf(
    pdf_path: Path,
    rows: list[dict[str, Any]],
    summary: Mapping[str, Any],
    events: list[dict[str, Any]],
) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

    page_size = landscape(letter)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=page_size,
        rightMargin=0.42 * inch,
        leftMargin=0.42 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.55 * inch,
        title="ADAS Visual Event Report",
        author="ADAS Event Reporting Agent",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.HexColor("#17324D"), alignment=TA_LEFT, spaceAfter=7))
    styles.add(ParagraphStyle(name="SectionHeading", parent=styles["Heading2"], fontSize=12, leading=15, textColor=colors.HexColor("#17324D"), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.3, leading=9, wordWrap="CJK"))
    styles.add(ParagraphStyle(name="CellHeader", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.3, leading=9, textColor=colors.white))

    def on_page(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#17324D"))
        canvas.rect(0, page_size[1] - 0.30 * inch, page_size[0], 0.30 * inch, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(0.42 * inch, page_size[1] - 0.20 * inch, "ADAS VISUAL EVENT REPORT")
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.setFont("Helvetica", 7)
        canvas.drawRightString(page_size[0] - 0.42 * inch, 0.28 * inch, f"Page {document.page}")
        canvas.restoreState()

    story: list[Any] = [Paragraph("Driving Video Event Summary", styles["ReportTitle"])]
    story.append(Paragraph(escape(str(summary.get("summary_text", ""))), styles["BodyText"]))
    overview = [
        ["Grouped events", str(summary.get("event_count", 0)), "Inferred visual scenarios", str(summary.get("inferred_visual_scenario_count", 0))],
        ["Mean event duration", f"{summary.get('mean_event_duration_seconds', 0):.3f} s", "Mean detection confidence", str(summary.get("mean_detection_confidence", "N/A"))],
    ]
    overview_table = LongTable(overview, colWidths=[1.25 * inch, 1.55 * inch, 1.75 * inch, 1.65 * inch], hAlign="LEFT")
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF4")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E8EEF4")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([Spacer(1, 8), overview_table, Spacer(1, 7)])

    metadata = summary.get("video_metadata")
    if isinstance(metadata, Mapping) and metadata:
        metadata_text = " | ".join(f"{escape(str(key).replace('_', ' ').title())}: {escape(str(value))}" for key, value in metadata.items())
        story.append(Paragraph(f"Video metadata: {metadata_text}", styles["BodyText"]))

    story.append(Paragraph("Grouped Events", styles["SectionHeading"]))
    table_data: list[list[Any]] = [[Paragraph(escape(column), styles["CellHeader"]) for column in CSV_COLUMNS]]
    for index, row in enumerate(rows):
        pdf_row = dict(row)
        if index < len(events):
            pdf_row["Evidence Reference"] = _pdf_evidence_reference(events[index])
        table_data.append([Paragraph(escape(str(pdf_row[column])), styles["Cell"]) for column in CSV_COLUMNS])
    if len(table_data) == 1:
        story.append(Paragraph("No events were recorded for this video.", styles["BodyText"]))
    else:
        widths = [0.65 * inch, 1.05 * inch, 0.85 * inch, 0.85 * inch, 0.70 * inch, 0.70 * inch, 2.85 * inch, 2.50 * inch]
        event_table = LongTable(table_data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        event_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#245B83")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(event_table)

    story.extend([
        Spacer(1, 10),
        Paragraph(escape(str(summary.get("interpretation_scope", "Visual detections only."))), styles["BodyText"]),
    ])
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def generate_reports(
    event_data: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    video_metadata: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    base_name: str = "adas_event_report",
) -> dict[str, Any]:
    """Generate a CSV, JSON, and PDF report with a video-level summary."""
    events = _events_from(event_data)
    summary = _driving_summary(events, video_metadata)
    rows = _report_rows(events)
    parent = Path(output_dir) if output_dir is not None else REPORTS_DIR
    run_dir = parent / f"{_safe_basename(base_name)}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "csv": run_dir / f"{_safe_basename(base_name)}.csv",
        "json": run_dir / f"{_safe_basename(base_name)}.json",
        "pdf": run_dir / f"{_safe_basename(base_name)}.pdf",
    }

    try:
        with paths["csv"].open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        json_report = {
            "report_title": "ADAS Visual Event Report",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "events": events,
            "report_fields": CSV_COLUMNS,
        }
        with paths["json"].open("w", encoding="utf-8") as stream:
            json.dump(json_report, stream, indent=2, ensure_ascii=False, default=str)

        _build_pdf(paths["pdf"], rows, summary, events)
    except Exception as exc:
        return {
            "success": False,
            "output_dir": str(run_dir.resolve()),
            "files": {key: str(path.resolve()) for key, path in paths.items() if path.is_file()},
            "error": f"Report generation failed: {exc}",
        }

    return {
        "success": True,
        "output_dir": str(run_dir.resolve()),
        "files": {key: str(path.resolve()) for key, path in paths.items()},
        "summary": summary,
        "event_count": len(events),
    }


__all__ = ["CSV_COLUMNS", "generate_reports"]
