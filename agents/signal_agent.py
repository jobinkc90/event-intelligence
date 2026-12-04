"""Interpret synchronized vehicle-signal CSVs conservatively.

Enable-state flags describe availability/arming. Only explicit active/event
flags are emitted as signal-reported activations; image detections are not
used to infer ECU state.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd


SIGNAL_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": (
        "timestamp_seconds", "timestamp_s", "time_seconds", "time_s", "seconds",
        "timestamp", "time", "logMonoTime", "log_mono_time", "timestamp_ns",
    ),
    "vehicle_speed_mps": ("vehicle_speed_mps", "speed_mps", "vEgo", "v_ego", "speed_m_s"),
    "vehicle_speed_kph": ("vehicle_speed_kph", "speed_kph", "vehicle_speed_kmh", "speed_kmh"),
    "stopped": ("vehicle_stopped", "stopped", "standstill"),
    "aeb_enabled": ("aeb_enabled", "aeb_enable", "aebEnabled", "AEB_enabled"),
    "aeb_active": ("aeb_active", "aeb_intervention", "aeb_activation", "aebActive"),
    "acc_enabled": ("acc_enabled", "acc_enable", "accEnabled", "adaptive_cruise_enabled"),
    "acc_active": ("acc_active", "acc_engaged", "accActive", "adaptive_cruise_active"),
    "acc_hold": ("acc_stop_hold", "acc_standstill_hold", "standstill_hold", "stop_hold"),
    "fcw_active": ("fcw_active", "fcw", "fcw_warning", "longitudinalPlan.fcw"),
    "bluecruise_enabled": ("bluecruise_enabled", "bluecruise_enable", "bluecruiseEnabled"),
    "bluecruise_active": ("bluecruise_active", "bluecruise_engaged", "bluecruiseActive"),
    "adas_enabled": ("adas_enabled", "controlsState.enabled", "controls_enabled", "cruiseState.enabled"),
    "adas_active": ("adas_active", "controlsState.active", "controls_active"),
}


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _timestamp_seconds(series: pd.Series, column_name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        values = numeric.astype(float)
        first = float(values.dropna().iloc[0])
        magnitude = abs(first)
        normalized_name = _key(column_name)
        if "nanosecond" in normalized_name or normalized_name in {"logmonotime", "timestampns"} or magnitude > 1e15:
            values = (values - first) / 1e9
        elif "millisecond" in normalized_name or normalized_name.endswith("ms") or magnitude > 1e11:
            values = (values - first) / 1e3
        else:
            values = values - first
        return values

    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.notna().mean() >= 0.8:
        first = parsed.dropna().iloc[0]
        return (parsed - first).dt.total_seconds()
    raise ValueError(f"Could not parse timestamps from signal column '{column_name}'.")


def _boolean(value: Any) -> bool | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) if math.isfinite(float(value)) else None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled", "active", "engaged"}:
        return True
    if text in {"0", "false", "no", "off", "disabled", "inactive", "disengaged", ""}:
        return False
    return None


def _time_text(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d}.{millis:03d}"


def _column_map(columns: list[Any]) -> dict[str, str]:
    normalized = {_key(column): str(column) for column in columns}
    found: dict[str, str] = {}
    for target, aliases in SIGNAL_ALIASES.items():
        for alias in aliases:
            source = normalized.get(_key(alias))
            if source is not None:
                found[target] = source
                break
    return found


def _event_specs() -> list[tuple[str, str, str, str]]:
    return [
        ("aeb_enabled", "aeb_enabled_at_standstill", "enabled_state", "AEB enabled while the vehicle was stopped"),
        ("acc_enabled", "acc_enabled_at_standstill", "enabled_state", "ACC enabled while the vehicle was stopped"),
        ("bluecruise_enabled", "bluecruise_enabled_at_standstill", "enabled_state", "BlueCruise enabled while the vehicle was stopped"),
        ("adas_enabled", "adas_enabled_at_standstill", "enabled_state", "ADAS reported enabled while the vehicle was stopped"),
        ("aeb_active", "aeb_intervention_reported", "active_state", "The uploaded signal log reports AEB active"),
        ("acc_active", "acc_active_reported", "active_state", "The uploaded signal log reports ACC active"),
        ("acc_hold", "acc_stop_hold_reported", "active_state", "The uploaded signal log reports ACC standstill hold"),
        ("fcw_active", "fcw_warning_reported", "active_state", "The uploaded signal log reports an FCW warning"),
        ("bluecruise_active", "bluecruise_active_reported", "active_state", "The uploaded signal log reports BlueCruise active"),
        ("adas_active", "adas_active_reported", "active_state", "The uploaded signal log reports ADAS actively controlling"),
    ]


def _group_events(
    rows: pd.DataFrame,
    *,
    timestamp_column: str,
    mapped: Mapping[str, str],
    max_gap_seconds: float,
    stopped_threshold_mps: float,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for signal, event_type, mode, description in _event_specs():
        source_column = mapped.get(signal)
        if source_column is None:
            continue
        active_rows = rows[rows[source_column].map(_boolean).fillna(False)]
        if mode == "enabled_state":
            if "stopped" in mapped:
                is_stopped = active_rows[mapped["stopped"]].map(_boolean).fillna(False)
            elif "vehicle_speed_mps" in mapped:
                is_stopped = pd.to_numeric(active_rows[mapped["vehicle_speed_mps"]], errors="coerce").abs() <= stopped_threshold_mps
            elif "vehicle_speed_kph" in mapped:
                is_stopped = pd.to_numeric(active_rows[mapped["vehicle_speed_kph"]], errors="coerce").abs() <= stopped_threshold_mps * 3.6
            else:
                # Feature enabled is a state, but no stopped-vehicle event can
                # be claimed without a stopped flag or speed measurement.
                continue
            active_rows = active_rows[is_stopped.fillna(False)]
        if active_rows.empty:
            continue

        time_values = active_rows["_video_time_seconds"].astype(float).tolist()
        groups: list[list[int]] = []
        for position, timestamp in enumerate(time_values):
            if not groups or timestamp - time_values[groups[-1][-1]] > max_gap_seconds:
                groups.append([position])
            else:
                groups[-1].append(position)

        active_rows = active_rows.reset_index(drop=True)
        for occurrence, positions in enumerate(groups, start=1):
            group = active_rows.iloc[positions]
            start = float(group["_video_time_seconds"].iloc[0])
            end = float(group["_video_time_seconds"].iloc[-1])
            speed_values: list[float] = []
            stopped_values: list[bool] = []
            if "vehicle_speed_mps" in mapped:
                speed_values = pd.to_numeric(group[mapped["vehicle_speed_mps"]], errors="coerce").dropna().astype(float).tolist()
            elif "vehicle_speed_kph" in mapped:
                speed_values = (pd.to_numeric(group[mapped["vehicle_speed_kph"]], errors="coerce").dropna() / 3.6).astype(float).tolist()
            if not speed_values and "stopped" in mapped:
                stopped_values = group[mapped["stopped"]].map(_boolean).dropna().tolist()
            else:
                stopped_values = []
            stopped = bool(speed_values and all(abs(value) <= stopped_threshold_mps for value in speed_values))
            if not speed_values and "stopped" in mapped:
                stopped = bool(stopped_values and all(stopped_values))
            signal_reported = mode == "active_state"
            context = " Vehicle speed was at standstill." if stopped else ""
            if mode == "enabled_state":
                context = " The enable flag does not establish that the feature intervened."
            events.append({
                "event_id": "",
                "event_type": event_type,
                "object_class": signal,
                "track_id": f"signal_{signal}_{occurrence:04d}",
                "start_timestamp_seconds": start,
                "end_timestamp_seconds": end,
                "start_timestamp": _time_text(start),
                "end_timestamp": _time_text(end),
                "duration_seconds": max(0.0, end - start),
                "mean_detection_confidence": None,
                "confidence": None,
                "observation_count": int(len(group)),
                "frame_indices": [],
                "description": description + context,
                "interpretation": "vehicle_signal_state" if not signal_reported else "vehicle_signal_reported",
                "evidence_basis": "uploaded_vehicle_signal_csv",
                "signal_name": source_column,
                "signal_source": "uploaded_vehicle_signal_csv",
                "signal_reported_active": signal_reported,
                "vehicle_stopped": stopped,
                "mean_vehicle_speed_mps": sum(speed_values) / len(speed_values) if speed_values else None,
                "adas_activation": {
                    "status": "reported_by_vehicle_signal" if signal_reported else "enabled_state_only",
                    # Record the uploaded flag without independently validating its semantics.
                    "confirmed": False,
                    "signal_reported": signal_reported,
                    "source_signal": source_column,
                },
            })
    return events


def analyze_signal_csv(
    signal_csv_path: str | Path,
    *,
    video_duration_seconds: float,
    video_time_offset_seconds: float = 0.0,
    max_gap_seconds: float = 1.0,
    stopped_threshold_mps: float = 0.1,
) -> dict[str, Any]:
    """Parse common signal-log schemas and produce time-aligned event records.

    Signal time is normalized to the first usable row, then shifted by
    ``video_time_offset_seconds``. Positive offsets place signal t=0 later in
    the video. Feature enabled flags produce state observations only; explicit
    active/warning flags produce signal-reported events.
    """
    if not math.isfinite(video_duration_seconds) or video_duration_seconds <= 0:
        raise ValueError("video_duration_seconds must be a positive finite number")
    if not math.isfinite(video_time_offset_seconds):
        raise ValueError("video_time_offset_seconds must be finite")
    if not math.isfinite(max_gap_seconds) or max_gap_seconds < 0:
        raise ValueError("max_gap_seconds must be finite and non-negative")
    if not math.isfinite(stopped_threshold_mps) or stopped_threshold_mps < 0:
        raise ValueError("stopped_threshold_mps must be finite and non-negative")

    path = Path(signal_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vehicle signal CSV does not exist: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read vehicle signal CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("Vehicle signal CSV has no data rows.")

    mapped = _column_map(list(frame.columns))
    timestamp_column = mapped.get("timestamp")
    if timestamp_column is None:
        raise ValueError("Signal CSV needs a timestamp column (for example timestamp_seconds, timestamp, or logMonoTime).")
    event_columns = {signal for signal, *_ in _event_specs()}
    if not event_columns.intersection(mapped):
        raise ValueError(
            "No supported ADAS flag columns were found. Expected fields such as AEB_enabled, ACC_enabled, "
            "AEB_active, ACC_active, FCW_active, BlueCruise_active, controlsState.enabled, or longitudinalPlan.fcw."
        )

    frame["_signal_time_seconds"] = _timestamp_seconds(frame[timestamp_column], timestamp_column)
    frame = frame.dropna(subset=["_signal_time_seconds"]).sort_values("_signal_time_seconds").reset_index(drop=True)
    frame["_video_time_seconds"] = frame["_signal_time_seconds"] + video_time_offset_seconds
    before = len(frame)
    frame = frame[(frame["_video_time_seconds"] >= 0) & (frame["_video_time_seconds"] <= video_duration_seconds)].copy()
    excluded_rows = before - len(frame)
    if frame.empty:
        raise ValueError("No signal rows overlap the video after applying the signal-to-video time offset.")

    events = _group_events(
        frame,
        timestamp_column=timestamp_column,
        mapped=mapped,
        max_gap_seconds=max_gap_seconds,
        stopped_threshold_mps=stopped_threshold_mps,
    )
    events.sort(key=lambda event: (event["start_timestamp_seconds"], event["event_type"], event["signal_name"]))
    return {
        "success": True,
        "source_path": str(path.resolve()),
        "row_count": int(len(frame)),
        "excluded_out_of_video_rows": int(excluded_rows),
        "video_time_offset_seconds": float(video_time_offset_seconds),
        "mapped_signals": mapped,
        "event_count": len(events),
        "events": events,
        "warnings": [],
        "interpretation": "Enable flags describe state; active/warning events are reported from explicitly named input signals.",
    }


__all__ = ["SIGNAL_ALIASES", "analyze_signal_csv"]
