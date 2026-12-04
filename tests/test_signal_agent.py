"""Signal CSV parsing and conservative ADAS state classification tests."""

from __future__ import annotations

import pandas as pd
import pytest

from agents.signal_agent import analyze_signal_csv


def test_enabled_flags_at_standstill_are_state_events_not_interventions(tmp_path) -> None:
    path = tmp_path / "signals.csv"
    pd.DataFrame({
        "timestamp_seconds": [0, 0.5, 1.0, 1.5, 2.0],
        "vehicle_speed_kph": [0, 0, 0, 0, 12],
        "AEB_enabled": [0, 1, 1, 1, 1],
        "ACC_enabled": [0, 1, 1, 1, 1],
        "AEB_active": [0, 0, 0, 0, 0],
    }).to_csv(path, index=False)

    result = analyze_signal_csv(path, video_duration_seconds=3)

    assert result["success"]
    assert {event["event_type"] for event in result["events"]} == {
        "aeb_enabled_at_standstill", "acc_enabled_at_standstill"
    }
    for event in result["events"]:
        assert event["vehicle_stopped"] is True
        assert event["adas_activation"]["status"] == "enabled_state_only"
        assert event["adas_activation"]["confirmed"] is False
        assert "does not establish" in event["description"]


def test_explicit_active_and_fcw_flags_are_reported_from_the_signal_log(tmp_path) -> None:
    path = tmp_path / "signals.csv"
    pd.DataFrame({
        "time_s": [0, 0.1, 0.2, 0.3, 0.4],
        "vEgo": [0, 0, 0, 2, 2],
        "aeb_active": [0, 1, 1, 0, 0],
        "fcw": [0, 0, 0, 1, 1],
        "acc_stop_hold": [0, 1, 1, 0, 0],
    }).to_csv(path, index=False)

    result = analyze_signal_csv(path, video_duration_seconds=1)
    by_type = {event["event_type"]: event for event in result["events"]}

    assert set(by_type) == {"aeb_intervention_reported", "fcw_warning_reported", "acc_stop_hold_reported"}
    assert by_type["aeb_intervention_reported"]["adas_activation"]["status"] == "reported_by_vehicle_signal"
    assert by_type["aeb_intervention_reported"]["adas_activation"]["signal_reported"] is True
    assert by_type["aeb_intervention_reported"]["adas_activation"]["confirmed"] is False
    assert by_type["fcw_warning_reported"]["evidence_basis"] == "uploaded_vehicle_signal_csv"
    assert by_type["acc_stop_hold_reported"]["vehicle_stopped"] is True


def test_maps_public_adas_to_style_fields_without_calling_generic_adas_aeb(tmp_path) -> None:
    path = tmp_path / "openpilot_style.csv"
    pd.DataFrame({
        "logMonoTime": [1_000_000_000, 1_500_000_000, 2_000_000_000],
        "vEgo": [0.0, 0.0, 0.0],
        "controlsState.enabled": [True, True, True],
        "controlsState.active": [False, True, True],
        "longitudinalPlan.fcw": [False, False, True],
    }).to_csv(path, index=False)

    result = analyze_signal_csv(path, video_duration_seconds=3)
    types = {event["event_type"] for event in result["events"]}

    assert "adas_enabled_at_standstill" in types
    assert "adas_active_reported" in types
    assert "fcw_warning_reported" in types
    assert "aeb_intervention_reported" not in types
    assert result["mapped_signals"]["vehicle_speed_mps"] == "vEgo"


def test_signal_rows_are_clipped_to_video_and_offset_is_applied(tmp_path) -> None:
    path = tmp_path / "offset.csv"
    pd.DataFrame({
        "timestamp_seconds": [0, 1, 2, 3],
        "vehicle_speed_mps": [0, 0, 0, 0],
        "ACC_enabled": [1, 1, 1, 1],
    }).to_csv(path, index=False)

    result = analyze_signal_csv(path, video_duration_seconds=2, video_time_offset_seconds=0.5)
    event = result["events"][0]

    assert result["excluded_out_of_video_rows"] == 2
    assert event["start_timestamp_seconds"] == pytest.approx(0.5)
    assert event["end_timestamp_seconds"] == pytest.approx(1.5)


def test_rejects_logs_without_timestamp_or_supported_flags(tmp_path) -> None:
    no_time = tmp_path / "no_time.csv"
    pd.DataFrame({"ACC_enabled": [1], "vehicle_speed_kph": [0]}).to_csv(no_time, index=False)
    with pytest.raises(ValueError, match="timestamp column"):
        analyze_signal_csv(no_time, video_duration_seconds=2)

    no_flags = tmp_path / "no_flags.csv"
    pd.DataFrame({"timestamp_seconds": [0], "vehicle_speed_kph": [0]}).to_csv(no_flags, index=False)
    with pytest.raises(ValueError, match="No supported ADAS flag"):
        analyze_signal_csv(no_flags, video_duration_seconds=2)
