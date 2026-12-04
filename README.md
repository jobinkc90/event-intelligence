# AI-Powered ADAS Event Detection and Data Visualization Agent

A CPU-first hackathon project scaffold for detecting driving events in video and presenting results with an interactive Streamlit dashboard.

## Current stage

The Streamlit dashboard and video, detection, event, evidence, and reporting agents are implemented. Analysis results and history are stored in SQLite. Model weights and datasets are not included; the dashboard asks before downloading the small YOLOv8n checkpoint on first inference.

## Development environment

The target runtime is Python 3.11. Confirm it is available with `py -3.11 --version`, then create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For a CPU-only setup, install the CPU PyTorch wheels first, then the project dependencies:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

No CUDA-specific package is listed in `requirements.txt`. The CPU-only PyTorch command prevents installing a GPU-enabled PyTorch build. The project virtual environment uses Python 3.11.9.

## Planned layout

- `agents/` — video, object and lane cue detection, event intelligence, evidence, reporting, and pipeline orchestration.
- `data/uploads/` — user-provided videos uploaded through the app.
- `data/samples/` — small, approved sample clips for local development.
- `data/frames/` — extracted or annotated video frames.
- `models/` — model configuration and locally stored weights (weights are not included yet).
- `outputs/evidence/` — event evidence such as selected frames and annotated clips.
- `outputs/reports/` — generated summaries, exports, and analysis reports.
- `utils/` — shared helpers for video, storage, and data handling.
- `tests/` — automated tests added during later development.
- `requirements.txt` — Python package requirements.
- `config.py` — central paths and default runtime settings.
- `README.md` — setup notes and project overview.

## Planned stack

Python 3.11, OpenCV, YOLOv8n via Ultralytics, Streamlit, Plotly, Pandas, and SQLite (through Python's standard-library `sqlite3` module).

## Run the dashboard

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

The dashboard stores videos under `data/uploads/`, SQLite history in `data/adas_events.sqlite3`, sampled frames under `data/frames/`, and evidence and reports under `outputs/`. The first analysis requires `models/yolov8n.pt` or the explicit one-time download option in the Video Analysis page. Inference is configured for CPU.

Lane departure candidates are inferred from visible lane geometry and do not confirm an ADAS ECU activation. AEB/FCW activation requires verified vehicle signals or labels.

## Optional vehicle signal log

On **Video Analysis**, you can attach a timestamped CSV alongside the driving video. The CSV should use one row per time sample and include a timestamp column plus any supported signals. The app aligns the signal timeline to the video; use the offset control when the two recordings do not start together. Signal events can be included in the event list, evidence selection, and generated reports.

Example columns:

```csv
timestamp_seconds,vehicle_speed_kph,AEB_enabled,AEB_active,ACC_enabled,ACC_active,acc_stop_hold,FCW_active
0.0,0,1,0,1,0,0,0
0.5,0,1,0,1,1,1,0
1.0,0,1,0,1,1,1,0
```

Common aliases include `time_s`, `timestamp`, `logMonoTime`, and `vEgo` (m/s), as well as the feature fields shown above. `controlsState.enabled` and `cruiseState.enabled` are treated only as generic ADAS enabled state. AEB/ACC enable flags observed at standstill are state observations, not interventions. Explicit active or warning flags are labeled **reported by uploaded vehicle signal** and are not independently validated by the application, so reports do not present them as verified ECU activations. Video-only detections likewise do not establish feature activation. The app does not download or bundle a signal dataset.

## Multiple video sessions

Use [`data/samples/video_log_manifest.csv`](data/samples/video_log_manifest.csv) as a one-row-per-video index for local collections. The checked-in row points only to the included synthetic demo pair; add a row per local MP4 and its matching signal CSV. Mark feature signal families as `yes`, `no`, or `unknown`. This organizer file is not a batch-import feature; analyze each video and its matching signal CSV as a pair in the dashboard. Keep private or third-party recordings and signal logs out of public commits unless you have permission to share them.
