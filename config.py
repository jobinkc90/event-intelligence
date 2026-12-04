"""Central configuration for the ADAS event detection project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = DATA_DIR / "samples"
FRAMES_DIR = DATA_DIR / "frames"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVIDENCE_DIR = OUTPUTS_DIR / "evidence"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DATABASE_PATH = DATA_DIR / "adas_events.sqlite3"

# Model weights will be added in a later, explicitly approved development stage.
YOLO_MODEL_NAME = "yolov8n.pt"
YOLO_CONFIDENCE_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD = 0.45
INFERENCE_DEVICE = "cpu"

# Process only a subset of frames by default to keep CPU workloads manageable.
DEFAULT_FRAME_STRIDE = 5
MAX_UPLOAD_SIZE_MB = 500
