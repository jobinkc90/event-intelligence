"""CPU-only YOLOv8n object detection for sampled video frames.

This agent reports detected visual objects and does not verify or imply that
an ADAS feature was active.
"""

from __future__ import annotations

import math
import os
import uuid
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from config import EVIDENCE_DIR, MODELS_DIR, YOLO_CONFIDENCE_THRESHOLD, YOLO_IOU_THRESHOLD, YOLO_MODEL_NAME


DEFAULT_IMAGE_SIZE = 640
DEFAULT_MAX_DETECTIONS = 100
DEFAULT_CPU_THREADS = min(4, os.cpu_count() or 1)

# COCO IDs: road users, traffic light (9), and stop sign (11).
DETECTED_CLASS_CATEGORIES = {
    0: "pedestrian",
    1: "vehicle",
    2: "vehicle",
    3: "vehicle",
    5: "vehicle",
    6: "vehicle",
    7: "vehicle",
    9: "traffic_light",
    11: "traffic_sign",
}


def _format_timestamp(seconds: float) -> str:
    total_milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _as_numpy(value: Any) -> np.ndarray:
    """Convert Ultralytics tensors or test doubles to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _resolve_class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    try:
        return str(names[class_id])
    except (IndexError, KeyError, TypeError):
        return str(class_id)


class DetectionAgent:
    """Detect COCO pedestrians and vehicles on CPU using Ultralytics YOLOv8n.

    Model loading is lazy. By default, weights must already exist at
    ``models/yolov8n.pt``; set ``allow_download=True`` to let Ultralytics fetch
    the approximately 6.5 MB checkpoint on the first non-empty inference call.
    Tests can pass a lightweight ``model`` object and never need the weights.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        confidence_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
        iou_threshold: float = YOLO_IOU_THRESHOLD,
        image_size: int = DEFAULT_IMAGE_SIZE,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        allow_download: bool = False,
        model: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else MODELS_DIR / YOLO_MODEL_NAME
        self.confidence_threshold = self._validate_probability(confidence_threshold, "confidence_threshold")
        self.iou_threshold = self._validate_probability(iou_threshold, "iou_threshold")
        if image_size <= 0:
            raise ValueError("image_size must be greater than zero")
        if max_detections <= 0:
            raise ValueError("max_detections must be greater than zero")
        if cpu_threads <= 0:
            raise ValueError("cpu_threads must be greater than zero")

        self.image_size = int(image_size)
        self.max_detections = int(max_detections)
        self.cpu_threads = int(cpu_threads)
        self.allow_download = allow_download
        self.model = model

    @staticmethod
    def _validate_probability(value: float, name: str) -> float:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        return float(value)

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model

        if not self.model_path.is_file() and not self.allow_download:
            raise FileNotFoundError(
                f"YOLOv8n weights were not found at '{self.model_path}'. "
                "Place yolov8n.pt there or set allow_download=True to fetch the "
                "approximately 6.5 MB checkpoint on first inference."
            )

        try:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(self.cpu_threads)
            # YOLO's loader attempts the official asset download for this
            # path only when allow_download was explicitly enabled above.
            self.model = YOLO(str(self.model_path))
            return self.model
        except Exception as exc:
            raise RuntimeError(f"Could not load the YOLOv8n model: {exc}") from exc

    def _predict(self, frame: np.ndarray, timestamp_seconds: float) -> tuple[list[dict[str, Any]], np.ndarray]:
        model = self._load_model()
        results = model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device="cpu",
            half=False,
            max_det=self.max_detections,
            verbose=False,
        )

        annotated = frame.copy()
        detections: list[dict[str, Any]] = []
        if not results:
            return detections, annotated

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections, annotated

        coordinates = _as_numpy(boxes.xyxy).reshape(-1, 4)
        confidences = _as_numpy(boxes.conf).reshape(-1)
        class_ids = _as_numpy(boxes.cls).reshape(-1).astype(int)
        names = getattr(result, "names", getattr(model, "names", {}))

        for coords, confidence, class_id in zip(coordinates, confidences, class_ids):
            category = DETECTED_CLASS_CATEGORIES.get(int(class_id))
            if category is None or float(confidence) < self.confidence_threshold:
                continue

            x1, y1, x2, y2 = (float(value) for value in coords)
            class_name = _resolve_class_name(names, int(class_id))
            label = f"{class_name} {float(confidence):.2f}"
            color = (0, 165, 255) if category == "pedestrian" else (0, 200, 0)
            cv2.rectangle(annotated, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
            cv2.putText(
                annotated,
                label,
                (round(x1), max(18, round(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

            detections.append(
                {
                    "object_class": class_name,
                    "category": category,
                    "class_id": int(class_id),
                    "confidence": float(confidence),
                    "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "timestamp_seconds": float(timestamp_seconds),
                    "timestamp": _format_timestamp(timestamp_seconds),
                }
            )

        return detections, annotated

    def process_frames(
        self,
        frames: Iterable[dict[str, Any]],
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Detect and annotate Agent 1 sampled-frame records.

        Each input record must contain ``path`` and may contain ``frame_index``,
        ``timestamp_seconds``, and ``timestamp``. The returned result is safe
        for JSON serialization and includes paths to saved annotated images.
        """
        frame_records = list(frames)
        result: dict[str, Any] = {
            "success": True,
            "model_name": YOLO_MODEL_NAME,
            "device": "cpu",
            "confidence_threshold": self.confidence_threshold,
            "processed_frames": 0,
            "frames": [],
            "detections": [],
            "errors": [],
            "error": None,
        }
        if not frame_records:
            return result

        try:
            self._load_model()
        except Exception as exc:
            result.update(success=False, error=str(exc))
            return result

        destination = Path(output_dir) if output_dir is not None else EVIDENCE_DIR
        run_dir = destination / f"detections_{uuid.uuid4().hex[:8]}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            result.update(success=False, error=f"Could not create annotation output directory: {exc}")
            return result

        for ordinal, record in enumerate(frame_records):
            try:
                image_path = Path(record["path"])
                frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if frame is None or frame.size == 0:
                    raise ValueError(f"Could not read frame image '{image_path}'.")

                timestamp_seconds = float(record.get("timestamp_seconds", 0.0))
                if not math.isfinite(timestamp_seconds) or timestamp_seconds < 0:
                    raise ValueError("Frame timestamp_seconds must be a finite, non-negative number.")

                detections, annotated = self._predict(frame, timestamp_seconds)
                frame_index = record.get("frame_index", ordinal)
                annotated_path = run_dir / f"annotated_frame_{int(frame_index):08d}.jpg"
                if not cv2.imwrite(str(annotated_path), annotated):
                    raise OSError(f"Could not save annotated frame to '{annotated_path}'.")

                timestamp = str(record.get("timestamp") or _format_timestamp(timestamp_seconds))
                frame_output = {
                    "frame_index": int(frame_index),
                    "frame_width": int(frame.shape[1]),
                    "frame_height": int(frame.shape[0]),
                    "timestamp_seconds": timestamp_seconds,
                    "timestamp": timestamp,
                    "annotated_frame_path": str(annotated_path.resolve()),
                    "detections": detections,
                }
                result["frames"].append(frame_output)
                result["detections"].extend(
                    {
                        **detection,
                        "frame_index": int(frame_index),
                        "frame_width": int(frame.shape[1]),
                        "frame_height": int(frame.shape[0]),
                        "annotated_frame_path": frame_output["annotated_frame_path"],
                    }
                    for detection in detections
                )
                result["processed_frames"] += 1
            except (KeyError, TypeError, ValueError, OSError, cv2.error, RuntimeError) as exc:
                result["errors"].append({"frame_index": record.get("frame_index", ordinal), "error": str(exc)})

        result["output_dir"] = str(run_dir.resolve())
        if result["errors"]:
            result["success"] = False
            result["error"] = f"{len(result['errors'])} frame(s) could not be processed."
        return result


def detect_frames(
    frames: Iterable[dict[str, Any]],
    *,
    confidence_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    output_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Convenience function for one detection pass over sampled frames."""
    agent = DetectionAgent(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        allow_download=allow_download,
    )
    return agent.process_frames(frames, output_dir=output_dir)


__all__ = ["DETECTED_CLASS_CATEGORIES", "DetectionAgent", "detect_frames"]
