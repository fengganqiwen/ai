"""YOLO image detection service for the local medical portal."""

from __future__ import annotations

import base64
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from rag.logger import logger


BASE_DIR = Path(__file__).resolve().parents[1]
YOLO_PROJECT_DIR = Path(os.getenv("MEDICAL_CV_YOLO_DIR", BASE_DIR / "ultralytics-8.3.105"))
YOLO_WEIGHTS = Path(
    os.getenv(
        "MEDICAL_CV_MODEL_PATH",
        YOLO_PROJECT_DIR / "runs" / "train" / "best" / "weights" / "best.pt",
    )
)

CLASS_NAME_ZH = {
    "Meningioma": "脑膜瘤",
    "Glioma": "胶质瘤",
    "Pituitary_tumor": "垂体瘤",
    "meningioma": "脑膜瘤",
    "glioma": "胶质瘤",
    "pituitary": "垂体瘤",
    "pituitary_tumor": "垂体瘤",
}

CLASS_COLORS = {
    "Meningioma": (29, 120, 220),
    "Glioma": (18, 160, 92),
    "Pituitary_tumor": (170, 75, 220),
    "meningioma": (29, 120, 220),
    "glioma": (18, 160, 92),
    "pituitary": (170, 75, 220),
    "pituitary_tumor": (170, 75, 220),
}


@dataclass
class CVDetectionService:
    weights_path: Path = YOLO_WEIGHTS
    yolo_project_dir: Path = YOLO_PROJECT_DIR

    def __post_init__(self) -> None:
        self._model: Any | None = None
        self._load_error = ""
        self._lock = Lock()

    def health(self) -> dict[str, Any]:
        return {
            "model_path": str(self.weights_path),
            "model_exists": self.weights_path.exists(),
            "model_loaded": self._model is not None,
            "load_error": self._load_error,
        }

    def detect_image(self, image_bytes: bytes, conf: float = 0.5, iou: float = 0.45) -> dict[str, Any]:
        if not image_bytes:
            raise ValueError("没有收到图片数据。")
        if len(image_bytes) > 20 * 1024 * 1024:
            raise ValueError("图片不能超过 20MB。")

        model = self._load_model()
        cv2 = self._import_cv2()
        conf = min(max(float(conf), 0.01), 0.99)
        iou = min(max(float(iou), 0.01), 0.99)

        started_at = time.time()
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解析图片，请上传 JPG、PNG 或 BMP 图片。")

        original_height, original_width = image.shape[:2]
        results = model(image, conf=conf, iou=iou, verbose=False)
        detections: list[dict[str, Any]] = []
        annotated = image.copy()

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                class_name = self._class_name(model, class_id)
                class_name_zh = CLASS_NAME_ZH.get(class_name, class_name)

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "class_name_zh": class_name_zh,
                        "confidence": round(confidence, 4),
                        "box": {
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                        },
                    }
                )
                self._draw_box(cv2, annotated, x1, y1, x2, y2, class_name, class_name_zh, confidence)

        ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("标注图片编码失败。")

        elapsed_ms = round((time.time() - started_at) * 1000, 2)
        summary = self._summary(detections)
        logger.info(
            "cv_detect_complete | detections=%s | elapsed_ms=%s | conf=%s | iou=%s | image=%sx%s",
            len(detections),
            elapsed_ms,
            conf,
            iou,
            original_width,
            original_height,
        )

        return {
            "ok": True,
            "model_path": str(self.weights_path),
            "image_width": original_width,
            "image_height": original_height,
            "conf": conf,
            "iou": iou,
            "elapsed_ms": elapsed_ms,
            "total": len(detections),
            "summary": summary,
            "detections": detections,
            "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii"),
        }

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            if not self.weights_path.exists():
                self._load_error = f"YOLO 权重文件不存在：{self.weights_path}"
                logger.error("cv_model_missing | path=%s", self.weights_path)
                raise FileNotFoundError(self._load_error)

            try:
                if str(self.yolo_project_dir) not in sys.path:
                    sys.path.insert(0, str(self.yolo_project_dir))
                from ultralytics import YOLO

                logger.info("cv_model_load_start | path=%s", self.weights_path)
                self._model = YOLO(str(self.weights_path))
                self._load_error = ""
                logger.info("cv_model_load_complete | names=%s", getattr(self._model, "names", {}))
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("cv_model_load_failed | error=%s", exc)
                raise

    @staticmethod
    def _import_cv2() -> Any:
        try:
            import cv2

            return cv2
        except Exception as exc:
            logger.exception("cv2_import_failed | error=%s", exc)
            raise RuntimeError("缺少 OpenCV 依赖，请安装 opencv-python。") from exc

    @staticmethod
    def _class_name(model: Any, class_id: int) -> str:
        names = getattr(model, "names", {})
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    @staticmethod
    def _draw_box(
        cv2: Any,
        image: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        class_name: str,
        class_name_zh: str,
        confidence: float,
    ) -> None:
        color = CLASS_COLORS.get(class_name, (23, 105, 170))
        # OpenCV's built-in Hershey fonts do not render Chinese reliably, so the image
        # annotation uses the model's ASCII class name while the web UI shows Chinese.
        label = f"{class_name} {confidence:.2f}"
        p1 = (int(max(0, x1)), int(max(0, y1)))
        p2 = (int(max(0, x2)), int(max(0, y2)))
        cv2.rectangle(image, p1, p2, color, 2)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        label_y = max(p1[1], text_h + 10)
        cv2.rectangle(image, (p1[0], label_y - text_h - 8), (p1[0] + text_w + 8, label_y), color, -1)
        cv2.putText(image, label, (p1[0] + 4, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    @staticmethod
    def _summary(detections: list[dict[str, Any]]) -> dict[str, int]:
        summary: dict[str, int] = {}
        for detection in detections:
            key = str(detection["class_name_zh"])
            summary[key] = summary.get(key, 0) + 1
        return summary
