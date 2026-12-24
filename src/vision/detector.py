"""Object detection with YOLO and attribute computation."""
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from .objects import DetectedObject, make_class

log = logging.getLogger(__name__)
YOLO_WEIGHTS = "yolo11m.pt"


class ImageAnalyzer:
    """Keeps three objects per image and computes color, size and position."""

    def __init__(self, weights: str = YOLO_WEIGHTS, confidence: float = 0.25) -> None:
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.confidence = confidence

    @staticmethod
    def dominant_color(crop: np.ndarray) -> str:
        """Name the most frequent colour of a BGR crop using HSV ranges."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        names = np.select(
            [v < 50, (s < 40) & (v > 190), s < 40, ((h < 25) & (v < 150)) & (h >= 8),
             (h < 8) | (h >= 170), h < 22, h < 35, h < 85, h < 130, h < 170],
            ["black", "white", "gray", "brown", "red", "orange", "yellow", "green", "blue", "purple"], default="pink")
        values, counts = np.unique(names, return_counts=True)
        return str(values[counts.argmax()])

    def detect(self, path: Path) -> tuple[list[DetectedObject], np.ndarray]:
        """Return up to three objects (distinct labels first, then by confidence)."""
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        boxes = self.model(image, conf=self.confidence, verbose=False)[0].boxes
        found = sorted(((float(c), self.model.names[int(k)], [int(x) for x in box])
                        for box, k, c in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())),
                       reverse=True)
        first, rest, seen = [], [], set()
        for det in found:
            (rest if det[1] in seen else first).append(det)
            seen.add(det[1])
        objects = []
        for conf, label, (x1, y1, x2, y2) in (first + rest)[:3]:
            area = (x2 - x1) * (y2 - y1) / (width * height)
            center = (x1 + x2) / 2 / width
            objects.append(make_class(label)(
                label=label, confidence=round(conf, 4), bbox=(x1, y1, x2, y2),
                color=self.dominant_color(image[y1:y2, x1:x2]),
                size="small" if area < 0.05 else "medium" if area < 0.25 else "large",
                position="left" if center < 1 / 3 else "center" if center < 2 / 3 else "right"))
        return objects, image

    def run(self, source: Path, selected: Path, out_dir: Path) -> None:
        """Keep images with at least three distinct objects, export JSON and annotated copies."""
        for folder in (selected, out_dir / "annotated"):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
        report, skipped = {}, []
        for path in sorted(source.glob("*.jpg"), key=lambda p: (len(p.name), p.name)):
            objects, image = self.detect(path)
            if len({o.label for o in objects}) < 3:
                skipped.append(path.name)
                continue
            shutil.copy(path, selected / path.name)
            report[path.name] = [{"class": type(o).__name__, **o.to_dict()} for o in objects]
            for obj in objects:
                x1, y1, x2, y2 = obj.bbox
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, f"{obj.label} {obj.confidence:.2f}", (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(out_dir / "annotated" / path.name), image)
            log.info("%s: %s", path.name, objects)
        (out_dir / "image_objects.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("Kept %d images, skipped %d", len(report), len(skipped))
