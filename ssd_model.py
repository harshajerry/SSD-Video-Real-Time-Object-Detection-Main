import os
import cv2
import numpy as np
import tensorflow as tf

from labels import COCO_LABELS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COCO_DIR = os.path.join(
    BASE_DIR, "models", "ssd_mobilenet_v2_320x320_coco17_tpu-8", "saved_model"
)
OPENIMAGES_URL = "https://tfhub.dev/google/openimages_v4/ssd/mobilenet_v2/1"


class SSDModel:
    """model_type: "coco" (80 classes) or "openimages" (about 600 classes,
    includes watch, glasses, shoes, etc.)"""

    def __init__(self, model_type="coco", model_dir=None, threshold=0.5):
        self.model_type = model_type
        self.threshold = threshold

        if model_type == "openimages":
            # Cache the downloaded model inside the project's models/ folder
            os.environ.setdefault(
                "TFHUB_CACHE_DIR", os.path.join(BASE_DIR, "models", "tfhub_cache")
            )
            import tensorflow_hub as hub
            self.model = hub.load(OPENIMAGES_URL).signatures["default"]
        elif model_type == "coco":
            model_dir = model_dir or os.environ.get("SSD_MODEL_DIR", COCO_DIR)
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(
                    f"Model not found at: {model_dir}\n"
                    "Run  python download_model.py  first."
                )
            self.model = tf.saved_model.load(model_dir)
        else:
            raise ValueError('model_type must be "coco" or "openimages"')

    def detect(self, frame_bgr):
        """Returns a list of dicts: box=(xmin, ymin, xmax, ymax) in pixels,
        score, class_id, label."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.model_type == "openimages":
            return self._detect_openimages(rgb, width, height)
        return self._detect_coco(rgb, width, height)

    def _detect_coco(self, rgb, width, height):
        tensor = tf.convert_to_tensor(rgb, dtype=tf.uint8)[tf.newaxis, ...]
        out = self.model(tensor)

        count = int(out["num_detections"][0])
        boxes = out["detection_boxes"][0].numpy()[:count]
        scores = out["detection_scores"][0].numpy()[:count]
        classes = out["detection_classes"][0].numpy().astype(np.int32)[:count]

        results = []
        for box, score, cid in zip(boxes, scores, classes):
            if score < self.threshold:
                continue
            ymin, xmin, ymax, xmax = box
            results.append({
                "box": (int(xmin * width), int(ymin * height),
                        int(xmax * width), int(ymax * height)),
                "score": float(score),
                "class_id": int(cid),
                "label": COCO_LABELS.get(int(cid), "unknown"),
            })
        return results

    def _detect_openimages(self, rgb, width, height):
        longest = max(width, height)
        if longest > 640:
            s = 640.0 / longest
            rgb = cv2.resize(rgb, (int(width * s), int(height * s)))

        tensor = tf.convert_to_tensor(rgb, dtype=tf.uint8)
        tensor = tf.image.convert_image_dtype(tensor, tf.float32)[tf.newaxis, ...]
        out = self.model(tensor)

        boxes = out["detection_boxes"].numpy()
        scores = out["detection_scores"].numpy()
        entities = out["detection_class_entities"].numpy()
        labels = out["detection_class_labels"].numpy()

        results = []
        for box, score, name, cid in zip(boxes, scores, entities, labels):
            if score < self.threshold:
                continue
            ymin, xmin, ymax, xmax = box
            results.append({
                "box": (max(int(xmin * width), 0), max(int(ymin * height), 0),
                        min(int(xmax * width), width), min(int(ymax * height), height)),
                "score": float(score),
                "class_id": int(cid),
                "label": name.decode("utf-8") if isinstance(name, bytes) else str(name),
            })
        return results