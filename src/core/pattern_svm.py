"""
Fingerprint pattern classifier (Loop / Whorl / Arch) used by the hosted demo.
============================================================================

This loads the project's own trained model: a C-SVC with an RBF kernel over
144-bin ridge-orientation histograms (4x4 grid x 9 orientation bins), produced
by ``src/models/train_svm_tuned.py`` on the project's labeled fingerprint set
(Arch / Tented Arch -> Arch, Left Loop / Right Loop -> Loop, Whorl).

Files it needs, both kept in the repository root:

* ``pattern_svm.yml``          - the SVM saved by OpenCV (support vectors,
                                 coefficients, gamma, rho).
* ``pattern_svm_config.json``  - feature parameters and the standardisation
                                 statistics the model was trained with.

The held-out evaluation that came with the training run is in
``src/reports/confusion_matrix_val.csv`` and ``src/reports/svm_gridsearch_results.csv``.

This is a statistical classifier for a student demo, not a forensic
determination, and it is not a biometric identification system.
"""

import json
import os
from typing import Dict, Optional

import cv2
import numpy as np

MODEL_FILENAME = "pattern_svm.yml"
CONFIG_FILENAME = "pattern_svm_config.json"

# Candidate folders, checked in order. The repository root comes first because
# that is where the hosted deployment keeps the files; src/models is the local
# development location.
_SEARCH_DIRS = (
    "",
    "src/models",
    os.path.join("src", "models"),
)


def _candidate_dirs():
    here = os.path.dirname(os.path.abspath(__file__))
    # src/core -> src -> repo root
    repo_root = os.path.dirname(os.path.dirname(here))
    for rel in _SEARCH_DIRS:
        yield os.path.join(repo_root, rel) if rel else repo_root
    # Also look next to this module, for a flat checkout
    yield here


def _find_pair():
    for folder in _candidate_dirs():
        model_path = os.path.join(folder, MODEL_FILENAME)
        config_path = os.path.join(folder, CONFIG_FILENAME)
        if os.path.exists(model_path) and os.path.exists(config_path):
            return model_path, config_path
    return None, None


class PatternClassifier:
    """Loop / Whorl / Arch classifier backed by the project's trained SVM."""

    def __init__(self):
        self.model = None
        self.config = None
        self.error = None
        self._load()

    def _load(self):
        model_path, config_path = _find_pair()
        if not model_path:
            self.error = "pattern model files not found"
            return
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                self.config = json.load(fh)
            self.model = cv2.ml.SVM_load(model_path)
            if self.model is None or self.model.empty():
                self.model = None
                self.error = "pattern model file could not be read"
                return
            self._mean = np.asarray(self.config["standardize"]["mean"], dtype=np.float32)
            self._std = np.asarray(self.config["standardize"]["std"], dtype=np.float32)
            self._img_size = tuple(self.config["img_size"])
            self._num_bins = int(self.config["num_bins"])
            self._grid = tuple(self.config["grid_yx"])
            self._idx_to_class = {int(k): v for k, v in self.config["idx_to_class"].items()}
        except Exception as exc:  # pragma: no cover - defensive
            self.model = None
            self.error = f"pattern model could not be loaded: {exc}"

    @property
    def available(self) -> bool:
        return self.model is not None

    def _features(self, gray: np.ndarray) -> np.ndarray:
        """HOG-like orientation histogram, exactly as in train_svm_tuned.py."""
        img = cv2.resize(gray, self._img_size, interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang = ang % 180.0
        h, w = img.shape
        cells_y, cells_x = self._grid
        cell_h, cell_w = h // cells_y, w // cells_x
        bin_width = 180.0 / self._num_bins
        feats = []
        for cy in range(cells_y):
            for cx in range(cells_x):
                a = ang[cy * cell_h:(cy + 1) * cell_h, cx * cell_w:(cx + 1) * cell_w].ravel()
                m = mag[cy * cell_h:(cy + 1) * cell_h, cx * cell_w:(cx + 1) * cell_w].ravel()
                bins = np.clip(np.floor(a / bin_width).astype(np.int32), 0, self._num_bins - 1)
                feats.extend(np.bincount(bins, weights=m, minlength=self._num_bins).astype(np.float32).tolist())
        vec = np.asarray(feats, dtype=np.float32)
        vec /= (np.linalg.norm(vec) + 1e-6)
        return vec

    def classify(self, image_path: str) -> Dict:
        if not self.available:
            return {"label": "Unknown", "error": self.error or "pattern model unavailable"}

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return {"label": "Unknown", "error": "Could not load image"}

        try:
            x = (self._features(gray) - self._mean) / self._std
            _, prediction = self.model.predict(x.astype(np.float32)[None, :])
            class_idx = int(prediction.ravel()[0])
            label = self._idx_to_class.get(class_idx, "Unknown")
        except Exception as exc:  # pragma: no cover - defensive
            return {"label": "Unknown", "error": f"pattern classification failed: {exc}"}

        return {
            "label": label,
            "class_index": class_idx,
            "method": "HOG + RBF-SVM",
            "note": (
                "Statistical estimate from the project's trained classifier; "
                "demo-grade, not a forensic determination."
            ),
        }


_classifier_instance: Optional[PatternClassifier] = None


def get_pattern_classifier() -> PatternClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = PatternClassifier()
    return _classifier_instance


def classify_pattern(image_path: str) -> Dict:
    return get_pattern_classifier().classify(image_path)
