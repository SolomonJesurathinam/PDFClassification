"""
Reusable on-device PDF & document text classification engine.

Loads the trained TF-IDF vectorizer, preprocessing rules, label mapping,
and TFLite (or Keras) neural classifier from `finalmodels/`.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "finalmodels"


@dataclass
class Prediction:
    label: str
    confidence: float
    top_k: List[Tuple[str, float]]


def apply_preprocessing_rules(text: str, rules: Dict) -> str:
    """Apply the exact preprocessing pipeline defined in preprocessing_rules.json."""
    out = text or ""
    if rules.get("lowercase"):
        out = out.lower()
    for step in rules.get("regex_replace", []):
        out = re.sub(step["pattern"], step["replacement"], out)
    return out.strip()


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from .pdf, .txt, or .md documents."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return file_path.read_text(encoding="utf-8", errors="ignore")


class DocumentClassifier:
    """Lightweight TFLite / Keras document classifier for 6 document categories."""

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir or DEFAULT_MODELS_DIR)
        self.rules = json.loads((self.models_dir / "preprocessing_rules.json").read_text(encoding="utf-8"))
        raw_labels = json.loads((self.models_dir / "label_mapping.json").read_text(encoding="utf-8"))
        self.labels: Dict[int, str] = {int(k): str(v) for k, v in raw_labels.items()}

        self._vectorizer = None
        self._interpreter = None
        self._keras_model = None

    def _load_vectorizer(self):
        if self._vectorizer is None:
            vec_path = self.models_dir / "tfidf_vectorizer.pkl"
            try:
                import joblib
                self._vectorizer = joblib.load(vec_path)
            except Exception:
                with vec_path.open("rb") as f:
                    self._vectorizer = pickle.load(f)
        return self._vectorizer

    def _load_runtime(self):
        if self._interpreter is not None or self._keras_model is not None:
            return

        tflite_path = self.models_dir / "modeltf.tflite"
        if tflite_path.exists():
            interpreter_cls = None
            for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
                try:
                    mod = __import__(mod_name, fromlist=["Interpreter"])
                    interpreter_cls = getattr(mod, "Interpreter")
                    break
                except Exception:
                    continue
            if interpreter_cls is not None:
                interp = interpreter_cls(model_path=str(tflite_path))
                interp.allocate_tensors()
                self._interpreter = interp
                return

        keras_path = self.models_dir / "kerasmodel.keras"
        if keras_path.exists():
            import tensorflow as tf

            self._keras_model = tf.keras.models.load_model(str(keras_path))
            return

        raise RuntimeError(
            "No TFLite or Keras runtime available. Install `ai-edge-litert`, `tflite-runtime`, or `tensorflow`."
        )

    def preprocess(self, text: str) -> str:
        return apply_preprocessing_rules(text, self.rules)

    def predict_text(self, text: str, top_k: int = 3) -> Prediction:
        import numpy as np

        cleaned = self.preprocess(text)
        vec = self._load_vectorizer()
        features = vec.transform([cleaned]).toarray().astype(np.float32)

        self._load_runtime()
        if self._interpreter is not None:
            in_det = self._interpreter.get_input_details()[0]
            out_det = self._interpreter.get_output_details()[0]
            self._interpreter.set_tensor(in_det["index"], features)
            self._interpreter.invoke()
            probs = self._interpreter.get_tensor(out_det["index"])[0]
        else:
            probs = self._keras_model.predict(features, verbose=0)[0]

        probs = [float(p) for p in probs]
        ranked = sorted(
            [(self.labels.get(idx, str(idx)), prob) for idx, prob in enumerate(probs)],
            key=lambda x: x[1],
            reverse=True,
        )
        best_label, best_conf = ranked[0]
        return Prediction(label=best_label, confidence=best_conf, top_k=ranked[: max(1, top_k)])

    def predict_file(self, file_path: Path, top_k: int = 3) -> Prediction:
        text = extract_text_from_file(Path(file_path))
        return self.predict_text(text, top_k=top_k)

    def explain_tokens(self, text: str, limit: int = 8) -> List[Tuple[str, float]]:
        """Return the highest-weighted TF-IDF tokens driving classification (Explainable AI)."""
        cleaned = self.preprocess(text)
        vec = self._load_vectorizer()
        row = vec.transform([cleaned])
        feature_names = vec.get_feature_names_out()
        pairs = [(str(feature_names[idx]), round(float(val), 4)) for idx, val in zip(row.indices, row.data)]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[: max(1, limit)]
