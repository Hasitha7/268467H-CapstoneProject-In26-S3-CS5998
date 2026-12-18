import json
import math
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.validation import check_is_fitted

from app.services.preprocessing import TextPreprocessor


class TfIdfBaselineService:
    def __init__(
        self,
        preprocessor: TextPreprocessor | None = None,
        *,
        vectorizer_path: str | None = None,
        thresholds_path: str | None = None,
    ) -> None:
        self._preprocessor = preprocessor or TextPreprocessor()
        self._vectorizer_path = Path(vectorizer_path) if vectorizer_path else None
        self._thresholds_path = Path(thresholds_path) if thresholds_path else None
        self._vectorizer: TfidfVectorizer | None = None
        self._thresholds: tuple[float, float, float] | None = None
        self._model_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._vectorizer is not None and self._thresholds is not None

    @property
    def model_version(self) -> str:
        return self._model_version or "unavailable"

    @property
    def thresholds(self) -> tuple[float, float, float]:
        if self._thresholds is None:
            raise RuntimeError("The TF-IDF baseline has not been loaded.")
        return self._thresholds

    def load(self) -> None:
        if self._vectorizer_path is None or self._thresholds_path is None:
            raise ValueError("Both TF-IDF baseline artifact paths are required.")

        vectorizer = joblib.load(self._vectorizer_path)
        if not isinstance(vectorizer, TfidfVectorizer):
            raise ValueError("The TF-IDF baseline artifact is not a vectorizer.")
        check_is_fitted(vectorizer, attributes=["vocabulary_", "idf_"])

        threshold_data = json.loads(
            self._thresholds_path.read_text(encoding="utf-8")
        )
        if not isinstance(threshold_data, dict):
            raise ValueError("The baseline thresholds artifact must be a JSON object.")
        thresholds = threshold_data.get("thresholds")
        if not isinstance(thresholds, list) or len(thresholds) != 3:
            raise ValueError("The baseline thresholds artifact must contain 3 values.")
        self.set_model(
            vectorizer,
            tuple(float(value) for value in thresholds),
            model_version=str(threshold_data.get("model_version", "tfidf-baseline")),
        )

    def set_model(
        self,
        vectorizer: TfidfVectorizer,
        thresholds: tuple[float, float, float],
        *,
        model_version: str = "tfidf-baseline",
    ) -> None:
        if not isinstance(vectorizer, TfidfVectorizer):
            raise ValueError("The TF-IDF baseline artifact is not a vectorizer.")
        check_is_fitted(vectorizer, attributes=["vocabulary_", "idf_"])
        if len(thresholds) != 3 or any(
            not math.isfinite(value) or value < 0 or value > 1
            for value in thresholds
        ):
            raise ValueError("Baseline thresholds must be three finite values in [0,1].")
        if not thresholds[0] < thresholds[1] < thresholds[2]:
            raise ValueError("Baseline thresholds must be strictly increasing.")
        if not model_version.strip():
            raise ValueError("Baseline model version must not be empty.")

        self._vectorizer = vectorizer
        self._thresholds = thresholds
        self._model_version = model_version

    def score(self, resume_text: str, job_description: str) -> float:
        if self._vectorizer is None:
            raise RuntimeError("The TF-IDF baseline has not been loaded.")
        documents = [
            self._preprocessor.preprocess(resume_text),
            self._preprocessor.preprocess(job_description),
        ]
        vectors = self._vectorizer.transform(documents)
        score = float(cosine_similarity(vectors[0:1], vectors[1:2])[0, 0])
        if not math.isfinite(score):
            raise ValueError("The TF-IDF baseline returned a non-finite score.")
        return min(1.0, max(0.0, score))

    def predict_label(self, score: float) -> int:
        if not self.is_loaded:
            raise RuntimeError("The TF-IDF baseline has not been loaded.")
        for label, threshold in enumerate(self.thresholds):
            if score < threshold:
                return label
        return 3
