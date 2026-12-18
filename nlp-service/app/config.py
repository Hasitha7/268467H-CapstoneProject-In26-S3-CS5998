import math
import os
from dataclasses import dataclass
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model_name: str = os.getenv(
        "NLP_SEMANTIC_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    device: str = os.getenv("NLP_DEVICE", "cpu")
    model_cache_dir: str | None = os.getenv("NLP_MODEL_CACHE_DIR") or None
    tfidf_baseline_vectorizer_path: str | None = (
        os.getenv("NLP_TFIDF_BASELINE_VECTORIZER_PATH") or None
    )
    tfidf_baseline_thresholds_path: str | None = (
        os.getenv("NLP_TFIDF_BASELINE_THRESHOLDS_PATH") or None
    )
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("NLP_CORS_ORIGINS", "").split(",")
        if origin.strip()
    )
    load_model_at_startup: bool = os.getenv(
        "NLP_LOAD_MODEL", "true"
    ).strip().casefold() not in {"0", "false", "no"}
    max_text_length: int = int(os.getenv("NLP_MAX_TEXT_LENGTH", "200000"))
    tfidf_weight: float = float(os.getenv("NLP_TFIDF_WEIGHT", "0"))
    semantic_weight: float = float(os.getenv("NLP_SEMANTIC_WEIGHT", "0.5"))
    skill_weight: float = float(os.getenv("NLP_SKILL_WEIGHT", "0.5"))

    def validate(self) -> None:
        if self.max_text_length < 1 or self.max_text_length > 200_000:
            raise ValueError("NLP_MAX_TEXT_LENGTH must be between 1 and 200000.")
        weights = (self.tfidf_weight, self.semantic_weight, self.skill_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Scoring weights must be finite and non-negative.")
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
            raise ValueError("NLP scoring weights must sum to 1.")
        if bool(self.tfidf_baseline_vectorizer_path) != bool(
            self.tfidf_baseline_thresholds_path
        ):
            raise ValueError(
                "Both TF-IDF baseline artifact paths must be configured together."
            )
        for origin in self.cors_origins:
            parsed_origin = urlsplit(origin)
            if (
                parsed_origin.scheme not in {"http", "https"}
                or not parsed_origin.netloc
                or parsed_origin.path not in {"", "/"}
                or parsed_origin.query
                or parsed_origin.fragment
                or parsed_origin.username
                or parsed_origin.password
            ):
                raise ValueError(
                    "NLP_CORS_ORIGINS must contain comma-separated origins without paths."
                )
