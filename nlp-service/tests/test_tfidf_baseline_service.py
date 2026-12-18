import json

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from app.services.tfidf_baseline_service import TfIdfBaselineService


def test_baseline_loads_vectorizer_and_predicts_with_saved_thresholds(tmp_path):
    vectorizer = TfidfVectorizer().fit(
        ["python backend api", "finance reporting", "designer figma"]
    )
    vectorizer_path = tmp_path / "vectorizer.joblib"
    thresholds_path = tmp_path / "thresholds.json"
    joblib.dump(vectorizer, vectorizer_path)
    thresholds_path.write_text(
        json.dumps(
            {
                "model_version": "test-version",
                "thresholds": [0.2, 0.4, 0.6],
            }
        ),
        encoding="utf-8",
    )

    service = TfIdfBaselineService(
        vectorizer_path=str(vectorizer_path),
        thresholds_path=str(thresholds_path),
    )
    service.load()

    assert service.is_loaded is True
    assert service.model_version == "test-version"
    assert service.score("python backend api", "python backend api") == pytest.approx(1)
    assert service.predict_label(0.6) == 3
    assert service.predict_label(0.4) == 2


def test_baseline_rejects_non_increasing_thresholds():
    vectorizer = TfidfVectorizer().fit(["python backend", "finance"])
    service = TfIdfBaselineService()

    with pytest.raises(ValueError, match="strictly increasing"):
        service.set_model(vectorizer, (0.2, 0.2, 0.8))


def test_baseline_returns_zero_when_input_has_no_vocabulary_overlap():
    vectorizer = TfidfVectorizer().fit(["python backend", "finance reporting"])
    service = TfIdfBaselineService()
    service.set_model(vectorizer, (0.2, 0.4, 0.6))

    assert service.score("unknownword", "anotherunknown") == 0
    assert service.predict_label(0) == 0
