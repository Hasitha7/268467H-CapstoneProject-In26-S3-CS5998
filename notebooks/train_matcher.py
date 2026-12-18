import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nlp-service"))

from app.services.preprocessing import TextPreprocessor
from app.services.skill_extraction_service import SkillExtractionService
from app.services.skill_matching_service import SkillMatchingService
from app.services.tfidf_service import TfIdfService


TRAIN_PATH = ROOT / "data" / "processed" / "resume_job_pairs_train.csv"
VALIDATION_PATH = ROOT / "data" / "processed" / "resume_job_pairs_validation.csv"
TEST_PATH = ROOT / "data" / "processed" / "resume_job_pairs_test.csv"
MODEL_DIR = ROOT / "ml" / "models"
RESULTS_PATH = ROOT / "data" / "trained_matcher_results.csv"
METRICS_PATH = ROOT / "docs" / "trained_matcher_metrics.json"

FEATURE_NAMES = [
    "tfidf_score",
    "semantic_score",
    "required_skill_coverage",
    "overall_skill_coverage",
    "job_skills_extracted",
]


def metrics(actual: list[int], predicted: list[int]) -> dict:
    precision, recall, f1, _support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )
    per_class_precision, per_class_recall, per_class_f1, per_label_support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0,
        )
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "mean_absolute_error": float(mean_absolute_error(actual, predicted)),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1, 2, 3]
        ).tolist(),
        "label_support": {
            str(label): int(per_label_support[label])
            for label in range(4)
        },
        "per_class": {
            str(label): {
                "precision": float(per_class_precision[label]),
                "recall": float(per_class_recall[label]),
                "f1": float(per_class_f1[label]),
                "support": int(per_label_support[label]),
            }
            for label in range(4)
        },
    }


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"pair_id", "resume_text", "job_description", "human_label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def build_tfidf_vectorizer(train: pd.DataFrame, preprocessor: TextPreprocessor):
    documents = []
    for record in train.to_dict("records"):
        documents.append(preprocessor.preprocess(str(record["resume_text"])))
        documents.append(preprocessor.preprocess(str(record["job_description"])))

    vectorizer = TfidfVectorizer(
        tokenizer=TfIdfService._tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_df=0.95,
    )
    vectorizer.fit(documents)
    return vectorizer


def score_tfidf(
    frame: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    preprocessor: TextPreprocessor,
) -> np.ndarray:
    resume_text = [
        preprocessor.preprocess(str(record["resume_text"]))
        for record in frame.to_dict("records")
    ]
    job_text = [
        preprocessor.preprocess(str(record["job_description"]))
        for record in frame.to_dict("records")
    ]
    resume_vectors = vectorizer.transform(resume_text)
    job_vectors = vectorizer.transform(job_text)
    return np.asarray(
        cosine_similarity(resume_vectors, job_vectors).diagonal(),
        dtype=np.float64,
    )


def encode_corpus_embeddings(
    frames: list[pd.DataFrame],
    model: SentenceTransformer,
    preprocessor: TextPreprocessor,
) -> dict[str, np.ndarray]:
    unique_texts = set()
    for frame in frames:
        for column in ("resume_text", "job_description"):
            unique_texts.update(
                preprocessor.preprocess(str(text))
                for text in frame[column].tolist()
            )
    texts = sorted(unique_texts)
    encoded = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=64,
    )
    return {
        text: np.asarray(vector, dtype=np.float64)
        for text, vector in zip(texts, encoded, strict=True)
    }


def score_semantic(
    frame: pd.DataFrame,
    embeddings_by_text: dict[str, np.ndarray],
    preprocessor: TextPreprocessor,
) -> np.ndarray:
    resume_text = [
        preprocessor.preprocess(str(text))
        for text in frame["resume_text"].tolist()
    ]
    job_text = [
        preprocessor.preprocess(str(text))
        for text in frame["job_description"].tolist()
    ]
    resume_embeddings = np.vstack(
        [embeddings_by_text[text] for text in resume_text]
    )
    job_embeddings = np.vstack(
        [embeddings_by_text[text] for text in job_text]
    )
    cosine = np.sum(resume_embeddings * job_embeddings, axis=1)
    return np.asarray((cosine + 1.0) / 2.0, dtype=np.float64)


def score_skills(
    frame: pd.DataFrame,
    preprocessor: TextPreprocessor,
    extractor: SkillExtractionService,
    matcher: SkillMatchingService,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required_coverage = []
    overall_coverage = []
    job_skills_extracted = []
    extracted_skills: dict[str, list[str]] = {}

    def skills_for(text: str) -> list[str]:
        if text not in extracted_skills:
            extracted_skills[text] = [
                item["name"] for item in extractor.extract(text)
            ]
        return extracted_skills[text]

    for record in frame.to_dict("records"):
        resume = preprocessor.preprocess(str(record["resume_text"]))
        job = preprocessor.preprocess(str(record["job_description"]))
        resume_skills = skills_for(resume)
        job_skills = [
            {"name": name, "importance": "Required"}
            for name in skills_for(job)
        ]
        coverage = matcher.calculate_coverage(
            resume_skills,
            job_skills,
            resume_context=resume,
            job_context=job,
        )
        required_coverage.append(
            float(coverage["required_skill_coverage_score"])
            if job_skills
            else 0.0
        )
        overall_coverage.append(
            float(coverage["overall_skill_coverage_score"])
        )
        job_skills_extracted.append(float(bool(job_skills)))

    return (
        np.asarray(required_coverage, dtype=np.float64),
        np.asarray(overall_coverage, dtype=np.float64),
        np.asarray(job_skills_extracted, dtype=np.float64),
    )


def build_features(
    frame: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    embeddings_by_text: dict[str, np.ndarray],
    preprocessor: TextPreprocessor,
    extractor: SkillExtractionService,
    matcher: SkillMatchingService,
) -> np.ndarray:
    tfidf = score_tfidf(frame, vectorizer, preprocessor)
    semantic = score_semantic(frame, embeddings_by_text, preprocessor)
    required, overall, has_job_skills = score_skills(
        frame,
        preprocessor,
        extractor,
        matcher,
    )
    features = np.column_stack([tfidf, semantic, required, overall, has_job_skills])
    if not np.isfinite(features).all():
        raise ValueError("Feature matrix contains non-finite values.")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a lightweight classifier on Kaggle similarity features."
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_split(TRAIN_PATH)
    validation = load_split(VALIDATION_PATH)
    test = load_split(TEST_PATH)
    preprocessor = TextPreprocessor()
    extractor = SkillExtractionService()
    matcher = SkillMatchingService(extractor)

    vectorizer = build_tfidf_vectorizer(train, preprocessor)
    sentence_model = SentenceTransformer(
        args.model,
        device=args.device,
        cache_folder=args.cache_dir,
    )
    embeddings_by_text = encode_corpus_embeddings(
        [train, validation, test],
        sentence_model,
        preprocessor,
    )

    train_features = build_features(
        train,
        vectorizer,
        embeddings_by_text,
        preprocessor,
        extractor,
        matcher,
    )
    validation_features = build_features(
        validation,
        vectorizer,
        embeddings_by_text,
        preprocessor,
        extractor,
        matcher,
    )
    test_features = build_features(
        test,
        vectorizer,
        embeddings_by_text,
        preprocessor,
        extractor,
        matcher,
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=args.seed,
                ),
            ),
        ]
    )
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=args.seed,
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "classifier__class_weight": [None, "balanced"],
        },
        scoring="f1_macro",
        cv=cross_validation,
        refit=True,
        n_jobs=1,
    )
    search.fit(
        train_features,
        train["human_label"].astype(int).tolist(),
    )
    classifier = search.best_estimator_

    validation_predictions = classifier.predict(validation_features).tolist()
    test_predictions = classifier.predict(test_features).tolist()

    rows = []
    for split_name, frame, features, predicted in (
        ("validation", validation, validation_features, validation_predictions),
        ("test", test, test_features, test_predictions),
    ):
        for record, feature_row, predicted_label in zip(
            frame.to_dict("records"),
            features,
            predicted,
            strict=True,
        ):
            rows.append(
                {
                    "split": split_name,
                    "pair_id": int(record["pair_id"]),
                    "source": str(record["source"]),
                    "actual_label": int(record["human_label"]),
                    "predicted_label": int(predicted_label),
                    **{
                        name: float(feature_row[index])
                        for index, name in enumerate(FEATURE_NAMES)
                    },
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)

    report = {
        "dataset": "combined labelled sources in data/processed/resume_job_pairs_all.csv",
        "method": "Logistic regression on TF-IDF + Sentence-BERT + skill coverage",
        "embedding_model": args.model,
        "device": args.device,
        "random_seed": args.seed,
        "feature_names": FEATURE_NAMES,
        "selected_hyperparameters": search.best_params_,
        "training_cross_validation": {
            "folds": 5,
            "selection_metric": "macro_f1",
            "best_mean_macro_f1": float(search.best_score_),
        },
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "limitation": (
            "The combined sources have different label definitions. "
            "Potential Fit is mapped to label 2 provisionally, and the added "
            "source has no label-1 examples. Metrics are development results; "
            "an independent hand-labelled set is needed before claiming "
            "real-world performance."
        ),
    }
    report["validation"] = metrics(
        validation["human_label"].astype(int).tolist(),
        validation_predictions,
    )
    report["test"] = metrics(
        test["human_label"].astype(int).tolist(),
        test_predictions,
    )
    test_results = results.loc[results["split"] == "test"]
    report["test_by_source"] = {
        str(source): metrics(
            source_frame["actual_label"].tolist(),
            source_frame["predicted_label"].tolist(),
        )
        for source, source_frame in test_results.groupby("source")
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, MODEL_DIR / "resume_match_classifier.joblib")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")

    feature_schema = {
        "feature_names": FEATURE_NAMES,
        "embedding_model": args.model,
        "classifier": "StandardScaler + sklearn.linear_model.LogisticRegression",
        "selected_hyperparameters": search.best_params_,
        "random_seed": args.seed,
    }
    (MODEL_DIR / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2) + "\n",
        encoding="utf-8",
    )
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"Saved predictions to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
