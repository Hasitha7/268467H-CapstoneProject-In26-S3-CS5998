import argparse
from itertools import combinations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nlp-service"))

from app.services.preprocessing import TextPreprocessor
from app.services.tfidf_service import TfIdfService


TRAIN_PATH = ROOT / "data" / "processed" / "resume_job_pairs_train.csv"
VALIDATION_PATH = ROOT / "data" / "processed" / "resume_job_pairs_validation.csv"
TEST_PATH = ROOT / "data" / "processed" / "resume_job_pairs_test.csv"
RESULTS_PATH = ROOT / "data" / "baseline_results.csv"
METRICS_PATH = ROOT / "docs" / "baseline_metrics.json"
MODEL_DIR = ROOT / "ml" / "models"
VECTORIZER_PATH = MODEL_DIR / "tfidf_baseline_vectorizer.joblib"
THRESHOLDS_PATH = MODEL_DIR / "tfidf_baseline_thresholds.json"


def score_to_label(score: float) -> int:
    return score_to_label_with_thresholds(score, (0.25, 0.50, 0.75))


def score_to_label_with_thresholds(
    score: float, thresholds: tuple[float, float, float]
) -> int:
    if score < thresholds[0]:
        return 0
    if score < thresholds[1]:
        return 1
    if score < thresholds[2]:
        return 2
    return 3


def select_thresholds(
    actual: list[int], scores: list[float]
) -> tuple[float, float, float]:
    score_array = np.asarray(scores, dtype=np.float64)
    actual_array = np.asarray(actual, dtype=np.int64)
    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(score_array, np.linspace(0.0, 1.0, 21)),
                [score_array.min() - 1e-9, score_array.max() + 1e-9],
            ]
        )
    )

    best_thresholds = (0.25, 0.50, 0.75)
    best_f1 = -1.0
    best_mae = float("inf")
    for thresholds in combinations(candidates, 3):
        predicted = np.searchsorted(
            np.asarray(thresholds),
            score_array,
            side="right",
        )
        confusion = np.bincount(
            actual_array * 4 + predicted,
            minlength=16,
        ).reshape(4, 4)
        true_positive = np.diag(confusion)
        precision = np.divide(
            true_positive,
            confusion.sum(axis=0),
            out=np.zeros(4, dtype=np.float64),
            where=confusion.sum(axis=0) != 0,
        )
        recall = np.divide(
            true_positive,
            confusion.sum(axis=1),
            out=np.zeros(4, dtype=np.float64),
            where=confusion.sum(axis=1) != 0,
        )
        class_f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(4, dtype=np.float64),
            where=(precision + recall) != 0,
        )
        macro_f1 = float(class_f1.mean())
        mae = float(np.mean(np.abs(actual_array - predicted)))
        if macro_f1 > best_f1 or (macro_f1 == best_f1 and mae < best_mae):
            best_thresholds = thresholds
            best_f1 = macro_f1
            best_mae = mae
    return tuple(float(value) for value in best_thresholds)


def labels_for_scores(
    scores: list[float], thresholds: tuple[float, float, float]
) -> list[int]:
    return [
        score_to_label_with_thresholds(score, thresholds)
        for score in scores
    ]


def metrics(actual: list[int], predicted: list[int]) -> dict:
    precision, recall, f1, _support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0,
    )
    per_class_precision, per_class_recall, per_class_f1, support = (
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
            str(label): int(support[label])
            for label in range(4)
        },
        "per_class": {
            str(label): {
                "precision": float(per_class_precision[label]),
                "recall": float(per_class_recall[label]),
                "f1": float(per_class_f1[label]),
                "support": int(support[label]),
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a corpus-fitted TF-IDF baseline."
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_split(TRAIN_PATH)
    validation = load_split(VALIDATION_PATH)
    test = load_split(TEST_PATH)
    preprocessor = TextPreprocessor()

    train_documents = []
    for record in train.to_dict("records"):
        train_documents.append(
            preprocessor.preprocess(str(record["resume_text"]))
        )
        train_documents.append(
            preprocessor.preprocess(str(record["job_description"]))
        )

    vectorizer = TfidfVectorizer(
        tokenizer=TfIdfService._tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_df=0.95,
        min_df=1,
    )
    vectorizer.fit(train_documents)

    split_scores: dict[str, list[float]] = {}
    rows = []
    for split_name, frame in (
        ("validation", validation),
        ("test", test),
    ):
        resume_documents = [
            preprocessor.preprocess(str(record["resume_text"]))
            for record in frame.to_dict("records")
        ]
        job_documents = [
            preprocessor.preprocess(str(record["job_description"]))
            for record in frame.to_dict("records")
        ]
        resume_vectors = vectorizer.transform(resume_documents)
        job_vectors = vectorizer.transform(job_documents)
        similarities = cosine_similarity(resume_vectors, job_vectors).diagonal()
        split_scores[split_name] = [
            float(max(0.0, min(1.0, score))) for score in similarities
        ]

        for record, score in zip(
            frame.to_dict("records"),
            split_scores[split_name],
            strict=True,
        ):
            rows.append(
                {
                    "split": split_name,
                    "pair_id": int(record["pair_id"]),
                    "source": str(record["source"]),
                    "actual_label": int(record["human_label"]),
                    "tfidf_score": score,
                    "predicted_label_fixed": score_to_label(score),
                }
            )

    results = pd.DataFrame(rows)
    validation_actual = validation["human_label"].astype(int).tolist()
    tuned_thresholds = select_thresholds(
        validation_actual,
        split_scores["validation"],
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    THRESHOLDS_PATH.write_text(
        json.dumps(
            {
                "model_version": "resume-matcher-tfidf-v1",
                "thresholds": list(tuned_thresholds),
                "threshold_source": "validation split",
                "threshold_selection_metric": "macro-F1 with MAE tie-breaker",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    results["predicted_label_tuned"] = [
        score_to_label_with_thresholds(float(score), tuned_thresholds)
        for score in results["tfidf_score"]
    ]
    results["predicted_label"] = results["predicted_label_tuned"]
    results.to_csv(RESULTS_PATH, index=False)

    report = {
        "dataset": "combined labelled sources in data/processed/resume_job_pairs_all.csv",
        "method": "TF-IDF unigram/bigram cosine",
        "tokenizer": "Technical-token regex preserving C++, C#, .NET and Node.js",
        "random_seed": args.seed,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "fixed_thresholds": {
            "0": "score < 0.25",
            "1": "0.25 <= score < 0.50",
            "2": "0.50 <= score < 0.75",
            "3": "score >= 0.75",
        },
        "validation_tuned_threshold_values": list(tuned_thresholds),
        "threshold_tuning_metric": (
            "Validation macro-F1, with mean absolute error as tie-breaker; "
            "threshold candidates are 5% validation-score quantiles"
        ),
        "baseline_model_version": "resume-matcher-tfidf-v1",
        "limitation": (
            "The combined sources have different label definitions. "
            "Potential Fit is mapped to label 2 provisionally, and the added "
            "source has no label-1 examples. Metrics are development results; "
            "an independent hand-labelled set is needed before claiming "
            "real-world performance."
        ),
    }

    validation_results = results.loc[results["split"] == "validation"]
    test_results = results.loc[results["split"] == "test"]
    report["validation_fixed_thresholds"] = metrics(
        validation_results["actual_label"].tolist(),
        validation_results["predicted_label_fixed"].tolist(),
    )
    report["validation_tuned_thresholds"] = metrics(
        validation_results["actual_label"].tolist(),
        validation_results["predicted_label_tuned"].tolist(),
    )
    report["test_fixed_thresholds"] = metrics(
        test_results["actual_label"].tolist(),
        test_results["predicted_label_fixed"].tolist(),
    )
    report["test_validation_tuned_thresholds"] = metrics(
        test_results["actual_label"].tolist(),
        test_results["predicted_label_tuned"].tolist(),
    )
    report["test_validation_tuned_by_source"] = {
        str(source): metrics(
            source_frame["actual_label"].tolist(),
            source_frame["predicted_label_tuned"].tolist(),
        )
        for source, source_frame in test_results.groupby("source")
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"Saved predictions to {RESULTS_PATH}")
    print(f"Saved TF-IDF vectorizer to {VECTORIZER_PATH}")
    print(f"Saved validation thresholds to {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
