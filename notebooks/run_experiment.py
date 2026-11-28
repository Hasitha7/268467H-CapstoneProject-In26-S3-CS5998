import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nlp-service"))

from app.services.evaluation_service import EvaluationService
from app.services.preprocessing import TextPreprocessor
from app.services.semantic_service import SemanticService
from app.services.skill_extraction_service import SkillExtractionService
from app.services.skill_matching_service import SkillMatchingService
from app.services.tfidf_service import TfIdfService


DATA_PATH = ROOT / "data" / "resume_job_pairs.csv"
RESULTS_PATH = ROOT / "data" / "experiment_results.csv"
METRICS_PATH = ROOT / "docs" / "evaluation_metrics.json"


def label(score: float) -> int:
    return EvaluationService.score_to_label(score)


def metrics(actual: list[int], predicted: list[int]) -> dict:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, labels=[0, 1, 2, 3], average="macro", zero_division=0)
        ),
        "mean_absolute_error": float(mean_absolute_error(actual, predicted)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2, 3]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    frame = pd.read_csv(DATA_PATH)
    preprocessor = TextPreprocessor()
    tfidf = TfIdfService(preprocessor)
    extractor = SkillExtractionService()
    skill_matcher = SkillMatchingService(extractor)
    semantic = SemanticService(args.model, device=args.device)

    try:
        semantic.load_model()
        semantic_status = "loaded"
    except Exception as exc:
        semantic_status = f"fallback: TF-IDF substituted ({type(exc).__name__})"

    rows = []
    for record in frame.to_dict("records"):
        resume = preprocessor.preprocess(str(record["resume_text"]))
        job = preprocessor.preprocess(str(record["job_description"]))
        tfidf_score = tfidf.score(resume, job)

        if semantic.is_loaded:
            semantic_score = semantic.score(resume, job)
        else:
            semantic_score = tfidf_score

        resume_skills = [skill["name"] for skill in extractor.extract(resume)]
        job_skills = [
            {"name": skill["name"], "importance": "Required"}
            for skill in extractor.extract(job)
        ]
        coverage = skill_matcher.calculate_coverage(
            resume_skills,
            job_skills,
            resume_context=resume,
            job_context=job,
        )
        skill_score = float(coverage["overall_skill_coverage_score"])
        improved_score = max(0.0, min(1.0, 0.5 * semantic_score + 0.5 * skill_score))

        rows.append(
            {
                "pair_id": int(record["pair_id"]),
                "actual_label": int(record["human_label"]),
                "tfidf_score": tfidf_score,
                "baseline_predicted_label": label(tfidf_score),
                "semantic_score": semantic_score,
                "skill_coverage_score": skill_score,
                "improved_score": improved_score,
                "improved_predicted_label": label(improved_score),
                "resume_skills": ", ".join(resume_skills),
                "job_skills": ", ".join(skill["name"] for skill in job_skills),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)

    actual = results["actual_label"].tolist()
    baseline = results["baseline_predicted_label"].tolist()
    improved = results["improved_predicted_label"].tolist()
    report = {
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "pair_count": len(results),
        "model": args.model,
        "semantic_status": semantic_status,
        "baseline": {
            "method": "TF-IDF unigram/bigram cosine",
            **metrics(actual, baseline),
        },
        "improved": {
            "method": "0.50 Sentence-BERT + 0.50 weighted skill coverage",
            **metrics(actual, improved),
        },
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved predictions to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
