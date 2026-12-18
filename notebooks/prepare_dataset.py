import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nlp-service"))

from app.utils.text_utils import normalize_text


RAW_DATA_PATH = ROOT / "data" / "raw" / "resumeJD2_pairs.csv"
FIT_DATA_PATH = ROOT / "data" / "raw" / "resume_job_description_fit_8000.csv"
PROJECT_DATA_PATH = ROOT / "data" / "resume_job_pairs.csv"
COMBINED_DATA_PATH = ROOT / "data" / "processed" / "resume_job_pairs_all.csv"
HAND_LABELLED_DATA_PATH = ROOT / "data" / "hand_labelled_pairs.csv"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_kaggle_label(label: object, score: float) -> int:
    normalized = str(label).strip().casefold()
    if normalized == "no match":
        return 0
    if normalized == "match":
        return 3
    if normalized == "partial match":
        return 2 if score >= 0.50 else 1
    raise ValueError(f"Unsupported Kaggle match label: {label!r}")


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["resume_text"] = frame["resume_text"].map(normalize_text)
    frame["job_description"] = frame["job_description"].map(normalize_text)
    return frame


def validate_synthetic_frame(frame: pd.DataFrame) -> None:
    required = {"resume_text", "job_description", "match_score", "match_label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required Kaggle columns: {sorted(missing)}")

    for column in ("resume_text", "job_description"):
        if frame[column].isna().any():
            raise ValueError(f"{column} contains null values.")

    frame = normalize_frame(frame)
    if frame["resume_text"].str.len().eq(0).any():
        raise ValueError("resume_text contains empty normalized text.")
    if frame["job_description"].str.len().eq(0).any():
        raise ValueError("job_description contains empty normalized text.")

    scores = pd.to_numeric(frame["match_score"], errors="coerce")
    if scores.isna().any():
        raise ValueError("match_score contains non-numeric values.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("match_score values must be between 0 and 1.")

    allowed = {"no match", "partial match", "match"}
    labels = frame["match_label"].astype(str).str.strip().str.casefold()
    unsupported = sorted(set(labels) - allowed)
    if unsupported:
        raise ValueError(f"Unsupported match_label values: {unsupported}")


def validate_project_frame(frame: pd.DataFrame) -> None:
    required = {"pair_id", "resume_text", "job_description", "human_label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required project columns: {sorted(missing)}")

    labels = pd.to_numeric(frame["human_label"], errors="coerce")
    if labels.isna().any():
        raise ValueError("human_label contains non-numeric values.")
    if not ((labels >= 0) & (labels <= 3) & (labels % 1 == 0)).all():
        raise ValueError("human_label values must be integers from 0 through 3.")


def add_pair_fingerprints(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["_fingerprint"] = (
        result["resume_text"].str.strip().str.casefold()
        + "\n"
        + result["job_description"].str.strip().str.casefold()
    )
    return result


def resume_fingerprints(frame: pd.DataFrame) -> pd.Series:
    return frame["resume_text"].str.strip().str.casefold()


def load_fit_dataset(path: Path, first_pair_id: int) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    required = {"resume_text", "job_description_text", "label"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing fit-dataset columns: {sorted(missing)}")
    if raw[["resume_text", "job_description_text", "label"]].isna().any().any():
        raise ValueError("Fit dataset contains null values in required columns.")

    labels = raw["label"].astype(str).str.strip().str.casefold()
    label_mapping = {
        "no fit": 0,
        "potential fit": 2,
        "good fit": 3,
    }
    unsupported = sorted(set(labels) - set(label_mapping))
    if unsupported:
        raise ValueError(f"Unsupported fit-dataset labels: {unsupported}")

    fit = pd.DataFrame(
        {
            "pair_id": range(first_pair_id, first_pair_id + len(raw)),
            "resume_text": raw["resume_text"].map(normalize_text),
            "job_description": raw["job_description_text"].map(normalize_text),
            "human_label": labels.map(label_mapping).astype(int),
            "source": "resume_job_description_fit_8000",
        }
    )
    fit = add_pair_fingerprints(fit)

    label_counts = fit.groupby("_fingerprint")["human_label"].nunique()
    conflicting_fingerprints = set(label_counts[label_counts > 1].index)
    conflicting_pair_count = len(conflicting_fingerprints)
    if conflicting_fingerprints:
        fit = fit.loc[
            ~fit["_fingerprint"].isin(conflicting_fingerprints)
        ].copy()

    duplicate_count = int(fit["_fingerprint"].duplicated().sum())
    fit = fit.drop_duplicates("_fingerprint", keep="first").copy()
    fit.drop(columns="_fingerprint", inplace=True)

    summary = {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "source_row_count": len(raw),
        "mapped_label_counts_before_deduplication": {
            str(label): int(count)
            for label, count in sorted(
                pd.Series(labels.map(label_mapping)).value_counts().items()
            )
        },
        "conflicting_duplicate_pair_count_excluded": conflicting_pair_count,
        "same_label_duplicate_rows_removed": duplicate_count,
        "usable_pair_count": len(fit),
        "label_mapping": {
            "No Fit": 0,
            "Potential Fit": 2,
            "Good Fit": 3,
        },
    }
    return fit, summary


def grouped_splits(
    frame: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    labels = frame["human_label"].astype(int)
    groups = resume_fingerprints(frame)
    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=seed,
    )
    fold_by_row = pd.Series(index=frame.index, dtype="int64")
    for fold, (_train_indices, held_out_indices) in enumerate(
        splitter.split(frame, labels, groups)
    ):
        fold_by_row.iloc[held_out_indices] = fold

    test = frame.loc[fold_by_row.isin([0, 1, 2])].copy()
    validation = frame.loc[fold_by_row.isin([3, 4, 5])].copy()
    train = frame.loc[fold_by_row.isin(range(6, 20))].copy()

    for split_name, split in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        missing_labels = sorted(set(range(4)) - set(split["human_label"].astype(int)))
        if missing_labels:
            raise ValueError(
                f"The {split_name} split is missing labels {missing_labels}; "
                "adjust the split or add examples before training."
            )

    resume_sets = {
        name: set(resume_fingerprints(split))
        for name, split in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
    }
    for first, second in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = resume_sets[first] & resume_sets[second]
        if overlap:
            raise ValueError(
                f"Resume leakage detected between {first} and {second}."
            )

    summary = {
        "strategy": "StratifiedGroupKFold by exact normalized resume text",
        "folds": 20,
        "test_folds": [0, 1, 2],
        "validation_folds": [3, 4, 5],
        "train_folds": list(range(6, 20)),
        "same_resume_cross_split_overlap": 0,
        "job_description_overlap_note": (
            "Job descriptions may occur across splits; this split measures "
            "generalization to unseen resumes, not unseen job descriptions."
        ),
    }
    return train, validation, test, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and prepare the resume/JD Kaggle dataset."
    )
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    raw = pd.read_csv(input_path)
    validate_synthetic_frame(raw)
    normalized = normalize_frame(raw)

    scores = pd.to_numeric(normalized["match_score"], errors="raise")
    project = pd.DataFrame(
        {
            "pair_id": range(1, len(normalized) + 1),
            "resume_text": normalized["resume_text"],
            "job_description": normalized["job_description"],
            "human_label": [
                map_kaggle_label(label, float(score))
                for label, score in zip(
                    normalized["match_label"].tolist(),
                    scores.tolist(),
                    strict=True,
                )
            ],
            "source": "resumeJD2_pairs",
        }
    )

    project = add_pair_fingerprints(project)
    duplicate_count = int(project["_fingerprint"].duplicated().sum())
    if duplicate_count:
        project = project.drop_duplicates("_fingerprint", keep="first")
    project = project.drop(columns="_fingerprint")
    project["pair_id"] = range(1, len(project) + 1)
    validate_project_frame(project)

    PROJECT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    project.drop(columns="source").to_csv(PROJECT_DATA_PATH, index=False)

    fit_summary = None
    combined = project
    if FIT_DATA_PATH.exists():
        fit, fit_summary = load_fit_dataset(
            FIT_DATA_PATH,
            first_pair_id=int(project["pair_id"].max()) + 1,
        )
        combined = pd.concat([project, fit], ignore_index=True)

    combined = add_pair_fingerprints(combined)
    conflicting_labels = combined.groupby("_fingerprint")["human_label"].nunique()
    conflicting_fingerprints = set(
        conflicting_labels[conflicting_labels > 1].index
    )
    cross_source_conflicts = len(conflicting_fingerprints)
    if conflicting_fingerprints:
        combined = combined.loc[
            ~combined["_fingerprint"].isin(conflicting_fingerprints)
        ].copy()
    combined_duplicate_count = int(combined["_fingerprint"].duplicated().sum())
    combined = combined.drop_duplicates("_fingerprint", keep="first").copy()
    combined.drop(columns="_fingerprint", inplace=True)
    combined["pair_id"] = range(1, len(combined) + 1)
    validate_project_frame(combined)

    train, validation, test, split_summary = grouped_splits(
        combined,
        args.seed,
    )
    combined.to_csv(COMBINED_DATA_PATH, index=False)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DATA_DIR / "resume_job_pairs_train.csv", index=False)
    validation.to_csv(
        PROCESSED_DATA_DIR / "resume_job_pairs_validation.csv", index=False
    )
    test.to_csv(PROCESSED_DATA_DIR / "resume_job_pairs_test.csv", index=False)

    hand_status = "missing"
    hand_row_count = 0
    hand_overlap_count = 0
    if HAND_LABELLED_DATA_PATH.exists():
        hand = pd.read_csv(HAND_LABELLED_DATA_PATH)
        hand_row_count = len(hand)
        if len(hand):
            validate_project_frame(hand)
            hand = normalize_frame(hand)
            hand = add_pair_fingerprints(hand)
            training_fingerprints = set(
                add_pair_fingerprints(combined)["_fingerprint"].tolist()
            )
            hand_overlap_count = int(
                hand["_fingerprint"].isin(training_fingerprints).sum()
            )
            hand_status = "ready"
            if hand_row_count < 40 or hand_row_count > 50:
                hand_status = "outside_recommended_40_to_50_range"
            if hand_overlap_count:
                hand_status = "overlap_with_synthetic_data"

    manifest = {
        "source": str(input_path.relative_to(ROOT)),
        "source_sha256": sha256(input_path),
        "project_dataset": str(PROJECT_DATA_PATH.relative_to(ROOT)),
        "combined_dataset": str(COMBINED_DATA_PATH.relative_to(ROOT)),
        "random_seed": args.seed,
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "source_row_count": len(raw),
        "duplicate_normalized_pair_count": duplicate_count,
        "final_synthetic_pair_count": len(project),
        "additional_dataset": fit_summary,
        "combined_pair_count": len(combined),
        "combined_conflicting_duplicate_pairs_excluded": cross_source_conflicts,
        "combined_same_label_duplicate_rows_removed": combined_duplicate_count,
        "combined_label_distribution": {
            str(label): int(count)
            for label, count in sorted(
                combined["human_label"].value_counts().items()
            )
        },
        "split_strategy": split_summary,
        "label_mapping": {
            "0": "no match",
            "1": "partial match - lower range",
            "2": "partial match - upper range",
            "3": "match",
        },
        "partial_match_boundary": "match_score < 0.50 -> 1; match_score >= 0.50 -> 2",
        "label_distribution": {
            str(label): int(count)
            for label, count in sorted(project["human_label"].value_counts().items())
        },
        "preprocessing": {
            "unicode_form": "NFKC",
            "whitespace": "collapsed",
            "technical_punctuation": "preserved",
            "model_max_text_length": 200000,
        },
        "hand_labelled": {
            "path": str(HAND_LABELLED_DATA_PATH.relative_to(ROOT)),
            "status": hand_status,
            "row_count": hand_row_count,
            "overlap_count": hand_overlap_count,
        },
        "limitation": (
            "The datasets use different label sources. Potential Fit is "
            "provisionally mapped to label 2; verify the source label rubric. "
            "The additional dataset does not supply label 1. Independent "
            "hand-labelled data is still needed for final evaluation."
        ),
    }

    manifest_path = ROOT / "data" / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))
    print(f"Created {PROJECT_DATA_PATH}")
    print(f"Created {COMBINED_DATA_PATH}")
    print(
        "Created train/validation/test files under "
        f"{PROCESSED_DATA_DIR.relative_to(ROOT)}"
    )
    if hand_status != "ready":
        print(
            "WARNING: Create 40-50 independent hand-labelled pairs in "
            f"{HAND_LABELLED_DATA_PATH}."
        )


if __name__ == "__main__":
    main()
