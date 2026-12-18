# Data Directory

This folder contains data used to reproduce the NLP matching experiments.

## Dataset

`resume_job_pairs.csv` is the project-format copy of the 500-pair Kaggle
demonstration dataset. It uses a four-level ordinal scale:

- `0`: Not relevant
- `1`: Weak relevance
- `2`: Partial relevance
- `3`: Strong relevance

The data is synthetic and is intended for pipeline demonstration and threshold
validation, not for claiming real-world model performance.

The experiment script treats the human labels as the ground truth and keeps the
raw resume and job-description text separate from derived features.

## Kaggle dataset preparation

Place `resumeJD2_pairs.csv` and `resume_job_description_fit_8000.csv` in
`data/raw/`, then run:

```powershell
python notebooks/prepare_dataset.py
```

This command:

- validates required Kaggle columns and match scores;
- normalizes resume and job-description text with the same Unicode and whitespace
  rules used by the NLP service;
- maps the original Kaggle labels to project labels `0`, `1`, `2`, and `3`;
- maps the additional dataset's `No Fit` to `0`, `Potential Fit` to `2`, and
  `Good Fit` to `3`; `Potential Fit` is provisionally interpreted as partial
  relevance, while label `1` continues to come from the original dataset;
- excludes exact resume/JD pairs that have conflicting labels and removes
  same-label duplicate pairs;
- combines usable rows into `data/processed/resume_job_pairs_all.csv`;
- creates reproducible, stratified train/validation/test splits grouped by
  normalized resume text, preventing the same resume from crossing splits;
- writes `data/dataset_manifest.json`.

The resume-based split may still place the same job description in multiple
splits. The evaluation therefore measures generalization to unseen resumes,
not necessarily unseen job descriptions. Both datasets' source terms and label
definitions should be checked. These datasets are development data; the
independent `data/hand_labelled_pairs.csv` file should still contain 40-50
separately reviewed pairs for final validation and must not be used during model
fitting or threshold selection.

## TF-IDF baseline

Run the corpus-fitted lexical baseline:

```powershell
python notebooks/evaluate_baseline.py
```

This fits one TF-IDF vectorizer using training resumes and job descriptions,
then compares fixed 0.25, 0.50, and 0.75 boundaries with boundaries selected
on the validation split. The held-out synthetic test split is not used to tune
thresholds. Predictions are saved to
`data/baseline_results.csv` and metrics are written to
`docs/baseline_metrics.json`.

## Combined Sentence-BERT classifier

Run the lightweight synthetic-data classifier:

```powershell
python notebooks/train_matcher.py --device cpu
```

The script:

- fits TF-IDF using only training rows;
- encodes resumes and job descriptions with `all-MiniLM-L6-v2`;
- extracts similarity/coverage features;
- adds a flag for whether any job skills were extracted, so missing extraction
  is not mistaken for perfect required-skill coverage;
- standardizes features and selects logistic-regression settings using
  stratified cross-validation on the training split only;
- evaluates the validation and synthetic-test splits;
- saves predictions and metrics;
- exports the classifier and TF-IDF vectorizer to `ml/models/`.

The resulting artifacts are development artifacts. The combined data has
different label sources, and the added dataset contributes no label-1 examples.
The test split holds out resumes, but job descriptions can occur in multiple
splits. Do not treat these metrics as proof of performance on unseen jobs or
real-world hiring decisions. Use a representative independent hand-labelled
set before final evaluation or production use.
