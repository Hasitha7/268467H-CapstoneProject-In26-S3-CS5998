# Data Directory

This folder contains data used to reproduce the NLP matching experiments.

## Dataset

`resume_job_pairs.csv` is a small, synthetic, human-labelled demonstration dataset.
It contains 16 resume/job-description pairs labelled on a four-level ordinal scale:

- `0`: Not relevant
- `1`: Weak relevance
- `2`: Partial relevance
- `3`: Strong relevance

The data is synthetic and is intended for pipeline demonstration and threshold
validation, not for claiming real-world model performance.

The experiment script treats the human labels as the ground truth and keeps the
raw resume and job-description text separate from derived features.
