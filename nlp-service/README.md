# Resume Matcher NLP Service

Python service for text similarity, technical-skill extraction and matching,
skill coverage, and evaluation against human-labelled resume/JD pairs. It
provides a FastAPI API and a private Streamlit UI that calls the same matching
services directly. SQL Server access, business logic, and persistence stay in
the ASP.NET Core API.

## Requirements and startup

Python 3.11 or newer is required. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## Streamlit UI

The Streamlit app provides a dashboard for comparing resume and job-description
files, including `.txt` and text-based `.pdf` uploads, match scores, keyword
baseline, skill gaps, and downloadable results. Scanned/image-only PDFs and
password-protected PDFs are not supported. It calls the NLP services
in-process; a separate FastAPI server is not required.

Run it locally from the repository root so file paths match Community Cloud:

```powershell
python -m pip install -r nlp-service/requirements.txt
python -m streamlit run nlp-service/streamlit_app.py
```

To deploy privately with Streamlit Community Cloud, connect this GitHub
repository, select `nlp-service/streamlit_app.py` as the app file, and set the
app's sharing access to **Only specific people can view this app**. Keep the
GitHub repository private if you also want its source code private. Community
Cloud supports one private app per account. Select Python 3.11 in the deploy
dialog; the pinned PyArrow version used by Streamlit does not support Python
3.14. The app uses CPU-only PyTorch to avoid downloading unused CUDA packages.

The app loads the semantic model when the first comparison is submitted. The
corpus-fitted TF-IDF score is shown when its vectorizer and threshold artifacts
are available under `ml/models` or their paths are configured. The vectorizer
artifact is required in the repository for Streamlit Community Cloud to use it.

The semantic model (`sentence-transformers/all-MiniLM-L6-v2`) is loaded once
when the application starts. Its first download requires network access. Set
`NLP_MODEL_CACHE_DIR` to retain the model at a chosen location and
`NLP_DEVICE` to select the inference device (defaults to CPU). If model loading
fails, the service logs the error, remains available for health, TF-IDF, and
skill routes, and responds with HTTP 503 on semantic-dependent routes.

The corpus-fitted TF-IDF baseline is optional. Generate its artifacts by running
`python notebooks/evaluate_baseline.py` from the repository root, then set
`NLP_TFIDF_BASELINE_VECTORIZER_PATH` and
`NLP_TFIDF_BASELINE_THRESHOLDS_PATH` to both generated files. For local
PowerShell use from `nlp-service`:

```powershell
$env:NLP_TFIDF_BASELINE_VECTORIZER_PATH = "..\ml\models\tfidf_baseline_vectorizer.joblib"
$env:NLP_TFIDF_BASELINE_THRESHOLDS_PATH = "..\ml\models\tfidf_baseline_thresholds.json"
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The existing `/nlp/tfidf-score` remains the pair-fitted lexical score for
compatibility. `/nlp/tfidf-baseline` uses the saved training-corpus vectorizer
and validation-selected class thresholds. It returns HTTP 503 if those
artifacts are not configured or could not be loaded.

`GET /health` reports whether the semantic model loaded and its configured
version. The root-level `main.py` is kept as the Uvicorn import target used by
the existing Docker Compose configuration; the application implementation is
in `app/main.py`.

## API

- `GET /health`
- `POST /nlp/extract-skills` — body `{"text":"..."}`; returns unique normalized
  skill names and categories.
- `POST /nlp/tfidf-score` and `POST /nlp/semantic-score` — body
  `{"resume_text":"...","job_description":"..."}`; return a score in `[0,1]`.
- `POST /nlp/tfidf-baseline` — same body; returns a corpus-fitted TF-IDF score,
  predicted ordinal label, validation-selected thresholds, and model version.
- `POST /nlp/skill-coverage` — compares `resume_skills` against `job_skills`,
  each of which has a name and `Required` or `Preferred` importance.
- `POST /nlp/analyze` — complete analysis; when lists are omitted or empty,
  skills are extracted from each text. Automatically extracted job skills are
  treated as Required because importance cannot be inferred reliably; clients
  should send reviewed `job_skills` to express Preferred requirements.
- `POST /nlp/evaluate` — accepts 1–500 labelled pairs with integer labels from
  0 through 3 and returns classification and ordinal-error metrics.

Text input is normalized for Unicode and whitespace without stripping
technical punctuation (for example `C#`, `C++`, `.NET`, or `Node.js`). Empty
text and inputs longer than `NLP_MAX_TEXT_LENGTH` are rejected. Logs include
operation counts but never resume or job-description contents.

The original `POST /similarity` route is retained for compatibility with the
existing ASP.NET Core client. It returns raw cosine as `cosineScore` and the
normalized score as `similarity`.

## Scores and limitations

TF-IDF uses lexical unigram/bigram cosine similarity. Semantic score is
`(Sentence-BERT cosine + 1) / 2`; it is a normalized similarity score, **not a
probability**. The legacy `cosineScore` remains the raw cosine for compatibility.
The corpus-fitted TF-IDF baseline has its own vectorizer fitted on training data.
Its score thresholds were selected on the validation split only; the held-out
test split was not used for threshold selection. These thresholds are specific
to the current development data and must be revalidated against independent
hand-labelled pairs.

The default final ranking score is:

```text
0.0 × TF-IDF + 0.5 × normalized semantic score + 0.5 × weighted skill coverage
```

Weights are configurable with `NLP_TFIDF_WEIGHT`, `NLP_SEMANTIC_WEIGHT`, and
`NLP_SKILL_WEIGHT`; they must be finite, non-negative, and sum to 1. Skill
coverage uses weight 1.0 for each Required skill and 0.5 for each Preferred
skill. Required coverage with no Required skills is 1.0; overall coverage with
no listed skills is 0.0. A missing resume-text mention is only a missing
mention for matching purposes, not evidence that the candidate lacks the skill.
Review automatically extracted skills and priorities before making decisions.

Evaluation maps final scores to labels with fixed boundaries: `<0.25` → 0,
`[0.25, 0.50)` → 1, `[0.50, 0.75)` → 2, and `>=0.75` → 3. This endpoint
does not train or tune the model. Reported metrics measure performance only on
the supplied labelled examples; thresholds need validation against a separate,
representative human-labelled set.

The initial skill lexicon is in `app/data/skills.json`; aliases are normalized
to canonical skill names. The `.NET Core` to `ASP.NET Core` equivalence is only
used when nearby web, ASP.NET, MVC, or Web API context supports that reading.

## Tests

The suite uses a small fake semantic model and does not download the Sentence-
BERT model:

```powershell
pytest
```

Run the API locally and open `http://localhost:8000/docs` for the interactive
OpenAPI UI.
