import html
import logging
import math
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import streamlit as st

SERVICE_DIR = str(Path(__file__).resolve().parent)
if SERVICE_DIR not in sys.path:
    sys.path.insert(0, SERVICE_DIR)

from app.config import Settings
from app.schemas.requests import AnalysisRequest
from app.schemas.responses import AnalysisResponse
from app.services.factory import NLPServices, build_services

logger = logging.getLogger(__name__)
MAX_TEXT_LENGTH = 200_000


def get_match_label(score: float) -> tuple[str, str]:
    if score < 0.25:
        return "Not relevant", "none"
    if score < 0.5:
        return "Weak match", "weak"
    if score < 0.75:
        return "Partial match", "partial"
    return "Strong match", "strong"


def score_percentage(score: float) -> int:
    return math.floor(score * 100 + 0.5)


def read_text_upload(filename: str, content: bytes, max_length: int) -> str:
    extension = Path(filename).suffix.lower()
    if extension == ".txt":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "This TXT file could not be opened. Save it as UTF-8 and upload it again."
            ) from exc
    elif extension == ".pdf":
        try:
            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted:
                raise ValueError(
                    "This PDF is password-protected. Upload an unlocked PDF instead."
                )
            pages = []
            text_length = 0
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text_length += len(page_text)
                if text_length > max_length:
                    raise ValueError(
                        f"The file exceeds the {max_length:,}-character limit. "
                        "Choose a shorter document."
                    )
                if page_text:
                    pages.append(page_text)
        except PdfReadError as exc:
            raise ValueError(
                "This PDF could not be opened. Check the file or upload another PDF."
            ) from exc
        text = "\n".join(pages)
        if not text.strip():
            raise ValueError(
                "No selectable text was found. Scanned or image-only PDFs aren't "
                "supported; upload a text-based PDF or TXT file."
            )
    else:
        raise ValueError("Please choose a .txt or .pdf file.")

    if len(text) > max_length:
        raise ValueError(
            f"The file exceeds the {max_length:,}-character limit. Choose a shorter document."
        )
    return text


def _resolve_configured_path(value: str, repo_root: Path) -> str:
    path = Path(value)
    if path.is_absolute():
        return value
    for base in (Path.cwd(), repo_root, Path(__file__).resolve().parent):
        candidate = (base / path).resolve()
        if candidate.is_file():
            return str(candidate)
    return value


def _settings_with_baseline_artifacts(
    settings: Settings,
    repo_root: Path | None = None,
) -> Settings:
    root = repo_root or Path(__file__).resolve().parents[1]
    vectorizer_path = settings.tfidf_baseline_vectorizer_path
    thresholds_path = settings.tfidf_baseline_thresholds_path

    if vectorizer_path is None and thresholds_path is None:
        candidate_vectorizer = root / "ml" / "models" / "tfidf_baseline_vectorizer.joblib"
        candidate_thresholds = root / "ml" / "models" / "tfidf_baseline_thresholds.json"
        if candidate_vectorizer.is_file() and candidate_thresholds.is_file():
            vectorizer_path = str(candidate_vectorizer)
            thresholds_path = str(candidate_thresholds)
    elif vectorizer_path and thresholds_path:
        vectorizer_path = _resolve_configured_path(vectorizer_path, root)
        thresholds_path = _resolve_configured_path(thresholds_path, root)

    return replace(
        settings,
        tfidf_baseline_vectorizer_path=vectorizer_path,
        tfidf_baseline_thresholds_path=thresholds_path,
    )


@st.cache_resource(show_spinner=False)
def get_services() -> tuple[NLPServices, str | None, str | None]:
    settings = _settings_with_baseline_artifacts(Settings())
    settings.validate()
    services = build_services(settings)

    semantic_error = None
    try:
        services.semantic.load_model()
    except Exception as exc:
        logger.exception("Failed to load the semantic model for the Streamlit app.")
        semantic_error = str(exc) or "The semantic model could not be loaded."

    baseline_error = None
    if settings.tfidf_baseline_vectorizer_path:
        try:
            services.tfidf_baseline.load()
        except (OSError, ValueError, TypeError, ImportError, EOFError) as exc:
            logger.exception("Failed to load configured TF-IDF baseline artifacts.")
            baseline_error = str(exc) or "The trained TF-IDF baseline could not be loaded."
    else:
        baseline_error = "The trained TF-IDF baseline is not configured."

    return services, semantic_error, baseline_error


def _clear_form() -> None:
    st.session_state.form_revision += 1
    st.session_state.comparison_result = None
    st.session_state.comparison_error = None
    st.session_state.comparison_notice = None


def _load_upload(
    upload_key: str,
    text_key: str,
    error_key: str,
    max_length: int,
) -> None:
    uploaded_file = st.session_state.get(upload_key)
    if uploaded_file is None:
        st.session_state[text_key] = ""
        st.session_state[error_key] = None
        return
    try:
        text = read_text_upload(
            uploaded_file.name,
            uploaded_file.getvalue(),
            max_length,
        )
    except ValueError as exc:
        st.session_state[text_key] = ""
        st.session_state[error_key] = str(exc)
        return
    st.session_state[text_key] = text
    st.session_state[error_key] = None


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(error["msg"] for error in exc.errors(include_input=False))


def _run_comparison(resume_text: str, job_description: str, max_length: int) -> None:
    st.session_state.comparison_result = None
    st.session_state.comparison_error = None
    st.session_state.comparison_notice = None

    if not resume_text.strip() or not job_description.strip():
        st.session_state.comparison_error = (
            "Upload both a resume and a job description to continue."
        )
        return
    if len(resume_text) > max_length or len(job_description) > max_length:
        st.session_state.comparison_error = (
            f"Each document must be no longer than {max_length:,} characters."
        )
        return

    try:
        request = AnalysisRequest(
            resume_text=resume_text,
            job_description=job_description,
        )
    except ValidationError as exc:
        st.session_state.comparison_error = _validation_message(exc)
        return

    with st.spinner("Analyzing your resume and job description...", show_time=True):
        services, semantic_load_error, baseline_load_error = get_services()
        analysis: dict[str, Any] | None = None
        baseline: dict[str, float] | None = None
        analysis_error = semantic_load_error
        baseline_error = baseline_load_error

        if services.semantic.is_loaded:
            try:
                analysis = AnalysisResponse(
                    **services.matcher.analyze(request)
                ).model_dump()
            except Exception as exc:
                logger.exception("Document analysis failed.")
                analysis_error = str(exc) or "Semantic analysis failed."

        if services.tfidf_baseline.is_loaded:
            try:
                baseline = {
                    "score": services.tfidf_baseline.score(
                        request.resume_text,
                        request.job_description,
                    )
                }
            except Exception as exc:
                logger.exception("Trained TF-IDF baseline scoring failed.")
                baseline_error = str(exc) or "Keyword-overlap scoring failed."

    if analysis is None and baseline is None:
        details = analysis_error or baseline_error or "No scoring service is available."
        st.session_state.comparison_error = (
            "Could not complete the comparison. " + details
        )
        return

    st.session_state.comparison_result = {
        "analysis": analysis,
        "baseline": baseline,
    }
    if analysis is None or baseline is None:
        st.session_state.comparison_notice = (
            "Some parts of the comparison are unavailable, so these results may be incomplete."
        )
        unavailable = []
        if analysis is None and analysis_error:
            unavailable.append(f"Semantic analysis: {analysis_error}")
        if baseline is None and baseline_error:
            unavailable.append(f"Keyword overlap: {baseline_error}")
        if unavailable:
            st.session_state.comparison_notice += " " + " ".join(unavailable)


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ink: #10243a;
          --muted: #60738a;
          --line: #dce8ee;
          --green: #07875f;
          --green-dark: #005b48;
          --mint: #e7f7f2;
          --surface: #ffffff;
        }
        [data-testid="stAppViewContainer"] {
          background:
            radial-gradient(ellipse at 76% 0%, rgba(213, 244, 236, 0.72), transparent 35rem),
            #f3f7fb;
          color: var(--ink);
        }
        [data-testid="stHeader"] { background: transparent; }
        section[data-testid="stSidebar"] {
          width: 12rem !important;
          min-width: 12rem !important;
          max-width: 12rem !important;
          background: linear-gradient(180deg, #003c36 0%, #004b40 68%, #00674f 100%);
          border-right: 1px solid rgba(255,255,255,0.12);
        }
        section[data-testid="stSidebar"] > div:first-child { background: transparent; }
        section[data-testid="stSidebar"] .block-container {
          padding: 1.5rem 1rem 1.25rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
          border-color: var(--line);
          border-radius: 15px;
          background: var(--surface);
          box-shadow: 0 8px 26px rgba(25, 55, 75, 0.055);
        }
        .block-container {
          max-width: 1650px;
          padding-top: 0.9rem;
          padding-bottom: 0.65rem;
        }
        @media (min-width: 701px) {
          [data-testid="stColumn"]:has(.st-key-upload_actions),
          [data-testid="stColumn"]:has(.analysis-card-header) {
            min-height: 330px;
          }
          [data-testid="stColumn"]:has(.skill-status),
          [data-testid="stColumn"]:has(.suggestion-list),
          [data-testid="stColumn"]:has(.empty-panel) {
            min-height: 184px;
          }
        }
        [data-testid="stMain"] .block-container [data-testid="stVerticalBlock"] {
          gap: 0.55rem;
        }
        .sidebar-brand { margin: 0.2rem 0 1.15rem; color: white; }
        .sidebar-logo {
          width: 48px;
          height: 48px;
          margin: 0 0 0.65rem;
        }
        .sidebar-logo svg { display: block; width: 100%; height: 100%; }
        .sidebar-brand h2 {
          margin: 0;
          color: #ffffff;
          font-size: 1.1rem;
          font-weight: 800;
        }
        .sidebar-brand h2 span { color: #36d4a0; }
        .sidebar-brand p {
          margin: 0.5rem 0 0;
          color: rgba(235, 250, 245, 0.76);
          font-size: 0.78rem;
          line-height: 1.45;
        }
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
          color: #e7f5f0;
          background: transparent;
          border-color: transparent;
        }
        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
          color: #ffffff;
          background: rgba(67, 174, 143, 0.36);
          border-color: rgba(128, 226, 196, 0.18);
        }
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
          justify-content: flex-start;
          min-height: 2.55rem;
          text-align: left;
        }
        [data-testid="stColumn"]:has(.st-key-upload_actions) > [data-testid="stVerticalBlock"] {
          height: 100%;
        }
        [data-testid="stColumn"]:has(.st-key-upload_actions) [data-testid="stLayoutWrapper"]:has(.st-key-upload_actions) {
          margin-top: auto;
        }
        .sidebar-footer {
          margin-top: 2rem;
          padding-top: 0.9rem;
          border-top: 1px solid rgba(255,255,255,0.16);
          color: rgba(235, 250, 245, 0.75);
          font-size: 0.7rem;
          text-align: center;
        }
        .page-heading { margin: 0 0 0.3rem; }
        .page-heading h1 {
          margin: 0;
          color: var(--ink);
          font-size: clamp(1.4rem, 2.1vw, 1.85rem);
          font-weight: 800;
          letter-spacing: -0.04em;
          line-height: 1.05;
        }
        .page-heading p {
          margin: 0.1rem 0 0.25rem;
          color: var(--muted);
          font-size: 0.75rem;
        }
        .heading-accent {
          width: 50px;
          height: 3px;
          border-radius: 3px;
          background: linear-gradient(90deg, #07875f, #56c8a1);
        }
        .panel-heading {
          display: flex;
          align-items: center;
          gap: 0.65rem;
          margin: 0 0 0.85rem;
        }
        .panel-icon {
          display: grid;
          width: 36px;
          height: 36px;
          place-items: center;
          border-radius: 10px;
          color: #ffffff;
          background: linear-gradient(145deg, #0da979, #087252);
          font-size: 1rem;
        }
        .panel-heading h2 {
          margin: 0;
          color: var(--ink);
          font-size: 1.05rem;
          font-weight: 750;
        }
        .panel-heading p {
          margin: 0.08rem 0 0;
          color: var(--muted);
          font-size: 0.72rem;
        }
        .upload-heading {
          display: flex;
          min-height: 44px;
          align-items: center;
          gap: 0.5rem;
          margin: 0;
        }
        .upload-heading-icon { color: var(--green); font-size: 1.15rem; }
        .upload-heading h3 { margin: 0; color: var(--ink); font-size: 0.82rem; }
        .upload-heading p {
          margin: 0.08rem 0 0;
          color: var(--muted);
          font-size: 0.64rem;
          line-height: 1.25;
        }
        [data-testid="stElementContainer"]:has(.upload-heading) [data-testid="stMarkdownContainer"],
        [data-testid="stElementContainer"]:has(.section-heading) [data-testid="stMarkdownContainer"],
        [data-testid="stElementContainer"]:has(.panel-heading) [data-testid="stMarkdownContainer"] {
          margin-bottom: 0 !important;
        }
        [data-testid="stFileUploader"] section {
          height: 130px !important;
          min-height: 130px !important;
          padding: 0.25rem 0.4rem;
          border: 1px dashed #a8d7ca;
          border-radius: 11px;
          background: linear-gradient(145deg, #f8fcfb, #eff9f6);
        }
        [data-testid="stFileUploader"] section button {
          border-color: #bed6d1;
          border-radius: 8px;
          color: #17473d;
          background: #ffffff;
        }
        .form-hint {
          margin: 0 !important;
          color: var(--muted);
          font-size: 0.65rem;
          line-height: 1.3;
        }
        [data-testid="stElementContainer"]:has(.form-hint) { min-height: 26px; }
        .analysis-card-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          margin: -1rem -1rem 0.9rem;
          padding: 0.72rem 0.9rem;
          border-radius: 14px 14px 0 0;
          color: white;
          background: linear-gradient(100deg, #078b66, #006b51);
          font-size: 1rem;
          font-weight: 750;
        }
        .analysis-header-title { display: flex; align-items: center; gap: 0.55rem; }
        .match-label {
          display: inline-block;
          padding: 0.35rem 0.6rem;
          border-radius: 999px;
          color: #90530a;
          background: #fff1c9;
          font-size: 0.68rem;
          font-weight: 750;
          white-space: nowrap;
        }
        .match-none { color: #53677b; background: #e8eef3; }
        .match-weak { color: #96530b; background: #ffedce; }
        .match-partial { color: #8b5a08; background: #fff1c9; }
        .match-strong { color: #087451; background: #d9f4e9; }
        .compatibility-hero {
          display: flex;
          min-height: 100px;
          align-items: center;
          gap: 1rem;
          margin: 0.1rem 0 0.8rem;
          padding: 0.45rem 0.8rem;
          border-radius: 12px;
          background: linear-gradient(110deg, #f8fbfd, #ffffff);
        }
        .compatibility-ring {
          position: relative;
          display: grid;
          width: 96px;
          height: 96px;
          flex: 0 0 96px;
          place-items: center;
        }
        .compatibility-ring svg { position: absolute; inset: 0; width: 100%; height: 100%; transform: rotate(-90deg); }
        .compatibility-ring circle { fill: none; stroke-width: 8; }
        .compatibility-ring .ring-track { stroke: #dbe5ed; }
        .compatibility-ring .ring-score {
          stroke: #07936d;
          stroke-linecap: round;
          transition: stroke-dashoffset 0.7s ease;
        }
        .compatibility-value { color: var(--ink); font-size: 1.65rem; font-weight: 800; }
        .compatibility-value span { font-size: 0.95rem; }
        .compatibility-copy {
          padding-left: 1rem;
          border-left: 1px solid #dce7ed;
        }
        .compatibility-copy h3 { margin: 0; color: var(--ink); font-size: 1.15rem; }
        .compatibility-copy p { margin: 0.3rem 0 0; color: var(--muted); font-size: 0.76rem; }
        .metric-card {
          box-sizing: border-box;
          width: 100%;
          height: 96px;
          min-height: 96px;
          margin: 0 0 0.55rem;
          padding: 0.52rem 0.62rem;
          border: 1px solid var(--line);
          border-radius: 11px;
          background: linear-gradient(145deg, #ffffff, #f8fbfd);
          overflow: hidden;
        }
        .metric-title {
          display: flex;
          align-items: center;
          gap: 0.4rem;
          margin: 0;
          color: #24394e;
          font-size: 0.67rem;
          font-weight: 750;
          text-transform: uppercase;
        }
        .metric-icon { color: var(--green); font-size: 0.95rem; }
        .metric-value { margin: 0.17rem 0 0; color: var(--ink); font-size: 1.12rem; font-weight: 800; }
        .metric-track {
          height: 5px;
          overflow: hidden;
          margin-top: 0.4rem;
          border-radius: 99px;
          background: #e1e9ed;
        }
        .metric-track span {
          display: block;
          height: 100%;
          border-radius: inherit;
          background: linear-gradient(90deg, #13aa7b, #057452);
        }
        .metric-caption { margin: 0.22rem 0 0; color: #53677b; font-size: 0.6rem; line-height: 1.3; }
        .disclaimer {
          margin: 0.15rem 0 0;
          padding: 0.58rem 0.68rem;
          border-radius: 9px;
          color: #315a50;
          background: linear-gradient(100deg, #e6f8f2, #f0fbf8);
          font-size: 0.66rem;
          line-height: 1.4;
        }
        .section-heading {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto auto;
          align-items: center;
          gap: 0.7rem;
          margin: 0 0 0.7rem;
        }
        .section-heading .panel-heading { min-width: 0; margin-bottom: 0; }
        .section-heading h3 { margin: 0; color: var(--ink); font-size: 1rem; }
        .section-heading p { margin: 0.16rem 0 0; color: var(--muted); font-size: 0.7rem; }
        .section-meta { color: #52677b; font-size: 0.68rem; white-space: nowrap; }
        .skill-status {
          padding: 0.3rem 0.5rem;
          border-radius: 999px;
          font-size: 0.62rem;
          font-weight: 750;
          white-space: nowrap;
        }
        .skill-status.attention { color: #99560b; background: #fff1d2; }
        .skill-status.on-track { color: #087451; background: #d9f4e9; }
        .skill-group {
          min-height: 78px;
          margin-bottom: 0.25rem;
          padding: 0.5rem;
          border: 1px solid #e4edf1;
          border-radius: 10px;
          background: #f8fbfd;
        }
        .skill-group h4 { margin: 0 0 0.45rem; color: #24394e; font-size: 0.7rem; }
        .skill-matched { background: #f0faf6; }
        .skill-missing { background: #fff5f3; }
        .skill-preferred { background: #f5f7fb; }
        .skill-chip {
          display: inline-block;
          margin: 0 0.2rem 0.25rem 0;
          padding: 0.26rem 0.43rem;
          border: 1px solid #dbe8e2;
          border-radius: 7px;
          color: #245347;
          background: #ffffff;
          font-size: 0.63rem;
          overflow-wrap: anywhere;
        }
        .skill-missing .skill-chip { border-color: #f1c7c0; color: #a63e39; }
        .skill-preferred .skill-chip { border-color: #dfe4ee; color: #5a6780; }
        .empty-skills { margin: 0; color: var(--muted); font-size: 0.66rem; }
        .skill-note {
          margin: 0.35rem 0 0;
          padding: 0.5rem 0.6rem;
          border-radius: 8px;
          color: #365679;
          background: #eef5ff;
          font-size: 0.63rem;
          line-height: 1.4;
        }
        .suggestion-list { margin: 0; padding: 0; list-style: none; }
        .suggestion-list li {
          display: flex;
          gap: 0.4rem;
          align-items: flex-start;
          margin: 0.35rem 0;
          color: #263d52;
          font-size: 0.68rem;
          line-height: 1.3;
        }
        .suggestion-check { color: #07875f; font-weight: 800; }
        .empty-panel {
          padding: 1.2rem 0.5rem;
          color: var(--muted);
          font-size: 0.76rem;
          line-height: 1.5;
        }
        .empty-analysis {
          padding: 2rem 0.5rem;
          color: var(--muted);
          text-align: center;
        }
        .empty-analysis-icon { color: #0a9a70; font-size: 1.8rem; }
        .empty-analysis h3 { margin: 0.35rem 0; color: var(--ink); font-size: 1rem; }
        .empty-analysis p { margin: 0; font-size: 0.72rem; line-height: 1.45; }
        .info-card {
          height: 100%;
          padding: 1rem;
          border: 1px solid var(--line);
          border-radius: 14px;
          background: #ffffff;
          box-shadow: 0 8px 26px rgba(25, 55, 75, 0.05);
        }
        .info-card h3 { margin: 0.4rem 0; color: var(--ink); font-size: 1rem; }
        .info-card p { margin: 0; color: var(--muted); font-size: 0.8rem; line-height: 1.5; }
        .info-icon { color: var(--green); font-size: 1.4rem; }
        [data-testid="stBaseButton-primary"] {
          border-color: #07875f;
          color: #ffffff;
          background: linear-gradient(95deg, #079a6b, #057c5b);
        }
        [data-testid="stDownloadButton"] button {
          border-color: #09875f;
          border-radius: 999px;
          color: #087451;
          background: #ffffff;
        }
        @media (max-width: 700px) {
          .block-container { padding: 0.8rem 1rem 1.5rem; }
          .compatibility-hero { justify-content: center; }
          .compatibility-ring { width: 92px; height: 92px; flex-basis: 92px; }
          .compatibility-value { font-size: 1.5rem; }
          .analysis-card-header { font-size: 0.9rem; }
        }
        @media (min-width: 701px) and (max-height: 760px) {
          .block-container { padding-top: 0.45rem; padding-bottom: 0.35rem; }
          [data-testid="stMain"] .block-container [data-testid="stVerticalBlock"] { gap: 0.35rem; }
          [data-testid="stColumn"]:has(.st-key-upload_actions) > [data-testid="stVerticalBlock"] {
            height: 100% !important;
          }
          [data-testid="stColumn"]:has(.st-key-upload_actions) [data-testid="stLayoutWrapper"]:has(.st-key-upload_actions) {
            margin-top: auto !important;
          }
          .page-heading { margin-bottom: 0.1rem; }
          .page-heading h1 { font-size: 1.45rem; }
          .page-heading p { margin: 0.05rem 0 0.15rem; font-size: 0.68rem; }
          .heading-accent { height: 2px; }
          [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
            position: relative;
            height: 56px !important;
            min-height: 56px !important;
            padding: 0.2rem 0.35rem;
          }
          [data-testid="stFileUploaderDropzoneInstructions"] {
            height: auto !important;
            min-height: 0 !important;
            padding-right: 5.4rem;
          }
          [data-testid="stFileUploaderDropzoneInstructions"] > div {
            align-items: flex-start;
          }
          [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
            font-size: 0.62rem;
            line-height: 1.2;
            overflow-wrap: anywhere;
          }
          [data-testid="stFileUploaderDropzoneInstructions"] > div > span:nth-child(2) { display: none; }
          [data-testid="stFileUploaderDropzone"] button {
            position: absolute;
            top: 50%;
            right: 0.35rem;
            min-height: 1.8rem;
            padding: 0.3rem 0.45rem;
            font-size: 0.62rem;
            transform: translateY(-50%);
          }
          [data-testid="stFileUploaderDropzone"] + div { padding-top: 0.25rem !important; }
          [data-testid="stFileUploaderFile"] { margin-bottom: 0 !important; }
          [data-testid="stFileUploaderFile"] > div:first-child {
            width: 28px;
            height: 28px;
            padding: 2px !important;
          }
          [data-testid="stFileUploaderFile"] > div:first-child svg {
            width: 22px;
            height: 22px;
          }
          [data-testid="stFileUploaderFileData"] { padding-left: 0.45rem !important; }
          [data-testid="stFileUploaderFileName"] {
            margin-bottom: 0 !important;
            font-size: 0.64rem;
            line-height: 1.15;
          }
          [data-testid="stFileUploaderFile"] small {
            font-size: 0.58rem;
            line-height: 1.1;
          }
          [data-testid="stFileUploaderDeleteBtn"],
          [data-testid="stFileUploaderDeleteBtn"] button { height: 28px !important; }
          .form-hint { margin-bottom: 0.2rem !important; }
          .compatibility-hero { min-height: 82px; margin-bottom: 0.35rem; }
          .compatibility-ring { width: 78px; height: 78px; flex-basis: 78px; }
          .compatibility-value { font-size: 1.35rem; }
          .compatibility-copy h3 { font-size: 0.95rem; }
          .metric-card { height: 82px; min-height: 82px; margin: 0; padding: 0.4rem 0.5rem; }
          .metric-value { font-size: 0.95rem; }
          .metric-track { margin-top: 0.25rem; }
          .metric-caption { margin-top: 0.15rem; }
          .disclaimer { padding: 0.4rem 0.5rem; font-size: 0.58rem; }
          .section-heading { margin-bottom: 0.35rem; }
          .empty-panel { padding: 0.55rem 0.45rem; font-size: 0.66rem; line-height: 1.35; }
          .skill-group { min-height: 58px; padding: 0.38rem; }
          .skill-group h4 { margin-bottom: 0.25rem; font-size: 0.62rem; }
          .skill-chip { padding: 0.18rem 0.3rem; font-size: 0.56rem; }
          .skill-note { margin-top: 0.15rem; padding: 0.35rem 0.45rem; font-size: 0.55rem; }
          .panel-heading { gap: 0.4rem; margin-bottom: 0.4rem; }
          .panel-icon { width: 28px; height: 28px; font-size: 0.82rem; }
          .panel-heading h2 { font-size: 0.87rem; }
          .panel-heading p { font-size: 0.58rem; }
          .suggestion-list li { margin: 0.2rem 0; font-size: 0.59rem; }
          [data-testid="stBaseButton-primary"] { min-height: 2.3rem; }
          .sidebar-footer { margin-top: 1.25rem; padding-top: 0.6rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_card(
    title: str,
    score: float,
    caption: str,
    icon: str,
) -> None:
    percentage = score_percentage(score)
    st.markdown(
        f"""
        <div class="metric-card">
          <p class="metric-title"><span class="metric-icon">{html.escape(icon)}</span>{html.escape(title)}</p>
          <p class="metric-value">{percentage}%</p>
          <div class="metric-track"><span style="width: {percentage}%"></span></div>
          <p class="metric-caption">{html.escape(caption)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_skill_group(title: str, skills: list[str], empty_message: str, style: str) -> None:
    if skills:
        skill_content = "".join(
            f'<span class="skill-chip">{html.escape(skill)}</span>'
            for skill in skills
        )
    else:
        skill_content = f'<p class="empty-skills">{html.escape(empty_message)}</p>'
    st.markdown(
        f"""
        <div class="skill-group skill-{style}">
          <h4>{html.escape(title)}</h4>
          {skill_content}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_analysis_panel() -> None:
    result = st.session_state.get("comparison_result")
    analysis = result["analysis"] if result else None
    baseline = result["baseline"] if result else None
    score = analysis["final_score"] if analysis else None
    label, label_style = get_match_label(score) if score is not None else ("Ready", "none")
    status = (
        f'<span class="match-label match-{label_style}">{html.escape(label)}</span>'
        if score is not None
        else '<span class="match-label">Awaiting analysis</span>'
    )

    with st.container(border=False):
        st.markdown(
            f"""
            <div class="analysis-card-header">
              <span class="analysis-header-title"><span>📊</span>Analysis Results</span>
              {status}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.session_state.get("comparison_error"):
            st.error(st.session_state.comparison_error)
        if st.session_state.get("comparison_notice"):
            st.warning(st.session_state.comparison_notice)

        if not result:
            st.markdown(
                """
                <div class="empty-analysis">
                  <div class="empty-analysis-icon">📊</div>
                  <h3>Your analysis will appear here</h3>
                  <p>Upload a resume and job description, then choose Analyze Compatibility.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        if analysis:
            percentage = score_percentage(analysis["final_score"])
            circumference = 2 * math.pi * 48
            offset = circumference * (1 - analysis["final_score"])
            hero_score, hero_copy = st.columns([1, 1.75], vertical_alignment="center")
            with hero_score:
                st.markdown(
                    f"""
                    <div class="compatibility-ring">
                      <svg viewBox="0 0 112 112" aria-hidden="true">
                        <circle class="ring-track" cx="56" cy="56" r="48"></circle>
                        <circle class="ring-score" cx="56" cy="56" r="48"
                          style="stroke-dasharray:{circumference:.2f};stroke-dashoffset:{offset:.2f}"></circle>
                      </svg>
                      <div class="compatibility-value">{percentage}<span>%</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with hero_copy:
                st.markdown(
                    """
                    <div class="compatibility-copy">
                      <h3>Overall Compatibility</h3>
                      <p>Resume and job description similarity</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            keyword_score = (
                baseline["score"] if baseline else analysis["tfidf_score"]
            )
            keyword_caption = (
                "Corpus-based keyword overlap."
                if baseline
                else "Pairwise term overlap."
            )
            st.markdown(
                "<div style='height: 30px;'></div>",
                unsafe_allow_html=True,
            )
            metrics = [
                (
                    "Job skills found",
                    analysis["skill_coverage_score"],
                    "Share of detected job skills also in the resume.",
                    "💼",
                ),
                (
                    "Meaning match",
                    analysis["semantic_score"],
                    "Recognizes related phrases, not just exact words.",
                    "◎",
                ),
                (
                    "Keyword overlap",
                    keyword_score,
                    keyword_caption,
                    "🔑",
                ),
                (
                    "Skill coverage",
                    analysis["required_skill_coverage_score"],
                    "Required skills identified.",
                    "🧩",
                ),
            ]

            # First row - 2 metric cards
            metric_columns = st.columns(2, gap="small")

            for index in range(2):
                with metric_columns[index]:
                    _render_metric_card(*metrics[index])

            # Space between the two rows
            st.markdown(
                "<div style='height: 20px;'></div>",
                unsafe_allow_html=True,
            )

            # Second row - 2 metric cards
            metric_columns = st.columns(2, gap="small")

            for index in range(2, 4):
                with metric_columns[index - 2]:
                    _render_metric_card(*metrics[index])

        elif baseline:
            _render_metric_card(
                "Keyword overlap",
                baseline["score"],
                "Corpus-based keyword overlap. Full compatibility is unavailable.",
                "🔑",
            )

        else:
            st.info("No scoring result is available for these documents.")


def _render_skill_gap_panel(analysis: dict[str, Any] | None) -> None:
    with st.container(border=False):
        matched = analysis["matched_skills"] if analysis else []
        missing_required = analysis["missing_required_skills"] if analysis else []
        status = "Needs attention" if missing_required else "On track"
        status_class = "attention" if missing_required else "on-track"
        st.markdown(
            f"""
            <div class="section-heading">
              <div class="panel-heading">
                <span class="panel-icon">🧩</span>
                <div><h2>Skill Gap Analysis</h2><p>Matched skills and possible gaps</p></div>
              </div>
              <span class="section-meta">{len(matched)} matched · {len(missing_required)} missing</span>
              <span class="skill-status {status_class}">{status}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not analysis:
            st.markdown(
                '<p class="empty-panel">Analyze your documents to see shared skills and potential gaps.</p>',
                unsafe_allow_html=True,
            )
            return

        skill_columns = st.columns(3, gap="small")
        with skill_columns[0]:
            _render_skill_group(
                "Found in both",
                matched,
                "No shared skills identified.",
                "matched",
            )
        with skill_columns[1]:
            _render_skill_group(
                "Required, not found",
                missing_required,
                "No required-skill gaps found.",
                "missing",
            )
        with skill_columns[2]:
            _render_skill_group(
                "Preferred, not found",
                analysis["missing_preferred_skills"],
                "No preferred-skill gaps found.",
                "preferred",
            )



def _improvement_suggestions(analysis: dict[str, Any]) -> list[str]:
    suggestions = []
    for skill in analysis["missing_required_skills"][:2]:
        suggestions.append(
            f"If you have experience with {skill}, add a relevant project or work example."
        )
    for skill in analysis["missing_preferred_skills"][:1]:
        suggestions.append(
            f"Consider highlighting relevant experience with {skill}, if applicable."
        )
    if analysis["matched_skills"]:
        skill = analysis["matched_skills"][0]
        suggestions.append(
            f"Add measurable outcomes to a bullet that demonstrates your {skill} experience."
        )
    if not suggestions:
        suggestions.append(
            "Tailor your summary to the role and use its terminology where it accurately reflects your experience."
        )
    return suggestions[:4]


def _build_report(result: dict[str, Any]) -> str:
    lines = ["ResumeMatch Analysis Report", "==========================="]
    analysis = result.get("analysis")
    baseline = result.get("baseline")
    if analysis:
        lines.extend(
            [
                f"Overall compatibility: {score_percentage(analysis['final_score'])}%",
                f"Job skills found: {score_percentage(analysis['skill_coverage_score'])}%",
                f"Meaning match: {score_percentage(analysis['semantic_score'])}%",
                f"Required skill coverage: {score_percentage(analysis['required_skill_coverage_score'])}%",
                f"Matched skills: {', '.join(analysis['matched_skills']) or 'None detected'}",
                f"Required skills not found: {', '.join(analysis['missing_required_skills']) or 'None detected'}",
                f"Preferred skills not found: {', '.join(analysis['missing_preferred_skills']) or 'None detected'}",
            ]
        )
    if baseline:
        lines.append(f"Keyword overlap: {score_percentage(baseline['score'])}%")
    lines.extend(
        [
            "",
            "Scores are guides, not probabilities or hiring decisions.",
            '"Not found" means a skill was not identified in the resume text.',
        ]
    )
    return "\n".join(lines)


def _render_suggestion_panel(result: dict[str, Any] | None) -> None:
    analysis = result["analysis"] if result else None
    with st.container(border=False):
        st.markdown(
            """
            <div class="panel-heading">
              <span class="panel-icon">✨</span>
              <div><h2>AI Improvement Suggestions</h2><p>Practical ideas based on this analysis</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not result or not analysis:
            st.markdown(
                '<p class="empty-panel">Suggestions will appear after a successful analysis.</p>',
                unsafe_allow_html=True,
            )
            return

        suggestions = "".join(
            f'<li><span class="suggestion-check">✓</span><span>{html.escape(item)}</span></li>'
            for item in _improvement_suggestions(analysis)
        )
        st.markdown(
            f'<ul class="suggestion-list">{suggestions}</ul>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Report",
            data=_build_report(result),
            file_name="resumematch-analysis.txt",
            mime="text/plain",
            use_container_width=True,
        )


def _render_page_heading(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-heading">
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
          <div class="heading-accent"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_info_page(page: str) -> None:
    if page == "How It Works":
        _render_page_heading(
            "How It Works",
            "A simple way to compare your resume with a role's requirements.",
        )
        steps = [
            (
                "01",
                "Upload both documents",
                "Choose a resume and a job description in PDF or TXT format.",
            ),
            (
                "02",
                "Analyze compatibility",
                "The NLP service compares meaning, keywords, and extracted skills.",
            ),
            (
                "03",
                "Review the results",
                "Use the scores and skill gaps as guidance when tailoring your resume.",
            ),
        ]
        columns = st.columns(3, gap="medium")
        for column, (number, title, description) in zip(columns, steps):
            with column:
                st.markdown(
                    f"""
                    <div class="info-card">
                      <span class="info-icon">{number}</span>
                      <h3>{html.escape(title)}</h3>
                      <p>{html.escape(description)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        _render_page_heading(
            "About ResumeMatch",
            "Resume and job-description matching with transparent, practical feedback.",
        )
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown(
                """
                <div class="info-card">
                  <span class="info-icon">◎</span>
                  <h3>What it measures</h3>
                  <p>ResumeMatch combines semantic similarity and skill coverage, with keyword overlap as an additional signal when available. It is an assistive tool, not a hiring decision or a prediction of success.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                """
                <div class="info-card">
                  <span class="info-icon">ⓘ</span>
                  <h3>Document support</h3>
                  <p>Upload TXT files or text-based PDFs. Scanned/image-only PDFs and password-protected PDFs cannot be read. "Not found" skills may still be part of your experience.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _set_active_page(page: str) -> None:
    st.session_state.active_page = page


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-logo">
                <svg viewBox="0 0 52 52" role="img" aria-label="ResumeMatch logo">
                  <path d="M11 5h22l9 9v32H11z" fill="none" stroke="#E8FFF7" stroke-width="2.5" stroke-linejoin="round"/>
                  <path d="M33 5v10h9M17 22h15M17 28h12" fill="none" stroke="#E8FFF7" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
                  <circle cx="33" cy="34" r="8" fill="#003C36" stroke="#37D4A0" stroke-width="3"/>
                  <path d="m39 40 5 5" fill="none" stroke="#37D4A0" stroke-width="3" stroke-linecap="round"/>
                </svg>
              </div>
              <h2>Resume<span>Match</span></h2>
              <p>Smarter Hiring.<br>Better Matching.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        active_page = st.session_state.get("active_page", "Home")
        pages = [("Home", "home"), ("How It Works", "help"), ("About", "info")]
        for page, icon in pages:
            st.button(
                page,
                key=f"navigate_{page.lower().replace(' ', '_')}",
                icon=f":material/{icon}:",
                type="primary" if active_page == page else "secondary",
                on_click=_set_active_page,
                args=(page,),
                use_container_width=True,
            )
        st.markdown(
            """
            <div class="sidebar-footer">
              <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
                <rect x="7" y="7" width="26" height="26" rx="7" fill="none" stroke="#34D5A1" stroke-width="1.8"/>
                <path d="M3 14h4m-4 6h4m-4 6h4m26-12h4m-4 6h4m-4 6h4M14 3v4m6-4v4m6-4v4m-12 26v4m6-4v4m6-4v4" stroke="#34D5A1" stroke-width="1.6" stroke-linecap="round"/>
                <text x="20" y="24" fill="#C9FFF0" font-size="9" font-family="sans-serif" font-weight="700" text-anchor="middle">AI</text>
              </svg>
              <strong>Powered by AI</strong><br>
              Analyze. Compare. Improve.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return st.session_state.get("active_page", "Home")


def _render_home(max_length: int) -> None:
    _render_page_heading(
        "Resume & Job Analysis",
        "Compare your resume against a job description and discover your skill gaps.",
    )
    revision = st.session_state.form_revision
    resume_key = f"resume_text_{revision}"
    job_key = f"job_text_{revision}"
    resume_upload_key = f"resume_upload_{revision}"
    job_upload_key = f"job_upload_{revision}"
    resume_error_key = f"resume_upload_error_{revision}"
    job_error_key = f"job_upload_error_{revision}"
    upload_column, analysis_column = st.columns(
        [1, 1.04],
        gap="small",
        border=True,
    )
    with upload_column, st.container(border=False):
        resume_column, job_column = st.columns(2, gap="small")
        with resume_column:
            st.markdown(
                """
                <div class="upload-heading">
                  <span class="upload-heading-icon">📄</span>
                  <div><h3>Your Resume</h3><p>Upload PDF or TXT</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.file_uploader(
                "Upload resume PDF or TXT",
                type=["pdf", "txt"],
                key=resume_upload_key,
                on_change=_load_upload,
                args=(
                    resume_upload_key,
                    resume_key,
                    resume_error_key,
                    max_length,
                ),
                label_visibility="collapsed",
            )
            if st.session_state.get(resume_error_key):
                st.error(st.session_state[resume_error_key])
        with job_column:
            st.markdown(
                """
                <div class="upload-heading">
                  <span class="upload-heading-icon">💼</span>
                  <div><h3>Job Description</h3><p>Upload job requirements</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.file_uploader(
                "Upload job description PDF or TXT",
                type=["pdf", "txt"],
                key=job_upload_key,
                on_change=_load_upload,
                args=(
                    job_upload_key,
                    job_key,
                    job_error_key,
                    max_length,
                ),
                label_visibility="collapsed",
            )
            if st.session_state.get(job_error_key):
                st.error(st.session_state[job_error_key])

        st.markdown(
            f'<p class="form-hint">Text-based PDFs · Max {max_length:,} characters</p>',
            unsafe_allow_html=True,
        )
        with st.container(key="upload_actions"):
            analyze_col, clear_col = st.columns(
                [2, 1],
                gap="small",
                vertical_alignment="center",
            )

            with analyze_col:
                if st.button(
                    "Analyze Compatibility",
                    type="primary",
                    use_container_width=True,
                ):
                    _run_comparison(
                        st.session_state.get(resume_key, ""),
                        st.session_state.get(job_key, ""),
                        max_length,
                    )

            with clear_col:
                st.button(
                    "Clear",
                    on_click=_clear_form,
                    use_container_width=True,
                )

    result = st.session_state.get("comparison_result")
    with analysis_column:
        _render_analysis_panel()

    lower_left, lower_right = st.columns(
        [1, 1.04],
        gap="small",
        border=True,
    )
    analysis = result["analysis"] if result else None
    with lower_left:
        _render_skill_gap_panel(analysis)
    with lower_right:
        _render_suggestion_panel(result)


def main() -> None:
    st.set_page_config(
        page_title="ResumeMatch",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_styles()

    settings = Settings()
    settings.validate()
    max_length = min(settings.max_text_length, MAX_TEXT_LENGTH)
    st.session_state.setdefault("form_revision", 0)
    st.session_state.setdefault("comparison_result", None)
    st.session_state.setdefault("comparison_error", None)
    st.session_state.setdefault("comparison_notice", None)
    st.session_state.setdefault("active_page", "Home")

    active_page = _render_sidebar()
    if active_page == "Home":
        _render_home(max_length)
    else:
        _render_info_page(active_page)


if __name__ == "__main__":
    main()
