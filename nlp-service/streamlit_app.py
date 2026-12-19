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
                "This file could not be opened. You can paste the text instead."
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
                        "Paste a shorter text."
                    )
                if page_text:
                    pages.append(page_text)
        except PdfReadError as exc:
            raise ValueError(
                "This PDF could not be opened. You can paste the text instead."
            ) from exc
        text = "\n".join(pages)
        if not text.strip():
            raise ValueError(
                "No selectable text was found. Scanned or image-only PDFs aren't "
                "supported; paste the text instead."
            )
    else:
        raise ValueError("Please choose a .txt or .pdf file.")

    if len(text) > max_length:
        raise ValueError(
            f"The file exceeds the {max_length:,}-character limit. Paste a shorter text."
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
        return
    try:
        text = read_text_upload(
            uploaded_file.name,
            uploaded_file.getvalue(),
            max_length,
        )
    except ValueError as exc:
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
            "Enter both a resume and a job description to continue."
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

    with st.spinner("Comparing documents..."):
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
          --ink: #172521;
          --muted: #68756f;
          --line: #e2e8e3;
          --green: #157a5c;
          --green-dark: #0c6047;
          --surface: #ffffff;
        }
        [data-testid="stAppViewContainer"] {
          background:
            radial-gradient(ellipse at 82% 0%, rgba(201, 231, 211, 0.45), transparent 34rem),
            #f5f7f4;
          color: var(--ink);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stVerticalBlockBorderWrapper"] {
          border-color: var(--line);
          border-radius: 17px;
          background: var(--surface);
          box-shadow: 0 10px 32px rgba(27, 55, 42, 0.045);
        }
        .block-container {
          max-width: 1500px;
          padding-top: 1.25rem;
          padding-bottom: 2rem;
        }
        .site-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 0 0.8rem;
          border-bottom: 1px solid rgba(226, 232, 227, 0.8);
          color: var(--ink);
          font-size: 0.82rem;
        }
        .brand { display: flex; align-items: center; gap: 0.6rem; font-weight: 800; }
        .brand-mark {
          display: grid;
          width: 32px;
          height: 32px;
          place-items: center;
          border-radius: 10px;
          color: white;
          background: var(--green);
          font-size: 0.72rem;
        }
        .brand-accent { color: var(--green); }
        .header-tag { color: var(--muted); font-size: 0.76rem; }
        .intro { padding: 1.2rem 0 0.7rem; }
        .eyebrow {
          margin: 0 0 0.25rem;
          color: var(--muted);
          font-size: 0.68rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
        }
        .intro h1 {
          margin: 0;
          color: var(--ink);
          font-size: clamp(1.45rem, 3vw, 2rem);
          letter-spacing: -0.045em;
        }
        .intro p:last-child { margin: 0.3rem 0 0; color: var(--muted); }
        .panel-subtitle { margin: 0.2rem 0 0; color: var(--muted); font-size: 0.76rem; }
        .privacy-note {
          display: inline-block;
          margin-top: 0.7rem;
          padding: 0.38rem 0.55rem;
          border-radius: 99px;
          color: var(--muted);
          background: #f3f6f3;
          font-size: 0.68rem;
        }
        [data-testid="stTextArea"] textarea {
          border-color: var(--line);
          border-radius: 9px;
          color: var(--ink);
          background: white;
          font-size: 0.8rem;
          line-height: 1.5;
        }
        [data-testid="stFileUploader"] section {
          border: 1px dashed #cbd8ce;
          border-radius: 9px;
          background: #fbfcfb;
        }
        .input-count { margin: -0.35rem 0 0.3rem; color: #86918b; font-size: 0.68rem; }
        .form-hint { margin: 0.5rem 0 0; color: var(--muted); font-size: 0.72rem; }
        .score-card {
          min-height: 130px;
          margin-bottom: 0.65rem;
          padding: 0.8rem;
          border: 1px solid var(--line);
          border-radius: 11px;
          background: white;
        }
        .score-title {
          margin: 0 0 0.45rem;
          color: var(--muted);
          font-size: 0.65rem;
          font-weight: 700;
          letter-spacing: 0.07em;
          text-transform: uppercase;
        }
        .score-value {
          margin: 0;
          color: var(--ink);
          font-size: 1.75rem;
          font-weight: 800;
          letter-spacing: -0.06em;
          line-height: 1;
        }
        .score-value span { margin-left: 1px; font-size: 0.95rem; }
        .score-track {
          height: 6px;
          overflow: hidden;
          margin-top: 0.65rem;
          border-radius: 99px;
          background: #edf1ed;
        }
        .score-track span {
          display: block;
          height: 100%;
          border-radius: inherit;
          background: linear-gradient(90deg, #5fb38a, var(--green));
        }
        .score-caption { margin: 0.45rem 0 0; color: var(--muted); font-size: 0.68rem; }
        .match-label {
          display: inline-block;
          padding: 0.4rem 0.65rem;
          border-radius: 999px;
          font-size: 0.72rem;
          font-weight: 700;
        }
        .match-none { color: #48534e; background: #edf0ed; }
        .match-weak { color: #8c4f12; background: #fff0d9; }
        .match-partial { color: #725713; background: #fff5c8; }
        .match-strong { color: #116044; background: #ddf3e7; }
        .disclaimer {
          margin: 0.1rem 0 0.8rem;
          padding: 0.6rem 0.7rem;
          border-radius: 9px;
          color: #52635a;
          background: #f3f7f4;
          font-size: 0.7rem;
          line-height: 1.45;
        }
        .skills-heading {
          display: flex;
          align-items: flex-end;
          justify-content: space-between;
          gap: 0.5rem;
          margin: 0.75rem 0;
          padding-top: 0.8rem;
          border-top: 1px solid var(--line);
        }
        .skills-heading h3 { margin: 0; color: var(--ink); font-size: 0.98rem; }
        .skills-count { color: var(--muted); font-size: 0.7rem; text-align: right; }
        .skill-group {
          min-height: 100px;
          margin-bottom: 0.5rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: #f7f9f7;
        }
        .skill-group h4 { margin: 0 0 0.5rem; color: var(--ink); font-size: 0.73rem; }
        .skill-matched { background: #f0f8f3; }
        .skill-missing { background: #fff6f3; }
        .skill-preferred { background: #f5f5fb; }
        .skill-chip {
          display: inline-block;
          margin: 0 0.25rem 0.3rem 0;
          padding: 0.3rem 0.45rem;
          border: 1px solid #e1e8e2;
          border-radius: 7px;
          color: #3d5047;
          background: white;
          font-size: 0.66rem;
          overflow-wrap: anywhere;
        }
        .skill-missing .skill-chip { border-color: #f1dfd7; color: #845345; }
        .skill-preferred .skill-chip { border-color: #e5e3f0; color: #5d5a77; }
        .empty-skills { margin: 0; color: var(--muted); font-size: 0.7rem; }
        .skills-disclaimer { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.66rem; }
        .empty-results { padding: 3rem 1rem; text-align: center; }
        .empty-results-mark {
          display: inline-grid;
          width: 42px;
          height: 42px;
          place-items: center;
          margin-bottom: 0.7rem;
          border-radius: 14px;
          color: var(--green);
          background: #eaf5ee;
          font-size: 1.3rem;
        }
        .empty-results h3 { margin: 0 0 0.5rem; color: var(--ink); font-size: 1.1rem; }
        .empty-results p { margin: 0.35rem auto; color: var(--muted); font-size: 0.78rem; }
        @media (max-width: 700px) {
          .block-container { padding: 0.8rem 1rem 1.5rem; }
          .header-tag { font-size: 0.68rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_score(title: str, score: float, caption: str) -> None:
    percentage = score_percentage(score)
    st.markdown(
        f"""
        <div class="score-card">
          <p class="score-title">{html.escape(title)}</p>
          <p class="score-value">{percentage}<span>%</span></p>
          <div class="score-track"><span style="width: {percentage}%"></span></div>
          <p class="score-caption">{html.escape(caption)}</p>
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


def _render_results() -> None:
    result = st.session_state.get("comparison_result")
    error = st.session_state.get("comparison_error")
    notice = st.session_state.get("comparison_notice")

    if error:
        st.error(error)
    if notice:
        st.warning(notice)

    if not result:
        st.markdown(
            """
            <div class="empty-results">
              <span class="empty-results-mark">↗</span>
              <h3>Your comparison will appear here</h3>
              <p>Add a resume and job description, then select <strong>Compare documents</strong>.</p>
              <p>We’ll highlight shared skills, possible gaps, and how closely the documents match.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    analysis = result["analysis"]
    baseline = result["baseline"]
    st.markdown('<p class="eyebrow">Your results</p>', unsafe_allow_html=True)
    heading, badge = st.columns([1.5, 1])
    with heading:
        st.markdown("### Match overview")
    if analysis:
        label, style = get_match_label(analysis["final_score"])
        with badge:
            st.markdown(
                f'<p style="text-align:right"><span class="match-label match-{style}">'
                f'{html.escape(label)}</span></p>',
                unsafe_allow_html=True,
            )

    scores: list[tuple[str, float, str]] = []
    if analysis:
        scores.extend(
            [
                ("Overall match", analysis["final_score"], "Considers skills and related wording."),
                (
                    "Job skills found",
                    analysis["skill_coverage_score"],
                    "Share of detected job skills also in the resume.",
                ),
                (
                    "Meaning match",
                    analysis["semantic_score"],
                    "Recognizes related phrases, not just exact words.",
                ),
            ]
        )
    if baseline:
        scores.append(
            (
                "Keyword overlap",
                baseline["score"],
                "Checks how many words appear in both documents.",
            )
        )
    score_columns = st.columns(2)
    for index, (title, score, caption) in enumerate(scores):
        with score_columns[index % 2]:
            _render_score(title, score, caption)

    st.markdown(
        """
        <p class="disclaimer">
          Scores are guides, not probabilities or hiring decisions. A low keyword score can still go with a higher overall match when wording differs.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if analysis:
        st.markdown(
            f"""
            <div class="skills-heading">
              <div><p class="eyebrow">Skills to review</p><h3>What matched and what did not</h3></div>
              <span class="skills-count">{len(analysis["matched_skills"])} found in both</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        skill_columns = st.columns(3)
        with skill_columns[0]:
            _render_skill_group(
                "Found in both",
                analysis["matched_skills"],
                "No shared skills were identified.",
                "matched",
            )
        with skill_columns[1]:
            _render_skill_group(
                "Required, not found",
                analysis["missing_required_skills"],
                "No required-skill gaps were identified.",
                "missing",
            )
        with skill_columns[2]:
            _render_skill_group(
                "Preferred, not found",
                analysis["missing_preferred_skills"],
                "No preferred-skill gaps were identified.",
                "preferred",
            )
        st.markdown(
            '<p class="skills-disclaimer">“Not found” means the skill was not identified in the resume text; it does not prove the person lacks it.</p>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="ResumeMatch",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _render_styles()

    settings = Settings()
    settings.validate()
    max_length = min(settings.max_text_length, MAX_TEXT_LENGTH)
    st.markdown(
        """
        <header class="site-header">
          <div class="brand"><span class="brand-mark">RM</span><span>Resume<span class="brand-accent">Match</span></span></div>
          <span class="header-tag">Resume &amp; job comparison</span>
        </header>
        """,
        unsafe_allow_html=True,
    )

    if "form_revision" not in st.session_state:
        st.session_state.form_revision = 0
    st.session_state.setdefault("comparison_result", None)
    st.session_state.setdefault("comparison_error", None)
    st.session_state.setdefault("comparison_notice", None)

    revision = st.session_state.form_revision
    resume_key = f"resume_text_{revision}"
    job_key = f"job_text_{revision}"
    resume_upload_key = f"resume_upload_{revision}"
    job_upload_key = f"job_upload_{revision}"
    resume_upload_error_key = f"resume_upload_error_{revision}"
    job_upload_error_key = f"job_upload_error_{revision}"

    left, right = st.columns([1.08, 0.92], gap="medium")
    with left, st.container(border=True):
        st.markdown(
            """
            <h2 style="margin:0">Add the documents</h2>
            <p class="panel-subtitle">Paste text or choose a .txt or text-based PDF for each.</p>
            <span class="privacy-note">Text is analyzed to create these results</span>
            """,
            unsafe_allow_html=True,
        )
        resume_column, job_column = st.columns(2, gap="small")
        with resume_column:
            st.markdown("**Resume**")
            st.caption("Work history, education, and skills")
            st.file_uploader(
                "Choose a .txt or .pdf file for the resume",
                type=["txt", "pdf"],
                key=resume_upload_key,
                on_change=_load_upload,
                args=(
                    resume_upload_key,
                    resume_key,
                    resume_upload_error_key,
                    max_length,
                ),
            )
            st.text_area(
                "Resume text",
                key=resume_key,
                height=260,
                max_chars=max_length,
                placeholder="Paste the resume text here...",
                label_visibility="collapsed",
            )
            st.markdown(
                f'<p class="input-count">{len(st.session_state.get(resume_key, "")):,} / {max_length:,} characters</p>',
                unsafe_allow_html=True,
            )
            upload_error = st.session_state.get(resume_upload_error_key)
            if upload_error:
                st.error(upload_error)
        with job_column:
            st.markdown("**Job description**")
            st.caption("Responsibilities and desired skills")
            st.file_uploader(
                "Choose a .txt or .pdf file for the job description",
                type=["txt", "pdf"],
                key=job_upload_key,
                on_change=_load_upload,
                args=(
                    job_upload_key,
                    job_key,
                    job_upload_error_key,
                    max_length,
                ),
            )
            st.text_area(
                "Job description text",
                key=job_key,
                height=260,
                max_chars=max_length,
                placeholder="Paste the job description here...",
                label_visibility="collapsed",
            )
            st.markdown(
                f'<p class="input-count">{len(st.session_state.get(job_key, "")):,} / {max_length:,} characters</p>',
                unsafe_allow_html=True,
            )
            upload_error = st.session_state.get(job_upload_error_key)
            if upload_error:
                st.error(upload_error)

        st.markdown(
            f'<p class="form-hint">PDFs must contain selectable text · Up to {max_length:,} extracted characters per document</p>',
            unsafe_allow_html=True,
        )
        clear_column, compare_column = st.columns([1, 1.5])
        with clear_column:
            st.button("Clear", on_click=_clear_form, use_container_width=True)
        with compare_column:
            compare_clicked = st.button(
                "Compare documents",
                type="primary",
                use_container_width=True,
            )
        if compare_clicked:
            _run_comparison(
                st.session_state.get(resume_key, ""),
                st.session_state.get(job_key, ""),
                max_length,
            )

    with right, st.container(border=True):
        _render_results()


if __name__ == "__main__":
    main()
