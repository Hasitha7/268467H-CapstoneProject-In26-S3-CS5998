from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)
from streamlit.testing.v1 import AppTest

from app.config import Settings
from streamlit_app import (
    _settings_with_baseline_artifacts,
    get_match_label,
    read_text_upload,
    score_percentage,
)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, ("Not relevant", "none")),
        (0.2499, ("Not relevant", "none")),
        (0.25, ("Weak match", "weak")),
        (0.5, ("Partial match", "partial")),
        (0.75, ("Strong match", "strong")),
    ],
)
def test_match_label_uses_the_ui_thresholds(score, expected):
    assert get_match_label(score) == expected


def test_score_percentage_matches_javascript_rounding():
    assert score_percentage(0.505) == 51


def test_read_text_upload_accepts_utf8_text_and_removes_bom():
    assert read_text_upload("resume.TXT", b"\xef\xbb\xbfPython developer", 100) == (
        "Python developer"
    )


def _text_pdf(content: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=100)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 10 30 Td ({content}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_read_text_upload_extracts_text_from_pdf():
    assert read_text_upload("resume.pdf", _text_pdf("Python developer"), 100) == (
        "Python developer"
    )


@pytest.mark.parametrize(
    ("filename", "content", "limit", "message"),
    [
        ("resume.docx", b"Python", 100, ".txt or .pdf"),
        ("resume.txt", b"\xff", 100, "could not be opened"),
        ("resume.txt", b"long text", 4, "character limit"),
        ("resume.pdf", b"not a pdf", 100, "could not be opened"),
        ("resume.pdf", _text_pdf("Python"), 3, "character limit"),
    ],
)
def test_read_text_upload_rejects_unsupported_or_invalid_files(
    filename, content, limit, message
):
    with pytest.raises(ValueError, match=message):
        read_text_upload(filename, content, limit)


def test_read_text_upload_explains_scanned_pdf_limitation():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=100)
    output = BytesIO()
    writer.write(output)

    with pytest.raises(ValueError, match="Scanned or image-only PDFs"):
        read_text_upload("scanned.pdf", output.getvalue(), 100)


def test_read_text_upload_rejects_password_protected_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=100)
    writer.encrypt("secret")
    output = BytesIO()
    writer.write(output)

    with pytest.raises(ValueError, match="password-protected"):
        read_text_upload("locked.pdf", output.getvalue(), 100)


def test_streamlit_settings_find_repository_baseline_artifacts(tmp_path):
    models_dir = tmp_path / "ml" / "models"
    models_dir.mkdir(parents=True)
    vectorizer = models_dir / "tfidf_baseline_vectorizer.joblib"
    thresholds = models_dir / "tfidf_baseline_thresholds.json"
    vectorizer.write_bytes(b"artifact")
    thresholds.write_text("{}", encoding="utf-8")
    settings = Settings(
        tfidf_baseline_vectorizer_path=None,
        tfidf_baseline_thresholds_path=None,
    )

    configured = _settings_with_baseline_artifacts(settings, tmp_path)

    assert configured.tfidf_baseline_vectorizer_path == str(vectorizer)
    assert configured.tfidf_baseline_thresholds_path == str(thresholds)


def test_streamlit_ui_renders_without_loading_the_semantic_model():
    app = AppTest.from_file("streamlit_app.py").run()

    assert not app.exception
    assert len(app.text_area) == 0
    assert any("Resume &amp; Job Analysis" in item.value for item in app.markdown)
    assert not any("Uploaded Files" in item.value for item in app.markdown)
    analyze_button = next(
        button for button in app.button if "Analyze Compatibility" in button.label
    )
    analyze_button.click().run()
    assert any(
        "Upload both a resume and a job description" in item.value
        for item in app.error
    )


def test_streamlit_ui_renders_analysis_cards_and_skill_gaps():
    app = AppTest.from_file("streamlit_app.py").run()
    app.session_state["comparison_result"] = {
        "analysis": {
            "final_score": 0.69,
            "semantic_score": 0.72,
            "tfidf_score": 0.08,
            "skill_coverage_score": 0.67,
            "required_skill_coverage_score": 0.67,
            "matched_skills": ["Python", "React"],
            "missing_required_skills": ["Java"],
            "missing_preferred_skills": [],
        },
        "baseline": {"score": 0.08},
    }

    app.run()

    assert not app.exception
    assert any("Overall Compatibility" in item.value for item in app.markdown)
    assert any("Required, not found" in item.value for item in app.markdown)


@pytest.mark.parametrize(
    ("page_label", "heading"),
    [
        ("How It Works", "How It Works"),
        ("About", "About ResumeMatch"),
    ],
)
def test_streamlit_sidebar_pages_render(page_label, heading):
    app = AppTest.from_file("streamlit_app.py").run()
    page_button = next(
        button for button in app.button if page_label in button.label
    )
    page_button.click().run()

    assert not app.exception
    assert any(heading in item.value for item in app.markdown)
