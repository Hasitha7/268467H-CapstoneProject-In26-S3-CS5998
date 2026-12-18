import { useState } from 'react';
import './App.css';

const API_BASE_URL = (
  import.meta.env.VITE_NLP_API_BASE_URL ||
  (import.meta.env.DEV ? 'http://localhost:8000' : '')
).replace(/\/+$/, '');

const LABELS = [
  { label: 'Not relevant', className: 'label-none' },
  { label: 'Weak match', className: 'label-weak' },
  { label: 'Partial match', className: 'label-partial' },
  { label: 'Strong match', className: 'label-strong' },
];

function getLabel(score) {
  if (score < 0.25) return LABELS[0];
  if (score < 0.5) return LABELS[1];
  if (score < 0.75) return LABELS[2];
  return LABELS[3];
}

async function postJson(path, payload) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      typeof result?.detail === 'string'
        ? result.detail
        : `The NLP service returned HTTP ${response.status}.`;
    throw new Error(detail);
  }
  return result;
}

function SkillList({ title, skills, emptyMessage, variant = 'neutral' }) {
  return (
    <section className={`skill-group skill-group-${variant}`}>
      <h3>{title}</h3>
      {skills?.length ? (
        <ul className="skill-list">
          {skills.map((skill) => (
            <li key={skill}>{skill}</li>
          ))}
        </ul>
      ) : (
        <p className="empty-skills">{emptyMessage}</p>
      )}
    </section>
  );
}

function TextInput({
  id,
  title,
  description,
  value,
  onChange,
  onFileLoaded,
  placeholder,
}) {
  const [fileError, setFileError] = useState('');

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.txt')) {
      setFileError('Please choose a .txt file.');
      event.target.value = '';
      return;
    }

    try {
      onFileLoaded(await file.text());
      setFileError('');
    } catch {
      setFileError('This file could not be opened. You can paste the text instead.');
    }
    event.target.value = '';
  }

  return (
    <div className="input-card">
      <div className="input-heading">
        <div>
          <label className="field-label" htmlFor={id}>
            {title}
          </label>
          <p className="field-description">{description}</p>
        </div>
        <label className="file-button" htmlFor={`${id}-file`}>
          Choose .txt
          <input
            id={`${id}-file`}
            type="file"
            accept=".txt,text/plain"
            onChange={handleFileChange}
            aria-label={`Choose a plain text file for ${title}`}
          />
        </label>
      </div>
      <textarea
        id={id}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        maxLength={200000}
        required
      />
      <div className="input-footer">
        <span>{value.length.toLocaleString()} / 200,000 characters</span>
        {fileError && <span className="file-error" role="alert">{fileError}</span>}
      </div>
    </div>
  );
}

function ScoreCard({ title, score, caption }) {
  const percentage = Math.round(score * 100);
  return (
    <section className="score-card">
      <div className="score-card-top">
        <div>
          <p className="eyebrow">{title}</p>
          <p className="score-value">{percentage}<span>%</span></p>
        </div>
      </div>
      <div
        className="score-track"
        role="progressbar"
        aria-label={`${title} score`}
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={percentage}
      >
        <span style={{ width: `${percentage}%` }} />
      </div>
      <p className="score-caption">{caption}</p>
    </section>
  );
}

export default function App() {
  const [resumeText, setResumeText] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [result, setResult] = useState(null);

  async function handleSubmit(event) {
    event.preventDefault();
    setError('');
    setNotice('');
    setResult(null);

    if (!API_BASE_URL) {
      setError('The comparison service is not configured. Please contact the administrator.');
      return;
    }
    if (!resumeText.trim() || !jobDescription.trim()) {
      setError('Enter both a resume and a job description to continue.');
      return;
    }

    const payload = {
      resume_text: resumeText,
      job_description: jobDescription,
    };

    setBusy(true);
    try {
      const [analysisResult, baselineResult] = await Promise.allSettled([
        postJson('/nlp/analyze', payload),
        postJson('/nlp/tfidf-baseline', payload),
      ]);
      const analysis =
        analysisResult.status === 'fulfilled' ? analysisResult.value : null;
      const baseline =
        baselineResult.status === 'fulfilled' ? baselineResult.value : null;

      if (!analysis && !baseline) {
        const analysisError = analysisResult.reason?.message;
        const baselineError = baselineResult.reason?.message;
        throw new Error(
          `Could not connect to the comparison service. Check that it is running and try again. ${
            analysisError || baselineError || ''
          }`.trim(),
        );
      }

      setResult({ analysis, baseline });
      if (!analysis || !baseline) {
        setNotice(
          'Some parts of the comparison are unavailable, so these results may be incomplete.',
        );
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'Could not connect to the comparison service. Please try again.',
      );
    } finally {
      setBusy(false);
    }
  }

  function clearForm() {
    setResumeText('');
    setJobDescription('');
    setResult(null);
    setError('');
    setNotice('');
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="/" aria-label="Resume Matcher home">
          <span className="brand-mark" aria-hidden="true">RM</span>
          <span>Resume<span className="brand-accent">Match</span></span>
        </a>
        <span className="header-tag">Resume &amp; job comparison</span>
      </header>

      <main className="workspace">
        <section className="workspace-intro">
          <div>
            <p className="eyebrow">Resume and job comparison</p>
            <h1>See how a resume fits a job</h1>
          </div>
          <p>Find shared skills and areas to review.</p>
        </section>

        <div className="workspace-grid">
          <form className="analysis-form" onSubmit={handleSubmit}>
            <div className="form-heading">
              <div>
                <h2>Add the documents</h2>
                <p>Paste text or choose a .txt file for each.</p>
              </div>
              <span className="privacy-note">Text is analyzed to create these results</span>
            </div>

            <div className="input-grid">
              <TextInput
                id="resume"
                title="Resume"
                description="Work history, education, and skills"
                value={resumeText}
                onChange={setResumeText}
                onFileLoaded={setResumeText}
                placeholder="Paste the resume text here..."
              />
              <TextInput
                id="job-description"
                title="Job description"
                description="Responsibilities and desired skills"
                value={jobDescription}
                onChange={setJobDescription}
                onFileLoaded={setJobDescription}
                placeholder="Paste the job description here..."
              />
            </div>

            {error && <div className="message message-error" role="alert">{error}</div>}
            {notice && <div className="message message-warning" role="status">{notice}</div>}

            <div className="form-actions">
              <p className="input-hint">Plain text only · Up to 200,000 characters per document</p>
              <div className="button-row">
                <button className="button button-secondary" type="button" onClick={clearForm} disabled={busy}>
                  Clear
                </button>
                <button className="button button-primary" type="submit" disabled={busy}>
                  {busy ? <><span className="spinner" aria-hidden="true" />Comparing…</> : 'Compare documents'}
                </button>
              </div>
            </div>
          </form>

          <section className="results" aria-labelledby="results-title" aria-live="polite">
            {result ? (
              <>
                <div className="results-heading">
                  <div>
                    <p className="eyebrow">Your results</p>
                    <h2 id="results-title">Match overview</h2>
                  </div>
                  {result.analysis && (
                    <span className={`match-label ${getLabel(result.analysis.final_score).className}`}>
                      {getLabel(result.analysis.final_score).label}
                    </span>
                  )}
                </div>

                <div className="score-grid">
                  {result.analysis && (
                    <>
                      <ScoreCard
                        title="Overall match"
                        score={result.analysis.final_score}
                        caption="Considers skills and related wording."
                      />
                      <ScoreCard
                        title="Job skills found"
                        score={result.analysis.skill_coverage_score}
                        caption="Share of detected job skills also in the resume."
                      />
                      <ScoreCard
                        title="Meaning match"
                        score={result.analysis.semantic_score}
                        caption="Recognizes related phrases, not just exact words."
                      />
                    </>
                  )}
                  {result.baseline && (
                    <ScoreCard
                      title="Keyword overlap"
                      score={result.baseline.score}
                      caption="Checks how many words appear in both documents."
                    />
                  )}
                </div>

                <p className="score-disclaimer">
                  Scores are guides, not probabilities or hiring decisions. A low keyword score can still go with a higher overall match when wording differs.
                </p>

                {result.analysis && (
                  <div className="skills-panel">
                    <div className="skills-panel-heading">
                      <div>
                        <p className="eyebrow">Skills to review</p>
                        <h2>What matched and what did not</h2>
                      </div>
                      <span>{result.analysis.matched_skills.length} found in both</span>
                    </div>
                    <div className="skills-grid">
                      <SkillList
                        title="Found in both"
                        skills={result.analysis.matched_skills}
                        emptyMessage="No shared skills were identified."
                        variant="matched"
                      />
                      <SkillList
                        title="Required, not found"
                        skills={result.analysis.missing_required_skills}
                        emptyMessage="No required-skill gaps were identified."
                        variant="missing"
                      />
                      <SkillList
                        title="Preferred, not found"
                        skills={result.analysis.missing_preferred_skills}
                        emptyMessage="No preferred-skill gaps were identified."
                        variant="preferred"
                      />
                    </div>
                    <p className="skills-disclaimer">
                      “Not found” means the skill was not identified in the resume text; it does not prove the person lacks it.
                    </p>
                  </div>
                )}
              </>
            ) : (
              <div className="empty-results">
                <span className="empty-results-icon" aria-hidden="true">↗</span>
                <h2 id="results-title">Your comparison will appear here</h2>
                <p>Add a resume and job description, then select <strong>Compare documents</strong>.</p>
                <p>We’ll highlight shared skills, possible gaps, and how closely the documents match.</p>
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}
