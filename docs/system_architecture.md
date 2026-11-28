# Resume Matcher System Architecture

```mermaid
flowchart LR
    A[React UI] --> B[ASP.NET Core API]
    B --> C[SQL Server]
    B --> D[FastAPI NLP Service]
    D --> E[Text Preprocessing]
    E --> F[TF-IDF Baseline]
    E --> G[Sentence-BERT Semantic Matching]
    E --> H[Skill Lexicon and Extraction]
    F --> I[Weighted Final Score]
    G --> I
    H --> I
    I --> B
    B --> J[Matches and Reports]
    B --> K[Human Evaluation Pairs]
```

The React interface collects resumes and job descriptions. ASP.NET Core owns
business rules and persistence. The FastAPI service performs Unicode/whitespace
normalization, TF-IDF matching, Sentence-BERT semantic matching, skill
extraction, skill coverage, and final-score calculation. SQL Server stores
raw text, normalized skills, matching results, and human-labelled evaluation
pairs.
