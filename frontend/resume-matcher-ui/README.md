# ResumeMatch UI

React/Vite single-page UI for the resume matching NLP service.
The desktop workspace keeps document entry and results together in one view;
smaller screens stack these panels inside the app rather than scrolling the
whole page.

## Run locally

From this directory:

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

The local Vite origin is `http://localhost:5173`; the default API URL is
`http://localhost:8000`. Configure the NLP service's `NLP_CORS_ORIGINS` to
include the frontend origin.

The UI accepts pasted text or `.txt` files and sends text to:

- `POST /nlp/analyze` for semantic, skill coverage, and skill-gap results;
- `POST /nlp/tfidf-baseline` for the trained corpus-fitted TF-IDF baseline.

PDF/DOCX parsing and database persistence are not implemented in this UI.
Scores are ranking signals and are not probabilities or hiring recommendations.

## Deploy the frontend to Vercel

The Vercel project should deploy only this React/Vite directory. The FastAPI
service and ASP.NET/SQL Server stack are separate services; the React UI calls
the NLP API directly using a public base URL. Do not put credentials in any
`VITE_*` variable because Vite embeds those values in the browser bundle.

1. Push the repository to GitHub and import it in Vercel.
2. Set **Root Directory** to `frontend/resume-matcher-ui`.
3. Use the Vite framework preset, build command `npm run build`, and output
   directory `dist`. The included `vercel.json` configures these settings and
   the SPA fallback.
4. Deploy the NLP API on a host that supports the project's model and
   dependencies. Add `VITE_NLP_API_BASE_URL` in the Vercel project's
   Production Environment Variables, for example `https://nlp-api.example.com`.
5. Add the exact Vercel production origin, such as
   `https://resume-match.vercel.app`, to the NLP service's
   `NLP_CORS_ORIGINS`. Include a custom domain too if one is configured.
6. Redeploy the NLP service after changing CORS, then redeploy the Vercel
   frontend after changing `VITE_NLP_API_BASE_URL`.
7. Verify `/health`, then use the deployed page to test a strong match, a
   mismatch, missing job skills, and service-unavailable errors.

Vercel's Python runtime supports ASGI applications such as FastAPI, but this
project's Sentence-Transformers/PyTorch dependencies and model may exceed the
standard Python function bundle limit or have unsuitable cold-start latency.
The ASP.NET Core API and SQL Server are also not part of this Vercel frontend
deployment. Host those services separately for a complete persistent
application.

See Vercel's current [Python runtime documentation](https://vercel.com/docs/functions/runtimes/python)
and [function limits](https://vercel.com/docs/functions/limitations).
