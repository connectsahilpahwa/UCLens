# 🔎 Intelligent Usecase Search Agent
*Don't scroll. Just ask.* Natural-language search over your RPA / Agentic use case tracker (Excel).

**Stack (all free):** Streamlit UI · CrewAI agent (2 tools) · TF-IDF retrieval (scikit-learn, no paid embeddings) ·
Groq or Google Gemini free-tier LLM · GitHub · Streamlit Community Cloud.

## Voice questions
Click the mic inside the question box, speak, click it again. The text appears in the box and the search runs.
The ✕ inside the box clears the text and the results.
- `LLM_MODEL = "groq/..."`: works with no extra setup. Another cloud LLM: add `STT_API_KEY = "<Groq key>"`.
- Local / confidential mode: `pip install faster-whisper`. The browser needs `https://` or `localhost`.

## Exact match first, then meaning
1. Exact: IDs, T-codes, filters, counts, a named use case's column value, or rows containing every word asked for.
2. Otherwise the LLM suggests related terms, reads the closest records and picks the ones that answer the question.
   Without an LLM key, keyword matches are shown instead. All tracker columns are searched.

## How it works (v2: reliable answers)
Counts, lists, filters, rankings and ID lookups are computed **deterministically** in `query_engine.py` (pandas), so numbers
and rows are always exact. `agent.py` calls the LLM (through CrewAI) only when there is no exact match. Typos are auto-corrected, and no match returns
"No result found in the use case tracker details."
Run `python test_queries.py` to execute 119 test questions against the data (all must pass) before each deployment.

## How it worked in v1 (kept for reference)
Question -> CrewAI agent -> picks a tool:
- `search_usecases`: semantic keyword search over name, description, T-codes, OCR/AI, apps (TF-IDF, 1-2 word phrases)
- `filter_usecases`: exact filters and counts (business unit, phase, compliance, geography, owner...)
-> agent answers ONLY from tool output with use case IDs. The UI also always shows the ranked matches table, so the app
still works (search-only) if the LLM key is missing or rate-limited.

## 0. Confidential data? Run everything locally (recommended)
1. Install Ollama (ollama.com/download), then run `ollama pull llama3.1:8b` (about 5 GB; use `qwen2.5:7b` as an alternative,
   or `llama3.2:3b` on low-RAM machines, with lower answer quality).
2. Keep `LLM_MODEL = "ollama/llama3.1:8b"` in `.streamlit/secrets.toml`. No API key needed; no cloud call is made.
3. Run locally only (do not deploy to Streamlit Cloud with confidential data). Telemetry is switched off in the code.

## 1. (Optional, cloud) Get a free LLM key (pick one)
- **Groq** (recommended, fast): console.groq.com -> sign up -> API Keys -> Create. Model: `groq/openai/gpt-oss-120b`
  (Groq changes its model list often; if you get a "not found" error, check console.groq.com/docs/models for a current model ID).
- **Google Gemini**: aistudio.google.com -> Get API key. Model: `gemini/gemini-2.0-flash`.
Free tiers have rate limits and can change; check the provider's current limits.

## 2. Run locally
```bash
git clone <your-repo-url> && cd <repo>        # or unzip this folder
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt               # Python 3.10 - 3.13
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your key
streamlit run app.py                          # opens http://localhost:8501
```

## 3. Push to GitHub
```bash
git init && git add . && git commit -m "Intelligent Usecase Search Agent"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
`secrets.toml` is git-ignored, so your key is never pushed. **Use a private repo if the Excel is confidential.**

## 4. Deploy free on Streamlit Community Cloud
1. Go to share.streamlit.io and sign in with GitHub (authorise access to the repo, private repos included).
2. **Create app** -> choose repo, branch `main`, main file `app.py`.
3. **Advanced settings** -> Python version **3.11** -> paste in **Secrets**:
   ```toml
   LLM_API_KEY = "your-key"
   LLM_MODEL = "groq/openai/gpt-oss-120b"
   ```
4. **Deploy**. First build takes a few minutes (CrewAI is a large install). You get a URL like `https://<name>.streamlit.app`.
5. Restrict viewers: app **Settings -> Sharing** and invite specific emails if you do not want it public.

Alternative free hosts: Hugging Face Spaces (Docker Space) or Render free web service (start command:
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`).

## 5. Update the data
Replace `data/usecases.xlsx` (same layout: sheet `Use Case Tracker`, headers on row 2), commit and push; the app redeploys.
Or upload a file at run time from the sidebar (not saved).

## Customising
- Different columns: edit `SEARCH_COLS` / `SHOW_COLS` in `data.py` and the filter arguments in `agent.py`.
- Better semantic matching: swap TF-IDF for free local embeddings (e.g. `fastembed`) in `UseCaseIndex`.
- Wording of the agent: `role`, `goal`, `backstory` and task rules in `agent.py`.

## Troubleshooting
- *Build fails on CrewAI*: set Python 3.11 in Advanced settings; reboot the app.
- *429 / rate limit*: wait a minute, switch to `llama-3.1-8b-instant`, or use Gemini. Search results still display.
- *Empty or wrong data*: check sheet name and that headers are on row 2.
- *Agent invents nothing but says "not found"*: rephrase using application names, T-codes or business unit.
- Do not put personal or confidential data in prompts to a free hosted LLM without your security team's approval.

## SharePoint list as the live data source
The app can read the list directly through Microsoft Graph (read-only). Data is cached for 10 minutes; use the sidebar
**Refresh from SharePoint** button to reload. If the SP_* secrets are not set, the app uses `data/usecases.xlsx`.

**One-time setup (needs an Entra ID / SharePoint admin)**
1. portal.azure.com -> Microsoft Entra ID -> App registrations -> New registration (single tenant). Note the Tenant ID and Client ID.
2. Certificates & secrets -> New client secret -> copy the secret VALUE.
3. API permissions -> Add -> Microsoft Graph -> Application permissions -> `Sites.Selected` (least privilege) -> Grant admin consent.
   Then an admin grants this app **read** access to the one site only (Graph: POST /sites/{site-id}/permissions with role "read").
   Simpler but broader: `Sites.Read.All` (read access to all sites; check with your security team).
4. Put the six SP_* values into `.streamlit/secrets.toml` (see the example file). Hostname and path come from the site URL
   `https://yourcompany.sharepoint.com/sites/AutomationCoE`; the list name is its display name.
5. Make the list column display names match the tracker headers (Use Case ID, Description (As-Is Process & Automation Scope),
   Business Unit, Current Phase ...), or map them in `COLUMN_ALIASES` in `sharepoint.py`. Missing columns are tolerated.
Keep the client secret out of Git (secrets.toml is git-ignored). Person, lookup and multi-choice columns are flattened to text.
Secrets expire (usually 6 to 24 months): set a reminder to rotate it.
