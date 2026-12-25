# ResearchLens

LLM-based research paper assistant — ingests a collection of papers and builds a
structured, searchable knowledge base for cross-paper comparison, gap discovery,
and trend/contradiction analysis.

**Team**
- Smruti Desai — Research-gap discovery algorithm, evaluation framework & integration
- Diya Singh — Section-aware ingestion, chunking, embeddings, ChromaDB retrieval & grounded question answering
- Anushka Pawar — Security layer: authentication, upload checks, rate limits, activity log & prompt-injection guard
- Aditya Nirantar — Trend analysis (BERTopic), web application & exports

## Repo layout

```
researchlens/
├── backend/
│   ├── main.py                          # FastAPI app entrypoint
│   ├── requirements.txt
│   ├── api/
│   │   ├── upload.py                    # [Smruti] upload endpoint
│   │   └── query.py                     # [Anushka] query/RAG endpoint (stub)
│   ├── services/
│   │   ├── extraction.py                # [Smruti] PDF text extraction
│   │   ├── chunking.py                  # [Smruti] cleaning + chunking
│   │   ├── structured_extraction.py     # [Smruti] structured field extraction
│   │   ├── embeddings.py                # [Diya] stub
│   │   ├── vector_store.py              # [Diya] stub
│   │   ├── comparison.py                # [Diya] stub
│   │   ├── generation.py                # [Anushka] stub
│   │   ├── prompts.py                   # [Anushka] stub
│   │   ├── gap_discovery.py             # [Anushka] stub
│   │   └── trend_analysis.py            # [Adiya] stub
│   └── storage/
│       └── structured_fields.json       # simple JSON side-table, keyed by paper_id
├── frontend/
│   └── src/
│       ├── pages/
│       │   ├── Upload.jsx               # [Adiya] stub
│       │   ├── Query.jsx                # [Adiya] stub
│       │   └── Insights.jsx             # [Adiya] stub
│       └── api/
│           └── client.js                # [Adiya] stub
├── sample_papers/                       # put 2-3 demo PDFs here (gitignored)
├── .env.example
├── .gitignore
└── README.md
```

## 1. Git setup (do this once, as a team)

One person creates the GitHub repo and pushes this skeleton, then everyone clones it.

```bash
# person creating the repo
cd researchlens
git init
git add .
git commit -m "Initial skeleton: backend/frontend structure, stubs, README"
git branch -M main
git remote add origin https://github.com/<your-org-or-user>/researchlens.git
git push -u origin main
```

Everyone else:

```bash
git clone https://github.com/<your-org-or-user>/researchlens.git
cd researchlens
```

Each person works on their own feature branch and opens a PR into `main` at
every checkpoint (don't wait until Day 10 to integrate):

```bash
# Smruti
git checkout -b feature/smruti-ingestion

# Diya
git checkout -b feature/diya-retrieval

# Anushka
git checkout -b feature/anushka-rag

# Adiya
git checkout -b feature/adiya-frontend
```

Day-to-day loop on your branch:

```bash
git add <files>
git commit -m "short, meaningful message"
git push -u origin <your-branch-name>
# open a PR into main when it's a checkpoint-ready piece of work
```

Keep your branch in sync with `main` as others merge in:

```bash
git checkout main
git pull
git checkout feature/smruti-ingestion
git merge main
```

**Never commit `.env` files, API keys, or secrets** — `.gitignore` below already
excludes `.env`.

## 2. Backend environment setup

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example ../.env      # fill in your real values, this file is gitignored
uvicorn main:app --reload       # runs at http://localhost:8000
```

Open `http://localhost:8000/` for the **web app** (log in, upload papers, ask questions, compare, research gaps, trends, activity log). It is a single page in `backend/static/` that calls the same API, served with a strict content-security policy; paper text is always shown as plain text.

Visit `http://localhost:8000/docs` for the auto-generated FastAPI Swagger UI —
useful for testing each endpoint directly.

## 3. Frontend environment setup (Adiya, or anyone testing the UI)

```bash
cd frontend
npm create vite@latest . -- --template react
npm install
npm install recharts axios
npm run dev                     # runs at http://localhost:5173
```

(The `frontend/src/pages/*.jsx` stubs in this repo show where Adiya's screens
plug in — `npm create vite` will scaffold the rest of the boilerplate around
them the first time this is run.)

## 4. Check your setup

```bash
cd backend
python check_setup.py
```

Checks the Python version (3.10-3.12), packages, `.env`, login secret,
storage folder, embedding model (downloads it on first run into
`.hf_cache/` in the project folder) and ChromaDB, and says what to fix.
`JWT_SECRET` is optional for local use: if it is not set, one is generated
and saved in `backend/storage/.jwt_secret`.

## 4b. Run the tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
```

51 tests. Most use in-memory fakes for ChromaDB and the embedding model, so they
run in a few seconds with no model download; `test_integration_chroma.py`
uses the real ChromaDB and the BERTopic test uses real BERTopic (both are
skipped if those packages are not installed).

## 5. Try it through the API (no frontend needed)

1. Set `JWT_SECRET` in `.env` (see `.env.example`), then run `uvicorn main:app --reload`.
2. Open `http://localhost:8000/docs`.
3. `POST /auth/register` with a username and password (8+ characters).
4. Click **Authorize** and log in with the same details.
5. `POST /upload` a PDF, then try `POST /query`, `GET /gaps`,
   `GET /gaps/baseline`, `GET /compare?method=CNN`, `GET /trends`.

Papers uploaded before v2 have no owner and are hidden: upload them again.

## 6. What v2 adds (three-member split)

| Member | Area | Main files |
| --- | --- | --- |
| 1 | Data & security: upload hardening, structured extraction v2 (lists, evidence, year), JWT login, per-user isolation, delete, audit log, rate limits | `api/auth.py`, `api/upload.py`, `services/auth.py`, `upload_guard.py`, `structured_extraction.py`, `paper_store.py`, `vector_store.py`, `audit.py`, `rate_limit.py` |
| 2 | Gap discovery: semantic normalisation, concept graph, double thresholds, evidence ranking, frequency baseline, evaluation | `services/gap_discovery.py`, `services/vocab.py`, `evaluation/` |
| 3 | RAG & trends: prompt-injection defence, citation validation, comparison, trends, contradictions | `services/generation.py`, `injection_guard.py`, `prompts.py`, `comparison.py`, `trend_analysis.py`, `api/query.py` |

### Endpoints

| Endpoint | What it does |
| --- | --- |
| `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `GET /auth/activity` | Accounts, tokens, your audit events |
| `POST /upload`, `GET /papers`, `GET/DELETE /papers/{id}` | Your papers |
| `POST /search` | Semantic search over your papers |
| `POST /query` | Citation-grounded answer with `[S#]` sources and a security report |
| `GET /gaps`, `GET /gaps/baseline` | Improved gap discovery and the Review-1 baseline |
| `GET /compare`, `GET /compare/all` | Cross-paper comparison |
| `GET /trends`, `GET /contradictions` | Methods over time, BERTopic topics (`?topics=true`), conflicting results |

### Upload a whole folder of papers

```bash
cd backend
python -m evaluation.bulk_upload C:\path\to\papers --user yourname
```

Uploads every PDF once (duplicates are refused), waits out rate limits and
prints what was extracted from each paper. Gap discovery needs a corpus of
related papers (about 20-30+ on one topic); below that the API adds warnings.

### Evaluate gap discovery

```bash
cd backend
python -m evaluation.evaluate_gaps                 # synthetic sample data
python -m evaluation.evaluate_gaps --records real_records.json --labels real_labels.json --semantic
```

`evaluation/sample_records.json` and `sample_labels.json` are synthetic and
only show the format. Final results must use real papers and labels agreed
by the team.

### Security evaluation and live demo

```bash
cd backend
python -m evaluation.injection_suite --show     # 27 attacks + 20 normal sentences
python -m evaluation.injection_suite --llm      # also test a real LLM (needs LLM_API_KEY)
python -m evaluation.injection_suite --attacks held_out_attacks.json   # your own unseen attacks

# with the server running (uvicorn main:app):
python -m evaluation.security_demo              # 18 live PASS/FAIL checks for the review demo
```

The guard's patterns were tuned on the built-in attack set, so report results
on a held-out set written by a team member who did not write the patterns.
Known limit: attacks written in other languages are not detected by the
patterns; they are still delimited in the prompt and checked at the output.

### Security summary

- Uploads: PDF signature check, size (50 MB) and page (200) limits, extraction timeout,
  encrypted PDFs refused, safe filenames, processed in memory.
- Accounts: PBKDF2-hashed passwords, expiring JWTs, login rate limit,
  identical errors for unknown user and wrong password.
- Isolation: every paper record and vector carries `owner_id`; every read filters on it.
- RAG: injected instructions removed from retrieved text, sources delimited
  in the prompt, invented citations stripped, uncited answers flagged.
- Audit log of uploads, queries, logins and deletes, with no paper text,
  questions or passwords.
