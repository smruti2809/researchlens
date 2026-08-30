# ResearchLens

LLM-based research paper assistant — ingests a collection of papers and builds a
structured, searchable knowledge base for cross-paper comparison, gap discovery,
and trend/contradiction analysis.

**Team**
- Smruti Desai — Data Ingestion & Structured Paper Understanding
- Anushka Pawar — RAG Generation & Automated Gap Discovery
- Diya Singh — Embeddings, Vector DB & Multi-Paper Comparison
- Aditiya Nirantar — Frontend, Integration & Trend/Contradiction Analysis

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

Visit `http://localhost:8000/docs` for the auto-generated FastAPI Swagger UI —
useful for testing `/upload` without a frontend yet.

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

## 4. What's already implemented vs. stubbed

- **Implemented (Smruti's pipeline):** `extraction.py`, `chunking.py`,
  `structured_extraction.py`, `api/upload.py` — you can upload a real PDF today
  and get back chunks + structured fields (problem/method/dataset at minimum).
- **Stubbed (everyone else):** files exist with the right function signatures
  from the implementation plan and raise `NotImplementedError` or return
  hardcoded placeholder data, so nobody is blocked wiring things together.
  Replace the stub bodies as you build.

## 5. Day-by-day (see the full 10-day plan for detail)

1. Repo/env/README done (this). Agree on the structured-field schema as a team.
2. Smruti: real upload → extract → chunk working on one paper.
3. Smruti: structured extraction on real papers. Diya: embeddings + indexing.
4. Diya: multi-paper `search_multi`. Smruti's real `extract_fields()` swaps
   in for the stub.
5. Anushka: `find_gaps()` + grounded RAG. Adiya: comparison table UI.
6. **First full demo**: upload → Q&A → comparison → gap statement → insights.
7. Bug bash across all four modules.
8. Tests + UI polish.
9. Docs + viva prep.
10. Final rehearsal, freeze scope.
