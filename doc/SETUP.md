# DocuMind-AI — Setup & Run Guide

Monorepo layout:

```
DocuMind-AI/
  app/                # FastAPI AI compute service (Python). Kept at repo root so
                      # tests/, evaluation/, scripts/ keep importing `app.*`.
  web/                # Next.js 14 App Router + TypeScript public SaaS (Supabase SSR)
  supabase/
    migrations/       # Version-controlled Postgres schema + RLS + storage + RPCs
    seed.sql          # Trusted superadmin provisioning notes (no secrets)
  data/               # local uploads/processed/vector_index/exports
  evaluation/         # offline benchmark harness
  scripts/            # DB + index maintenance
```

## Architecture decisions (this session)

- **Supabase** owns authentication, the Postgres data model, Row Level Security,
  private Storage, and Realtime. It is the source of truth for multi-tenant data.
- **Next.js (`web/`)** is the public app. It uses `@supabase/ssr` (server-side auth
  checks, httpOnly cookies) and talks to Postgres/Storage directly under RLS.
- **FastAPI (`app/`)** remains the Python AI engine (PDF parsing, OCR, embeddings,
  RAG retrieval, Groq extraction, paper generation) because those have no
  first-class JS equivalent here. It verifies the caller's Supabase JWT itself.
- The existing Python package was **not** relocated: `tests/`, `evaluation/`, and
  `scripts/` import `app.*` from the repo root, and `doc/decisions.md` documents
  the backend as already well-layered. Moving it would break working, tested code
  for no functional gain (the build prompt says not to force unnecessary migration).
- The **Streamlit UI was removed** along with its two coupled tests, replaced by `web/`.

## 1. Supabase

1. Create a Supabase project (hosted) or `supabase init && supabase start` (local, needs Docker + CLI).
2. Apply every migration in `supabase/migrations/` in numeric order (`0001_core_schema.sql`
   through `0006_research_features.sql`) via the SQL editor, `supabase db push`, or CLI.
3. Enable email auth; set Auth → URL Configuration → Redirect URL to
   `http://localhost:3000/auth/callback` (and your production origin).
4. Configure Auth rate limits and SMTP for verification/reset emails.
5. The private storage bucket `documents` is created by migration `0003`.
6. Provision the first superadmin via `supabase/seed.sql` instructions (service role only).

> Note: migrations require `pgvector`. It is enabled on Supabase Postgres by default;
> for self-hosted, ensure the extension is available.

## 2. Next.js web app (`web/`)

```powershell
cd web
copy .env.example .env.local   # fill Supabase URL + anon key + AI_API_BASE_URL
npm install
npm run dev                     # http://localhost:3000
```

- Only `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY` are browser-safe.
- `AI_API_BASE_URL` is server-side only and never reaches the bundle.
- The browser never calls FastAPI directly; Next.js route handlers forward the
  user's access token to FastAPI (see `web/app/(app)/research/api-ask/route.ts`).

## 3. FastAPI AI service (`app/`)

```powershell
# activate your Python environment, then:
pip install -r requirements.txt
copy .env.example .env          # add GROQ_API_KEY and the SUPABASE_* values
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000   # docs at /docs
```

## 4. Verify

```powershell
# Frontend type + production build
cd web; npx tsc --noEmit; npx next build

# Backend auth tests (identity derived only from a verified token)
python -m pytest tests/test_security.py tests/test_auth_reference.py -q
```

## Status / what is verified vs. remaining

See the top-level `README.md` "Current status" section. In short: the security and
tenancy foundation (schema, RLS, storage, RPCs), backend JWT verification, and a
building Next.js app with auth + core flows are implemented. Supabase migrations
and live provider calls are **not executed here** (no provisioned project/keys), and
the full authoring/editor/export, live realtime collaboration, and the Python
persistence re-tenancy onto Postgres are documented follow-ups.
