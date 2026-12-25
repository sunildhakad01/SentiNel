# Deployment guide

The website works alone. The API is optional.

| Part | Needs | Cost |
| --- | --- | --- |
| 1. Website with in-browser engine | GitHub | $0 |
| 2. API and database | Render account; Supabase or Neon account | $0 on free plans |
| 3. Retraining through the API | GitHub token | $0 |

## 1. Website

1. Make sure the code is on the `main` branch.
2. Open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Open **Actions → Deploy frontend → Run workflow**. Later changes on `main` deploy by themselves.

The site appears at `https://<owner>.github.io/<repository>/`.

## 2. API and database

1. Create a free PostgreSQL project at Supabase or Neon and copy the connection string. For Supabase, use the *session pooler* string if the direct one is IPv6 only.
2. In Render, choose **New → Blueprint** and select this repository. `render.yaml` requests one web service on the free plan. If Render asks for payment details, stop: the project does not need a paid plan.
3. Paste the connection string as `SENTINEL_DATABASE_URL`. Render generates the administrator key.
4. If your site is not at `https://sunildhakad01.github.io`, change `SENTINEL_CORS_ORIGINS`.
5. Copy the deploy hook from the service settings. In GitHub, open **Settings → Secrets and variables → Actions** and add
   - secret `RENDER_DEPLOY_HOOK_URL`: the hook,
   - variable `SENTINEL_API_URL`: the public address of the service, without a trailing slash.
6. Run **Deploy backend**, then **Deploy frontend**, so that the site knows the address.

Tables are created on the first start. Check:

```bash
curl https://YOUR-SERVICE.onrender.com/ready
```

The free service sleeps after 15 minutes without traffic and needs about a minute to wake. The dashboard waits, retries with growing pauses and says what is happening. Do not add a keep-alive job.

## 3. Retraining (optional)

Create a fine-grained token for this repository with *Actions: read and write* and store it in Render as `SENTINEL_GITHUB_TOKEN`. Without it, requests are recorded and you start **Retrain champion** by hand. An approved model arrives as a branch `model/<version>` for review.

## Local

API and tests:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[backend,research,dev]"
```

```bash
uvicorn backend.app.main:app --reload
```

Website, in a second terminal:

```bash
python scripts/build_frontend_assets.py && cd frontend && npm ci && npm run dev
```

API, PostgreSQL and site in containers (build the site first with `npm run build`):

```bash
docker compose up --build
```

## Problems

| Symptom | Cause |
| --- | --- |
| Pages workflow fails with "not found" | Pages source is not set to GitHub Actions |
| API is "unreachable" on the site | Service asleep, wrong `SENTINEL_API_URL`, or CORS origin missing |
| API stops at start | Wrong connection string; see the Render log |
| Administrative calls return 401 | `SENTINEL_ADMIN_API_KEY` missing, or a different key was sent |
| Engine does not start in the browser | CDN blocked, or WebAssembly disabled |

## Roll back

- Website: run **Deploy frontend** on an earlier commit.
- API: choose an earlier deployment in Render.
- Model: `POST /api/v1/models/{version}/rollback`.
