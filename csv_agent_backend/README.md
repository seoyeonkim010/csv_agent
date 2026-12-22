# CSV Agent Backend

FastAPI service for querying `csv_agent` from a web frontend.

## Run

```bash
cd csv_agent_backend
source ../.venv/bin/activate
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set `CSV_AGENT_ACCESS_TOKEN` in `csv_agent_backend/.env` to the generated value. Set `OPENAI_API_KEY` in the repo root `.env`, then start the server.

```bash
uvicorn main:app --reload --reload-dir .. --port 8000
```

The backend loads environment variables from both the repo root `.env` and `csv_agent_backend/.env`.

## API access and data

- `GET /health` reports service status. `POST /query` requires the access token as an `Authorization: Bearer` header. Every holder of the token can query any CSV served by the backend.
- The default limits are 6 queries per minute, 60 per rolling 24 hours, and 2 concurrent queries. Set `CSV_AGENT_QUERIES_PER_MINUTE` and `CSV_AGENT_QUERIES_PER_DAY` to adjust the quotas. Counters apply to one worker and reset on restart. For multiple workers or replicas, enforce shared quotas at the gateway.
- Requests are limited to 64 KiB and 4,000 question characters. Tables and charts return up to 100 rows per payload. Query responses are marked `no-store`.
- OpenAI receives user questions, CSV filenames, and schemas. CSV row samples stay local by default. Enable `CSV_AGENT_ALLOW_MODEL_DATA=true` only for data approved for OpenAI processing. This also enables model-written summaries and insights. Put only datasets approved for all token holders in the configured data directory.
- For a hosted setup, use HTTPS, set `CSV_AGENT_FRONTEND_ORIGIN` to the dashboard's exact origin, and distribute the access token only to authorized users. Use a dedicated OpenAI project and configure usage controls there for billing.

## Important Reload Note

The FastAPI app imports code from the sibling `csv_agent/` package.
If you run `uvicorn main:app --reload` without `--reload-dir`, Uvicorn may only watch
`csv_agent_backend/`, so edits in `csv_agent/` will not trigger a reload.

If the dashboard appears to use an older agent version while `test.py` uses the new one,
restart the backend or run it with:

```bash
uvicorn main:app --reload --reload-dir .. --port 8000
```
