# CSV Agent Dashboard

Next.js frontend for chatting with the FastAPI `csv_agent_backend`.

## Run

```bash
cd csv_agent_dashboard
npm install
cp .env.example .env.local
npm run dev
```

By default the frontend talks to `http://127.0.0.1:8000`.
Enter the backend's `CSV_AGENT_ACCESS_TOKEN` in the dashboard. The app keeps it in memory for the current page and sends it with each query. Keep it out of `NEXT_PUBLIC_*` settings, which are included in the browser bundle.
