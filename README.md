# Pseudo Oracle

Pseudo Oracle is a CSV question-answering project that uses a LangGraph agent to turn natural-language prompts into pandas-based analysis, then serves the results through a FastAPI backend and Next.js dashboard.

## Overview

The repository has three main parts:

- `csv_agent/`: core agent logic for selecting CSVs, generating analysis steps, executing them, and returning results
- `csv_agent_backend/`: FastAPI service that exposes the agent over HTTP
- `csv_agent_dashboard/`: Next.js frontend for chatting with the backend

At a high level, the agent flow is:

1. Load available CSV tables
2. Choose the most relevant table for the question
3. Generate a structured analysis plan with an LLM using the question and CSV schema
4. Execute the plan with pandas
5. Return a summary, table payload, chart payload, and insight

The main Python entrypoint is `intelligent_csv_query_langgraph`, exported from [csv_agent/__init__.py](csv_agent/__init__.py).

## Repository Layout

```text
pseudo_oracle/
├── csv_agent/              # Core LangGraph CSV agent
├── csv_agent_backend/      # FastAPI backend
├── csv_agent_dashboard/    # Next.js dashboard
├── requirements.txt        # Root Python dependencies
├── test.py                 # Simple local runner
└── README.md
```

## Requirements

- Python 3.11 or newer recommended
- Node.js and npm for the dashboard
- An OpenAI API key in a local `.env`

Example root `.env`:

```env
OPENAI_API_KEY=your_api_key_here
```

## Quick Start

### 1. Set up the Python environment

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This creates a single repository-level virtual environment and installs the shared Python dependencies for both the CSV agent and backend.

### 2. Run the CSV agent locally

```bash
source .venv/bin/activate
python test.py
```

This local runner:

- loads environment variables from `.env`
- points `CSV_AGENT_DATA_DIR` to `csv_agent/data`
- runs a sample question against the agent

If you want to change the prompt, edit [test.py](test.py).

## Using the Agent in Python

```python
from csv_agent import intelligent_csv_query_langgraph

result = intelligent_csv_query_langgraph(
    "What is the test program with the highest yield?"
)

print(result)
```

The returned object includes:

- `summary`
- `table`
- `chart`
- `insight`

## Data

By default, the project reads CSV data from:

`csv_agent/data`

You can override that location with:

```bash
export CSV_AGENT_DATA_DIR=/path/to/csv/folder
```

The agent sends questions, table filenames, and column names and types to OpenAI. It excludes CSV row values from prompts by default. To enable sample-based summaries and insights for data approved for OpenAI processing, set `CSV_AGENT_ALLOW_MODEL_DATA=true` in the root or backend `.env` and restart the app. Authorized API clients can receive actual CSV results in either mode.

## Backend

The backend lives in [csv_agent_backend/README.md](csv_agent_backend/README.md) and exposes the agent through FastAPI.

Main endpoints:

- `GET /health`
- `POST /query`

To run it:

```bash
cd csv_agent_backend
source ../.venv/bin/activate
cp .env.example .env
# Set CSV_AGENT_ACCESS_TOKEN in this .env before starting the backend.
uvicorn main:app --reload --reload-dir .. --port 8000
```

The backend loads environment variables from both the repo root `.env` and `csv_agent_backend/.env`.
See the [backend setup guide](csv_agent_backend/README.md) for token setup and query limits.

## Frontend

The dashboard lives in [csv_agent_dashboard/README.md](csv_agent_dashboard/README.md) and talks to the FastAPI backend.

To run it:

```bash
cd csv_agent_dashboard
npm install
cp .env.example .env.local
npm run dev
```

By default, the frontend expects the backend at `http://127.0.0.1:8000`.
Enter the backend access token in the dashboard before sending a question.

## Development Notes

- Run Python commands from the repository root unless a subproject README says otherwise.
- Avoid running files inside `csv_agent/` directly when module imports matter.
- If backend hot reload misses changes from `csv_agent/`, use the `--reload-dir ..` flag shown above when running from `csv_agent_backend/`.

## Related Readmes

- [Backend README](csv_agent_backend/README.md)
- [Dashboard README](csv_agent_dashboard/README.md)
