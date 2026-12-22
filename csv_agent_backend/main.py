import logging
import os
import secrets
import sys
from collections import deque
from math import ceil
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")

from csv_agent import intelligent_csv_query_langgraph  # noqa: E402

logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 64 * 1024
access_token = os.getenv("CSV_AGENT_ACCESS_TOKEN", "").strip().encode()
bearer = HTTPBearer(auto_error=False)
query_windows = (
    (60, int(os.getenv("CSV_AGENT_QUERIES_PER_MINUTE", "6")), deque()),
    (86400, int(os.getenv("CSV_AGENT_QUERIES_PER_DAY", "60")), deque()),
)
if any(limit < 1 for _, limit, _ in query_windows):
    raise ValueError("CSV agent query limits must be positive integers.")

quota_lock = Lock()
query_slots = BoundedSemaphore(2)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    summary: str | None = None
    table: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None
    insight: str | None = None


app = FastAPI(
    title="CSV Agent Backend",
    description="FastAPI backend for chatting with the CSV analytics agent.",
    version="0.1.0",
)


@app.middleware("http")
async def prevent_query_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.rstrip("/") == "/query":
        response.headers["Cache-Control"] = "no-store"
    return response


allowed_origins = [
    origin.strip()
    for origin in os.getenv("CSV_AGENT_FRONTEND_ORIGIN", "http://localhost:3000").split(",")
    if origin.strip()
]
if "*" in allowed_origins:
    raise ValueError("CSV_AGENT_FRONTEND_ORIGIN must list explicit trusted origins.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


async def require_access(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if len(access_token) < 32:
        raise HTTPException(503, "CSV agent access is pending server configuration.")
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode(), access_token
    ):
        raise HTTPException(
            401, "A valid access token is required.", headers={"WWW-Authenticate": "Bearer"}
        )


def reserve_query() -> None:
    with quota_lock:
        now = monotonic()
        retry_after = 0
        for duration, limit, timestamps in query_windows:
            while timestamps and timestamps[0] <= now - duration:
                timestamps.popleft()
            if len(timestamps) >= limit:
                retry_after = max(retry_after, ceil(timestamps[0] + duration - now))
        if retry_after:
            raise HTTPException(
                429, "Query limit reached. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        for _, _, timestamps in query_windows:
            timestamps.append(now)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_access)],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": QueryRequest.model_json_schema()}},
        },
    },
)
async def query_agent(request: Request) -> QueryResponse:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send the question as JSON.")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413, "The request is too large.")
        body.extend(chunk)
    try:
        question = QueryRequest.model_validate_json(body).question
    except ValidationError:
        raise HTTPException(422, "Provide a question between 1 and 4000 characters.") from None

    if not query_slots.acquire(blocking=False):
        raise HTTPException(
            429, "The CSV agent is busy. Try again shortly.", headers={"Retry-After": "5"}
        )
    try:
        reserve_query()
        try:
            result = await run_in_threadpool(intelligent_csv_query_langgraph, question)
            return QueryResponse.model_validate(result)
        except Exception as exc:
            logger.warning("CSV query failed (%s)", type(exc).__name__)
            raise HTTPException(500, "The CSV agent could not complete the query.") from None
    finally:
        query_slots.release()
