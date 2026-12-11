"""Vercel Python serverless FastAPI entrypoint."""

from __future__ import annotations

import os
import sys

# Ensure Vercel serverless runtime and local runners share canonical `api._app` imports.
API_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(API_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from api._app.config import AppError, Settings, get_settings
from api._app.embeddings import resolve_embedding_provider_name
from api._app.rag import ask_sync, prepare_rag_context, process_video, stream_rag_events
from api._app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    ProcessVideoRequest,
    ProcessVideoResponse,
)

app = FastAPI(
    title="YouTube RAG Assistant API",
    version="1.0.0",
    redirect_slashes=False,
)

_initial_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_initial_settings.allowed_origins),
    allow_credentials="*" not in _initial_settings.allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(AppError)
async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message,
            "error": {
                "code": exc.code,
                "message": exc.message,
            },
        },
    )


@app.get("/api/health", response_model=HealthResponse)
@app.get("/api/health/", response_model=HealthResponse, include_in_schema=False)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health and active RAG configuration without exposing secrets."""
    try:
        embedding_provider = resolve_embedding_provider_name(settings)
    except AppError:
        embedding_provider = "unconfigured"

    return HealthResponse(
        status="ok",
        llm_provider="groq" if settings.groq_api_key else "unconfigured",
        llm_model=settings.groq_model,
        embedding_provider=embedding_provider,
        cache_backend="redis+tmp" if settings.has_redis_cache else "tmp",
    )


@app.post("/api/process-video", response_model=ProcessVideoResponse)
def process_video_endpoint(
    payload: ProcessVideoRequest,
    settings: Settings = Depends(get_settings),
) -> ProcessVideoResponse:
    """Validate a YouTube URL, extract its transcript, and index embeddings."""
    return process_video(payload.youtube_url, settings)


@app.post("/api/ask", response_model=AskResponse)
def ask_endpoint(
    payload: AskRequest,
    settings: Settings = Depends(get_settings),
):
    """Answer a question strictly from the indexed YouTube video transcript."""
    if not payload.stream:
        return ask_sync(payload, settings)

    llm, prompt_inputs, sources = prepare_rag_context(payload, settings)
    return StreamingResponse(
        stream_rag_events(llm, prompt_inputs, sources, payload.video_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
