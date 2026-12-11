"""Pydantic request and response schemas for the YouTube RAG API."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    llm_provider: str
    llm_model: str
    embedding_provider: str
    cache_backend: str


class ProcessVideoRequest(BaseModel):
    youtube_url: str = Field(..., min_length=1, max_length=2048)

    @field_validator("youtube_url")
    @classmethod
    def strip_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("YouTube URL cannot be empty.")
        return cleaned


class ProcessVideoResponse(BaseModel):
    video_id: str
    title: str
    author: str
    thumbnail_url: str
    status: Literal["ready"] = "ready"
    language: str
    chunk_count: int
    duration_seconds: int
    cached: bool = False


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content cannot be empty.")
        return cleaned


class AskRequest(BaseModel):
    video_id: str = Field(..., min_length=11, max_length=20)
    question: str = Field(..., min_length=1, max_length=2000)
    chat_history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    stream: bool = True

    @field_validator("video_id")
    @classmethod
    def validate_video_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not VIDEO_ID_PATTERN.match(cleaned):
            raise ValueError("video_id must be a valid 11-character YouTube video ID.")
        return cleaned

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class SourceSnippet(BaseModel):
    chunk_index: int
    start_seconds: int
    end_seconds: int
    timestamp_label: str
    snippet: str
    score: float


class AskResponse(BaseModel):
    video_id: str
    answer: str
    sources: list[SourceSnippet]
