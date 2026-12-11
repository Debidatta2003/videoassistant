"""Environment configuration and domain error definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


class AppError(Exception):
    """Structured application error mapped directly to HTTP error responses."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Settings:
    """Application settings loaded strictly from environment variables."""

    groq_api_key: str
    groq_model: str
    hf_token: str
    hf_embedding_model: str
    hf_embedding_mode: str
    hf_onnx_file: str
    allowed_origins: tuple[str, ...]
    upstash_redis_rest_url: str
    upstash_redis_rest_token: str
    vector_cache_ttl_seconds: int
    ytt_proxy_http: str
    ytt_proxy_https: str
    webshare_proxy_username: str
    webshare_proxy_password: str
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    temperature: float = 0.2

    @property
    def has_redis_cache(self) -> bool:
        return bool(self.upstash_redis_rest_url and self.upstash_redis_rest_token)


def _parse_origins(raw: str) -> tuple[str, ...]:
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or ("*",)


def _parse_int(raw: str, default: int) -> int:
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime settings from environment variables."""
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        hf_token=(os.getenv("HF_TOKEN") or os.getenv("HF_API_KEY") or "").strip(),
        hf_embedding_model=(
            os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
            or "sentence-transformers/all-MiniLM-L6-v2"
        ),
        hf_embedding_mode=(os.getenv("HF_EMBEDDING_MODE", "onnx").strip().lower() or "onnx"),
        hf_onnx_file=os.getenv("HF_ONNX_FILE", "").strip(),
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS", "*")),
        upstash_redis_rest_url=(
            os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL") or ""
        ).strip().rstrip("/"),
        upstash_redis_rest_token=(
            os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN") or ""
        ).strip(),
        vector_cache_ttl_seconds=_parse_int(os.getenv("VECTOR_CACHE_TTL_SECONDS", "86400"), 86400),
        ytt_proxy_http=os.getenv("YTT_PROXY_HTTP", "").strip(),
        ytt_proxy_https=os.getenv("YTT_PROXY_HTTPS", "").strip(),
        webshare_proxy_username=os.getenv("WEBSHARE_PROXY_USERNAME", "").strip(),
        webshare_proxy_password=os.getenv("WEBSHARE_PROXY_PASSWORD", "").strip(),
    )
