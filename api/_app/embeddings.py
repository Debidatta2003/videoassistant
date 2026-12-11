"""Hugging Face text embeddings (lightweight ONNX runtime default or HF Inference API)."""

from __future__ import annotations

import os
import platform
import tempfile
import threading
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import onnxruntime as ort
from huggingface_hub import InferenceClient, hf_hub_download
from tokenizers import Tokenizer

from .config import AppError, Settings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class EmbeddingProvider(Protocol):
    """Interface for embedding document chunks and search queries."""

    provider_name: str
    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


def _coerce_embedding_matrix(raw: object, expected_rows: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 3:
        arr = arr.mean(axis=1)
    elif arr.ndim != 2:
        raise ValueError(f"Unexpected embedding tensor shape: {arr.shape}")

    if arr.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} embeddings, got {arr.shape[0]}")
    return _l2_normalize_matrix(arr)


class HuggingFaceOnnxEmbeddings:
    """Runs Hugging Face all-MiniLM-L6-v2 ONNX weights directly (zero torch, zero API credits)."""

    provider_name = "huggingface-onnx"

    def __init__(self, model_name: str, hf_token: str = "", onnx_file: str = "") -> None:
        self.model_name = model_name
        self._hf_token = hf_token or None
        self._onnx_file = onnx_file
        self._cache_dir = Path(tempfile.gettempdir()) / "yt_rag_hf"
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: set[str] = set()

    def _candidate_onnx_files(self) -> list[str]:
        if self._onnx_file:
            return [self._onnx_file]
        arch = platform.machine().lower()
        if arch in {"x86_64", "amd64"}:
            return ["onnx/model_quint8_avx2.onnx", "onnx/model.onnx"]
        return ["onnx/model.onnx"]

    def _ensure_loaded(self) -> tuple[ort.InferenceSession, Tokenizer]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer

            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                tokenizer_path = hf_hub_download(
                    repo_id=self.model_name,
                    filename="tokenizer.json",
                    cache_dir=str(self._cache_dir),
                    token=self._hf_token,
                )
                tokenizer = Tokenizer.from_file(tokenizer_path)
                tokenizer.enable_truncation(max_length=256)
                tokenizer.enable_padding()

                last_exc: Exception | None = None
                session: ort.InferenceSession | None = None
                for onnx_filename in self._candidate_onnx_files():
                    try:
                        model_path = hf_hub_download(
                            repo_id=self.model_name,
                            filename=onnx_filename,
                            cache_dir=str(self._cache_dir),
                            token=self._hf_token,
                        )
                        session = ort.InferenceSession(
                            model_path,
                            providers=["CPUExecutionProvider"],
                        )
                        break
                    except Exception as exc:
                        last_exc = exc

                if session is None:
                    raise last_exc or RuntimeError("Failed to initialize ONNX session.")

                self._input_names = {inp.name for inp in session.get_inputs()}
                self._tokenizer = tokenizer
                self._session = session
                return session, tokenizer
            except Exception as exc:
                raise AppError(
                    502,
                    "EMBEDDING_LOAD_ERROR",
                    f"Failed to load Hugging Face embedding model '{self.model_name}': {exc}",
                ) from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        session, tokenizer = self._ensure_loaded()
        vectors: list[list[float]] = []
        batch_size = 32

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            with self._lock:
                encoded = tokenizer.encode_batch(batch)
                input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
                attention_mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
                feed: dict[str, np.ndarray] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if "token_type_ids" in self._input_names:
                    feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
                token_embeddings = session.run(None, feed)[0]

            mask_expanded = attention_mask[..., None].astype(np.float32)
            summed = (token_embeddings * mask_expanded).sum(axis=1)
            counts = np.clip(mask_expanded.sum(axis=1), 1e-9, None)
            pooled = summed / counts
            normalized = _l2_normalize_matrix(pooled)
            vectors.extend(normalized.tolist())

        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class HuggingFaceInferenceEmbeddings:
    """Remote embeddings via huggingface_hub InferenceClient (requires active HF credits)."""

    provider_name = "huggingface-api"

    def __init__(self, api_key: str, model_name: str) -> None:
        self.model_name = model_name
        self._client = InferenceClient(
            provider="hf-inference",
            api_key=api_key,
            timeout=30.0,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            try:
                raw = self._client.feature_extraction(batch, model=self.model_name)
                normalized = _coerce_embedding_matrix(raw, len(batch))
                vectors.extend(normalized.tolist())
            except httpx.TimeoutException as exc:
                raise AppError(
                    504,
                    "EMBEDDING_TIMEOUT",
                    "Hugging Face embedding request timed out. Please retry.",
                ) from exc
            except Exception as exc:
                msg = str(exc)
                if "402" in msg or "Payment Required" in msg:
                    raise AppError(
                        402,
                        "EMBEDDING_CREDITS_EXHAUSTED",
                        "Hugging Face Inference Providers returned 402 Payment Required. Top up HF credits or use HF_EMBEDDING_MODE=onnx.",
                    ) from exc
                if "401" in msg or "Invalid username or password" in msg or "Invalid credentials" in msg:
                    raise AppError(
                        502,
                        "EMBEDDING_AUTH_ERROR",
                        "Hugging Face authentication failed (401). Your HF_TOKEN / HF_API_KEY is invalid or expired.",
                    ) from exc
                if "403" in msg:
                    raise AppError(
                        502,
                        "EMBEDDING_AUTH_ERROR",
                        "Hugging Face permission denied (403). Enable 'Make calls to Inference Providers' on your token.",
                    ) from exc
                if "429" in msg:
                    raise AppError(
                        429,
                        "EMBEDDING_RATE_LIMITED",
                        "Hugging Face embedding rate limit exceeded. Please wait and retry.",
                    ) from exc
                raise AppError(
                    502,
                    "EMBEDDING_ERROR",
                    f"Hugging Face embedding API failed: {msg}",
                ) from exc
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


_onnx_clients: dict[tuple[str, str], HuggingFaceOnnxEmbeddings] = {}
_onnx_lock = threading.Lock()


def resolve_embedding_provider_name(settings: Settings) -> str:
    """Resolve active Hugging Face embedding mode."""
    mode = settings.hf_embedding_mode
    if mode == "onnx":
        return "huggingface-onnx"
    if mode == "api":
        if not settings.hf_token:
            raise AppError(
                500,
                "MISSING_API_KEY",
                "HF_EMBEDDING_MODE is set to 'api', but HF_TOKEN / HF_API_KEY is missing.",
            )
        return "huggingface-api"
    raise AppError(
        500,
        "INVALID_CONFIG",
        f"Unsupported HF_EMBEDDING_MODE '{mode}'. Expected 'onnx' or 'api'.",
    )


def get_embedding_client(settings: Settings) -> EmbeddingProvider:
    """Instantiate the Hugging Face embedding provider (no third-party fallback)."""
    provider = resolve_embedding_provider_name(settings)
    if provider == "huggingface-api":
        return HuggingFaceInferenceEmbeddings(
            api_key=settings.hf_token,
            model_name=settings.hf_embedding_model,
        )

    cache_key = (settings.hf_embedding_model, settings.hf_onnx_file)
    with _onnx_lock:
        client = _onnx_clients.get(cache_key)
        if client is None:
            client = HuggingFaceOnnxEmbeddings(
                model_name=settings.hf_embedding_model,
                hf_token=settings.hf_token,
                onnx_file=settings.hf_onnx_file,
            )
            _onnx_clients[cache_key] = client
        return client
