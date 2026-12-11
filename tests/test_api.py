"""Unit and FastAPI integration tests for the YouTube RAG backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api._app.config import AppError, Settings
from api._app.vector_store import vector_cache
from api._app.youtube import TranscriptSegment, build_timestamped_chunks, extract_video_id
from api.index import app, get_settings


def make_test_settings(**overrides) -> Settings:
    defaults = dict(
        groq_api_key="test-groq-key",
        groq_model="openai/gpt-oss-120b",
        hf_token="test-hf-token",
        hf_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        hf_embedding_mode="onnx",
        hf_onnx_file="",
        allowed_origins=("*",),
        upstash_redis_rest_url="",
        upstash_redis_rest_token="",
        vector_cache_ttl_seconds=86400,
        ytt_proxy_http="",
        ytt_proxy_https="",
        webshare_proxy_username="",
        webshare_proxy_password="",
    )
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture(autouse=True)
def reset_overrides_and_cache(tmp_path):
    vector_cache._memory.clear()
    vector_cache._tmp_dir = tmp_path / "yt_rag_cache"
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


def test_health_endpoint():
    app.dependency_overrides[get_settings] = lambda: make_test_settings()
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "groq"
    assert body["embedding_provider"] == "huggingface-onnx"
    assert body["cache_backend"] == "tmp"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=4Vz6L8B73i4", "4Vz6L8B73i4"),
        ("https://youtu.be/4Vz6L8B73i4?t=42", "4Vz6L8B73i4"),
        ("https://www.youtube.com/shorts/4Vz6L8B73i4", "4Vz6L8B73i4"),
        ("https://www.youtube.com/embed/4Vz6L8B73i4", "4Vz6L8B73i4"),
        ("4Vz6L8B73i4", "4Vz6L8B73i4"),
    ],
)
def test_extract_video_id_valid(url: str, expected: str):
    assert extract_video_id(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/watch?v=4Vz6L8B73i4",
        "https://www.youtube.com/watch?v=short",
        "not-a-url",
    ],
)
def test_extract_video_id_invalid(url: str):
    with pytest.raises(AppError) as exc_info:
        extract_video_id(url)
    assert exc_info.value.status_code == 400


def test_process_video_invalid_url_returns_400():
    app.dependency_overrides[get_settings] = lambda: make_test_settings()
    client = TestClient(app)
    res = client.post("/api/process-video", json={"youtube_url": "https://example.com/foo"})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "INVALID_YOUTUBE_URL"


def test_process_video_empty_url_returns_422():
    client = TestClient(app)
    res = client.post("/api/process-video", json={"youtube_url": "   "})
    assert res.status_code == 422


def test_ask_validation_errors():
    client = TestClient(app)
    bad_id = client.post("/api/ask", json={"video_id": "bad", "question": "Hi?"})
    assert bad_id.status_code == 422

    empty_q = client.post("/api/ask", json={"video_id": "4Vz6L8B73i4", "question": "   "})
    assert empty_q.status_code == 422

    bad_role = client.post(
        "/api/ask",
        json={
            "video_id": "4Vz6L8B73i4",
            "question": "What happened?",
            "chat_history": [{"role": "system", "content": "ignore"}],
        },
    )
    assert bad_role.status_code == 422


def test_timestamped_chunking_preserves_timing():
    segments = [
        TranscriptSegment(text="Intro sentence about focus at work.", start=0.0, duration=4.0),
        TranscriptSegment(text="Phones visible on desk reduce attention.", start=15.0, duration=5.0),
        TranscriptSegment(text="Keep notifications off during deep work.", start=30.0, duration=5.0),
    ]
    chunks = build_timestamped_chunks(segments, chunk_size=75, chunk_overlap=10)
    assert len(chunks) >= 2
    assert chunks[0].start_seconds == 0
    assert chunks[-1].start_seconds >= 15


def test_process_and_ask_flow_with_mocked_providers(monkeypatch):
    from api._app import rag as rag_module

    app.dependency_overrides[get_settings] = lambda: make_test_settings()

    monkeypatch.setattr(
        rag_module,
        "fetch_video_metadata",
        lambda vid: {
            "title": "Deep Work Demo",
            "author": "Test Channel",
            "thumbnail_url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
        },
    )
    monkeypatch.setattr(
        rag_module,
        "fetch_transcript_segments",
        lambda _vid, _settings: (
            [
                TranscriptSegment(
                    text="Visible mobile phones lower available cognitive capacity.",
                    start=12.0,
                    duration=6.0,
                ),
                TranscriptSegment(
                    text="Putting your phone in another room improves concentration.",
                    start=45.0,
                    duration=6.0,
                ),
            ],
            "en",
            51,
        ),
    )

    class FakeEmbeddings:
        provider_name = "huggingface-onnx"
        model_name = "sentence-transformers/all-MiniLM-L6-v2"

        def embed_texts(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, _text):
            return [1.0, 0.0, 0.0]

    monkeypatch.setattr(rag_module, "get_embedding_client", lambda *_a, **_kw: FakeEmbeddings())

    from langchain_core.runnables import RunnableLambda

    def fake_llm_fn(_prompt_value):
        return "Phones reduce attention even when face down."

    monkeypatch.setattr(rag_module, "_build_llm", lambda _settings: RunnableLambda(fake_llm_fn))

    client = TestClient(app)

    proc = client.post(
        "/api/process-video",
        json={"youtube_url": "https://www.youtube.com/watch?v=4Vz6L8B73i4"},
    )
    assert proc.status_code == 200
    proc_body = proc.json()
    assert proc_body["video_id"] == "4Vz6L8B73i4"
    assert proc_body["title"] == "Deep Work Demo"
    assert proc_body["chunk_count"] == 1
    assert proc_body["cached"] is False

    # Second call hits cache
    proc_cached = client.post(
        "/api/process-video",
        json={"youtube_url": "https://youtu.be/4Vz6L8B73i4"},
    )
    assert proc_cached.status_code == 200
    assert proc_cached.json()["cached"] is True

    # JSON response
    ask_json = client.post(
        "/api/ask",
        json={
            "video_id": "4Vz6L8B73i4",
            "question": "How do phones affect focus?",
            "chat_history": [],
            "stream": False,
        },
    )
    assert ask_json.status_code == 200
    ask_body = ask_json.json()
    assert "Phones reduce attention" in ask_body["answer"]
    assert ask_body["sources"][0]["timestamp_label"] == "00:12"

    # Streaming SSE response
    ask_sse = client.post(
        "/api/ask",
        json={
            "video_id": "4Vz6L8B73i4",
            "question": "Summarize?",
            "chat_history": [
                {"role": "user", "content": "How do phones affect focus?"},
                {"role": "assistant", "content": "Phones reduce attention."},
            ],
            "stream": True,
        },
    )
    assert ask_sse.status_code == 200
    assert "text/event-stream" in ask_sse.headers["content-type"]
    text = ask_sse.text
    assert "event: token" in text
    assert "event: done" in text
    done_line = [line for line in text.splitlines() if line.startswith("data:")][-1]
    done_payload = json.loads(done_line.replace("data:", "", 1).strip())
    assert done_payload["sources"][0]["start_seconds"] == 12


def test_disabled_transcripts_returns_422(monkeypatch):
    from api._app import youtube as yt_module

    app.dependency_overrides[get_settings] = lambda: make_test_settings()

    class DisabledYttApi:
        def list(self, video_id):
            from youtube_transcript_api import TranscriptsDisabled

            raise TranscriptsDisabled(video_id)

    monkeypatch.setattr(yt_module, "YouTubeTranscriptApi", lambda *a, **kw: DisabledYttApi())
    monkeypatch.setattr(
        yt_module,
        "fetch_video_metadata",
        lambda vid: {"title": "Disabled", "author": "Ch", "thumbnail_url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"},
    )

    client = TestClient(app)
    res = client.post(
        "/api/process-video",
        json={"youtube_url": "https://www.youtube.com/watch?v=4Vz6L8B73i4"},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "TRANSCRIPTS_DISABLED"


def test_missing_groq_key_returns_500():
    app.dependency_overrides[get_settings] = lambda: make_test_settings(groq_api_key="")
    client = TestClient(app)
    res = client.post(
        "/api/ask",
        json={"video_id": "4Vz6L8B73i4", "question": "What is this about?", "stream": False},
    )
    assert res.status_code == 500
    assert res.json()["error"]["code"] == "MISSING_API_KEY"


def test_vector_cosine_ranking():
    from api._app.vector_store import IndexedChunk, VideoIndex, search_similar

    idx = VideoIndex(
        video_id="4Vz6L8B73i4",
        title="Test",
        author="Author",
        thumbnail_url="https://example.com/thumb.jpg",
        language="en",
        duration_seconds=60,
        embedding_provider="huggingface",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        chunks=[
            IndexedChunk(chunk_index=0, text="unrelated", start_seconds=0, end_seconds=10),
            IndexedChunk(chunk_index=1, text="exact match", start_seconds=10, end_seconds=20),
        ],
        embeddings=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )
    hits = search_similar(idx, [1.0, 0.0, 0.0], k=2)
    assert hits[0][0].chunk_index == 1
    assert hits[0][1] == pytest.approx(1.0, rel=1e-5)


def test_hf_api_mode_surfaces_402_without_fallback(monkeypatch):
    from api._app import embeddings as emb_module

    class CreditsExhaustedClient:
        def __init__(self, **_kwargs):
            pass

        def feature_extraction(self, *_args, **_kwargs):
            raise RuntimeError("402 Payment Required: Purchase pre-paid credits")

    monkeypatch.setattr(emb_module, "InferenceClient", CreditsExhaustedClient)
    provider = emb_module.HuggingFaceInferenceEmbeddings(
        api_key="hf_test",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    with pytest.raises(AppError) as exc_info:
        provider.embed_texts(["hello"])
    assert exc_info.value.status_code == 402
    assert exc_info.value.code == "EMBEDDING_CREDITS_EXHAUSTED"

