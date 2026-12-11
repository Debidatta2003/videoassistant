"""RAG orchestration preserving the original ChatGroq + grounded transcript prompt logic."""

from __future__ import annotations

import json
from collections.abc import Iterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from .config import AppError, Settings
from .embeddings import get_embedding_client
from .schemas import AskRequest, AskResponse, ChatMessage, ProcessVideoResponse, SourceSnippet
from .vector_store import IndexedChunk, VideoIndex, search_similar, vector_cache
from .youtube import (
    build_timestamped_chunks,
    extract_video_id,
    fetch_transcript_segments,
    fetch_video_metadata,
    format_timestamp,
)

RAG_PROMPT = PromptTemplate(
    template="""
You are a helpful assistant answering questions about a YouTube video.
Answer ONLY from the provided transcript context.
If the context is insufficient to answer the question, just say you don't know based on the transcript.
When helpful, structure your response cleanly with concise markdown headings or bullet points.

{history_block}Transcript Context:
{context}

Question: {question}
""".strip(),
    input_variables=["history_block", "context", "question"],
)


def _build_llm(settings: Settings) -> ChatGroq:
    if not settings.groq_api_key:
        raise AppError(
            500,
            "MISSING_API_KEY",
            "GROQ_API_KEY is not configured in environment variables.",
        )
    return ChatGroq(
        groq_api_key=settings.groq_api_key,
        model_name=settings.groq_model,
        temperature=settings.temperature,
    )


def _format_history(chat_history: list[ChatMessage]) -> str:
    if not chat_history:
        return ""
    recent = chat_history[-6:]
    lines = [
        f"{'User' if msg.role == 'user' else 'Assistant'}: {msg.content}"
        for msg in recent
    ]
    return "Recent Conversation:\n" + "\n".join(lines) + "\n\n"


def _build_retrieval_query(question: str, chat_history: list[ChatMessage]) -> str:
    """Enrich short follow-up questions with the last user topic without an extra LLM call."""
    if len(question.split()) >= 7 or not chat_history:
        return question
    prior_user_msgs = [msg.content for msg in chat_history if msg.role == "user"]
    if not prior_user_msgs:
        return question
    return f"{prior_user_msgs[-1]} {question}"


def _format_context(hits: list[tuple[IndexedChunk, float]]) -> str:
    sections = [
        f"[{format_timestamp(chunk.start_seconds)}] {chunk.text}"
        for chunk, _ in hits
    ]
    return "\n\n".join(sections)


def _to_source_snippets(hits: list[tuple[IndexedChunk, float]]) -> list[SourceSnippet]:
    sources: list[SourceSnippet] = []
    for chunk, score in hits:
        preview = chunk.text.strip()
        if len(preview) > 240:
            preview = preview[:237].rstrip() + "..."
        sources.append(
            SourceSnippet(
                chunk_index=chunk.chunk_index,
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                timestamp_label=format_timestamp(chunk.start_seconds),
                snippet=preview,
                score=round(score, 4),
            )
        )
    return sources


def index_youtube_video(
    youtube_url_or_id: str, settings: Settings, force_refresh: bool = False
) -> tuple[VideoIndex, bool]:
    """Fetch transcript, embed chunks with Hugging Face embeddings, and cache VideoIndex."""
    video_id = extract_video_id(youtube_url_or_id)
    embed_client = get_embedding_client(settings)

    if not force_refresh:
        cached = vector_cache.get(video_id, settings)
        if (
            cached is not None
            and cached.embedding_provider == embed_client.provider_name
            and cached.embedding_model == embed_client.model_name
        ):
            return cached, True

    metadata = fetch_video_metadata(video_id)
    segments, language, duration_seconds = fetch_transcript_segments(video_id, settings)
    chunks = build_timestamped_chunks(
        segments,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    vectors = embed_client.embed_texts([chunk.text for chunk in chunks])

    indexed_chunks = [
        IndexedChunk(
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            start_seconds=chunk.start_seconds,
            end_seconds=chunk.end_seconds,
        )
        for chunk in chunks
    ]
    video_index = VideoIndex(
        video_id=video_id,
        title=metadata["title"],
        author=metadata["author"],
        thumbnail_url=metadata["thumbnail_url"],
        language=language,
        duration_seconds=duration_seconds,
        embedding_provider=embed_client.provider_name,
        embedding_model=embed_client.model_name,
        chunks=indexed_chunks,
        embeddings=vectors,
    )
    vector_cache.set(video_index, settings)
    return video_index, False


def process_video(youtube_url: str, settings: Settings) -> ProcessVideoResponse:
    """Process a YouTube URL and return indexing status + video metadata."""
    video_index, was_cached = index_youtube_video(youtube_url, settings)
    return ProcessVideoResponse(
        video_id=video_index.video_id,
        title=video_index.title,
        author=video_index.author,
        thumbnail_url=video_index.thumbnail_url,
        status="ready",
        language=video_index.language,
        chunk_count=len(video_index.chunks),
        duration_seconds=video_index.duration_seconds,
        cached=was_cached,
    )


def prepare_rag_context(
    request: AskRequest, settings: Settings
) -> tuple[ChatGroq, dict[str, str], list[SourceSnippet]]:
    """Ensure video is indexed, retrieve top-k transcript chunks, and build chain inputs."""
    llm = _build_llm(settings)
    video_index, _ = index_youtube_video(request.video_id, settings)

    embed_client = get_embedding_client(settings)
    retrieval_query = _build_retrieval_query(request.question, request.chat_history)
    query_vector = embed_client.embed_query(retrieval_query)
    hits = search_similar(video_index, query_vector, k=settings.top_k)

    prompt_inputs = {
        "history_block": _format_history(request.chat_history),
        "context": _format_context(hits),
        "question": request.question,
    }
    sources = _to_source_snippets(hits)
    return llm, prompt_inputs, sources


def ask_sync(request: AskRequest, settings: Settings) -> AskResponse:
    """Execute the grounded RAG chain synchronously and return structured JSON."""
    llm, prompt_inputs, sources = prepare_rag_context(request, settings)
    chain = RAG_PROMPT | llm | StrOutputParser()
    try:
        answer = chain.invoke(prompt_inputs)
    except Exception as exc:
        raise AppError(
            502,
            "LLM_ERROR",
            f"Failed to generate answer from Groq LLM: {exc}",
        ) from exc
    return AskResponse(video_id=request.video_id, answer=answer, sources=sources)


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_rag_events(
    llm: ChatGroq,
    prompt_inputs: dict[str, str],
    sources: list[SourceSnippet],
    video_id: str,
) -> Iterator[str]:
    """Stream LLM tokens as Server-Sent Events followed by grounded source citations."""
    chain = RAG_PROMPT | llm | StrOutputParser()
    try:
        for chunk in chain.stream(prompt_inputs):
            if chunk:
                yield _sse_event("token", {"text": chunk})
        yield _sse_event(
            "done",
            {
                "video_id": video_id,
                "sources": [source.model_dump() for source in sources],
            },
        )
    except Exception as exc:
        yield _sse_event(
            "error",
            {
                "code": "LLM_STREAM_ERROR",
                "message": f"Streaming response failed: {exc}",
            },
        )
