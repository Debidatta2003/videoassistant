"""YouTube URL validation, metadata retrieval, and timestamped transcript chunking."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (
    AgeRestricted,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeRequestFailed,
    YouTubeTranscriptApi,
)
from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig

from .config import AppError, Settings
from .schemas import VIDEO_ID_PATTERN

ALLOWED_YOUTUBE_HOSTS = {
    "youtu.be",
    "www.youtu.be",
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

PREFERRED_ENGLISH_LANGS = ["en", "en-US", "en-GB", "en-CA", "en-AU"]


@dataclass(frozen=True)
class TranscriptSegment:
    """Single transcript snippet with timing metadata."""

    text: str
    start: float
    duration: float


@dataclass(frozen=True)
class TranscriptChunk:
    """Chunked transcript segment mapped back to video timestamps."""

    chunk_index: int
    text: str
    start_seconds: int
    end_seconds: int


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS for display."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def extract_video_id(youtube_url: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or ID."""
    candidate = youtube_url.strip()
    if VIDEO_ID_PATTERN.match(candidate):
        return candidate

    normalized = candidate if "://" in candidate else f"https://{candidate}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_YOUTUBE_HOSTS:
        raise AppError(
            400,
            "INVALID_YOUTUBE_URL",
            "Please provide a valid YouTube URL (youtube.com/watch?v=..., youtu.be/..., or /shorts/...).",
        )

    video_id: str | None = None
    path_parts = [part for part in parsed.path.split("/") if part]

    if host in {"youtu.be", "www.youtu.be"}:
        video_id = path_parts[0] if path_parts else None
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live", "v"}:
        video_id = path_parts[1]
    elif "v" in parse_qs(parsed.query):
        video_id = parse_qs(parsed.query).get("v", [None])[0]

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise AppError(
            400,
            "INVALID_YOUTUBE_URL",
            "Could not extract a valid 11-character YouTube video ID from that URL.",
        )

    return video_id


def fetch_video_metadata(video_id: str) -> dict[str, str]:
    """Fetch public YouTube title/author via oEmbed with safe fallback."""
    fallback = {
        "title": f"YouTube Video ({video_id})",
        "author": "YouTube",
        "thumbnail_url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
    }
    oembed_url = (
        "https://www.youtube.com/oembed"
        f"?url=https://www.youtube.com/watch?v={video_id}&format=json"
    )
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(oembed_url)
            if response.status_code != 200:
                return fallback
            data = response.json()
            return {
                "title": str(data.get("title") or fallback["title"]),
                "author": str(data.get("author_name") or fallback["author"]),
                "thumbnail_url": str(data.get("thumbnail_url") or fallback["thumbnail_url"]),
            }
    except Exception:
        return fallback


def _build_proxy_config(settings: Settings):
    if settings.webshare_proxy_username and settings.webshare_proxy_password:
        return WebshareProxyConfig(
            proxy_username=settings.webshare_proxy_username,
            proxy_password=settings.webshare_proxy_password,
        )
    if settings.ytt_proxy_http or settings.ytt_proxy_https:
        return GenericProxyConfig(
            http_url=settings.ytt_proxy_http or None,
            https_url=settings.ytt_proxy_https or None,
        )
    return None


def _select_transcript(transcript_list):
    """Select preferred English transcript, or fall back to translated/available transcript."""
    try:
        return transcript_list.find_transcript(PREFERRED_ENGLISH_LANGS)
    except NoTranscriptFound:
        pass

    available = list(transcript_list)
    if not available:
        raise NoTranscriptFound("unknown", PREFERRED_ENGLISH_LANGS, transcript_list)

    # Prefer manually created transcripts over auto-generated ones.
    available.sort(key=lambda item: item.is_generated)
    chosen = available[0]
    if chosen.is_translatable:
        try:
            return chosen.translate("en")
        except Exception:
            return chosen
    return chosen


def fetch_transcript_segments(
    video_id: str, settings: Settings
) -> tuple[list[TranscriptSegment], str, int]:
    """Fetch transcript snippets with start/duration metadata for a YouTube video."""
    proxy_config = _build_proxy_config(settings)
    ytt_api = YouTubeTranscriptApi(proxy_config=proxy_config) if proxy_config else YouTubeTranscriptApi()

    try:
        transcript_list = ytt_api.list(video_id)
        selected = _select_transcript(transcript_list)
        fetched = selected.fetch()
        language = getattr(fetched, "language_code", None) or getattr(selected, "language_code", "en")
    except InvalidVideoId as exc:
        raise AppError(400, "INVALID_VIDEO_ID", "Invalid YouTube video ID.") from exc
    except (VideoUnavailable, VideoUnplayable) as exc:
        raise AppError(
            404,
            "VIDEO_UNAVAILABLE",
            "This YouTube video is unavailable, private, or cannot be played.",
        ) from exc
    except AgeRestricted as exc:
        raise AppError(
            422,
            "AGE_RESTRICTED",
            "This video is age-restricted and its transcript cannot be accessed.",
        ) from exc
    except TranscriptsDisabled as exc:
        raise AppError(
            422,
            "TRANSCRIPTS_DISABLED",
            "Transcripts/captions are disabled for this YouTube video.",
        ) from exc
    except NoTranscriptFound as exc:
        raise AppError(
            422,
            "NO_TRANSCRIPT_FOUND",
            "No usable transcript or caption track was found for this video.",
        ) from exc
    except (IpBlocked, RequestBlocked, PoTokenRequired) as exc:
        raise AppError(
            503,
            "YOUTUBE_BLOCKED",
            "YouTube blocked the transcript request from this server IP. Configure optional proxy variables or try again later.",
        ) from exc
    except YouTubeRequestFailed as exc:
        raise AppError(
            502,
            "YOUTUBE_FETCH_FAILED",
            f"Failed to fetch transcript from YouTube: {exc}",
        ) from exc
    except Exception as exc:
        raise AppError(
            502,
            "TRANSCRIPT_ERROR",
            f"Unexpected error retrieving video transcript: {exc}",
        ) from exc

    segments: list[TranscriptSegment] = []
    max_end = 0.0
    for item in fetched:
        text = " ".join(str(item.text).split())
        if not text:
            continue
        start = float(getattr(item, "start", 0.0) or 0.0)
        duration = float(getattr(item, "duration", 0.0) or 0.0)
        max_end = max(max_end, start + duration)
        segments.append(TranscriptSegment(text=text, start=start, duration=duration))

    if not segments:
        raise AppError(
            422,
            "EMPTY_TRANSCRIPT",
            "The transcript for this video is empty.",
        )

    return segments, str(language), int(round(max_end))


def build_timestamped_chunks(
    segments: list[TranscriptSegment],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TranscriptChunk]:
    """Split transcript text using RecursiveCharacterTextSplitter while retaining timestamps."""
    parts: list[str] = []
    char_starts: list[int] = []
    cursor = 0

    for idx, seg in enumerate(segments):
        if idx > 0:
            parts.append(" ")
            cursor += 1
        char_starts.append(cursor)
        parts.append(seg.text)
        cursor += len(seg.text)

    full_text = "".join(parts)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_chunks = splitter.split_text(full_text)

    chunks: list[TranscriptChunk] = []
    search_from = 0

    for chunk_idx, chunk_text in enumerate(raw_chunks):
        window_start = max(0, search_from - chunk_overlap - 64)
        pos = full_text.find(chunk_text, window_start)
        if pos == -1:
            pos = full_text.find(chunk_text)
        if pos == -1:
            pos = search_from

        end_pos = min(len(full_text) - 1, pos + max(0, len(chunk_text) - 1))
        start_seg_idx = max(0, bisect_right(char_starts, pos) - 1)
        end_seg_idx = max(start_seg_idx, bisect_right(char_starts, end_pos) - 1)

        start_sec = int(segments[start_seg_idx].start)
        end_seg = segments[end_seg_idx]
        end_sec = max(start_sec, int(round(end_seg.start + end_seg.duration)))

        chunks.append(
            TranscriptChunk(
                chunk_index=chunk_idx,
                text=chunk_text,
                start_seconds=start_sec,
                end_seconds=end_sec,
            )
        )
        search_from = pos + len(chunk_text)

    return chunks
