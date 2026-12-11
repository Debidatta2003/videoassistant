import type {
  ApiErrorPayload,
  HealthResponse,
  SourceSnippet,
  VideoMetadata,
} from "../types/api";

const VIDEO_ID_REGEX = /^[A-Za-z0-9_-]{11}$/;
const ALLOWED_HOSTS = new Set([
  "youtu.be",
  "www.youtu.be",
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtube-nocookie.com",
  "www.youtube-nocookie.com",
]);

export class ApiClientError extends Error {
  code?: string;
  status?: number;

  constructor(message: string, code?: string, status?: number) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
  }
}

export function extractYouTubeVideoId(input: string): string | null {
  const trimmed = input.trim();
  if (!trimmed) return null;
  if (VIDEO_ID_REGEX.test(trimmed)) return trimmed;

  const normalized = trimmed.includes("://") ? trimmed : `https://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(normalized);
  } catch {
    return null;
  }

  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_HOSTS.has(host)) return null;

  const parts = parsed.pathname.split("/").filter(Boolean);
  let candidate: string | null = null;

  if (host === "youtu.be" || host === "www.youtu.be") {
    candidate = parts[0] ?? null;
  } else if (parsed.pathname === "/watch") {
    candidate = parsed.searchParams.get("v");
  } else if (parts.length >= 2 && ["shorts", "embed", "live", "v"].includes(parts[0])) {
    candidate = parts[1];
  } else if (parsed.searchParams.has("v")) {
    candidate = parsed.searchParams.get("v");
  }

  return candidate && VIDEO_ID_REGEX.test(candidate) ? candidate : null;
}

export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  let message = `Request failed (${response.status})`;
  let code: string | undefined;

  try {
    const body = (await response.json()) as ApiErrorPayload;
    if (body?.error?.message) {
      message = body.error.message;
      code = body.error.code;
    } else if (typeof body?.detail === "string" && body.detail.trim()) {
      message = body.detail;
    } else if (Array.isArray(body?.detail)) {
      const first = body.detail[0] as { msg?: string } | undefined;
      if (first?.msg) message = first.msg;
    }
  } catch {
    if (response.statusText) {
      message = response.statusText;
    }
  }

  return new ApiClientError(message, code, response.status);
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as HealthResponse;
}

export async function processVideoRequest(
  youtubeUrl: string,
  signal?: AbortSignal
): Promise<VideoMetadata> {
  const response = await fetch("/api/process-video", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ youtube_url: youtubeUrl }),
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  return (await response.json()) as VideoMetadata;
}

export interface StreamCallbacks {
  onToken: (delta: string) => void;
  onDone: (sources: SourceSnippet[]) => void;
}

export async function askVideoStream(
  payload: {
    video_id: string;
    question: string;
    chat_history: Array<{ role: "user" | "assistant"; content: string }>;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, stream: true }),
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    const data = (await response.json()) as {
      answer: string;
      sources?: SourceSnippet[];
    };
    callbacks.onToken(data.answer);
    callbacks.onDone(data.sources ?? []);
    return;
  }

  if (!response.body) {
    throw new ApiClientError("Server returned an empty stream response.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let receivedDone = false;

  const processEventBlock = (rawBlock: string) => {
    const lines = rawBlock.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");

    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      return;
    }

    if (eventName === "token" && typeof parsed.text === "string") {
      callbacks.onToken(parsed.text);
    } else if (eventName === "done") {
      receivedDone = true;
      const sources = Array.isArray(parsed.sources)
        ? (parsed.sources as SourceSnippet[])
        : [];
      callbacks.onDone(sources);
    } else if (eventName === "error") {
      const msg =
        typeof parsed.message === "string"
          ? parsed.message
          : "Streaming response failed.";
      const code = typeof parsed.code === "string" ? parsed.code : undefined;
      throw new ApiClientError(msg, code);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary).trim();
      buffer = buffer.slice(boundary + 2);
      if (block) {
        processEventBlock(block);
      }
      boundary = buffer.indexOf("\n\n");
    }
  }

  if (buffer.trim()) {
    processEventBlock(buffer.trim());
  }

  if (!receivedDone) {
    callbacks.onDone([]);
  }
}
