export type IndexingStatus = "idle" | "loading" | "processing" | "ready" | "error";

export interface HealthResponse {
  status: "ok";
  llm_provider: string;
  llm_model: string;
  embedding_provider: string;
  cache_backend: string;
}

export interface VideoMetadata {
  video_id: string;
  title: string;
  author: string;
  thumbnail_url: string;
  status: "ready";
  language: string;
  chunk_count: number;
  duration_seconds: number;
  cached: boolean;
}

export interface SourceSnippet {
  chunk_index: number;
  start_seconds: number;
  end_seconds: number;
  timestamp_label: string;
  snippet: string;
  score: number;
}

export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceSnippet[];
  isStreaming?: boolean;
  isError?: boolean;
}

export interface ApiErrorPayload {
  detail?: string;
  error?: {
    code?: string;
    message?: string;
  };
}
