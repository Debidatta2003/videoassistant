import { useEffect, useMemo, useRef, useState } from "react";
import { ChatPanel } from "./components/ChatPanel";
import { HeaderBar } from "./components/HeaderBar";
import { VideoPanel } from "./components/VideoPanel";
import {
  ApiClientError,
  askVideoStream,
  extractYouTubeVideoId,
  fetchHealth,
  processVideoRequest,
} from "./lib/api";
import type {
  ChatTurn,
  HealthResponse,
  IndexingStatus,
  VideoMetadata,
} from "./types/api";

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function App() {
  const [urlInput, setUrlInput] = useState("");
  const [status, setStatus] = useState<IndexingStatus>("idle");
  const [video, setVideo] = useState<VideoMetadata | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatTurn[]>([]);
  const [questionInput, setQuestionInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [seekSeconds, setSeekSeconds] = useState<number | null>(null);
  const [seekVersion, setSeekVersion] = useState(0);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const processAbortRef = useRef<AbortController | null>(null);
  const askAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => {
        // Non-blocking; real API errors surface when user loads or asks.
      });

    return () => {
      processAbortRef.current?.abort();
      askAbortRef.current?.abort();
    };
  }, []);

  const previewVideoId = useMemo(
    () => extractYouTubeVideoId(urlInput),
    [urlInput]
  );

  const validationMessage = useMemo(() => {
    if (!urlInput.trim()) return null;
    if (!previewVideoId) {
      return "Enter a valid YouTube link (youtube.com/watch?v=..., youtu.be/..., or /shorts/...)";
    }
    return null;
  }, [urlInput, previewVideoId]);

  const handleUrlChange = (value: string) => {
    setUrlInput(value);
    if (status === "error") {
      setStatus(video ? "ready" : "idle");
      setVideoError(null);
    }
  };

  const handleClearUrl = () => {
    processAbortRef.current?.abort();
    askAbortRef.current?.abort();
    setUrlInput("");
    setVideo(null);
    setMessages([]);
    setQuestionInput("");
    setVideoError(null);
    setChatError(null);
    setSeekSeconds(null);
    setSeekVersion(0);
    setIsGenerating(false);
    setStatus("idle");
  };

  const loadVideo = async (overrideUrl?: string) => {
    const targetUrl = (overrideUrl ?? urlInput).trim();
    if (!extractYouTubeVideoId(targetUrl)) {
      setStatus("error");
      setVideoError("Please enter a valid YouTube URL before loading.");
      return;
    }

    processAbortRef.current?.abort();
    askAbortRef.current?.abort();

    const controller = new AbortController();
    processAbortRef.current = controller;

    setStatus("loading");
    setVideo(null);
    setVideoError(null);
    setChatError(null);
    setMessages([]);
    setSeekSeconds(null);
    setSeekVersion(0);
    setIsGenerating(false);

    const stageTimer = window.setTimeout(() => {
      setStatus((prev) => (prev === "loading" ? "processing" : prev));
    }, 550);

    try {
      const metadata = await processVideoRequest(targetUrl, controller.signal);
      window.clearTimeout(stageTimer);
      setVideo(metadata);
      setStatus("ready");
    } catch (err) {
      window.clearTimeout(stageTimer);
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      const message =
        err instanceof ApiClientError || err instanceof Error
          ? err.message
          : "Unable to process this YouTube video.";
      setStatus("error");
      setVideoError(message);
    }
  };

  const handleSelectSample = (sampleUrl: string) => {
    setUrlInput(sampleUrl);
    void loadVideo(sampleUrl);
  };

  const handleSeekVideo = (seconds: number) => {
    setSeekSeconds(seconds);
    setSeekVersion((v) => v + 1);
  };

  const handleSendQuestion = async (overrideQuestion?: string) => {
    if (!video || status !== "ready" || isGenerating) return;
    const text = (overrideQuestion ?? questionInput).trim();
    if (!text) return;

    const historySnapshot = messages
      .filter((msg) => !msg.isError && msg.content.trim().length > 0)
      .map((msg) => ({ role: msg.role, content: msg.content }));

    const userTurn: ChatTurn = {
      id: makeId(),
      role: "user",
      content: text,
    };
    const assistantId = makeId();
    const assistantPlaceholder: ChatTurn = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
    };

    if (!overrideQuestion) {
      setQuestionInput("");
    }
    setChatError(null);
    setIsGenerating(true);
    setMessages((prev) => [...prev, userTurn, assistantPlaceholder]);

    const controller = new AbortController();
    askAbortRef.current = controller;

    try {
      await askVideoStream(
        {
          video_id: video.video_id,
          question: text,
          chat_history: historySnapshot,
        },
        {
          onToken: (delta) => {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? { ...item, content: item.content + delta }
                  : item
              )
            );
          },
          onDone: (sources) => {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? {
                      ...item,
                      isStreaming: false,
                      sources,
                      content:
                        item.content.trim() ||
                        "I couldn't find enough context in the transcript to answer that.",
                    }
                  : item
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      const message =
        err instanceof ApiClientError || err instanceof Error
          ? err.message
          : "Failed to get an answer from the server.";
      setChatError(message);
      setMessages((prev) =>
        prev.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                isStreaming: false,
                isError: true,
                content: item.content || `**Error:** ${message}`,
              }
            : item
        )
      );
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Subtle ambient background accent */}
      <div className="pointer-events-none fixed inset-x-0 top-0 -z-10 h-80 bg-gradient-to-b from-emerald-500/[0.06] via-cyan-500/[0.03] to-transparent" />

      <HeaderBar
        urlInput={urlInput}
        onUrlChange={handleUrlChange}
        onSubmit={() => void loadVideo()}
        onClear={handleClearUrl}
        isValidUrl={Boolean(previewVideoId)}
        validationMessage={validationMessage}
        status={status}
        activeModel={health?.llm_model}
      />

      <main className="mx-auto max-w-7xl px-4 py-5 sm:px-6 lg:py-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
          <div className="lg:col-span-5">
            <VideoPanel
              video={video}
              previewVideoId={previewVideoId}
              status={status}
              errorMessage={videoError}
              seekSeconds={seekSeconds}
              seekVersion={seekVersion}
              onSelectSample={handleSelectSample}
            />
          </div>

          <div className="lg:col-span-7">
            <ChatPanel
              video={video}
              status={status}
              messages={messages}
              questionInput={questionInput}
              onQuestionChange={setQuestionInput}
              onSendQuestion={(q) => void handleSendQuestion(q)}
              onClearChat={() => {
                setMessages([]);
                setChatError(null);
              }}
              onSeekVideo={handleSeekVideo}
              isGenerating={isGenerating}
              errorBanner={chatError}
              onDismissError={() => setChatError(null)}
            />
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
