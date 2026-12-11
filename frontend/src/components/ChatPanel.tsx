import { useEffect, useRef, type KeyboardEvent } from "react";
import {
  AlertTriangle,
  CornerDownLeft,
  Loader2,
  MessageSquareText,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { ChatTurn, IndexingStatus, VideoMetadata } from "../types/api";
import { MessageBubble } from "./MessageBubble";

interface ChatPanelProps {
  video: VideoMetadata | null;
  status: IndexingStatus;
  messages: ChatTurn[];
  questionInput: string;
  onQuestionChange: (value: string) => void;
  onSendQuestion: (questionText?: string) => void;
  onClearChat: () => void;
  onSeekVideo: (seconds: number) => void;
  isGenerating: boolean;
  errorBanner: string | null;
  onDismissError: () => void;
}

const STARTER_CHIPS = [
  "Summarize this video",
  "Key takeaways & main points",
  "What actionable advice is shared?",
];

export function ChatPanel({
  video,
  status,
  messages,
  questionInput,
  onQuestionChange,
  onSendQuestion,
  onClearChat,
  onSeekVideo,
  isGenerating,
  errorBanner,
  onDismissError,
}: ChatPanelProps) {
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const canAsk = Boolean(video) && status === "ready" && !isGenerating;

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (canAsk && questionInput.trim()) {
        onSendQuestion();
      }
    }
  };

  return (
    <section className="flex min-h-[540px] flex-col overflow-hidden rounded-2xl border border-zinc-800/80 bg-zinc-900/55 shadow-xl shadow-black/30 lg:h-[calc(100vh-8.25rem)]">
      {/* Workspace Header */}
      <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-3.5 sm:px-5">
        <div className="flex items-center gap-2">
          <MessageSquareText className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold text-zinc-100">
            Transcript Q&amp;A
          </h2>
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            onClick={onClearChat}
            disabled={isGenerating}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950/60 px-2.5 py-1 text-xs font-medium text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-200 disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Clear</span>
          </button>
        )}
      </div>

      {/* Dismissible Error Banner */}
      {errorBanner && (
        <div
          role="alert"
          className="mx-4 mt-3 flex items-start justify-between gap-3 rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200 sm:mx-5"
        >
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <span className="leading-relaxed">{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss error"
            className="rounded p-0.5 text-rose-300/80 hover:bg-rose-500/20 hover:text-rose-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Conversation Thread / Empty State */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4 sm:px-5">
        {messages.length === 0 ? (
          <div className="flex h-full min-h-[280px] flex-col items-center justify-center text-center">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-emerald-500/25 bg-emerald-500/10 text-emerald-400">
              <Sparkles className="h-5 w-5" />
            </div>
            <h3 className="text-base font-semibold text-zinc-100">
              {video && status === "ready"
                ? "Transcript indexed & ready"
                : "Ask anything about a video"}
            </h3>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-400">
              {video && status === "ready"
                ? "Pick a starter prompt below or ask your own question. Answers cite the exact transcript moments."
                : "Load a YouTube video first, then explore summaries, key arguments, or specific details from the transcript."}
            </p>

            {/* Starter Question Chips */}
            <div className="mt-5 flex max-w-lg flex-wrap items-center justify-center gap-2">
              {STARTER_CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  disabled={!canAsk}
                  onClick={() => onSendQuestion(chip)}
                  className="rounded-full border border-zinc-700/80 bg-zinc-950/75 px-3.5 py-1.5 text-xs font-medium text-zinc-200 transition-all hover:border-emerald-500/50 hover:bg-emerald-500/10 hover:text-emerald-200 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:border-zinc-700/80 disabled:hover:bg-zinc-950/75 disabled:hover:text-zinc-200"
                >
                  {chip}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                onSeekVideo={onSeekVideo}
              />
            ))}
            <div ref={scrollEndRef} />
          </>
        )}
      </div>

      {/* Question Composer */}
      <div className="border-t border-zinc-800/80 bg-zinc-950/60 p-3.5 sm:px-5 sm:py-4">
        <div className="flex items-end gap-2.5 rounded-xl border border-zinc-800 bg-zinc-900/90 p-2 focus-within:border-emerald-500/50 focus-within:ring-2 focus-within:ring-emerald-500/15">
          <textarea
            rows={1}
            value={questionInput}
            onChange={(e) => onQuestionChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={!canAsk}
            placeholder={
              !video
                ? "Load a video to ask questions…"
                : isGenerating
                  ? "Generating answer…"
                  : "Ask about this video…"
            }
            aria-label="Ask a question about the video"
            className="max-h-32 min-h-[42px] flex-1 resize-none bg-transparent px-2 py-2.5 text-sm leading-5 text-zinc-100 placeholder-zinc-500 placeholder:truncate focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
          />

          <button
            type="button"
            disabled={!canAsk || !questionInput.trim()}
            onClick={() => onSendQuestion()}
            aria-label="Send question"
            className="inline-flex h-10 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 text-sm font-medium text-zinc-950 transition-all hover:bg-emerald-400 active:scale-[0.98] disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500"
          >
            {isGenerating ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <>
                <span className="hidden sm:inline">Ask</span>
                <CornerDownLeft className="h-4 w-4" />
              </>
            )}
          </button>
        </div>
        <p className="mt-1.5 px-1 text-[11px] text-zinc-500">
          Press <kbd className="rounded bg-zinc-800 px-1 py-0.5 text-[10px] text-zinc-300">Enter</kbd> to send ·{" "}
          <kbd className="rounded bg-zinc-800 px-1 py-0.5 text-[10px] text-zinc-300">Shift+Enter</kbd> for a new line
        </p>
      </div>
    </section>
  );
}
