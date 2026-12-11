import { useState } from "react";
import {
  Bot,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  User,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatTurn } from "../types/api";

interface MessageBubbleProps {
  message: ChatTurn;
  onSeekVideo: (seconds: number) => void;
}

export function MessageBubble({ message, onSeekVideo }: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);
  const [showSources, setShowSources] = useState(false);

  const isUser = message.role === "user";

  const handleCopy = async () => {
    if (!message.content) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  if (isUser) {
    return (
      <div className="flex justify-end gap-2.5">
        <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-emerald-500/25 bg-emerald-500/12 px-4 py-2.5 text-sm leading-relaxed text-zinc-100 shadow-sm">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
        <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/15 text-emerald-300">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  const hasSources = Boolean(message.sources && message.sources.length > 0);
  const showSkeleton = message.isStreaming && !message.content;

  return (
    <div className="flex items-start gap-2.5">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-zinc-700/80 bg-zinc-800/80 text-cyan-300">
        <Bot className="h-4 w-4" />
      </div>

      <div
        className={`group min-w-0 flex-1 rounded-2xl rounded-tl-sm border px-4 py-3 shadow-sm ${
          message.isError
            ? "border-rose-500/35 bg-rose-500/10 text-rose-200"
            : "border-zinc-800/90 bg-zinc-900/90 text-zinc-100"
        }`}
      >
        {showSkeleton ? (
          <div className="space-y-2.5 py-1" aria-label="Generating answer">
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 animate-bounce rounded-full bg-emerald-400 [animation-delay:-0.3s]" />
              <span className="h-2 w-2 animate-bounce rounded-full bg-emerald-400 [animation-delay:-0.15s]" />
              <span className="h-2 w-2 animate-bounce rounded-full bg-emerald-400" />
              <span className="ml-1.5 text-xs text-zinc-400">
                Searching transcript &amp; drafting answer…
              </span>
            </div>
            <div className="h-3 w-11/12 animate-pulse rounded bg-zinc-800" />
            <div className="h-3 w-4/5 animate-pulse rounded bg-zinc-800" />
          </div>
        ) : (
          <div className="markdown-body">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {message.content}
            </ReactMarkdown>
            {message.isStreaming && (
              <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-emerald-400 align-middle" />
            )}
          </div>
        )}

        {/* Footer actions: Copy & Timestamp Sources */}
        {!message.isStreaming && message.content && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/80 pt-2.5">
            <div className="flex flex-wrap items-center gap-1.5">
              {hasSources && (
                <>
                  {message.sources!.map((src) => (
                    <button
                      key={`${message.id}-chunk-${src.chunk_index}`}
                      type="button"
                      onClick={() => onSeekVideo(src.start_seconds)}
                      title={`Jump video to ${src.timestamp_label}`}
                      className="inline-flex items-center gap-1 rounded-md border border-zinc-700/80 bg-zinc-950/80 px-2 py-0.5 font-mono text-[11px] text-zinc-300 transition-colors hover:border-emerald-500/40 hover:bg-emerald-500/10 hover:text-emerald-300"
                    >
                      <Clock className="h-2.5 w-2.5" />
                      <span>{src.timestamp_label}</span>
                    </button>
                  ))}

                  <button
                    type="button"
                    onClick={() => setShowSources((prev) => !prev)}
                    className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium text-zinc-400 transition-colors hover:text-zinc-200"
                  >
                    <span>Snippets</span>
                    {showSources ? (
                      <ChevronUp className="h-3 w-3" />
                    ) : (
                      <ChevronDown className="h-3 w-3" />
                    )}
                  </button>
                </>
              )}
            </div>

            {!message.isError && (
              <button
                type="button"
                onClick={handleCopy}
                aria-label="Copy answer to clipboard"
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 px-2.5 py-1 text-[11px] font-medium text-zinc-400 transition-all hover:border-zinc-700 hover:text-zinc-100"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" />
                    <span className="text-emerald-300">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            )}
          </div>
        )}

        {/* Expandable Source Excerpts */}
        {showSources && hasSources && (
          <div className="mt-2.5 space-y-2 border-t border-zinc-800/60 pt-2.5">
            {message.sources!.map((src) => (
              <div
                key={`${message.id}-excerpt-${src.chunk_index}`}
                className="rounded-xl border border-zinc-800/80 bg-zinc-950/70 p-2.5 text-xs text-zinc-400"
              >
                <div className="mb-1 flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => onSeekVideo(src.start_seconds)}
                    className="font-mono text-[11px] font-medium text-emerald-400 hover:underline"
                  >
                    {src.timestamp_label}
                  </button>
                  <span className="font-mono text-[10px] text-zinc-500">
                    match {(src.score * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="leading-relaxed text-zinc-300">{src.snippet}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
