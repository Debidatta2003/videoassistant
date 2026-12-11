import type { FormEvent } from "react";
import { CheckCircle2, Link2, Loader2, Sparkles, X, Youtube } from "lucide-react";
import type { IndexingStatus } from "../types/api";

interface HeaderBarProps {
  urlInput: string;
  onUrlChange: (value: string) => void;
  onSubmit: () => void;
  onClear: () => void;
  isValidUrl: boolean;
  validationMessage: string | null;
  status: IndexingStatus;
  activeModel?: string;
}

export function HeaderBar({
  urlInput,
  onUrlChange,
  onSubmit,
  onClear,
  isValidUrl,
  validationMessage,
  status,
  activeModel,
}: HeaderBarProps) {
  const isBusy = status === "loading" || status === "processing";

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!isBusy) {
      onSubmit();
    }
  };

  return (
    <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-zinc-950/85 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between lg:gap-6">
        {/* Brand Identity */}
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500/20 via-emerald-500/10 to-cyan-500/20 ring-1 ring-emerald-500/30">
              <Youtube className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-zinc-50">
                  TubeMind
                </h1>
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                  <Sparkles className="h-2.5 w-2.5" />
                  RAG
                </span>
              </div>
              <p className="text-xs text-zinc-400">
                Grounded Q&amp;A for YouTube transcripts
              </p>
            </div>
          </div>

          {activeModel && (
            <span className="hidden rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1 font-mono text-[11px] text-zinc-400 sm:inline-flex lg:hidden">
              {activeModel}
            </span>
          )}
        </div>

        {/* YouTube URL Form */}
        <form onSubmit={handleSubmit} className="w-full lg:max-w-2xl">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <div className="relative flex-1">
                <Link2 className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                <input
                  type="text"
                  value={urlInput}
                  onChange={(e) => onUrlChange(e.target.value)}
                  placeholder="Paste a YouTube URL (e.g. https://www.youtube.com/watch?v=...)"
                  aria-label="YouTube Video URL"
                  disabled={isBusy}
                  className={`w-full rounded-xl border bg-zinc-900/90 py-2.5 pl-10 pr-16 text-sm text-zinc-100 placeholder-zinc-500 transition-all focus:outline-none focus:ring-2 disabled:cursor-not-allowed disabled:opacity-60 ${
                    validationMessage
                      ? "border-rose-500/60 focus:border-rose-500 focus:ring-rose-500/20"
                      : isValidUrl
                        ? "border-emerald-500/50 focus:border-emerald-400 focus:ring-emerald-500/20"
                        : "border-zinc-800 focus:border-zinc-600 focus:ring-zinc-500/20"
                  }`}
                />

                <div className="absolute right-3 top-1/2 flex -translate-y-1/2 items-center gap-1.5">
                  {isValidUrl && !validationMessage && (
                    <CheckCircle2
                      className="h-4 w-4 text-emerald-400"
                      aria-label="Valid YouTube URL"
                    />
                  )}
                  {urlInput && !isBusy && (
                    <button
                      type="button"
                      onClick={onClear}
                      aria-label="Clear URL"
                      className="rounded-md p-0.5 text-zinc-500 transition-colors hover:bg-zinc-800 hover:text-zinc-200"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              <button
                type="submit"
                disabled={!urlInput.trim() || !isValidUrl || isBusy}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-medium text-zinc-950 shadow-lg shadow-emerald-500/15 transition-all hover:bg-emerald-400 active:scale-[0.98] disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500 disabled:shadow-none"
              >
                {isBusy ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span className="hidden sm:inline">Indexing…</span>
                  </>
                ) : (
                  <span>Load Video</span>
                )}
              </button>
            </div>

            {validationMessage && (
              <p role="alert" className="px-1 text-xs text-rose-400">
                {validationMessage}
              </p>
            )}
          </div>
        </form>
      </div>
    </header>
  );
}
