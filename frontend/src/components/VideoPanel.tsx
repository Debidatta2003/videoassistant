import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Database,
  Globe,
  Layers,
  Loader2,
  PlaySquare,
} from "lucide-react";
import { formatDuration } from "../lib/api";
import type { IndexingStatus, VideoMetadata } from "../types/api";

interface VideoPanelProps {
  video: VideoMetadata | null;
  previewVideoId: string | null;
  status: IndexingStatus;
  errorMessage: string | null;
  seekSeconds: number | null;
  seekVersion: number;
  onSelectSample?: (url: string) => void;
}

const STATUS_BADGE: Record<
  IndexingStatus,
  { label: string; classes: string; spin?: boolean }
> = {
  idle: {
    label: "Waiting for video",
    classes: "border-zinc-700/80 bg-zinc-800/70 text-zinc-300",
  },
  loading: {
    label: "Loading",
    classes: "border-sky-500/30 bg-sky-500/10 text-sky-300",
    spin: true,
  },
  processing: {
    label: "Processing Transcript",
    classes: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    spin: true,
  },
  ready: {
    label: "Ready",
    classes: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  },
  error: {
    label: "Error",
    classes: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  },
};

export function VideoPanel({
  video,
  previewVideoId,
  status,
  errorMessage,
  seekSeconds,
  seekVersion,
  onSelectSample,
}: VideoPanelProps) {
  const badge = STATUS_BADGE[status];
  const activeVideoId = video?.video_id ?? previewVideoId;

  const embedSrc = video
    ? `https://www.youtube.com/embed/${video.video_id}?rel=0${
        seekSeconds !== null && seekVersion > 0
          ? `&start=${seekSeconds}&autoplay=1`
          : ""
      }`
    : null;

  return (
    <section className="flex flex-col gap-4 rounded-2xl border border-zinc-800/80 bg-zinc-900/55 p-4 shadow-xl shadow-black/30 sm:p-5">
      {/* Status Header */}
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-zinc-400">
          <PlaySquare className="h-4 w-4 text-zinc-400" />
          <span>Video Context</span>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${badge.classes}`}
        >
          {badge.spin ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : status === "ready" ? (
            <CheckCircle2 className="h-3.5 w-3.5" />
          ) : status === "error" ? (
            <AlertCircle className="h-3.5 w-3.5" />
          ) : (
            <span className="h-1.5 w-1.5 rounded-full bg-zinc-400" />
          )}
          <span>{badge.label}</span>
        </span>
      </div>

      {/* Responsive 16:9 Player or Preview */}
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950">
        {embedSrc ? (
          <iframe
            key={`${video?.video_id ?? ""}-${seekVersion}`}
            src={embedSrc}
            title={video?.title ?? "YouTube Video Player"}
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowFullScreen
            className="h-full w-full border-0"
          />
        ) : activeVideoId ? (
          <div className="relative h-full w-full">
            <img
              src={`https://i.ytimg.com/vi/${activeVideoId}/hqdefault.jpg`}
              alt="YouTube thumbnail preview"
              className="h-full w-full object-cover opacity-80"
            />
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-zinc-950/55 p-4 text-center backdrop-blur-[2px]">
              {status === "loading" || status === "processing" ? (
                <>
                  <Loader2 className="mb-2.5 h-8 w-8 animate-spin text-emerald-400" />
                  <p className="text-sm font-medium text-zinc-100">
                    {status === "loading"
                      ? "Fetching video transcript…"
                      : "Chunking & indexing transcript vectors…"}
                  </p>
                </>
              ) : (
                <>
                  <p className="text-sm font-medium text-zinc-100">
                    Valid YouTube video detected
                  </p>
                  <p className="mt-1 text-xs text-zinc-300">
                    Click <span className="font-semibold text-emerald-300">Load Video</span> to index its transcript
                  </p>
                </>
              )}
            </div>
          </div>
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-3 p-6 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-zinc-800 bg-zinc-900 text-zinc-400">
              <PlaySquare className="h-6 w-6" />
            </div>
            <div>
              <p className="text-sm font-medium text-zinc-200">
                No video loaded yet
              </p>
              <p className="mt-1 max-w-xs text-xs leading-relaxed text-zinc-400">
                Paste any YouTube link above to embed the video and build a
                searchable transcript index.
              </p>
            </div>
            {onSelectSample && (
              <button
                type="button"
                onClick={() =>
                  onSelectSample("https://www.youtube.com/watch?v=4Vz6L8B73i4")
                }
                className="mt-1 rounded-lg border border-zinc-700/80 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-emerald-500/40 hover:bg-zinc-800 hover:text-emerald-300"
              >
                Try sample video
              </button>
            )}
          </div>
        )}
      </div>

      {/* Video Metadata or Error Detail */}
      {status === "error" && errorMessage && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs leading-relaxed text-rose-200"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMessage}</span>
        </div>
      )}

      {video ? (
        <div className="space-y-3">
          <div>
            <h2 className="line-clamp-2 text-base font-semibold leading-snug text-zinc-50">
              {video.title}
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">{video.author}</p>
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            <div className="flex items-center gap-2 rounded-xl border border-zinc-800/90 bg-zinc-950/70 px-3 py-2">
              <Layers className="h-3.5 w-3.5 text-emerald-400" />
              <div className="min-w-0">
                <p className="text-[10px] uppercase tracking-wider text-zinc-500">
                  Chunks
                </p>
                <p className="truncate text-xs font-medium text-zinc-200">
                  {video.chunk_count} indexed
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-zinc-800/90 bg-zinc-950/70 px-3 py-2">
              <Clock className="h-3.5 w-3.5 text-cyan-400" />
              <div className="min-w-0">
                <p className="text-[10px] uppercase tracking-wider text-zinc-500">
                  Duration
                </p>
                <p className="truncate text-xs font-medium text-zinc-200">
                  {formatDuration(video.duration_seconds)}
                </p>
              </div>
            </div>

            <div className="col-span-2 flex items-center gap-2 rounded-xl border border-zinc-800/90 bg-zinc-950/70 px-3 py-2 sm:col-span-1">
              {video.cached ? (
                <Database className="h-3.5 w-3.5 text-violet-400" />
              ) : (
                <Globe className="h-3.5 w-3.5 text-amber-400" />
              )}
              <div className="min-w-0">
                <p className="text-[10px] uppercase tracking-wider text-zinc-500">
                  Transcript
                </p>
                <p className="truncate text-xs font-medium text-zinc-200">
                  {video.language.toUpperCase()}
                  {video.cached ? " · cached" : ""}
                </p>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-zinc-800/60 bg-zinc-950/50 p-3 text-xs leading-relaxed text-zinc-400">
          Answers are strictly grounded in retrieved transcript segments with
          clickable timestamps so you can jump straight to the exact moment in
          the video.
        </div>
      )}
    </section>
  );
}
