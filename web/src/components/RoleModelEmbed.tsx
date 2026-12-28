import { useEffect, useRef, useState } from "react";
import type { RoleModelEntry } from "../types/api";

const YOUTUBE_ID_PATTERN = /^[A-Za-z0-9_-]{11}$/;

export function isValidYoutubeVideoId(raw: string | null | undefined): boolean {
  if (typeof raw !== "string") return false;
  return YOUTUBE_ID_PATTERN.test(raw.trim());
}

function buildSafeFallbackUrl(entry: RoleModelEntry, startSec: number): string {
  const trimmedId = entry.youtube_video_id.trim();
  if (isValidYoutubeVideoId(trimmedId)) {
    return startSec > 0
      ? `https://www.youtube.com/watch?v=${trimmedId}&t=${startSec}s`
      : `https://www.youtube.com/watch?v=${trimmedId}`;
  }
  const query = `${entry.boxer_name} ${entry.title}`.trim() || "복싱 트레이닝";
  return `https://www.youtube.com/results?search_query=${encodeURIComponent(query)}`;
}

export interface RoleModelEmbedProps {
  entry: RoleModelEntry;
}

export function RoleModelEmbed({ entry }: RoleModelEmbedProps) {
  const [embedError, setEmbedError] = useState(false);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);

  useEffect(() => {
    setEmbedError(false);
  }, [entry.id, entry.youtube_video_id, entry.embed_allowed]);

  const trimmedId = entry.youtube_video_id.trim();
  const validId = isValidYoutubeVideoId(trimmedId);
  const startSec = Number.isFinite(entry.start_sec)
    ? Math.max(0, Math.floor(entry.start_sec))
    : 0;
  const canEmbed = entry.embed_allowed === true && validId && !embedError;
  const externalUrl = buildSafeFallbackUrl(entry, startSec);
  const embedSrc = `https://www.youtube-nocookie.com/embed/${trimmedId}?start=${startSec}&rel=0`;

  useEffect(() => {
    const iframe = iframeRef.current;
    if (!iframe || !canEmbed) return;
    const handleErr = () => setEmbedError(true);
    iframe.addEventListener("error", handleErr);
    return () => iframe.removeEventListener("error", handleErr);
  }, [canEmbed, embedSrc]);

  return (
    <article className="role-model-card">
      <header className="role-model-header">
        <div>
          <strong className="role-model-boxer">{entry.boxer_name}</strong>
          <h4 className="role-model-title">{entry.title}</h4>
        </div>
        <div className="role-model-tags">
          {entry.skill_tags.slice(0, 3).map((tag) => (
            <span key={tag} className="tag-chip">
              {tag}
            </span>
          ))}
        </div>
      </header>

      <p className="role-model-focus">{entry.coaching_focus_ko}</p>

      {canEmbed ? (
        <div className="role-model-player">
          <div className="iframe-aspect">
            <iframe
              ref={iframeRef}
              src={embedSrc}
              title={entry.title}
              loading="lazy"
              sandbox="allow-scripts allow-same-origin allow-presentation"
              allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
              allowFullScreen
              referrerPolicy="strict-origin-when-cross-origin"
              onError={() => setEmbedError(true)}
            />
          </div>
          <div className="role-model-embed-footer">
            <a
              href={externalUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-ghost btn-sm"
            >
              YouTube에서 열기
            </a>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setEmbedError(true)}
            >
              임베드 재생 오류(101/150) 전환
            </button>
          </div>
        </div>
      ) : (
        <div className="role-model-fallback">
          <p className="muted-text">
            {embedError
              ? "임베드 재생 오류(101/150 또는 오프라인)가 감지되어 외부 링크로 전환했습니다."
              : "임베드 불가 또는 미검증 영상 — 유튜브에서 직접 보기"}
          </p>
          <a
            href={externalUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="btn btn-secondary btn-sm"
          >
            YouTube에서 열기{!validId ? " (검색)" : ""}
          </a>
        </div>
      )}
    </article>
  );
}
