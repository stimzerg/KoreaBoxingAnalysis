import { type ChangeEvent, type DragEvent, type PointerEvent, type MouseEvent, useEffect, useRef, useState } from "react";
import {
  analyzeSession,
  ApiClientError,
  createRingPreset,
  createSession,
  listRingPresets,
  patchRingPresetById,
  pickVideoDialog,
  uploadSessionVideo,
} from "../api/client";
import { JobProgressBar } from "../components/JobProgressBar";
import { DATE_SOURCE_LABELS, formatDurationMs } from "../components/labels";
import {
  DEFAULT_BLUE_NAME,
  DEFAULT_RED_NAME,
  type Corner,
  type JobStage,
  type Point2D,
  type RingCalibration,
  type RingPresetRow,
  type SessionRow,
} from "../types/api";

export interface UploadCalibratePageProps {
  onOpenSession?: (sessionId: string) => void;
}

type ToolMode = "drag" | "sequentialCorners" | "redPost" | "bluePost";

const SVG_WIDTH = 1000;
const SVG_HEIGHT = 500;
const CORNER_LABELS = ["좌상 (TL)", "우상 (TR)", "우하 (BR)", "좌하 (BL)"] as const;

const DEFAULT_CALIBRATION: RingCalibration = {
  corners: [
    { x: 0.15, y: 0.24 },
    { x: 0.85, y: 0.24 },
    { x: 0.92, y: 0.88 },
    { x: 0.08, y: 0.88 },
  ],
  width_m: 5.5,
  height_m: 5.5,
  red_post: { x: 0.15, y: 0.24 },
  blue_post: { x: 0.92, y: 0.88 },
};

function cloneCalibration(c: RingCalibration): RingCalibration {
  return {
    corners: [
      { ...c.corners[0] },
      { ...c.corners[1] },
      { ...c.corners[2] },
      { ...c.corners[3] },
    ],
    width_m: c.width_m,
    height_m: c.height_m,
    red_post: { ...c.red_post },
    blue_post: { ...c.blue_post },
  };
}

function clamp01(val: number): number {
  return Math.round(Math.max(0, Math.min(1, val)) * 10000) / 10000;
}

function toNormalizedPoint(
  clientX: number,
  clientY: number,
  svgEl: SVGSVGElement,
): Point2D {
  const rect = svgEl.getBoundingClientRect();
  const w = rect.width || SVG_WIDTH;
  const h = rect.height || SVG_HEIGHT;
  const safeX = Number.isFinite(clientX) ? clientX : rect.left;
  const safeY = Number.isFinite(clientY) ? clientY : rect.top;
  return {
    x: clamp01((safeX - rect.left) / w),
    y: clamp01((safeY - rect.top) / h),
  };
}

export function UploadCalibratePage({ onOpenSession }: UploadCalibratePageProps) {
  const [videoPath, setVideoPath] = useState("");
  const [redName, setRedName] = useState("");
  const [blueName, setBlueName] = useState("");
  const [redProfileId, setRedProfileId] = useState("");
  const [blueProfileId, setBlueProfileId] = useState("");
  const [recordedDate, setRecordedDate] = useState("");
  const [primaryCorner, setPrimaryCorner] = useState<"" | Corner>("");

  const [presets, setPresets] = useState<RingPresetRow[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [presetName, setPresetName] = useState("");
  const [calibration, setCalibration] = useState<RingCalibration>(() =>
    cloneCalibration(DEFAULT_CALIBRATION),
  );
  const [calibrationDirty, setCalibrationDirty] = useState(false);

  const [toolMode, setToolMode] = useState<ToolMode>("drag");
  const [nextCornerIdx, setNextCornerIdx] = useState(0);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [framePreviewUrl, setFramePreviewUrl] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [registeredSession, setRegisteredSession] = useState<SessionRow | null>(null);
  const [activeJob, setActiveJob] = useState<{ jobId: string; stage: JobStage } | null>(
    null,
  );

  const svgRef = useRef<SVGSVGElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let active = true;
    listRingPresets()
      .then((list) => {
        if (!active) return;
        setPresets(list);
      })
      .catch(() => {
        // Non-blocking; presets can still be created
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (framePreviewUrl) {
        URL.revokeObjectURL(framePreviewUrl);
      }
    };
  }, [framePreviewUrl]);

  const handleNativePick = async () => {
    setError(null);
    setNotice(null);
    try {
      const res = await pickVideoDialog();
      if (!res.cancelled && res.video_path) {
        setVideoPath(res.video_path);
        setNotice(`선택된 파일: ${res.video_path}`);
      }
    } catch (err) {
      if (
        err instanceof ApiClientError &&
        (err.status === 501 || err.code === "NATIVE_DIALOG_UNSUPPORTED")
      ) {
        setNotice(
          "Windows 환경에서만 네이티브 파일 선택창을 지원합니다. 아래 영상 파일 경로 입력 또는 드래그&드롭 업로드를 이용해 주세요.",
        );
      } else if (err instanceof ApiClientError) {
        setError(`파일 선택 실패 (${err.code}): ${err.message}`);
      } else {
        setError("네이티브 파일 선택창을 열 수 없습니다.");
      }
    }
  };

  const handleUploadFile = async (file: File) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const session = await uploadSessionVideo({
        file,
        red_display_name: redName.trim() || undefined,
        blue_display_name: blueName.trim() || undefined,
        red_profile_id: redProfileId.trim() || undefined,
        blue_profile_id: blueProfileId.trim() || undefined,
        ring_preset_id: selectedPresetId || undefined,
        recorded_date: recordedDate.trim() || undefined,
        primary_corner: primaryCorner || undefined,
      });
      setRegisteredSession(session);
      setActiveJob(null);
      setNotice(`업로드 완료: ${file.name}`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`업로드 실패 (${err.code}): ${err.message}`);
      } else {
        setError("영상 업로드 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
    e.target.value = "";
  };

  const handleRegisterPath = async () => {
    const trimmedPath = videoPath.trim();
    if (!trimmedPath) {
      setError("영상 파일 경로를 입력하거나 업로드해 주세요.");
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const session = await createSession({
        video_path: trimmedPath,
        red_display_name: redName.trim() || undefined,
        blue_display_name: blueName.trim() || undefined,
        red_profile_id: redProfileId.trim() || undefined,
        blue_profile_id: blueProfileId.trim() || undefined,
        primary_corner: primaryCorner || undefined,
        ring_preset_id: selectedPresetId || undefined,
        calibration: cloneCalibration(calibration),
        recorded_date: recordedDate.trim() || undefined,
      });
      setRegisteredSession(session);
      setActiveJob(null);
      setNotice(`세션 등록 완료: ${session.red_display_name} vs ${session.blue_display_name}`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`세션 등록 실패 (${err.code}): ${err.message}`);
      } else {
        setError("세션 등록 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleAnalyze = async () => {
    if (!registeredSession) return;
    setBusy(true);
    setError(null);
    try {
      const res = await analyzeSession(registeredSession.id);
      setActiveJob({ jobId: res.job_id, stage: res.stage });
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`분석 시작 실패 (${err.code}): ${err.message}`);
      } else {
        setError("분석 작업을 시작하지 못했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleSelectPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    const found = presets.find((p) => p.id === presetId);
    if (found) {
      setPresetName(found.name);
      setCalibration(cloneCalibration(found.calibration));
      setCalibrationDirty(false);
      setNotice(`프리셋 적용: ${found.name}`);
    }
  };

  const handleSaveNewPreset = async () => {
    const trimmedName = presetName.trim();
    if (!trimmedName) {
      setError("저장할 프리셋 이름을 입력해 주세요.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const saved = await createRingPreset({
        name: trimmedName,
        calibration: cloneCalibration(calibration),
      });
      setPresets((prev) => [...prev.filter((p) => p.id !== saved.id), saved]);
      setSelectedPresetId(saved.id);
      setPresetName(saved.name);
      setCalibrationDirty(false);
      setNotice(`새 프리셋 '${saved.name}' 저장 완료`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`프리셋 저장 실패 (${err.code}): ${err.message}`);
      } else {
        setError("프리셋 저장 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleUpdatePreset = async () => {
    if (!selectedPresetId) {
      setError("수정할 프리셋을 먼저 선택해 주세요.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const updated = await patchRingPresetById(selectedPresetId, {
        name: presetName.trim() || undefined,
        calibration: cloneCalibration(calibration),
      });
      setPresets((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      setPresetName(updated.name);
      setCalibrationDirty(false);
      setNotice(`프리셋 '${updated.name}' 수정 완료`);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`프리셋 수정 실패 (${err.code}): ${err.message}`);
      } else {
        setError("프리셋 수정 중 오류가 발생했습니다.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleFrameImageChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (framePreviewUrl) {
      URL.revokeObjectURL(framePreviewUrl);
    }
    setFramePreviewUrl(URL.createObjectURL(file));
    e.target.value = "";
  };

  const updateCorner = (idx: number, pt: Point2D) => {
    setCalibration((prev) => {
      const next: [Point2D, Point2D, Point2D, Point2D] = [
        { ...prev.corners[0] },
        { ...prev.corners[1] },
        { ...prev.corners[2] },
        { ...prev.corners[3] },
      ];
      next[idx] = pt;
      return { ...prev, corners: next };
    });
    setCalibrationDirty(true);
  };

  const handleCornerPointerDown = (
    idx: number,
    e: PointerEvent<SVGCircleElement>,
  ) => {
    e.stopPropagation();
    setToolMode("drag");
    setDraggingIdx(idx);
    try {
      if (typeof e.currentTarget.setPointerCapture === "function") {
        e.currentTarget.setPointerCapture(e.pointerId);
      }
    } catch {
      // Ignore environments without pointer capture support (e.g., jsdom)
    }
  };

  const handleSvgPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (draggingIdx === null || !svgRef.current) return;
    updateCorner(draggingIdx, toNormalizedPoint(e.clientX, e.clientY, svgRef.current));
  };

  const handleSvgPointerUp = () => {
    setDraggingIdx(null);
  };

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    if (!svgRef.current || draggingIdx !== null) return;
    const pt = toNormalizedPoint(e.clientX, e.clientY, svgRef.current);
    if (toolMode === "redPost") {
      setCalibration((prev) => ({ ...prev, red_post: pt }));
      setCalibrationDirty(true);
      setToolMode("drag");
    } else if (toolMode === "bluePost") {
      setCalibration((prev) => ({ ...prev, blue_post: pt }));
      setCalibrationDirty(true);
      setToolMode("drag");
    } else if (toolMode === "sequentialCorners") {
      updateCorner(nextCornerIdx, pt);
      if (nextCornerIdx >= 3) {
        setNextCornerIdx(0);
        setToolMode("drag");
      } else {
        setNextCornerIdx((prev) => prev + 1);
      }
    }
  };

  const polygonPoints = calibration.corners
    .map((p) => `${p.x * SVG_WIDTH},${p.y * SVG_HEIGHT}`)
    .join(" ");

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">영상 업로드 & 링 설정</h1>
          <p className="page-subtitle">
            스파링 영상을 등록하고 링 바닥 4코너 및 홍·청 기둥 좌표를 보정한 뒤 분석을 시작합니다.
          </p>
        </div>
      </header>

      {notice ? <div className="notice-banner">{notice}</div> : null}
      {error ? <div className="error-banner">{error}</div> : null}

      <div className="upload-layout">
        <section className="panel-card" aria-label="영상 등록">
          <h2 className="panel-title">1. 영상 등록 및 선수 정보</h2>

          <div className="form-row-inline">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleNativePick}
              disabled={busy}
            >
              네이티브 파일 선택
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
            >
              브라우저에서 파일 선택
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              className="sr-only"
              onChange={handleFileInputChange}
            />
          </div>

          <div
            data-testid="upload-dropzone"
            className={`dropzone ${isDragOver ? "is-dragover" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <strong>여기에 영상 파일을 드래그&드롭하거나 클릭하여 업로드</strong>
            <span className="muted-text">MP4, MOV, MKV, AVI, WebM 지원</span>
            {calibrationDirty ? (
              <span className="dropzone-hint">
                수정된 링 좌표를 업로드에 적용하려면 먼저 우측에서 프리셋으로 저장·선택하세요.
              </span>
            ) : null}
          </div>

          <div className="field-grid">
            <div className="field-group field-full">
              <label htmlFor="video-path-input">영상 파일 경로</label>
              <input
                id="video-path-input"
                type="text"
                value={videoPath}
                onChange={(e) => setVideoPath(e.target.value)}
                placeholder="예: D:\Sparring\2026-12-28_sparring.mp4"
              />
            </div>

            <div className="field-group">
              <label htmlFor="red-name-input" className="label-red">
                홍코너 이름
              </label>
              <input
                id="red-name-input"
                type="text"
                value={redName}
                onChange={(e) => setRedName(e.target.value)}
                placeholder={`${DEFAULT_RED_NAME} (미입력 기본값)`}
              />
            </div>

            <div className="field-group">
              <label htmlFor="blue-name-input" className="label-blue">
                청코너 이름
              </label>
              <input
                id="blue-name-input"
                type="text"
                value={blueName}
                onChange={(e) => setBlueName(e.target.value)}
                placeholder={`${DEFAULT_BLUE_NAME} (미입력 기본값)`}
              />
            </div>

            <div className="field-group">
              <label htmlFor="recorded-date-input">촬영일 (선택)</label>
              <input
                id="recorded-date-input"
                type="date"
                value={recordedDate}
                onChange={(e) => setRecordedDate(e.target.value)}
              />
              <span className="field-hint">
                비워두면 메타데이터·파일명·수정 시각 순으로 자동 추출
              </span>
            </div>

            <div className="field-group">
              <label htmlFor="primary-corner-select">주요 분석 코너</label>
              <select
                id="primary-corner-select"
                value={primaryCorner}
                onChange={(e) => setPrimaryCorner(e.target.value as "" | Corner)}
              >
                <option value="">균형 분석 (미지정)</option>
                <option value="Red">홍코너 중심</option>
                <option value="Blue">청코너 중심</option>
              </select>
            </div>
          </div>

          <details className="optional-details">
            <summary>선택: 선수 프로필 ID 연결 (미션 자동 채점용)</summary>
            <div className="field-grid">
              <div className="field-group">
                <label htmlFor="red-profile-input">홍코너 프로필 ID</label>
                <input
                  id="red-profile-input"
                  type="text"
                  value={redProfileId}
                  onChange={(e) => setRedProfileId(e.target.value)}
                  placeholder="선택 입력"
                />
              </div>
              <div className="field-group">
                <label htmlFor="blue-profile-input">청코너 프로필 ID</label>
                <input
                  id="blue-profile-input"
                  type="text"
                  value={blueProfileId}
                  onChange={(e) => setBlueProfileId(e.target.value)}
                  placeholder="선택 입력"
                />
              </div>
            </div>
          </details>

          <div className="panel-footer-actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleRegisterPath}
              disabled={busy}
            >
              경로로 세션 등록
            </button>
          </div>

          {registeredSession ? (
            <div className="registered-card" aria-label="등록된 세션 정보">
              <div className="registered-header">
                <strong>등록된 세션</strong>
                <span className="status-badge status-registered">
                  {DATE_SOURCE_LABELS[registeredSession.date_source]}
                </span>
              </div>
              <div className="registered-matchup">
                <span className="corner-pill pill-red">
                  {registeredSession.red_display_name}
                </span>
                <span className="muted-text">vs</span>
                <span className="corner-pill pill-blue">
                  {registeredSession.blue_display_name}
                </span>
              </div>
              <dl className="meta-dl">
                <div>
                  <dt>촬영일</dt>
                  <dd>{registeredSession.recorded_date}</dd>
                </div>
                <div>
                  <dt>길이</dt>
                  <dd>{formatDurationMs(registeredSession.duration_ms)}</dd>
                </div>
                <div>
                  <dt>해상도</dt>
                  <dd>
                    {registeredSession.width > 0 && registeredSession.height > 0
                      ? `${registeredSession.width}×${registeredSession.height}`
                      : "자동 감지 대기"}
                  </dd>
                </div>
              </dl>
              <div className="registered-actions">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={handleAnalyze}
                  disabled={busy}
                >
                  분석 시작
                </button>
                {onOpenSession ? (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => onOpenSession(registeredSession.id)}
                  >
                    세션 화면 이동
                  </button>
                ) : null}
              </div>
            </div>
          ) : null}

          {activeJob && registeredSession ? (
            <JobProgressBar
              jobId={activeJob.jobId}
              sessionId={registeredSession.id}
              initialStage={activeJob.stage}
              onOpenSession={onOpenSession}
            />
          ) : null}
        </section>

        <section className="panel-card" aria-label="링 캘리브레이션">
          <h2 className="panel-title">2. 링 바닥 4코너 & 홍·청 기둥 보정</h2>

          <div className="preset-bar">
            <div className="field-group">
              <label htmlFor="preset-select">링 프리셋 불러오기</label>
              <select
                id="preset-select"
                value={selectedPresetId}
                onChange={(e) => handleSelectPreset(e.target.value)}
              >
                <option value="">프리셋 선택…</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="field-group">
              <label htmlFor="preset-name-input">프리셋 이름</label>
              <input
                id="preset-name-input"
                type="text"
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                placeholder="예: A관 중앙링"
              />
            </div>
          </div>

          <div className="form-row-inline">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleSaveNewPreset}
              disabled={busy}
            >
              새 프리셋 저장
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={handleUpdatePreset}
              disabled={busy || !selectedPresetId}
            >
              선택 프리셋 업데이트
            </button>
            <label className="btn btn-ghost btn-sm file-btn-label">
              대표 프레임 이미지 불러오기
              <input
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={handleFrameImageChange}
              />
            </label>
          </div>

          <div className="tool-toggle-bar" role="group" aria-label="캘리브레이션 도구">
            <button
              type="button"
              className={`tool-btn ${toolMode === "drag" ? "is-active" : ""}`}
              onClick={() => setToolMode("drag")}
            >
              꼭짓점 드래그
            </button>
            <button
              type="button"
              className={`tool-btn ${toolMode === "sequentialCorners" ? "is-active" : ""}`}
              onClick={() => {
                setNextCornerIdx(0);
                setToolMode("sequentialCorners");
              }}
            >
              4코너 순차 클릭
            </button>
            <button
              type="button"
              className={`tool-btn tool-red ${toolMode === "redPost" ? "is-active" : ""}`}
              onClick={() => setToolMode("redPost")}
            >
              홍 기둥 지정
            </button>
            <button
              type="button"
              className={`tool-btn tool-blue ${toolMode === "bluePost" ? "is-active" : ""}`}
              onClick={() => setToolMode("bluePost")}
            >
              청 기둥 지정
            </button>
          </div>

          <p className="field-hint">
            {toolMode === "redPost"
              ? "화면 위 홍코너 기둥 위치를 클릭하세요."
              : toolMode === "bluePost"
                ? "화면 위 청코너 기둥 위치를 클릭하세요."
                : toolMode === "sequentialCorners"
                  ? `순서대로 링 바닥 코너를 클릭하세요 (다음: ${CORNER_LABELS[nextCornerIdx]}).`
                  : "4개의 꼭짓점을 드래그하여 원근 보정 영역을 미세 조정하세요."}
          </p>

          <div className="calibration-stage">
            <svg
              ref={svgRef}
              data-testid="ring-calibration-svg"
              className={`calibration-svg mode-${toolMode}`}
              viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
              onPointerMove={handleSvgPointerMove}
              onPointerUp={handleSvgPointerUp}
              onPointerLeave={handleSvgPointerUp}
              onClick={handleSvgClick}
              aria-label="링 4코너 캘리브레이션 캔버스"
            >
              {framePreviewUrl ? (
                <image
                  href={framePreviewUrl}
                  x="0"
                  y="0"
                  width={SVG_WIDTH}
                  height={SVG_HEIGHT}
                  preserveAspectRatio="xMidYMid slice"
                />
              ) : (
                <g className="ring-backdrop">
                  <rect x="0" y="0" width={SVG_WIDTH} height={SVG_HEIGHT} fill="#0e1524" />
                  {[1, 2, 3, 4].map((i) => (
                    <line
                      key={`h-${i}`}
                      x1="0"
                      y1={i * 100}
                      x2={SVG_WIDTH}
                      y2={i * 100}
                      stroke="#1f2c44"
                      strokeDasharray="6 6"
                    />
                  ))}
                  {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => (
                    <line
                      key={`v-${i}`}
                      x1={i * 100}
                      y1="0"
                      x2={i * 100}
                      y2={SVG_HEIGHT}
                      stroke="#1f2c44"
                      strokeDasharray="6 6"
                    />
                  ))}
                  <text
                    x={SVG_WIDTH / 2}
                    y={SVG_HEIGHT / 2}
                    textAnchor="middle"
                    fill="#64748b"
                    fontSize="18"
                  >
                    링 바닥 4코너 가이드 (대표 프레임을 불러오거나 좌표를 직접 보정)
                  </text>
                </g>
              )}

              <polygon
                points={polygonPoints}
                fill="rgba(59, 130, 246, 0.14)"
                stroke="#f8fafc"
                strokeWidth="2.5"
                strokeDasharray="8 5"
              />

              {/* Red & Blue corner post markers */}
              <g data-testid="red-post-marker" className="post-marker">
                <circle
                  cx={calibration.red_post.x * SVG_WIDTH}
                  cy={calibration.red_post.y * SVG_HEIGHT}
                  r="14"
                  fill="rgba(239, 68, 68, 0.35)"
                  stroke="#ef4444"
                  strokeWidth="3"
                />
                <text
                  x={calibration.red_post.x * SVG_WIDTH}
                  y={calibration.red_post.y * SVG_HEIGHT + 5}
                  textAnchor="middle"
                  fill="#ffffff"
                  fontSize="11"
                  fontWeight="700"
                >
                  홍
                </text>
              </g>

              <g data-testid="blue-post-marker" className="post-marker">
                <circle
                  cx={calibration.blue_post.x * SVG_WIDTH}
                  cy={calibration.blue_post.y * SVG_HEIGHT}
                  r="14"
                  fill="rgba(59, 130, 246, 0.35)"
                  stroke="#3b82f6"
                  strokeWidth="3"
                />
                <text
                  x={calibration.blue_post.x * SVG_WIDTH}
                  y={calibration.blue_post.y * SVG_HEIGHT + 5}
                  textAnchor="middle"
                  fill="#ffffff"
                  fontSize="11"
                  fontWeight="700"
                >
                  청
                </text>
              </g>

              {/* Draggable 4 corner vertices */}
              {calibration.corners.map((pt, idx) => (
                <g key={idx}>
                  <circle
                    data-testid={`corner-handle-${idx}`}
                    cx={pt.x * SVG_WIDTH}
                    cy={pt.y * SVG_HEIGHT}
                    r="11"
                    fill={draggingIdx === idx ? "#f59e0b" : "#f8fafc"}
                    stroke="#0f172a"
                    strokeWidth="2.5"
                    className="corner-handle"
                    onPointerDown={(e) => handleCornerPointerDown(idx, e)}
                  />
                  <text
                    x={pt.x * SVG_WIDTH}
                    y={pt.y * SVG_HEIGHT - 16}
                    textAnchor="middle"
                    fill="#e2e8f0"
                    fontSize="12"
                    fontWeight="600"
                    className="handle-label"
                  >
                    {idx + 1}
                  </text>
                </g>
              ))}
            </svg>
          </div>

          <div className="coords-summary">
            <div className="dims-row">
              <div className="field-group">
                <label htmlFor="ring-width-input">링 가로 (m)</label>
                <input
                  id="ring-width-input"
                  type="number"
                  step="0.1"
                  min="2"
                  max="12"
                  value={calibration.width_m}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (Number.isFinite(val)) {
                      setCalibration((prev) => ({ ...prev, width_m: val }));
                      setCalibrationDirty(true);
                    }
                  }}
                />
              </div>
              <div className="field-group">
                <label htmlFor="ring-height-input">링 세로 (m)</label>
                <input
                  id="ring-height-input"
                  type="number"
                  step="0.1"
                  min="2"
                  max="12"
                  value={calibration.height_m}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (Number.isFinite(val)) {
                      setCalibration((prev) => ({ ...prev, height_m: val }));
                      setCalibrationDirty(true);
                    }
                  }}
                />
              </div>
            </div>

            <div className="coords-grid">
              {calibration.corners.map((c, idx) => (
                <div key={idx} className="coord-chip">
                  <span>{CORNER_LABELS[idx]}</span>
                  <code>
                    ({c.x.toFixed(2)}, {c.y.toFixed(2)})
                  </code>
                </div>
              ))}
              <div className="coord-chip chip-red">
                <span>홍 기둥</span>
                <code>
                  ({calibration.red_post.x.toFixed(2)}, {calibration.red_post.y.toFixed(2)})
                </code>
              </div>
              <div className="coord-chip chip-blue">
                <span>청 기둥</span>
                <code>
                  ({calibration.blue_post.x.toFixed(2)}, {calibration.blue_post.y.toFixed(2)})
                </code>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
