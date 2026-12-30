import type {
  AiProviderConfigView,
  AiProvidersListResponse,
  AnalyzeOptions,
  ApiErrorBody,
  CalendarDaySummary,
  CancelJobResponse,
  CreateRingPresetRequest,
  CreateSessionRequest,
  DownloadArtifactResponse,
  EnqueueJobResponse,
  ExportClipRequest,
  ExportClipResponse,
  JobEvent,
  JobStatus,
  ListSessionsQuery,
  PatchRingPresetRequest,
  PatchRoundsRequest,
  PickVideoResponse,
  PosesResponse,
  RecoachRequest,
  RecomputeResponse,
  RingPresetRow,
  RoleModelEntry,
  RuntimeStatusResponse,
  SessionDetailResponse,
  SessionRow,
  SwapCornersRequest,
  SwapCornersResponse,
  TestAiProviderRequest,
  TestAiProviderResponse,
  TrendsResponse,
  UploadSessionParams,
  UpsertAiProviderRequest,
} from "../types/api";

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
  }
}

function buildQuery(params: Record<string, string | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    const trimmed = value?.trim();
    if (trimmed) {
      sp.set(key, trimmed);
    }
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : "";
}

async function parseError(res: Response): Promise<ApiClientError> {
  const contentType = res.headers.get("Content-Type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      const body = (await res.json()) as Partial<ApiErrorBody>;
      if (typeof body.error === "string") {
        return new ApiClientError(
          res.status,
          typeof body.code === "string" ? body.code : `HTTP_${res.status}`,
          body.error,
        );
      }
    } catch {
      // Fall through to generic status message
    }
  }
  const text = await res.text().catch(() => "");
  return new ApiClientError(
    res.status,
    `HTTP_${res.status}`,
    text || `요청이 실패했습니다 (HTTP ${res.status})`,
  );
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = init === undefined ? await fetch(url) : await fetch(url, init);
  if (!res.ok) {
    throw await parseError(res);
  }
  return (await res.json()) as T;
}

function jsonInit(method: string, body?: unknown): RequestInit {
  if (body === undefined) {
    return { method };
  }
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

// --- Sessions ---

export function listSessions(query: ListSessionsQuery = {}): Promise<SessionRow[]> {
  return requestJson<SessionRow[]>(
    `/api/sessions${buildQuery({
      from: query.from,
      to: query.to,
      name: query.name,
      profile_id: query.profile_id,
    })}`,
  );
}

export function createSession(req: CreateSessionRequest): Promise<SessionRow> {
  return requestJson<SessionRow>("/api/sessions", jsonInit("POST", req));
}

export function uploadSessionVideo(params: UploadSessionParams): Promise<SessionRow> {
  const form = new FormData();
  form.append("file", params.file);
  if (params.red_display_name?.trim()) {
    form.append("red_display_name", params.red_display_name.trim());
  }
  if (params.blue_display_name?.trim()) {
    form.append("blue_display_name", params.blue_display_name.trim());
  }
  if (params.red_profile_id?.trim()) {
    form.append("red_profile_id", params.red_profile_id.trim());
  }
  if (params.blue_profile_id?.trim()) {
    form.append("blue_profile_id", params.blue_profile_id.trim());
  }
  if (params.ring_preset_id?.trim()) {
    form.append("ring_preset_id", params.ring_preset_id.trim());
  }
  if (params.recorded_date?.trim()) {
    form.append("recorded_date", params.recorded_date.trim());
  }
  if (params.primary_corner) {
    form.append("primary_corner", params.primary_corner);
  }
  return requestJson<SessionRow>("/api/sessions/upload", {
    method: "POST",
    body: form,
  });
}

export function pickVideoDialog(): Promise<PickVideoResponse> {
  return requestJson<PickVideoResponse>("/api/dialog/pick-video", {
    method: "POST",
  });
}

export function getSessionDetail(sessionId: string): Promise<SessionDetailResponse> {
  return requestJson<SessionDetailResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
  );
}

export function getSessionVideoUrl(
  sessionId: string,
  variant?: "original" | "proxy",
): string {
  const qs = variant ? `?variant=${encodeURIComponent(variant)}` : "";
  return `/api/sessions/${encodeURIComponent(sessionId)}/video${qs}`;
}

export function getSessionPoses(
  sessionId: string,
  roundId?: string,
): Promise<PosesResponse> {
  return requestJson<PosesResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/poses${buildQuery({
      round_id: roundId,
    })}`,
  );
}

export function patchSessionRounds(
  sessionId: string,
  req: PatchRoundsRequest,
): Promise<RecomputeResponse> {
  return requestJson<RecomputeResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/rounds`,
    jsonInit("PATCH", req),
  );
}

export function swapSessionCorners(
  sessionId: string,
  req: SwapCornersRequest,
): Promise<SwapCornersResponse> {
  return requestJson<SwapCornersResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/swap-corners`,
    jsonInit("POST", req),
  );
}

export function exportSessionClip(
  sessionId: string,
  req: ExportClipRequest,
): Promise<ExportClipResponse> {
  return requestJson<ExportClipResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/clips`,
    jsonInit("POST", req),
  );
}

export function analyzeSession(
  sessionId: string,
  opts?: AnalyzeOptions,
): Promise<EnqueueJobResponse> {
  return requestJson<EnqueueJobResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/analyze`,
    jsonInit("POST", opts),
  );
}

export function recoachSession(
  sessionId: string,
  req?: RecoachRequest,
): Promise<EnqueueJobResponse> {
  return requestJson<EnqueueJobResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/recoach`,
    jsonInit("POST", req),
  );
}

export function listJobs(params?: {
  session_id?: string;
  active_only?: boolean;
}): Promise<JobStatus[]> {
  const qs = buildQuery({
    session_id: params?.session_id,
    active_only:
      params?.active_only !== undefined ? String(params.active_only) : undefined,
  });
  return requestJson<JobStatus[]>(`/api/jobs${qs}`);
}

export function cancelJob(jobId: string): Promise<CancelJobResponse> {
  return requestJson<CancelJobResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" },
  );
}

// --- Ring Presets ---

export function listRingPresets(): Promise<RingPresetRow[]> {
  return requestJson<RingPresetRow[]>("/api/ring-presets");
}

export function createRingPreset(req: CreateRingPresetRequest): Promise<RingPresetRow> {
  return requestJson<RingPresetRow>("/api/ring-presets", jsonInit("POST", req));
}

export function patchRingPreset(req: PatchRingPresetRequest): Promise<RingPresetRow> {
  return requestJson<RingPresetRow>("/api/ring-presets", jsonInit("PATCH", req));
}

export function patchRingPresetById(
  presetId: string,
  req: PatchRingPresetRequest,
): Promise<RingPresetRow> {
  return requestJson<RingPresetRow>(
    `/api/ring-presets/${encodeURIComponent(presetId)}`,
    jsonInit("PATCH", req),
  );
}

// --- Calendar, Trends, Role Models ---

export function getCalendar(month: string): Promise<CalendarDaySummary[]> {
  return requestJson<CalendarDaySummary[]>(
    `/api/calendar${buildQuery({ month })}`,
  );
}

export function getTrends(
  query: { profile_id?: string; from?: string; to?: string } = {},
): Promise<TrendsResponse> {
  return requestJson<TrendsResponse>(
    `/api/trends${buildQuery({
      profile_id: query.profile_id,
      from: query.from,
      to: query.to,
    })}`,
  );
}

export function getRoleModels(tag?: string): Promise<RoleModelEntry[]> {
  return requestJson<RoleModelEntry[]>(
    `/api/role-models${buildQuery({ tag })}`,
  );
}

// --- AI Providers ---

export function listAiProviders(): Promise<AiProvidersListResponse> {
  return requestJson<AiProvidersListResponse>("/api/ai/providers");
}

export function upsertAiProvider(
  providerId: string,
  req: UpsertAiProviderRequest,
): Promise<AiProviderConfigView> {
  return requestJson<AiProviderConfigView>(
    `/api/ai/providers/${encodeURIComponent(providerId)}`,
    jsonInit("PUT", req),
  );
}

export function testAiProvider(
  req: TestAiProviderRequest,
): Promise<TestAiProviderResponse> {
  return requestJson<TestAiProviderResponse>(
    "/api/ai/providers/test",
    jsonInit("POST", req),
  );
}

// --- Runtime Manager ---

export function getRuntimeStatus(): Promise<RuntimeStatusResponse> {
  return requestJson<RuntimeStatusResponse>("/api/runtime/status");
}

export function downloadRuntimeArtifact(
  artifactId: string,
): Promise<DownloadArtifactResponse> {
  return requestJson<DownloadArtifactResponse>(
    "/api/runtime/download",
    jsonInit("POST", { artifact_id: artifactId }),
  );
}

// --- WebSocket /api/ws/jobs ---

export interface JobsWsOptions {
  sessionId?: string;
  jobId?: string;
  onEvent: (event: JobEvent) => void;
  onStatusChange?: (status: "connecting" | "open" | "closed" | "error") => void;
  reconnect?: boolean;
  initialBackoffMs?: number;
  maxBackoffMs?: number;
}

export interface JobsWsHandle {
  close: () => void;
}

export function buildJobsWsUrl(opts: { sessionId?: string; jobId?: string }): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = window.location.host || "127.0.0.1:8765";
  const qs = buildQuery({
    session_id: opts.sessionId,
    job_id: opts.jobId,
  });
  return `${protocol}//${host}/api/ws/jobs${qs}`;
}

export function connectJobsWebSocket(opts: JobsWsOptions): JobsWsHandle {
  const allowReconnect = opts.reconnect ?? true;
  const initialBackoff = opts.initialBackoffMs ?? 1000;
  const maxBackoff = opts.maxBackoffMs ?? 10000;

  let socket: WebSocket | null = null;
  let closedByUser = false;
  let attempt = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const openSocket = () => {
    if (closedByUser) return;
    opts.onStatusChange?.("connecting");
    const ws = new WebSocket(
      buildJobsWsUrl({ sessionId: opts.sessionId, jobId: opts.jobId }),
    );
    socket = ws;

    ws.onopen = () => {
      attempt = 0;
      opts.onStatusChange?.("open");
    };

    ws.onmessage = (msg) => {
      if (typeof msg.data !== "string") return;
      try {
        const parsed = JSON.parse(msg.data) as JobEvent;
        if (parsed && typeof parsed.stage === "string" && typeof parsed.job_id === "string") {
          opts.onEvent(parsed);
        }
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onerror = () => {
      opts.onStatusChange?.("error");
    };

    ws.onclose = () => {
      opts.onStatusChange?.("closed");
      if (!closedByUser && allowReconnect) {
        const delay = Math.min(initialBackoff * 2 ** attempt, maxBackoff);
        attempt += 1;
        timer = setTimeout(openSocket, delay);
      }
    };
  };

  openSocket();

  return {
    close: () => {
      closedByUser = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      if (socket) {
        socket.close();
        socket = null;
      }
    },
  };
}
