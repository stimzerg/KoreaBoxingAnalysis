import { useCallback, useEffect, useState } from "react";
import {
  ApiClientError,
  downloadRuntimeArtifact,
  getRuntimeStatus,
  listAiProviders,
  listSessions,
  recoachSession,
  testAiProvider,
  upsertAiProvider,
} from "../api/client";
import { JobProgressBar } from "../components/JobProgressBar";
import {
  formatBytes,
  PROVIDER_STATUS_LABELS,
  RUNTIME_STATE_LABELS,
} from "../components/labels";
import {
  getArtifactFriendlyLabel,
  getInstalledBundledGemmaModels,
  getMissingEssentialArtifactIds,
  getMissingLocalVisionAiIds,
  isPoseModelSelectable,
  normalizeSelectablePoseModelId,
  POSE_MODEL_OPTIONS,
  POSE_MODEL_STORAGE_KEY,
} from "../components/runtimeSetup";
import type {
  AiProviderConfigView,
  AiProviderType,
  DiscoveredProvider,
  RuntimeArtifactStatus,
  RuntimeStatusResponse,
  SessionRow,
} from "../types/api";

export interface SettingsPageProps {
  onBackToCalendar?: () => void;
  onOpenSession?: (sessionId: string) => void;
  onNavigateUpload?: () => void;
  onAiConfigChanged?: () => void;
}

const CLOUD_PROVIDERS: ReadonlyArray<{
  id: string;
  providerType: AiProviderType;
  label: string;
  defaultModel: string;
  needsBaseUrl?: boolean;
}> = [
  {
    id: "anthropic",
    providerType: "Anthropic",
    label: "Anthropic",
    defaultModel: "claude-sonnet-4-20250514",
  },
  {
    id: "openai",
    providerType: "OpenAi",
    label: "OpenAI",
    defaultModel: "gpt-4o",
  },
  {
    id: "gemini",
    providerType: "Gemini",
    label: "Gemini",
    defaultModel: "gemini-2.5-flash",
  },
  {
    id: "openai-compat",
    providerType: "OpenAiCompat",
    label: "OpenAI-Compatible",
    defaultModel: "default",
    needsBaseUrl: true,
  },
];

const RECOACH_PROVIDER_OPTIONS: ReadonlyArray<{
  id: string;
  label: string;
  requiresConsent: boolean;
  unsupportedReason?: string;
}> = [
  { id: "ollama", label: "Google Gemma 4 (Ollama)", requiresConsent: false },
  {
    id: "managed_llama",
    label: "Google Gemma 4 (앱 내장 원클릭 · 무료 로컬 비전 AI)",
    requiresConsent: false,
  },
  { id: "lmstudio", label: "LM Studio (로컬 OpenAI 호환)", requiresConsent: false },
  { id: "dory", label: "Dory2.0 4B (실험/텍스트 전용)", requiresConsent: false },
  { id: "claude", label: "Claude CLI (공식 로그인)", requiresConsent: true },
  { id: "codex", label: "Codex CLI (공식 로그인)", requiresConsent: true },
  { id: "gemini-cli", label: "Gemini CLI (공식 로그인)", requiresConsent: true },
  { id: "anthropic", label: "Anthropic API", requiresConsent: true },
  { id: "openai", label: "OpenAI API", requiresConsent: true },
  { id: "gemini", label: "Gemini API", requiresConsent: true },
  { id: "openai-compat", label: "OpenAI-Compatible API", requiresConsent: true },
  { id: "rule", label: "내장 룰 코치 (오프라인)", requiresConsent: false },
];

function safeParseJsonObject(raw: string | undefined): Record<string, unknown> {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

function resolveDefaultAiSelection(configs: AiProviderConfigView[]): string {
  const enabled = configs
    .filter((c) => c.enabled)
    .sort((a, b) => a.priority - b.priority);
  const top = enabled[0];
  if (!top) return "rule";
  if (top.id === "managed_llama" || top.provider_type === "ManagedLlama") {
    const model =
      top.default_model === "gemma4-12b" ? "gemma4-12b" : "gemma4-e4b";
    return `managed_llama:${model}`;
  }
  return top.id;
}

const CLOUD_DEFAULT_IDS = new Set([
  "anthropic",
  "openai",
  "gemini",
  "openai-compat",
]);
const CLI_DEFAULT_IDS = new Set(["claude", "codex", "gemini-cli"]);

function requiresConsentForDefault(selection: string): boolean {
  return CLOUD_DEFAULT_IDS.has(selection) || CLI_DEFAULT_IDS.has(selection);
}

export function SettingsPage({
  onBackToCalendar,
  onOpenSession,
  onNavigateUpload,
  onAiConfigChanged,
}: SettingsPageProps) {
  const [discovered, setDiscovered] = useState<DiscoveredProvider[]>([]);
  const [configs, setConfigs] = useState<AiProviderConfigView[]>([]);
  const [runtime, setRuntime] = useState<RuntimeStatusResponse | null>(null);
  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<Record<string, { ok: boolean; msg: string }>>({});

  // Gemma 4 (Ollama) state
  const [gemmaModel, setGemmaModel] = useState("gemma4:e4b");
  const [gemmaNumCtx, setGemmaNumCtx] = useState("16384");
  const [gemmaKeyframes, setGemmaKeyframes] = useState("8");
  const [ollamaUrl, setOllamaUrl] = useState("http://127.0.0.1:11434");

  // Experimental Dory2.0 4B state
  const [doryBinPath, setDoryBinPath] = useState("");
  const [doryBaseUrl, setDoryBaseUrl] = useState("");
  const [doryLoopCount, setDoryLoopCount] = useState("1");

  // Cloud API key inputs (NEVER persisted to localStorage/sessionStorage, cleared immediately after PUT)
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [cloudBaseUrls, setCloudBaseUrls] = useState<Record<string, string>>({});
  const [cloudModels, setCloudModels] = useState<Record<string, string>>({});
  const [cloudConsentGranted, setCloudConsentGranted] = useState(false);

  // Re-coach & Quick Start default AI/pose state
  const [selectedSessionId, setSelectedSessionId] = useState("");
  const [defaultPoseModelId, setDefaultPoseModelId] = useState<string>(() => {
    try {
      return window.localStorage.getItem(POSE_MODEL_STORAGE_KEY) ?? "";
    } catch {
      return "";
    }
  });
  const [defaultAiSelection, setDefaultAiSelection] = useState<string>("rule");
  const [defaultAiBusy, setDefaultAiBusy] = useState(false);
  const [selectedProviderId, setSelectedProviderId] = useState("ollama");
  const [recoachModelOverride, setRecoachModelOverride] = useState("");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [recoachBusy, setRecoachBusy] = useState(false);

  // Download job tracking
  const [downloadJobByArtifact, setDownloadJobByArtifact] = useState<Record<string, string>>({});
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [bulkInstallBusy, setBulkInstallBusy] = useState(false);
  const [bulkDownloadIds, setBulkDownloadIds] = useState<string[]>([]);

  const refreshRuntimeOnly = useCallback(async () => {
    try {
      const rtRes = await getRuntimeStatus();
      setRuntime(rtRes);
    } catch {
      // Leave current runtime list intact on transient refresh failure
    }
  }, []);

  const hasDownloadingArtifact = Boolean(
    runtime?.artifacts.some((a) => a.state === "downloading"),
  );
  const hasPendingBulk = bulkDownloadIds.some((id) => {
    const art = runtime?.artifacts.find((a) => a.id === id);
    return !art || (!art.installed && art.state !== "error" && art.state !== "quarantined");
  });

  useEffect(() => {
    if (!hasDownloadingArtifact && !hasPendingBulk) {
      return;
    }
    const timer = window.setInterval(() => {
      void refreshRuntimeOnly();
    }, 1500);
    return () => {
      window.clearInterval(timer);
    };
  }, [hasDownloadingArtifact, hasPendingBulk, refreshRuntimeOnly]);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [aiRes, rtRes, sessRes] = await Promise.all([
        listAiProviders(),
        getRuntimeStatus(),
        listSessions().catch(() => [] as SessionRow[]),
      ]);

      setDiscovered(aiRes.discovered);
      setConfigs(aiRes.configs);
      setDefaultAiSelection(resolveDefaultAiSelection(aiRes.configs));
      setRuntime(rtRes);
      setDefaultPoseModelId((prev) => normalizeSelectablePoseModelId(rtRes, prev));
      setSessions(sessRes);

      const firstSession = sessRes[0];
      if (firstSession) {
        setSelectedSessionId((prev) => prev || firstSession.id);
      }

      const ollamaCfg = aiRes.configs.find((c) => c.id === "ollama");
      if (ollamaCfg) {
        setGemmaModel(ollamaCfg.default_model || "gemma4:e4b");
        setOllamaUrl(ollamaCfg.base_url || "http://127.0.0.1:11434");
        const params = safeParseJsonObject(ollamaCfg.default_params_json);
        if (typeof params.num_ctx === "number") setGemmaNumCtx(String(params.num_ctx));
        if (typeof params.max_keyframes === "number") {
          setGemmaKeyframes(String(params.max_keyframes));
        }
      }

      const doryCfg = aiRes.configs.find((c) => c.id === "dory");
      if (doryCfg) {
        setDoryBaseUrl(doryCfg.base_url ?? "");
        const params = safeParseJsonObject(doryCfg.default_params_json);
        const hydratedBin =
          typeof params.custom_llama_bin === "string" && params.custom_llama_bin.trim()
            ? params.custom_llama_bin
            : typeof params.custom_dory_llama_bin === "string"
              ? params.custom_dory_llama_bin
              : null;
        if (hydratedBin !== null) {
          setDoryBinPath(hydratedBin);
        }
        if (
          params.loop_count === 1 ||
          params.loop_count === 2 ||
          params.loop_count === 4
        ) {
          setDoryLoopCount(String(params.loop_count));
        }
      }

      const nextBaseUrls: Record<string, string> = {};
      const nextModels: Record<string, string> = {};
      for (const cp of CLOUD_PROVIDERS) {
        const cfg = aiRes.configs.find((c) => c.id === cp.id);
        nextBaseUrls[cp.id] = cfg?.base_url ?? "";
        nextModels[cp.id] = cfg?.default_model ?? cp.defaultModel;
      }
      setCloudBaseUrls(nextBaseUrls);
      setCloudModels(nextModels);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(`설정 불러오기 실패 (${err.code}): ${err.message}`);
      } else {
        setError("AI/런타임 설정 정보를 불러오지 못했습니다.");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleSaveGemma = async () => {
    setError(null);
    setNotice(null);
    const existing = configs.find((c) => c.id === "ollama");
    const numCtx = Math.max(2048, Number.parseInt(gemmaNumCtx, 10) || 16384);
    const maxKeyframes = Math.max(1, Math.min(24, Number.parseInt(gemmaKeyframes, 10) || 8));
    try {
      const saved = await upsertAiProvider("ollama", {
        provider_type: "Ollama",
        display_name: "Google Gemma 4 (Ollama)",
        base_url: ollamaUrl.trim() || "http://127.0.0.1:11434",
        default_model: gemmaModel.trim() || "gemma4:e4b",
        supports_vision: true,
        default_params_json: JSON.stringify({ num_ctx: numCtx, max_keyframes: maxKeyframes }),
        enabled: existing?.enabled ?? true,
        priority: existing?.priority ?? 10,
      });
      setConfigs((prev) => [...prev.filter((c) => c.id !== saved.id), saved]);
      setNotice("Google Gemma 4 (Ollama) 기본 설정을 저장했습니다.");
      onAiConfigChanged?.();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `저장 실패 (${err.code}): ${err.message}`
          : "Ollama 설정 저장에 실패했습니다.",
      );
    }
  };

  const handleSaveDory = async () => {
    setError(null);
    setNotice(null);
    const existing = configs.find((c) => c.id === "dory");
    const loopCount = Number.parseInt(doryLoopCount, 10);
    const validLoop = loopCount === 2 || loopCount === 4 ? loopCount : 1;
    try {
      const saved = await upsertAiProvider("dory", {
        provider_type: "LocalGguf",
        display_name: "NVIDIA Dory2.0 4B (실험/텍스트 전용)",
        base_url: doryBaseUrl.trim(),
        default_model: "dory2.0-4b",
        supports_vision: false,
        default_params_json: JSON.stringify({
          custom_llama_bin: doryBinPath.trim(),
          loop_count: validLoop,
        }),
        enabled: existing?.enabled ?? false,
        priority: existing?.priority ?? 40,
      });
      setConfigs((prev) => [...prev.filter((c) => c.id !== saved.id), saved]);
      setNotice("Dory2.0 4B 실험 설정을 저장했습니다.");
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `저장 실패 (${err.code}): ${err.message}`
          : "Dory2.0 4B 설정 저장에 실패했습니다.",
      );
    }
  };

  const handleSaveCloudProvider = async (
    id: string,
    providerType: AiProviderType,
    label: string,
  ) => {
    setError(null);
    setNotice(null);
    const existing = configs.find((c) => c.id === id);
    const keyDraft = apiKeys[id] ?? "";
    const trimmedKey = keyDraft.trim();
    const baseUrl = (cloudBaseUrls[id] ?? "").trim();
    const defaultModel = (cloudModels[id] ?? "").trim();

    if (id === "openai-compat" && !baseUrl) {
      setError("OpenAI-Compatible 제공자는 Base URL이 필요합니다.");
      return;
    }

    try {
      const saved = await upsertAiProvider(id, {
        provider_type: providerType,
        display_name: `${label} API`,
        base_url: baseUrl,
        default_model: defaultModel,
        supports_vision: true,
        api_key: trimmedKey ? trimmedKey : undefined,
        enabled: existing?.enabled ?? false,
        priority: existing?.priority ?? 50,
      });
      // Immediately clear plaintext API key input state
      setApiKeys((prev) => ({ ...prev, [id]: "" }));
      setConfigs((prev) => [...prev.filter((c) => c.id !== saved.id), saved]);
      setNotice(`${label} 설정을 저장했습니다. (API 키는 OS Keyring에만 보관됩니다.)`);
      onAiConfigChanged?.();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${label} 저장 실패 (${err.code}): ${err.message}`
          : `${label} 저장 중 오류가 발생했습니다.`,
      );
    }
  };

  const handleTest = async (
    key: string,
    providerId: string,
    providerType: AiProviderType,
    baseUrl?: string,
    model?: string,
  ) => {
    setTestResult((prev) => ({ ...prev, [key]: { ok: true, msg: "테스트 중…" } }));
    try {
      const res = await testAiProvider({
        provider_id: providerId,
        provider_type: providerType,
        base_url: baseUrl || undefined,
        model: model || undefined,
      });
      setTestResult((prev) => ({
        ...prev,
        [key]: {
          ok: res.ok,
          msg: `${PROVIDER_STATUS_LABELS[res.status] ?? res.status}: ${res.message}`,
        },
      }));
    } catch (err) {
      setTestResult((prev) => ({
        ...prev,
        [key]: {
          ok: false,
          msg: err instanceof ApiClientError ? err.message : "연결 테스트 실패",
        },
      }));
    }
  };

  const selectedProviderMeta = RECOACH_PROVIDER_OPTIONS.find(
    (p) => p.id === selectedProviderId,
  );
  const consentBlocked =
    Boolean(selectedProviderMeta?.requiresConsent) && !cloudConsentGranted;
  const unsupportedReason = selectedProviderMeta?.unsupportedReason ?? null;

  const handleRecoachSubmit = async () => {
    if (!selectedSessionId) {
      setError("재코칭할 세션을 선택하세요.");
      return;
    }
    if (unsupportedReason) {
      setError(unsupportedReason);
      return;
    }
    if (consentBlocked) {
      setError("외부 CLI/클라우드 전송에 동의해야 실행할 수 있습니다.");
      return;
    }
    setRecoachBusy(true);
    setError(null);
    setNotice(null);
    try {
      let inferenceParams: Record<string, unknown> | undefined;
      if (selectedProviderId === "ollama") {
        inferenceParams = {
          num_ctx: Number.parseInt(gemmaNumCtx, 10) || 16384,
          max_keyframes: Number.parseInt(gemmaKeyframes, 10) || 8,
        };
      } else if (selectedProviderId === "dory") {
        inferenceParams = {
          loop_count: Number.parseInt(doryLoopCount, 10) || 1,
          custom_llama_bin: doryBinPath.trim() || undefined,
        };
      }

      const job = await recoachSession(selectedSessionId, {
        provider_id: selectedProviderId,
        model_name: recoachModelOverride.trim() || undefined,
        inference_params: inferenceParams,
        cloud_consent_granted: cloudConsentGranted,
      });
      setActiveJobId(job.job_id);
      setNotice("재코칭 작업을 대기열에 등록했습니다.");
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `재코칭 실패 (${err.code}): ${err.message}`
          : "재코칭 요청에 실패했습니다.",
      );
    } finally {
      setRecoachBusy(false);
    }
  };

  const handleDownload = async (artifact: RuntimeArtifactStatus) => {
    if (!artifact.downloadable) return;
    setDownloadingId(artifact.id);
    setError(null);
    try {
      const res = await downloadRuntimeArtifact(artifact.id);
      setDownloadJobByArtifact((prev) => ({
        ...prev,
        [artifact.id]: res.job_id,
      }));
      setNotice(`"${artifact.id}" 다운로드를 시작했습니다.`);
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `다운로드 실패 (${err.code}): ${err.message}`
          : "다운로드 시작에 실패했습니다.",
      );
    } finally {
      setDownloadingId(null);
    }
  };

  const handleBulkInstall = async (artifactIds: string[], groupLabel: string) => {
    const targets = Array.from(new Set(artifactIds));
    if (targets.length === 0) return;
    setBulkInstallBusy(true);
    setBulkDownloadIds((prev) => Array.from(new Set([...prev, ...targets])));
    setError(null);
    setNotice(`${groupLabel} (${targets.length}종) 자동 다운로드를 시작했습니다.`);
    try {
      for (const id of targets) {
        try {
          const res = await downloadRuntimeArtifact(id);
          setDownloadJobByArtifact((prev) => ({
            ...prev,
            [id]: res.job_id,
          }));
        } catch (err) {
          if (err instanceof ApiClientError && (err.status === 409 || err.code === "DOWNLOAD_IN_PROGRESS")) {
            continue;
          }
          throw err;
        }
      }
      await refreshRuntimeOnly();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `일괄 설치 시작 실패 (${err.code}): ${err.message}`
          : "일괄 설치 시작 중 오류가 발생했습니다.",
      );
    } finally {
      setBulkInstallBusy(false);
    }
  };

  const installedBundledGemmaModels = getInstalledBundledGemmaModels(runtime);

  const activateDefaultAiProvider = async (target: string) => {
    setError(null);
    setNotice(null);

    if (requiresConsentForDefault(target) && !cloudConsentGranted) {
      setError(
        "외부 CLI/클라우드 제공자를 기본 AI 코치로 사용하려면 외부 클라우드 전송 동의에 체크해 주세요.",
      );
      return;
    }

    const targetId = target.startsWith("managed_llama:")
      ? "managed_llama"
      : target;

    setDefaultAiBusy(true);
    try {
      const updatedMap = new Map<string, AiProviderConfigView>();
      for (const c of configs) {
        updatedMap.set(c.id, c);
      }

      const othersToDisable = configs.filter(
        (c) => c.enabled && c.id !== targetId,
      );
      for (const other of othersToDisable) {
        const disabledRow = await upsertAiProvider(other.id, { enabled: false });
        updatedMap.set(disabledRow.id, disabledRow);
      }

      if (target === "rule") {
        setConfigs(Array.from(updatedMap.values()));
        setDefaultAiSelection("rule");
        setNotice("내장 룰 코치(오프라인)를 기본 분석 AI 코치로 설정했습니다.");
        onAiConfigChanged?.();
        return;
      }

      let saved: AiProviderConfigView;
      if (target.startsWith("managed_llama:")) {
        const modelId =
          target.slice("managed_llama:".length) === "gemma4-12b"
            ? "gemma4-12b"
            : "gemma4-e4b";
        const meta = installedBundledGemmaModels.find((m) => m.id === modelId);
        const hasVision = meta?.hasVision ?? true;
        saved = await upsertAiProvider("managed_llama", {
          provider_type: "ManagedLlama",
          display_name:
            modelId === "gemma4-12b"
              ? "앱 내장 Gemma 4 12B (llama-server)"
              : "앱 내장 Gemma 4 (llama-server)",
          default_model: modelId,
          supports_vision: hasVision,
          enabled: true,
          priority: 1,
        });
      } else if (target === "ollama") {
        const existing = configs.find((c) => c.id === "ollama");
        const numCtx = Math.max(2048, Number.parseInt(gemmaNumCtx, 10) || 16384);
        const maxKeyframes = Math.max(
          1,
          Math.min(24, Number.parseInt(gemmaKeyframes, 10) || 8),
        );
        saved = await upsertAiProvider("ollama", {
          provider_type: "Ollama",
          display_name: "Google Gemma 4 (Ollama)",
          base_url: ollamaUrl.trim() || "http://127.0.0.1:11434",
          default_model: gemmaModel.trim() || "gemma4:e4b",
          supports_vision: true,
          default_params_json: existing?.default_params_json ?? JSON.stringify({ num_ctx: numCtx, max_keyframes: maxKeyframes }),
          enabled: true,
          priority: 1,
        });
      } else if (target === "lmstudio") {
        const existing = configs.find((c) => c.id === "lmstudio");
        saved = await upsertAiProvider("lmstudio", {
          provider_type: "LmStudio",
          display_name: existing?.display_name || "LM Studio (로컬)",
          default_model: existing?.default_model || "default",
          supports_vision: existing?.supports_vision ?? true,
          enabled: true,
          priority: 1,
        });
      } else if (CLOUD_DEFAULT_IDS.has(target)) {
        const cp = CLOUD_PROVIDERS.find((p) => p.id === target);
        const existing = configs.find((c) => c.id === target);
        const mergedParams = {
          ...safeParseJsonObject(existing?.default_params_json),
          cloud_consent_granted: true,
        };
        saved = await upsertAiProvider(target, {
          provider_type: cp?.providerType ?? existing?.provider_type ?? "OpenAiCompat",
          display_name: existing?.display_name || `${cp?.label ?? target} API`,
          base_url: (cloudBaseUrls[target] ?? existing?.base_url ?? "").trim() || undefined,
          default_model:
            (cloudModels[target] ?? existing?.default_model ?? cp?.defaultModel ?? "default").trim(),
          supports_vision: existing?.supports_vision ?? true,
          default_params_json: JSON.stringify(mergedParams),
          enabled: true,
          priority: 1,
        });
      } else {
        const existing = configs.find((c) => c.id === target);
        const mergedParams = {
          ...safeParseJsonObject(existing?.default_params_json),
          cloud_consent_granted: true,
        };
        const label =
          target === "codex"
            ? "Codex CLI"
            : target === "gemini-cli"
              ? "Gemini CLI"
              : "Claude CLI";
        saved = await upsertAiProvider(target, {
          provider_type: "Cli",
          display_name: existing?.display_name || label,
          supports_vision: false,
          default_params_json: JSON.stringify(mergedParams),
          enabled: true,
          priority: 1,
        });
      }

      updatedMap.set(saved.id, saved);
      setConfigs(Array.from(updatedMap.values()));
      setDefaultAiSelection(target);
      setNotice(
        target.startsWith("managed_llama:")
          ? "앱 내장 Gemma 4 (무료 로컬 비전 AI)를 기본 AI 코치로 활성화했습니다."
          : `${saved.display_name} 제공자를 기본 분석 AI 코치로 적용했습니다.`,
      );
      onAiConfigChanged?.();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `기본 AI 코치 적용 실패 (${err.code}): ${err.message}`
          : "기본 AI 코치 설정 중 오류가 발생했습니다.",
      );
    } finally {
      setDefaultAiBusy(false);
    }
  };

  const handleActivateBundledGemma4 = async (
    modelId: "gemma4-e4b" | "gemma4-12b" = "gemma4-e4b",
  ) => {
    await activateDefaultAiProvider(`managed_llama:${modelId}`);
  };

  const missingEssentialIds = getMissingEssentialArtifactIds(runtime, defaultPoseModelId);
  const missingLocalVisionAiIds = getMissingLocalVisionAiIds(runtime, "e4b");
  const localVisionAiReady = installedBundledGemmaModels.length > 0;
  const preferredBundledGemmaId: "gemma4-e4b" | "gemma4-12b" =
    installedBundledGemmaModels.some((m) => m.id === "gemma4-e4b")
      ? "gemma4-e4b"
      : "gemma4-12b";
  const bundledGemmaEnabled = configs.some(
    (c) => c.id === "managed_llama" && c.enabled,
  );
  const activeDefaultConfig =
    configs
      .filter((c) => c.enabled)
      .sort((a, b) => a.priority - b.priority)[0] ?? null;
  const activeDefaultAiSummary = activeDefaultConfig
    ? `${activeDefaultConfig.display_name}${activeDefaultConfig.default_model ? ` · ${activeDefaultConfig.default_model}` : ""}`
    : "내장 룰 코치 (오프라인 · 즉시 분석 가능)";

  const cliProviders = discovered.filter((d) => d.provider_type === "Cli");
  const localDetected = discovered.filter(
    (d) =>
      d.provider_type === "Ollama" ||
      d.provider_type === "LmStudio" ||
      d.provider_type === "ManagedLlama" ||
      d.provider_type === "LocalGguf",
  );

  const defaultAiOptions: Array<{ value: string; label: string }> = [
    { value: "rule", label: "내장 룰 코치 (오프라인 · 무료 · 즉시 사용)" },
    ...installedBundledGemmaModels.map((m) => ({
      value: `managed_llama:${m.id}`,
      label: m.label,
    })),
    { value: "ollama", label: "Google Gemma 4 (Ollama · 로컬 서버)" },
    { value: "lmstudio", label: "LM Studio (로컬 서버)" },
    ...CLOUD_PROVIDERS.filter((cp) => {
      const cfg = configs.find((c) => c.id === cp.id);
      if (cp.id === "openai-compat") {
        return Boolean(cfg?.has_api_key || cfg?.base_url);
      }
      return Boolean(cfg?.has_api_key);
    }).map((cp) => ({
      value: cp.id,
      label: `${cp.label} API (외부 클라우드)`,
    })),
    ...cliProviders
      .filter((cli) => cli.status === "installed")
      .map((cli) => {
        const lowerName = cli.name.toLowerCase();
        const cliId = lowerName.includes("codex")
          ? "codex"
          : lowerName.includes("gemini")
            ? "gemini-cli"
            : "claude";
        return {
          value: cliId,
          label: `${cli.name} (공식 로그인 · 외부 클라우드)`,
        };
      }),
  ];
  if (
    defaultAiSelection &&
    !defaultAiOptions.some((opt) => opt.value === defaultAiSelection)
  ) {
    defaultAiOptions.push({
      value: defaultAiSelection,
      label: `${defaultAiSelection} (현재 저장된 설정)`,
    });
  }

  return (
    <div className="page-container">
      <header className="page-header">
        <div>
          <h1 className="page-title">AI 코치 &amp; 런타임 관리 센터</h1>
          <p className="page-subtitle">
            기본 로컬 비전 AI(Google Gemma 4), 실험 추론(Dory2.0 4B), CLI/클라우드 키(OS Keyring), 모델 아티팩트를 관리합니다.
          </p>
        </div>
        <div className="header-actions">
          {onBackToCalendar ? (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBackToCalendar}>
              캘린더
            </button>
          ) : null}
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => void loadData()}>
            새로고침
          </button>
        </div>
      </header>

      {error ? (
        <div className="error-banner" role="alert">
          {error}
        </div>
      ) : null}
      {notice ? <div className="notice-banner">{notice}</div> : null}

      {loading && discovered.length === 0 ? (
        <section className="panel-card">
          <p className="muted-text">설정 및 런타임 상태를 조회하는 중…</p>
        </section>
      ) : (
        <>
          {/* 0. Quick Start: Setup, Default Pose Model, Default AI Coach, Go Upload */}
          <section
            className="panel-card settings-section-primary"
            data-testid="settings-quickstart-card"
            aria-label="빠른 시작 설정"
          >
            <div className="settings-card-head">
              <div>
                <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
                  빠른 시작: 분석 준비 &amp; 기본 모델 설정
                </h2>
                <p className="muted-text" style={{ margin: 0 }}>
                  1단계(필수 엔진·포즈 모델) → 2단계(기본 AI 코치 선택) 설정을 마치면 바로 영상을 업로드해 분석할 수 있습니다.
                </p>
              </div>
              <span
                className={`mission-pill ${missingEssentialIds.length === 0 ? "pill-achieved" : "pill-partial"}`}
              >
                {missingEssentialIds.length === 0
                  ? "필수 구성 준비 완료"
                  : `필수 구성 설치 필요 (${missingEssentialIds.length}종)`}
              </span>
            </div>

            <div className="pose-model-readiness-strip" aria-label="포즈 모델 기본 설정 및 준비 상태">
              <div>
                <div style={{ marginBottom: "0.3rem" }}>
                  <strong>1단계 · 포즈 모델 기본 선택</strong>
                </div>
                {(() => {
                  const rtmposeReady = Boolean(
                    runtime?.artifacts.some((a) => a.id === "rtmpose-m" && a.installed),
                  );
                  const rtmdetReady = Boolean(
                    runtime?.artifacts.some((a) => a.id === "rtmdet-m-person" && a.installed),
                  );
                  const yoloxReady = Boolean(
                    runtime?.artifacts.some((a) => a.id === "yolox-s-person" && a.installed),
                  );
                  const commercialReady = rtmposeReady && (rtmdetReady || yoloxReady);
                  const selectedReady = defaultPoseModelId
                    ? defaultPoseModelId === "rtmpose-m"
                      ? commercialReady
                      : Boolean(
                          runtime?.artifacts.some(
                            (a) => a.id === defaultPoseModelId && a.installed,
                          ),
                        )
                    : Boolean(
                        commercialReady ||
                          runtime?.artifacts.some(
                            (a) =>
                              a.kind === "pose_model" &&
                              a.id.startsWith("yolo") &&
                              a.id.endsWith("-pose") &&
                              a.installed,
                          ),
                      );
                  return (
                    <span
                      className={`mission-pill ${commercialReady || selectedReady ? "pill-achieved" : "pill-partial"}`}
                    >
                      {commercialReady
                        ? "상업용 Apache-2.0 준비 완료"
                        : selectedReady
                          ? "포즈 모델 준비 완료"
                          : "원클릭 자동 설치 지원"}
                    </span>
                  );
                })()}
              </div>
              <div className="field-group" style={{ minWidth: "260px" }}>
                <label htmlFor="default-pose-model-select">기본 포즈 추정 모델</label>
                <select
                  id="default-pose-model-select"
                  value={defaultPoseModelId}
                  onChange={(e) => {
                    const next = e.target.value;
                    setDefaultPoseModelId(next);
                    try {
                      if (next) {
                        window.localStorage.setItem(POSE_MODEL_STORAGE_KEY, next);
                      } else {
                        window.localStorage.removeItem(POSE_MODEL_STORAGE_KEY);
                      }
                    } catch {
                      // Ignore storage failure
                    }
                    const nextArt = next
                      ? runtime?.artifacts.find((a) => a.id === next)
                      : undefined;
                    if (!next) {
                      setNotice(
                        "기본 포즈 모델이 자동 선택(기본: yolo26n-pose)으로 초기화되었습니다.",
                      );
                    } else if (nextArt && !nextArt.installed && nextArt.downloadable) {
                      setNotice(
                        `기본 포즈 모델이 '${next}'로 저장되었습니다. 아래 '원클릭 설치'를 누르거나 분석 시작 시 자동으로 다운로드됩니다.`,
                      );
                    } else {
                      setNotice(`기본 포즈 모델이 '${next}'로 저장되었습니다.`);
                    }
                  }}
                >
                  {POSE_MODEL_OPTIONS.map((opt) => {
                    const selectable = isPoseModelSelectable(runtime, opt.id);
                    const installed = opt.id
                      ? Boolean(
                          runtime?.artifacts.some(
                            (a) => a.id === opt.id && a.installed,
                          ),
                        )
                      : false;
                    return (
                      <option
                        key={opt.id || "default"}
                        value={opt.id}
                        disabled={!selectable}
                      >
                        {opt.label}
                        {installed ? " (설치됨)" : !selectable ? " (수동 배치 필요)" : ""}
                      </option>
                    );
                  })}
                </select>
              </div>
            </div>

            {missingEssentialIds.length > 0 ||
            missingLocalVisionAiIds.length > 0 ||
            localVisionAiReady ||
            bulkDownloadIds.length > 0 ? (
              <div
                className="panel-card"
                data-testid="settings-bulk-install-bar"
                style={{
                  marginTop: "0.75rem",
                  marginBottom: "0.75rem",
                  padding: "0.85rem 1rem",
                  background: "var(--bg-sunken)",
                  borderColor: "var(--blue-border)",
                }}
              >
                <div className="settings-card-head">
                  <div>
                    <strong>원클릭 자동 설치</strong>
                    <p className="muted-text" style={{ margin: "0.2rem 0 0" }}>
                      수동 배치 없이 버튼 한 번으로 SHA-256 검증된 공식 바이너리와 가중치를 다운로드·압축 해제합니다.
                    </p>
                  </div>
                  <div className="header-actions" style={{ flexWrap: "wrap" }}>
                    {missingEssentialIds.length > 0 ? (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        data-testid="settings-install-essentials-btn"
                        disabled={bulkInstallBusy}
                        onClick={() =>
                          void handleBulkInstall(missingEssentialIds, "필수 분석 구성")
                        }
                      >
                        필수 분석 구성 원클릭 설치 ({missingEssentialIds.length}종)
                      </button>
                    ) : null}
                    {missingLocalVisionAiIds.length > 0 ? (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        data-testid="settings-install-gemma-btn"
                        disabled={bulkInstallBusy}
                        onClick={() =>
                          void handleBulkInstall(
                            missingLocalVisionAiIds,
                            "로컬 무료 비전 AI (Gemma 4 E4B)",
                          )
                        }
                      >
                        로컬 무료 비전 AI 원클릭 설치 (Gemma 4 E4B)
                      </button>
                    ) : null}
                    {localVisionAiReady ? (
                      bundledGemmaEnabled ? (
                        <span
                          className="mission-pill pill-achieved"
                          data-testid="settings-bundled-gemma-enabled-pill"
                        >
                          내장 Gemma 4 활성화됨
                        </span>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          data-testid="settings-activate-bundled-gemma-btn"
                          disabled={defaultAiBusy}
                          onClick={() =>
                            void handleActivateBundledGemma4(preferredBundledGemmaId)
                          }
                        >
                          내장 Gemma 4 기본 코치로 활성화
                        </button>
                      )
                    ) : null}
                  </div>
                </div>
                {missingEssentialIds.length > 0 ? (
                  <p className="muted-text" style={{ margin: "0.45rem 0 0", fontSize: "0.82rem" }}>
                    필수 설치 대상: {missingEssentialIds.map((id) => getArtifactFriendlyLabel(id)).join(" · ")}
                  </p>
                ) : null}
                {bulkDownloadIds.length > 0 ? (
                  <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.6rem" }}>
                    {bulkDownloadIds.map((id) => {
                      const art = runtime?.artifacts.find((a) => a.id === id);
                      const jobId = downloadJobByArtifact[id] ?? art?.active_job_id;
                      if (!jobId) return null;
                      return (
                        <div key={`bulk-${id}`}>
                          <div className="muted-text" style={{ fontSize: "0.82rem", marginBottom: "0.15rem" }}>
                            {getArtifactFriendlyLabel(id)}
                          </div>
                          <JobProgressBar
                            jobId={jobId}
                            allowCancel={false}
                            variant="download"
                            onComplete={() => {
                              void refreshRuntimeOnly();
                            }}
                          />
                        </div>
                      );
                    })}
                  </div>
                ) : null}
              </div>
            ) : null}

            <div
              className="pose-model-readiness-strip"
              aria-label="기본 분석 AI 코치 선택"
              style={{ marginTop: "0.75rem" }}
            >
              <div>
                <div style={{ marginBottom: "0.25rem" }}>
                  <strong>2단계 · 기본 AI 코치 선택 (자동 분석 시 사용)</strong>
                </div>
                <span className="muted-text" style={{ fontSize: "0.85rem" }}>
                  현재 적용: <strong>{activeDefaultAiSummary}</strong>
                </span>
              </div>
              <div className="header-actions" style={{ flexWrap: "wrap", alignItems: "flex-end" }}>
                <div className="field-group" style={{ minWidth: "260px" }}>
                  <label htmlFor="active-default-ai-select">기본 분석 AI 코치</label>
                  <select
                    id="active-default-ai-select"
                    aria-label="기본 분석 AI 코치"
                    value={defaultAiSelection}
                    onChange={(e) => setDefaultAiSelection(e.target.value)}
                  >
                    {defaultAiOptions.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  data-testid="settings-apply-default-ai-btn"
                  disabled={
                    defaultAiBusy ||
                    (requiresConsentForDefault(defaultAiSelection) &&
                      !cloudConsentGranted)
                  }
                  onClick={() => void activateDefaultAiProvider(defaultAiSelection)}
                >
                  {defaultAiBusy ? "적용 중…" : "기본 코치 적용"}
                </button>
              </div>
            </div>

            {requiresConsentForDefault(defaultAiSelection) ? (
              <label className="consent-box" style={{ marginTop: "0.6rem" }}>
                <input
                  type="checkbox"
                  checked={cloudConsentGranted}
                  onChange={(e) => setCloudConsentGranted(e.target.checked)}
                />
                <span>
                  외부 CLI/클라우드 제공자를 기본 AI 코치로 사용할 때 익명화된 스파링 지표/요약 프롬프트 전송에 동의합니다.
                </span>
              </label>
            ) : null}

            {onNavigateUpload ? (
              <div className="panel-footer-actions" style={{ justifyContent: "flex-end" }}>
                <button
                  type="button"
                  data-testid="settings-go-upload-btn"
                  className={`btn ${missingEssentialIds.length === 0 ? "btn-primary" : "btn-secondary"}`}
                  onClick={onNavigateUpload}
                >
                  영상 업로드 &amp; 분석으로 이동 →
                </button>
              </div>
            ) : null}
          </section>

          {/* 1. Primary Local AI: Google Gemma 4 */}
          <section className="panel-card settings-section-primary" aria-label="기본 로컬 AI">
            <div className="settings-card-head">
              <div>
                <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
                  기본 로컬 AI: Google Gemma 4
                </h2>
                <p className="muted-text" style={{ margin: 0 }}>
                  기본 모델 <code>gemma4:e4b</code> · VRAM ≥ 12GB &amp; RAM ≥ 16GB 환경에서는 <strong>12B 자동 권장</strong>
                </p>
              </div>
              <span className="status-badge status-completed">비전 멀티모달 기본</span>
            </div>

            <div className="field-grid">
              <div className="field-group">
                <label htmlFor="gemma-model">Gemma 4 모델</label>
                <select
                  id="gemma-model"
                  value={gemmaModel}
                  onChange={(e) => setGemmaModel(e.target.value)}
                >
                  <option value="gemma4:e4b">gemma4:e4b (기본 권장)</option>
                  <option value="gemma4:12b">gemma4:12b (12B 자동 권장 / 고사양)</option>
                  <option value="qwen3.5">qwen3.5 (로컬 대안)</option>
                  <option value="nemotron-3.5-bolt">nemotron-3.5-bolt (로컬 대안)</option>
                </select>
              </div>
              <div className="field-group">
                <label htmlFor="ollama-url">Ollama Base URL</label>
                <input
                  id="ollama-url"
                  type="text"
                  value={ollamaUrl}
                  onChange={(e) => setOllamaUrl(e.target.value)}
                />
              </div>
              <div className="field-group">
                <label htmlFor="gemma-ctx">컨텍스트 길이 (num_ctx)</label>
                <input
                  id="gemma-ctx"
                  type="number"
                  min="2048"
                  step="1024"
                  value={gemmaNumCtx}
                  onChange={(e) => setGemmaNumCtx(e.target.value)}
                />
              </div>
              <div className="field-group">
                <label htmlFor="gemma-keyframes">핵심 키프레임 장수</label>
                <input
                  id="gemma-keyframes"
                  type="number"
                  min="1"
                  max="24"
                  value={gemmaKeyframes}
                  onChange={(e) => setGemmaKeyframes(e.target.value)}
                />
              </div>
            </div>

            <div className="panel-footer-actions">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void handleSaveGemma()}
              >
                Gemma 4 설정 저장
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() =>
                  void handleTest("ollama", "ollama", "Ollama", ollamaUrl, gemmaModel)
                }
              >
                연결 테스트
              </button>
              {testResult.ollama ? (
                <span className={testResult.ollama.ok ? "test-ok" : "test-fail"}>
                  {testResult.ollama.msg}
                </span>
              ) : null}
            </div>

            <div className="discovered-list">
              <div className="breakdown-heading">자동 감지된 로컬 제공자</div>
              <div className="provider-chip-row">
                {localDetected.map((d) => (
                  <div key={`${d.provider_type}-${d.name}`} className="discovered-chip">
                    <strong>{d.name}</strong>
                    <span className="muted-text">
                      {PROVIDER_STATUS_LABELS[d.status] ?? d.status}
                    </span>
                    {d.models.length > 0 ? (
                      <span className="chip-models">{d.models.join(", ")}</span>
                    ) : null}
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* 2. Experimental Dory2.0 4B */}
          <section className="panel-card" aria-label="실험적 Dory2.0 4B 설정">
            <div className="settings-card-head">
              <div>
                <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
                  NVIDIA Dory2.0 4B
                </h2>
                <p className="muted-text" style={{ margin: 0 }}>
                  <strong>실험적 / 텍스트 전용</strong> (비전 이미지 입력 비활성화). 사용자 제공 패치 <code>llama.cpp#32766+</code> 바이너리 경로가 필요합니다.
                </p>
              </div>
              <span className="mission-pill pill-partial">실험적 / 텍스트 전용</span>
            </div>

            <div className="field-grid">
              <div className="field-group field-full">
                <label htmlFor="dory-bin">llama.cpp#32766+ 바이너리 경로</label>
                <input
                  id="dory-bin"
                  type="text"
                  placeholder="예: C:\\tools\\llama-server-dory.exe 또는 /opt/llama/llama-server"
                  value={doryBinPath}
                  onChange={(e) => setDoryBinPath(e.target.value)}
                />
              </div>
              <div className="field-group field-full">
                <label htmlFor="dory-base-url">실행 중인 llama-server Base URL (선택)</label>
                <input
                  id="dory-base-url"
                  type="text"
                  placeholder="예: http://127.0.0.1:8080 (직접 실행 시 입력)"
                  value={doryBaseUrl}
                  onChange={(e) => setDoryBaseUrl(e.target.value)}
                />
              </div>
              <div className="field-group">
                <label htmlFor="dory-loop">Loop 횟수</label>
                <select
                  id="dory-loop"
                  value={doryLoopCount}
                  onChange={(e) => setDoryLoopCount(e.target.value)}
                >
                  <option value="1">1</option>
                  <option value="2">2</option>
                  <option value="4">4</option>
                </select>
              </div>
            </div>

            <div className="panel-footer-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void handleSaveDory()}
              >
                Dory2.0 설정 저장
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() =>
                  void handleTest(
                    "dory",
                    "dory",
                    "LocalGguf",
                    doryBaseUrl.trim() || undefined,
                    "dory2.0-4b",
                  )
                }
              >
                연결 테스트
              </button>
              {testResult.dory ? (
                <span className={testResult.dory.ok ? "test-ok" : "test-fail"}>
                  {testResult.dory.msg}
                </span>
              ) : null}
            </div>
          </section>

          {/* 3. Logged-in CLI providers & Cloud transfer consent */}
          <section className="panel-card" aria-label="공식 로그인 CLI">
            <h2 className="panel-title">공식 로그인 CLI (claude / codex / gemini)</h2>
            <div className="provider-chip-row" style={{ marginBottom: "0.85rem" }}>
              {cliProviders.length > 0 ? (
                cliProviders.map((cli) => {
                  const lowerName = cli.name.toLowerCase();
                  const cliId = lowerName.includes("codex")
                    ? "codex"
                    : lowerName.includes("gemini")
                      ? "gemini-cli"
                      : "claude";
                  const res = testResult[`cli-${cliId}`];
                  return (
                    <div key={cli.name} className="discovered-chip">
                      <strong>{cli.name}</strong>
                      <span className="muted-text">
                        {PROVIDER_STATUS_LABELS[cli.status] ?? cli.status}
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => void handleTest(`cli-${cliId}`, cliId, "Cli")}
                      >
                        {cli.name} 연결 테스트
                      </button>
                      {res ? (
                        <span className={res.ok ? "test-ok" : "test-fail"}>{res.msg}</span>
                      ) : null}
                    </div>
                  );
                })
              ) : (
                <span className="muted-text">감지된 CLI 도구가 없습니다.</span>
              )}
            </div>

            <label className="consent-box">
              <input
                type="checkbox"
                checked={cloudConsentGranted}
                onChange={(e) => setCloudConsentGranted(e.target.checked)}
              />
              <span>
                <strong>외부 클라우드 전송 동의</strong> — CLI 및 클라우드 API 실행 시 익명화된 스파링 지표/요약 프롬프트가 외부 서비스로 전송됨을 확인하고 동의합니다.
              </span>
            </label>
          </section>

          {/* 4. Cloud API Keys (OS Keyring only) */}
          <section className="panel-card" aria-label="클라우드 API 키">
            <h2 className="panel-title">클라우드 API 키 (OS Keyring 전용)</h2>
            <p className="muted-text" style={{ marginTop: "-0.4rem" }}>
              입력한 API 키는 브라우저 저장소(localStorage)나 SQLite에 평문 저장되지 않으며, 저장 즉시 입력란이 비워지고 OS Keyring에만 안전하게 보관됩니다.
            </p>
            <div className="cloud-providers-grid">
              {CLOUD_PROVIDERS.map((cp) => {
                const cfg = configs.find((c) => c.id === cp.id);
                const hasKey = Boolean(cfg?.has_api_key);
                return (
                  <div key={cp.id} className="cloud-card">
                    <div className="settings-card-head">
                      <strong>{cp.label}</strong>
                      <span
                        className={`mission-pill ${hasKey ? "pill-achieved" : "pill-anon"}`}
                      >
                        {hasKey ? "OS Keyring 저장됨" : "미설정"}
                      </span>
                    </div>

                    <div className="field-group">
                      <label htmlFor={`key-${cp.id}`}>{cp.label} API 키</label>
                      <input
                        id={`key-${cp.id}`}
                        type="password"
                        autoComplete="off"
                        placeholder={hasKey ? "저장됨 (변경 시 새 키 입력)" : "API 키 입력"}
                        value={apiKeys[cp.id] ?? ""}
                        onChange={(e) =>
                          setApiKeys((prev) => ({ ...prev, [cp.id]: e.target.value }))
                        }
                      />
                    </div>

                    {cp.needsBaseUrl ? (
                      <div className="field-group">
                        <label htmlFor={`url-${cp.id}`}>{cp.label} Base URL</label>
                        <input
                          id={`url-${cp.id}`}
                          type="text"
                          placeholder="https://api.example.com/v1"
                          value={cloudBaseUrls[cp.id] ?? ""}
                          onChange={(e) =>
                            setCloudBaseUrls((prev) => ({ ...prev, [cp.id]: e.target.value }))
                          }
                        />
                      </div>
                    ) : null}

                    <div className="field-group">
                      <label htmlFor={`model-${cp.id}`}>{cp.label} 기본 모델</label>
                      <input
                        id={`model-${cp.id}`}
                        type="text"
                        value={cloudModels[cp.id] ?? cp.defaultModel}
                        onChange={(e) =>
                          setCloudModels((prev) => ({ ...prev, [cp.id]: e.target.value }))
                        }
                      />
                    </div>

                    <div className="panel-footer-actions">
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() =>
                          void handleSaveCloudProvider(cp.id, cp.providerType, cp.label)
                        }
                      >
                        {cp.label} 키 저장
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          void handleTest(
                            cp.id,
                            cp.id,
                            cp.providerType,
                            cloudBaseUrls[cp.id],
                            cloudModels[cp.id],
                          )
                        }
                      >
                        연결 테스트
                      </button>
                    </div>
                    {testResult[cp.id] ? (
                      <p className={testResult[cp.id]?.ok ? "test-ok" : "test-fail"}>
                        {testResult[cp.id]?.msg}
                      </p>
                    ) : null}
                  </div>
                );
              })}
            </div>
          </section>

          {/* 5. Re-coach Trigger */}
          <section className="panel-card" aria-label="세션 재코칭">
            <h2 className="panel-title">세션 재코칭 실행</h2>
            <div className="field-grid">
              <div className="field-group">
                <label htmlFor="recoach-session">대상 세션</label>
                <select
                  id="recoach-session"
                  value={selectedSessionId}
                  onChange={(e) => setSelectedSessionId(e.target.value)}
                >
                  {sessions.length === 0 ? (
                    <option value="">등록된 세션 없음</option>
                  ) : (
                    sessions.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.recorded_date} · {s.red_display_name} vs {s.blue_display_name} ({s.id.slice(0, 8)})
                      </option>
                    ))
                  )}
                </select>
              </div>
              <div className="field-group">
                <label htmlFor="recoach-provider">재코칭 제공자</label>
                <select
                  id="recoach-provider"
                  value={selectedProviderId}
                  onChange={(e) => setSelectedProviderId(e.target.value)}
                >
                  {RECOACH_PROVIDER_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label htmlFor="recoach-model">모델 오버라이드 (선택)</label>
                <input
                  id="recoach-model"
                  type="text"
                  placeholder="비워두면 기본 모델 사용"
                  value={recoachModelOverride}
                  onChange={(e) => setRecoachModelOverride(e.target.value)}
                />
              </div>
            </div>

            {unsupportedReason ? (
              <p className="inline-error" role="alert">
                {unsupportedReason}
              </p>
            ) : null}

            {consentBlocked ? (
              <p className="inline-error" role="alert">
                선택한 외부 CLI/클라우드 제공자를 사용하려면 위 &ldquo;외부 클라우드 전송 동의&rdquo;를 체크하세요.
              </p>
            ) : null}

            <div className="panel-footer-actions">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={recoachBusy || Boolean(unsupportedReason) || consentBlocked || !selectedSessionId}
                onClick={() => void handleRecoachSubmit()}
              >
                {recoachBusy ? "요청 중…" : "재코칭 실행"}
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void handleTest("rule", "rule", "Rule")}
              >
                내장 룰 코치 테스트
              </button>
              {testResult.rule ? (
                <span className={testResult.rule.ok ? "test-ok" : "test-fail"}>
                  {testResult.rule.msg}
                </span>
              ) : null}
            </div>

            {activeJobId ? (
              <JobProgressBar
                jobId={activeJobId}
                sessionId={selectedSessionId || undefined}
                onOpenSession={onOpenSession}
              />
            ) : null}
          </section>

          {/* 6. Runtime & Model Manager */}
          <section className="panel-card" aria-label="런타임 및 모델 관리">
            <div className="settings-card-head">
              <div>
                <h2 className="panel-title" style={{ marginBottom: "0.2rem" }}>
                  런타임 &amp; 모델 관리
                </h2>
                {runtime ? (
                  <p className="muted-text" style={{ margin: 0 }}>
                    데이터 경로: <code>{runtime.data_dir}</code>
                  </p>
                ) : null}
              </div>
              {runtime ? (
                <div className="header-actions">
                  <span
                    className={`mission-pill ${runtime.ffmpeg_found ? "pill-achieved" : "pill-missed"}`}
                  >
                    ffmpeg {runtime.ffmpeg_found ? "감지됨" : "없음"}
                  </span>
                  <span
                    className={`mission-pill ${runtime.ffprobe_found ? "pill-achieved" : "pill-missed"}`}
                  >
                    ffprobe {runtime.ffprobe_found ? "감지됨" : "없음"}
                  </span>
                </div>
              ) : null}
            </div>

            {(() => {
              const allArtifacts = runtime?.artifacts ?? [];
              const autoArtifacts = allArtifacts.filter(
                (art) => art.downloadable || art.installed,
              );
              const manualArtifacts = allArtifacts.filter(
                (art) => !(art.downloadable || art.installed),
              );

              const renderArtifactCard = (art: RuntimeArtifactStatus) => {
                const blocked =
                  !art.downloadable ||
                  art.state === "placeholder" ||
                  art.state === "manual_only" ||
                  art.installed ||
                  art.state === "downloading";
                const dlJobId = downloadJobByArtifact[art.id] ?? art.active_job_id;
                const badgeClass =
                  art.state === "installed"
                    ? "pill-achieved"
                    : art.state === "quarantined" || art.state === "error"
                      ? "pill-missed"
                      : art.state === "downloading" || art.state === "partial"
                        ? "pill-pending"
                        : "pill-partial";

                return (
                  <article key={art.id} className="artifact-card">
                    <div className="artifact-head">
                      <div>
                        <strong>{art.id}</strong>{" "}
                        <span className="muted-text">({art.kind} · {art.version})</span>
                      </div>
                      <span className={`mission-pill ${badgeClass}`}>
                        {RUNTIME_STATE_LABELS[art.state] ?? art.state}
                      </span>
                    </div>
                    <div className="artifact-meta">
                      <span>경로: <code>{art.dest_rel_path}</code></span>
                      <span>
                        SHA-256:{" "}
                        {art.sha256 ? (
                          <code>{art.sha256.slice(0, 12)}…</code>
                        ) : (
                          "미고정"
                        )}
                      </span>
                      {art.size_bytes > 0 ? (
                        <span>크기: {formatBytes(art.size_bytes)}</span>
                      ) : null}
                    </div>
                    <p className="artifact-license">{art.license_note}</p>
                    {art.notes ? <p className="muted-text" style={{ margin: 0 }}>{art.notes}</p> : null}
                    {art.last_error ? (
                      <p className="inline-error" role="alert">
                        오류: {art.last_error}
                      </p>
                    ) : null}

                    <div className="artifact-actions">
                      <button
                        type="button"
                        data-testid={`runtime-dl-${art.id}`}
                        className="btn btn-secondary btn-sm"
                        disabled={blocked || downloadingId === art.id}
                        onClick={() => void handleDownload(art)}
                      >
                        {art.installed
                          ? "설치 완료"
                          : art.state === "downloading"
                            ? "다운로드 중…"
                            : "다운로드"}
                      </button>
                      {art.state === "placeholder" ? (
                        <span className="muted-text">
                          미고정 플레이스홀더 항목입니다. 배포 URL 및 SHA-256 고정 후 활성화됩니다.
                        </span>
                      ) : art.state === "manual_only" ? (
                        <span className="muted-text">
                          수동 설치 전용 항목입니다. 라이선스 및 안내에 따라 직접 배치하세요.
                        </span>
                      ) : null}
                    </div>

                    {dlJobId ? (
                      <JobProgressBar
                        jobId={dlJobId}
                        allowCancel={false}
                        variant="download"
                        onComplete={() => {
                          void refreshRuntimeOnly();
                        }}
                      />
                    ) : null}
                  </article>
                );
              };

              return (
                <>
                  <div className="artifact-list">
                    {autoArtifacts.map(renderArtifactCard)}
                  </div>
                  {manualArtifacts.length > 0 ? (
                    <details
                      className="optional-details"
                      data-testid="settings-manual-artifacts-drawer"
                      style={{ marginTop: "0.85rem" }}
                    >
                      <summary>
                        고급 · 수동 설치 전용 항목 ({manualArtifacts.length}종)
                      </summary>
                      <div className="artifact-list" style={{ marginTop: "0.65rem" }}>
                        {manualArtifacts.map(renderArtifactCard)}
                      </div>
                    </details>
                  ) : null}
                </>
              );
            })()}
          </section>
        </>
      )}
    </div>
  );
}
