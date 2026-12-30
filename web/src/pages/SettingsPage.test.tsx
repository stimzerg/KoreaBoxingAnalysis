import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SettingsPage } from "./SettingsPage";
import type { JobEvent } from "../types/api";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  close = vi.fn();

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  emit(event: JobEvent) {
    act(() => {
      this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(event) }));
    });
  }
}

const MOCK_PROVIDERS = {
  discovered: [
    {
      provider_type: "Ollama",
      name: "Ollama",
      status: "running",
      supports_vision: true,
      models: ["gemma4:e4b", "gemma4:12b"],
      experimental: false,
    },
    {
      provider_type: "LmStudio",
      name: "LM Studio",
      status: "unreachable",
      supports_vision: false,
      models: [],
      experimental: false,
    },
    {
      provider_type: "LocalGguf",
      name: "NVIDIA Dory2.0 4B (실험/텍스트 전용)",
      status: "not_configured",
      supports_vision: false,
      models: [],
      experimental: true,
    },
    {
      provider_type: "Cli",
      name: "Claude CLI",
      status: "installed",
      supports_vision: false,
      models: ["claude"],
      experimental: false,
    },
    {
      provider_type: "Anthropic",
      name: "Anthropic API",
      status: "key_missing",
      supports_vision: true,
      models: [],
      experimental: false,
    },
    {
      provider_type: "Rule",
      name: "내장 룰 코치",
      status: "available",
      supports_vision: false,
      models: ["deterministic-rule-v1"],
      experimental: false,
    },
  ],
  configs: [
    {
      id: "ollama",
      provider_type: "Ollama",
      display_name: "Google Gemma 4 (Ollama)",
      base_url: "http://127.0.0.1:11434",
      default_model: "gemma4:e4b",
      supports_vision: true,
      default_params_json: '{"num_ctx":16384,"max_keyframes":8}',
      has_api_key: false,
      secret_ref: null,
      enabled: true,
      priority: 15,
      updated_at: "2026-12-28T10:00:00Z",
    },
    {
      id: "anthropic",
      provider_type: "Anthropic",
      display_name: "Anthropic API",
      base_url: null,
      default_model: "claude-sonnet-4-20250514",
      supports_vision: true,
      default_params_json: "{}",
      has_api_key: false,
      secret_ref: null,
      enabled: true,
      priority: 25,
      updated_at: "2026-12-28T10:00:00Z",
    },
  ],
};

const MOCK_RUNTIME = {
  schema_version: 1,
  data_dir: "/data",
  manifest_path: "/manifest.json",
  ffmpeg_found: true,
  ffprobe_found: true,
  artifacts: [
    {
      id: "gemma4-e4b",
      kind: "llm_model",
      version: "unpinned-template",
      url: "",
      sha256: "",
      size_bytes: 0,
      dest_rel_path: "models/llm/gemma4-e4b-q4_k_m.gguf",
      dest_path: "/data/models/llm/gemma4-e4b-q4_k_m.gguf",
      license_note: "Apache-2.0 (Google Gemma 4 E4B)",
      manifest_status: "placeholder",
      notes: "Unpinned placeholder.",
      downloadable: false,
      installed: false,
      installed_bytes: null,
      partial_bytes: 0,
      quarantined: false,
      state: "placeholder",
      downloaded_bytes: 0,
      total_bytes: 0,
      progress_pct: 0,
      last_error: null,
      active_job_id: null,
    },
    {
      id: "dory2.0-4b",
      kind: "llm_model",
      version: "experimental-template",
      url: "",
      sha256: "",
      size_bytes: 0,
      dest_rel_path: "models/llm/dory2.0-4b.gguf",
      dest_path: "/data/models/llm/dory2.0-4b.gguf",
      license_note: "OpenMDW-1.1 — LICENSE and NOTICE files must accompany weights.",
      manifest_status: "manual_only",
      notes: "Requires llama.cpp#32766+.",
      downloadable: false,
      installed: false,
      installed_bytes: null,
      partial_bytes: 0,
      quarantined: false,
      state: "manual_only",
      downloaded_bytes: 0,
      total_bytes: 0,
      progress_pct: 0,
      last_error: null,
      active_job_id: null,
    },
    {
      id: "yolo26n-pose",
      kind: "pose_model",
      version: "1.0.0",
      url: "https://example.com/yolo26n-pose.onnx",
      sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      size_bytes: 1024,
      dest_rel_path: "models/pose/yolo26n-pose.onnx",
      dest_path: "/data/models/pose/yolo26n-pose.onnx",
      license_note: "Ultralytics AGPL-3.0",
      manifest_status: "pinned",
      notes: null,
      downloadable: true,
      installed: false,
      installed_bytes: null,
      partial_bytes: 0,
      quarantined: false,
      state: "not_installed",
      downloaded_bytes: 0,
      total_bytes: 1024,
      progress_pct: 0,
      last_error: null,
      active_job_id: null,
    },
  ],
};

describe("SettingsPage", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    MockWebSocket.instances = [];
    fetchMock.mockReset();
    localStorage.clear();
    sessionStorage.clear();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Gemma 4 default, Dory2.0 path+loop+baseUrl, preserves enabled/priority on PUT, tests connection, gates consent & lmstudio, recoaches gemini-cli, and downloads without cancel button", async () => {
    let providerGetCalls = 0;
    let runtimeGetCalls = 0;
    const putBodies: Array<{ url: string; body: Record<string, unknown> }> = [];
    const recoachBodies: Array<Record<string, unknown>> = [];

    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        providerGetCalls += 1;
        return Promise.resolve(
          new Response(JSON.stringify(MOCK_PROVIDERS), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/runtime/status") {
        runtimeGetCalls += 1;
        return Promise.resolve(
          new Response(JSON.stringify(MOCK_RUNTIME), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url.startsWith("/api/sessions") && (!init?.method || init.method === "GET")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: "sess-1",
                tenant_id: "local",
                owner_user_id: null,
                video_path: "/v.mp4",
                proxy_path: null,
                video_hash: null,
                recorded_date: "2026-12-28",
                date_source: "Manual",
                duration_ms: 180000,
                fps: 30,
                width: 1280,
                height: 720,
                red_profile_id: null,
                blue_profile_id: null,
                red_display_name: "홍프로",
                blue_display_name: "청프로",
                primary_corner: null,
                ring_preset_id: null,
                calibration_json: null,
                pose_cache_path: "/p.bpose",
                pose_model_id: null,
                status: "completed",
                created_at: "2026-12-28T10:00:00Z",
              },
            ]),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.startsWith("/api/ai/providers/") && init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        putBodies.push({ url, body });
        const id = url.split("/").pop() ?? "unknown";
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id,
              provider_type: body.provider_type ?? "Anthropic",
              display_name: body.display_name ?? id,
              base_url: body.base_url ?? null,
              default_model: body.default_model ?? null,
              supports_vision: body.supports_vision ?? true,
              default_params_json: body.default_params_json ?? "{}",
              has_api_key: Boolean(body.api_key) || id === "anthropic",
              secret_ref: id === "anthropic" ? "anthropic" : null,
              enabled: body.enabled ?? false,
              priority: body.priority ?? 50,
              updated_at: "2026-12-28T10:05:00Z",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/ai/providers/test" && init?.method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              ok: true,
              provider_id: "ollama",
              provider_type: "Ollama",
              status: "running",
              message: "Connected (2 models)",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/sessions/sess-1/recoach" && init?.method === "POST") {
        recoachBodies.push(JSON.parse(String(init.body)) as Record<string, unknown>);
        return Promise.resolve(
          new Response(
            JSON.stringify({ job_id: "recoach-1", session_id: "sess-1", stage: "Queued" }),
            { status: 202, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/runtime/download" && init?.method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              job_id: "dl-1",
              artifact_id: "yolo26n-pose",
              status: "downloading",
              dest_path: "/data/models/pose/yolo26n-pose.onnx",
            }),
            { status: 202, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<SettingsPage />);

    // Primary Gemma 4 save preserves existing priority=15 and enabled=true
    expect(await screen.findByText(/기본 로컬 AI: Google Gemma 4/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Gemma 4 설정 저장" }));
    await waitFor(() => {
      expect(putBodies.some((p) => p.url === "/api/ai/providers/ollama")).toBe(true);
    });
    const gemmaPut = putBodies.find((p) => p.url === "/api/ai/providers/ollama")!.body;
    expect(gemmaPut.priority).toBe(15);
    expect(gemmaPut.enabled).toBe(true);
    expect(JSON.parse(String(gemmaPut.default_params_json))).toEqual({
      num_ctx: 16384,
      max_keyframes: 8,
    });

    // Connection test
    const testBtns = screen.getAllByRole("button", { name: "연결 테스트" });
    await user.click(testBtns[0]!);
    expect(await screen.findByText(/실행 중: Connected \(2 models\)/)).toBeInTheDocument();

    // Experimental Dory2.0 4B text-only panel + base_url + loop_count
    expect(screen.getByRole("heading", { name: /NVIDIA Dory2\.0 4B/ })).toBeInTheDocument();
    expect(screen.getAllByText(/실험적 \/ 텍스트 전용/).length).toBeGreaterThanOrEqual(1);
    const doryBin = screen.getByLabelText(/llama\.cpp#32766/);
    await user.type(doryBin, "/opt/llama/llama-server");
    await user.type(screen.getByLabelText(/실행 중인 llama-server Base URL/), "http://127.0.0.1:8080");
    await user.selectOptions(screen.getByLabelText(/Loop 횟수/), "4");
    await user.click(screen.getByRole("button", { name: "Dory2.0 설정 저장" }));
    await waitFor(() => {
      expect(putBodies.some((p) => p.url === "/api/ai/providers/dory")).toBe(true);
    });
    const doryPut = putBodies.find((p) => p.url === "/api/ai/providers/dory")!.body;
    expect(doryPut.base_url).toBe("http://127.0.0.1:8080");
    expect(JSON.parse(String(doryPut.default_params_json))).toEqual({
      custom_llama_bin: "/opt/llama/llama-server",
      loop_count: 4,
    });

    // LmStudio recoach is enabled without cloud consent and sends provider_id="lmstudio"
    await user.selectOptions(screen.getByLabelText("재코칭 제공자"), "lmstudio");
    const recoachBtn = screen.getByRole("button", { name: "재코칭 실행" });
    expect(recoachBtn).toBeEnabled();
    expect(
      screen.queryByText(/LM Studio 재코칭은 현재 직접 지원되지 않습니다/),
    ).not.toBeInTheDocument();
    await user.click(recoachBtn);
    await waitFor(() => expect(recoachBodies).toHaveLength(1));
    expect(recoachBodies[0]?.provider_id).toBe("lmstudio");
    expect(recoachBodies[0]?.cloud_consent_granted).toBe(false);

    // gemini-cli gated by consent and sends provider_id="gemini-cli"
    await user.selectOptions(screen.getByLabelText("재코칭 제공자"), "gemini-cli");
    expect(recoachBtn).toBeDisabled();
    await user.click(screen.getByLabelText(/외부 클라우드 전송 동의/));
    expect(recoachBtn).toBeEnabled();
    await user.click(recoachBtn);
    await waitFor(() => expect(recoachBodies).toHaveLength(2));
    expect(recoachBodies[1]?.provider_id).toBe("gemini-cli");
    expect(recoachBodies[1]?.cloud_consent_granted).toBe(true);

    // API key input sends top-level api_key, preserves enabled=true/priority=25, clears input, never touches storage
    const keyInput = screen.getByLabelText("Anthropic API 키") as HTMLInputElement;
    await user.type(keyInput, "sk-ant-secret-12345");
    await user.click(screen.getByRole("button", { name: "Anthropic 키 저장" }));
    await waitFor(() => {
      expect(putBodies.filter((p) => p.url === "/api/ai/providers/anthropic")).toHaveLength(1);
    });
    const antPut1 = putBodies.find((p) => p.url === "/api/ai/providers/anthropic")!.body;
    expect(antPut1.api_key).toBe("sk-ant-secret-12345");
    expect(antPut1.enabled).toBe(true);
    expect(antPut1.priority).toBe(25);
    expect(String(antPut1.default_params_json ?? "{}")).not.toContain("sk-ant-secret");
    expect(keyInput.value).toBe("");
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    expect(screen.getByText(/OS Keyring 저장됨/)).toBeInTheDocument();

    // Saving again with empty key omits api_key (does not clear existing secret)
    await user.click(screen.getByRole("button", { name: "Anthropic 키 저장" }));
    await waitFor(() => {
      expect(putBodies.filter((p) => p.url === "/api/ai/providers/anthropic")).toHaveLength(2);
    });
    const antPut2 = putBodies.filter((p) => p.url === "/api/ai/providers/anthropic")[1]!.body;
    expect("api_key" in antPut2).toBe(false);

    // Dirty edit before runtime download completes must NOT be clobbered
    await user.clear(doryBin);
    await user.type(doryBin, "/dirty/unsaved/path");

    // Runtime & model manager badges & disabled placeholder/manual_only downloads
    expect(screen.getByTestId("runtime-dl-gemma4-e4b")).toBeDisabled();
    expect(screen.getByTestId("runtime-dl-dory2.0-4b")).toBeDisabled();
    expect(screen.getByTestId("runtime-dl-yolo26n-pose")).toBeEnabled();
    expect(screen.getByText(/OpenMDW-1\.1/)).toBeInTheDocument();

    // Start pinned download -> download progress bar hides cancel button & uses download wording
    const beforeProviders = providerGetCalls;
    const beforeRuntime = runtimeGetCalls;
    await user.click(screen.getByTestId("runtime-dl-yolo26n-pose"));
    expect(await screen.findByText("다운로드 대기")).toBeInTheDocument();
    const dlBar = screen.getByLabelText("다운로드 진행 상태");
    expect(dlBar.textContent).not.toContain("분석 취소");

    // Complete download via WS -> refreshes ONLY runtime status and preserves dirty Dory input
    const dlWs = MockWebSocket.instances.find((w) => w.url.includes("job_id=dl-1"));
    expect(dlWs).toBeDefined();
    dlWs!.emit({
      job_id: "dl-1",
      session_id: "runtime",
      stage: "Completed",
      progress_pct: 100,
      eta_sec: 0,
      message: "완료",
    });

    await waitFor(() => expect(runtimeGetCalls).toBe(beforeRuntime + 1));
    expect(providerGetCalls).toBe(beforeProviders);
    expect(doryBin).toHaveValue("/dirty/unsaved/path");
  });

  it("sends empty base_url when clearing saved Dory URL and tests each CLI card by its own provider_id", async () => {
    const putBodies: Array<{ url: string; body: Record<string, unknown> }> = [];
    const testBodies: Array<Record<string, unknown>> = [];

    const mockWithMultiCli = {
      discovered: [
        {
          provider_type: "Cli",
          name: "Claude CLI",
          status: "installed",
          supports_vision: false,
          models: ["claude"],
          experimental: false,
        },
        {
          provider_type: "Cli",
          name: "Codex CLI",
          status: "not_installed",
          supports_vision: false,
          models: [],
          experimental: false,
        },
        {
          provider_type: "Cli",
          name: "Gemini CLI",
          status: "not_installed",
          supports_vision: false,
          models: [],
          experimental: false,
        },
      ],
      configs: [
        {
          id: "dory",
          provider_type: "LocalGguf",
          display_name: "NVIDIA Dory2.0 4B (실험/텍스트 전용)",
          base_url: "http://127.0.0.1:8080",
          default_model: "dory2.0-4b",
          supports_vision: false,
          default_params_json: '{"custom_dory_llama_bin":"/legacy/dory-llama-server","loop_count":2}',
          has_api_key: false,
          secret_ref: null,
          enabled: false,
          priority: 40,
          updated_at: "2026-12-28T10:00:00Z",
        },
      ],
    };

    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        return Promise.resolve(
          new Response(JSON.stringify(mockWithMultiCli), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/runtime/status") {
        return Promise.resolve(
          new Response(JSON.stringify(MOCK_RUNTIME), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url.startsWith("/api/sessions")) {
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/ai/providers/dory" && init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        putBodies.push({ url, body });
        return Promise.resolve(
          new Response(
            JSON.stringify({
              ...mockWithMultiCli.configs[0],
              base_url: body.base_url ? String(body.base_url) : null,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url === "/api/ai/providers/test" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        testBodies.push(body);
        return Promise.resolve(
          new Response(
            JSON.stringify({
              ok: body.provider_id === "claude",
              provider_id: body.provider_id,
              provider_type: "Cli",
              status: body.provider_id === "claude" ? "installed" : "not_installed",
              message: body.provider_id === "claude" ? "found" : "missing",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({}), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<SettingsPage />);

    const doryBin = (await screen.findByLabelText(/llama\.cpp#32766/)) as HTMLInputElement;
    expect(doryBin.value).toBe("/legacy/dory-llama-server");
    const loopSelect = screen.getByLabelText(/Loop 횟수/) as HTMLSelectElement;
    expect(loopSelect.value).toBe("2");

    const urlInput = screen.getByLabelText(/실행 중인 llama-server Base URL/) as HTMLInputElement;
    expect(urlInput.value).toBe("http://127.0.0.1:8080");
    await user.clear(urlInput);
    await user.click(screen.getByRole("button", { name: "Dory2.0 설정 저장" }));
    await waitFor(() => expect(putBodies).toHaveLength(1));
    expect("base_url" in putBodies[0]!.body).toBe(true);
    expect(putBodies[0]!.body.base_url).toBe("");
    expect(JSON.parse(String(putBodies[0]!.body.default_params_json))).toEqual({
      custom_llama_bin: "/legacy/dory-llama-server",
      loop_count: 2,
    });

    await user.click(screen.getByRole("button", { name: "Codex CLI 연결 테스트" }));
    await user.click(screen.getByRole("button", { name: "Gemini CLI 연결 테스트" }));
    await waitFor(() => expect(testBodies).toHaveLength(2));
    expect(testBodies[0]?.provider_id).toBe("codex");
    expect(testBodies[1]?.provider_id).toBe("gemini-cli");
  });

  it("persists default pose model preference and displays Apache-2.0 readiness status", async () => {
    window.localStorage.clear();
    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        return Promise.resolve(
          new Response(JSON.stringify({ discovered: [], configs: [] }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/runtime/status") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              ...MOCK_RUNTIME,
              artifacts: [
                { ...MOCK_RUNTIME.artifacts[0], id: "rtmpose-m", installed: true },
                { ...MOCK_RUNTIME.artifacts[0], id: "rtmdet-m-person", installed: true },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<SettingsPage />);

    expect(await screen.findByText("상업용 Apache-2.0 준비 완료")).toBeInTheDocument();
    const poseSelect = screen.getByLabelText("기본 포즈 추정 모델") as HTMLSelectElement;
    await user.selectOptions(poseSelect, "rtmpose-m");
    expect(window.localStorage.getItem("kba_default_pose_model_id")).toBe("rtmpose-m");
  });

  it("renders Quick Start card, switches default AI cleanly by disabling competing provider, persists cloud consent in DB payload only, and navigates to upload", async () => {
    window.localStorage.clear();
    const putCalls: Array<{ id: string; body: Record<string, unknown> }> = [];
    const onNavigateUpload = vi.fn();

    const rtWithGemma = {
      ...MOCK_RUNTIME,
      ffmpeg_found: true,
      ffprobe_found: true,
      artifacts: [
        { ...MOCK_RUNTIME.artifacts[0], id: "onnxruntime-cpu", kind: "onnxruntime", installed: true, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[0], id: "yolo11n-pose", kind: "pose_model", installed: true, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[0], id: "yolo26n-pose", kind: "pose_model", installed: false, downloadable: false },
        { ...MOCK_RUNTIME.artifacts[0], id: "llama-server-vulkan-cpu", kind: "llm_runtime", installed: true, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[0], id: "gemma4-e4b", kind: "llm_model", installed: true, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[0], id: "gemma4-e4b-mmproj", kind: "llm_model", installed: true, downloadable: true },
      ],
    };

    const aiState = {
      discovered: [],
      configs: [
        {
          id: "ollama",
          provider_type: "Ollama",
          display_name: "Google Gemma 4 (Ollama)",
          base_url: "http://127.0.0.1:11434",
          default_model: "gemma4:e4b",
          supports_vision: true,
          default_params_json: "{}",
          has_api_key: false,
          secret_ref: null,
          enabled: true,
          priority: 10,
          updated_at: "2026-12-28T10:00:00Z",
        },
        {
          id: "anthropic",
          provider_type: "Anthropic",
          display_name: "Anthropic API",
          base_url: null,
          default_model: "claude-sonnet-4-20250514",
          supports_vision: true,
          default_params_json: "{}",
          has_api_key: true,
          secret_ref: "anthropic",
          enabled: false,
          priority: 50,
          updated_at: "2026-12-28T10:00:00Z",
        },
      ],
    };

    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        return Promise.resolve(
          new Response(JSON.stringify(aiState), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/runtime/status") {
        return Promise.resolve(
          new Response(JSON.stringify(rtWithGemma), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url.startsWith("/api/ai/providers/") && init?.method === "PUT") {
        const id = url.replace("/api/ai/providers/", "");
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        putCalls.push({ id, body });
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id,
              provider_type: body.provider_type ?? "ManagedLlama",
              display_name: body.display_name ?? id,
              base_url: body.base_url ?? null,
              default_model: body.default_model ?? null,
              supports_vision: body.supports_vision ?? true,
              default_params_json: body.default_params_json ?? "{}",
              has_api_key: id === "anthropic",
              secret_ref: id === "anthropic" ? "anthropic" : null,
              enabled: body.enabled ?? false,
              priority: body.priority ?? 1,
              updated_at: "2026-12-28T10:00:00Z",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<SettingsPage onNavigateUpload={onNavigateUpload} />);

    expect(await screen.findByTestId("settings-quickstart-card")).toBeInTheDocument();
    expect(screen.getByText("필수 구성 준비 완료")).toBeInTheDocument();

    // Non-downloadable placeholder pose model option is disabled
    const poseSelect = screen.getByLabelText("기본 포즈 추정 모델") as HTMLSelectElement;
    const yolo26Option = Array.from(poseSelect.options).find((o) => o.value === "yolo26n-pose");
    expect(yolo26Option).toBeDisabled();

    // Activate bundled Gemma 4 -> disables competing ollama and sets priority=1 on managed_llama
    await user.click(screen.getByTestId("settings-activate-bundled-gemma-btn"));
    await waitFor(() => {
      expect(putCalls.some((p) => p.id === "ollama" && p.body.enabled === false)).toBe(true);
      expect(
        putCalls.some(
          (p) => p.id === "managed_llama" && p.body.enabled === true && p.body.priority === 1,
        ),
      ).toBe(true);
    });

    // Switch default AI coach to Anthropic API -> requires consent checkbox, stores consent only in PUT payload
    putCalls.length = 0;
    const defaultAiSelect = screen.getByLabelText("기본 분석 AI 코치");
    await user.selectOptions(defaultAiSelect, "anthropic");
    const applyBtn = screen.getByTestId("settings-apply-default-ai-btn");
    expect(applyBtn).toBeDisabled();
    await user.click(screen.getByLabelText(/외부 CLI\/클라우드 제공자를 기본 AI 코치로 사용할 때/));
    expect(applyBtn).toBeEnabled();
    await user.click(applyBtn);

    await waitFor(() => {
      expect(putCalls.some((p) => p.id === "anthropic")).toBe(true);
    });
    const antPut = putCalls.find((p) => p.id === "anthropic")!;
    expect(antPut.body.enabled).toBe(true);
    expect(antPut.body.priority).toBe(1);
    expect(JSON.parse(String(antPut.body.default_params_json))).toMatchObject({
      cloud_consent_granted: true,
    });
    expect(window.localStorage.length).toBe(0);

    await user.click(screen.getByTestId("settings-go-upload-btn"));
    expect(onNavigateUpload).toHaveBeenCalledTimes(1);
  });

  it("enables all pinned pose models without manual placement labels and collapses manual-only artifacts", async () => {
    window.localStorage.clear();
    const rtAllPinned = {
      ...MOCK_RUNTIME,
      ffmpeg_found: false,
      ffprobe_found: false,
      artifacts: [
        { ...MOCK_RUNTIME.artifacts[2]!, id: "ffmpeg-win-x64", kind: "media_tool", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "onnxruntime-cpu", kind: "onnxruntime", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "yolo26n-pose", kind: "pose_model", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "yolo26s-pose", kind: "pose_model", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "yolo26m-pose", kind: "pose_model", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "yolo11n-pose", kind: "pose_model", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "rtmpose-m", kind: "pose_model", installed: false, downloadable: true },
        { ...MOCK_RUNTIME.artifacts[2]!, id: "yolox-s-person", kind: "pose_model", installed: false, downloadable: true },
        MOCK_RUNTIME.artifacts[1]!, // dory2.0-4b manual_only
      ],
    };

    fetchMock.mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        return Promise.resolve(
          new Response(JSON.stringify({ discovered: [], configs: [] }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url === "/api/runtime/status") {
        return Promise.resolve(
          new Response(JSON.stringify(rtAllPinned), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });

    const user = userEvent.setup();
    render(<SettingsPage />);

    const poseSelect = (await screen.findByLabelText("기본 포즈 추정 모델")) as HTMLSelectElement;
    for (const opt of Array.from(poseSelect.options)) {
      expect(opt).toBeEnabled();
      expect(opt.textContent).not.toContain("수동 배치 필요");
    }

    await user.selectOptions(poseSelect, "yolo26s-pose");
    expect(screen.getByText(/YOLO26s-Pose/)).toBeInTheDocument();

    const manualDrawer = screen.getByTestId("settings-manual-artifacts-drawer");
    expect(manualDrawer).not.toHaveAttribute("open");
    expect(manualDrawer.textContent).toContain("dory2.0-4b");
  });
});
