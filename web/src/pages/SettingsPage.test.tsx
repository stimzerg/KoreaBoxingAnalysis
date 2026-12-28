import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SettingsPage } from "./SettingsPage";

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
      priority: 10,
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
    fetchMock.mockReset();
    localStorage.clear();
    sessionStorage.clear();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders Gemma 4 default, Dory2.0 path+loop controls, CLI consent gate, clears API key after PUT, and disables placeholder download", async () => {
    fetchMock.mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/ai/providers") {
        return Promise.resolve(
          new Response(JSON.stringify(MOCK_PROVIDERS), {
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
      if (url === "/api/ai/providers/anthropic" && init?.method === "PUT") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id: "anthropic",
              provider_type: "Anthropic",
              display_name: "Anthropic API",
              base_url: null,
              default_model: "claude-sonnet-4-20250514",
              supports_vision: true,
              default_params_json: "{}",
              has_api_key: true,
              secret_ref: "anthropic",
              enabled: true,
              priority: 50,
              updated_at: "2026-12-28T10:05:00Z",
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

    // Primary Gemma 4 & auto-detected providers
    expect(await screen.findByText(/기본 로컬 AI: Google Gemma 4/)).toBeInTheDocument();
    expect(screen.getAllByText(/gemma4:e4b/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/12B 자동 권장/).length).toBeGreaterThanOrEqual(1);

    // Experimental Dory2.0 4B text-only panel
    expect(screen.getByRole("heading", { name: /NVIDIA Dory2\.0 4B/ })).toBeInTheDocument();
    expect(screen.getAllByText(/실험적 \/ 텍스트 전용/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByLabelText(/llama\.cpp#32766/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Loop 횟수/)).toHaveValue("1");
    await user.selectOptions(screen.getByLabelText(/Loop 횟수/), "4");
    expect(screen.getByLabelText(/Loop 횟수/)).toHaveValue("4");

    // CLI consent gate disables cloud/CLI recoach until checked
    await user.selectOptions(screen.getByLabelText("재코칭 제공자"), "claude");
    const recoachBtn = screen.getByRole("button", { name: "재코칭 실행" });
    expect(recoachBtn).toBeDisabled();
    await user.click(screen.getByLabelText(/외부 클라우드 전송 동의/));
    expect(recoachBtn).toBeEnabled();

    // API key input clears after save and never touches localStorage/sessionStorage
    const keyInput = screen.getByLabelText("Anthropic API 키") as HTMLInputElement;
    await user.type(keyInput, "sk-ant-secret-12345");
    await user.click(screen.getByRole("button", { name: "Anthropic 키 저장" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/ai/providers/anthropic",
        expect.objectContaining({
          method: "PUT",
        }),
      );
    });
    expect(keyInput.value).toBe("");
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    expect(screen.getByText(/OS Keyring 저장됨/)).toBeInTheDocument();

    // Runtime & model manager badges & disabled placeholder/manual_only downloads
    expect(screen.getByTestId("runtime-dl-gemma4-e4b")).toBeDisabled();
    expect(screen.getByTestId("runtime-dl-dory2.0-4b")).toBeDisabled();
    expect(screen.getByTestId("runtime-dl-yolo26n-pose")).toBeEnabled();
    expect(screen.getByText(/OpenMDW-1\.1/)).toBeInTheDocument();
  });
});
