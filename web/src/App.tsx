import { useCallback, useEffect, useState } from "react";
import { listAiProviders } from "./api/client";
import { CalendarPage } from "./pages/CalendarPage";
import { UploadCalibratePage } from "./pages/UploadCalibratePage";

type RouteState =
  | { view: "calendar" }
  | { view: "upload" }
  | { view: "analysis"; sessionId: string }
  | { view: "settings" };

function parseLocation(pathname: string): RouteState {
  if (pathname.startsWith("/upload")) {
    return { view: "upload" };
  }
  if (pathname.startsWith("/settings")) {
    return { view: "settings" };
  }
  const sessionMatch = pathname.match(/^\/sessions\/([^/]+)/);
  if (sessionMatch?.[1]) {
    return { view: "analysis", sessionId: decodeURIComponent(sessionMatch[1]) };
  }
  return { view: "calendar" };
}

function routeToPath(route: RouteState): string {
  switch (route.view) {
    case "calendar":
      return "/";
    case "upload":
      return "/upload";
    case "analysis":
      return `/sessions/${encodeURIComponent(route.sessionId)}`;
    case "settings":
      return "/settings";
  }
}

function formatAiBadge(
  configs: Array<{ enabled: boolean; display_name: string; default_model: string | null; supports_vision: boolean }>,
  discovered: Array<{ name: string; status: string; supports_vision: boolean; models: string[] }>,
): string {
  const activeConfig = configs.find((c) => c.enabled);
  if (activeConfig) {
    const label = activeConfig.default_model || activeConfig.display_name;
    return activeConfig.supports_vision ? `${label} (비전)` : `${label} (텍스트)`;
  }
  const running = discovered.find((d) => d.status === "running" || d.status === "configured");
  if (running) {
    const model = running.models[0] || running.name;
    return running.supports_vision ? `${model} (비전)` : `${model} (텍스트)`;
  }
  return "규칙 코치 (오프라인)";
}

export function App() {
  const [route, setRoute] = useState<RouteState>(() =>
    parseLocation(window.location.pathname),
  );
  const [aiStatusLabel, setAiStatusLabel] = useState<string>("Gemma 4 E4B (비전)");

  const navigate = useCallback((next: RouteState) => {
    setRoute(next);
    const targetPath = routeToPath(next);
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
  }, []);

  useEffect(() => {
    const handlePop = () => {
      setRoute(parseLocation(window.location.pathname));
    };
    window.addEventListener("popstate", handlePop);
    return () => window.removeEventListener("popstate", handlePop);
  }, []);

  useEffect(() => {
    let active = true;
    listAiProviders()
      .then((res) => {
        if (!active) return;
        setAiStatusLabel(formatAiBadge(res.configs, res.discovered));
      })
      .catch(() => {
        // Keep default fallback label while server is offline during dev
      });
    return () => {
      active = false;
    };
  }, []);

  const openSession = useCallback(
    (sessionId: string) => {
      navigate({ view: "analysis", sessionId });
    },
    [navigate],
  );

  return (
    <div className="app-shell">
      <nav className="top-nav" aria-label="주 메뉴">
        <div className="nav-brand">
          <span className="brand-corners" aria-hidden="true">
            <span className="brand-red" />
            <span className="brand-blue" />
          </span>
          <strong>KoreaBoxingAnalysis</strong>
        </div>

        <div className="nav-tabs">
          <button
            type="button"
            className={`nav-tab ${route.view === "calendar" ? "is-active" : ""}`}
            onClick={() => navigate({ view: "calendar" })}
          >
            캘린더
          </button>
          <button
            type="button"
            className={`nav-tab ${route.view === "upload" ? "is-active" : ""}`}
            onClick={() => navigate({ view: "upload" })}
          >
            업로드 & 분석
          </button>
          <button
            type="button"
            className={`nav-tab ${route.view === "analysis" ? "is-active" : ""}`}
            onClick={() =>
              navigate({
                view: "analysis",
                sessionId: route.view === "analysis" ? route.sessionId : "preview",
              })
            }
          >
            분석 뷰어
          </button>
          <button
            type="button"
            className={`nav-tab ${route.view === "settings" ? "is-active" : ""}`}
            onClick={() => navigate({ view: "settings" })}
          >
            AI·런타임 설정
          </button>
        </div>

        <div className="nav-status">
          <span className="ai-nav-pill">AI: {aiStatusLabel}</span>
        </div>
      </nav>

      <main className="app-main">
        {route.view === "calendar" ? (
          <CalendarPage
            onOpenSession={openSession}
            onNavigateUpload={() => navigate({ view: "upload" })}
            aiStatusLabel={aiStatusLabel}
          />
        ) : route.view === "upload" ? (
          <UploadCalibratePage onOpenSession={openSession} />
        ) : route.view === "analysis" ? (
          <div className="page-container">
            <section className="panel-card placeholder-card">
              <h1 className="page-title">세션 분석 뷰어</h1>
              <p className="page-subtitle">
                선택된 세션: <code>{route.sessionId}</code>
              </p>
              <p className="muted-text">
                스켈레톤 오버레이 영상 플레이어, 라운드/코너 보정, 홍·청 대칭 AI 코칭 리포트 및 롤모델 영상 패널은 다음 단계(Task 12)에서 연결됩니다.
              </p>
              <div className="panel-footer-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => navigate({ view: "calendar" })}
                >
                  캘린더로 돌아가기
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => navigate({ view: "upload" })}
                >
                  새 영상 업로드
                </button>
              </div>
            </section>
          </div>
        ) : (
          <div className="page-container">
            <section className="panel-card placeholder-card">
              <h1 className="page-title">AI 코치 및 런타임 설정</h1>
              <p className="muted-text">
                Ollama/llama-server/클라우드 API 제공자 설정 및 ONNX/Gemma 모델 다운로드 매니저는 다음 단계(Task 12)에서 연결됩니다.
              </p>
              <div className="panel-footer-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => navigate({ view: "calendar" })}
                >
                  캘린더로 돌아가기
                </button>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
