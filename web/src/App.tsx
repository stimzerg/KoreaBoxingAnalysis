import { useCallback, useEffect, useState } from "react";
import { listAiProviders } from "./api/client";
import {
  drillPrescriptionToConfig,
  type DrillConfig,
} from "./components/drillTimerEngine";
import { AnalysisPage } from "./pages/AnalysisPage";
import { CalendarPage } from "./pages/CalendarPage";
import { ComparePage } from "./pages/ComparePage";
import { DrillTimerPage } from "./pages/DrillTimerPage";
import { SettingsPage } from "./pages/SettingsPage";
import { UploadCalibratePage } from "./pages/UploadCalibratePage";
import {
  applyThemePreference,
  getStoredThemePreference,
  storeThemePreference,
  THEME_OPTIONS,
  type ThemePreference,
} from "./components/theme";
import type { DrillPrescription } from "./types/api";

type RouteState =
  | { view: "calendar" }
  | { view: "upload" }
  | { view: "analysis"; sessionId: string }
  | { view: "compare"; beforeId?: string; afterId?: string }
  | { view: "timer" }
  | { view: "settings" };

function parseLocation(pathname: string, search = ""): RouteState {
  if (pathname.startsWith("/upload")) {
    return { view: "upload" };
  }
  if (pathname.startsWith("/compare")) {
    const sp = new URLSearchParams(search);
    const beforeId = sp.get("before")?.trim() || undefined;
    const afterId = sp.get("after")?.trim() || undefined;
    return { view: "compare", beforeId, afterId };
  }
  if (pathname.startsWith("/timer")) {
    return { view: "timer" };
  }
  if (pathname.startsWith("/settings")) {
    return { view: "settings" };
  }
  const sessionMatch = pathname.match(/^\/sessions\/([^/]+)/);
  if (sessionMatch?.[1]) {
    try {
      return { view: "analysis", sessionId: decodeURIComponent(sessionMatch[1]) };
    } catch {
      return { view: "calendar" };
    }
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
    case "compare": {
      const sp = new URLSearchParams();
      if (route.beforeId) sp.set("before", route.beforeId);
      if (route.afterId) sp.set("after", route.afterId);
      const qs = sp.toString();
      return qs ? `/compare?${qs}` : "/compare";
    }
    case "timer":
      return "/timer";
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
    parseLocation(window.location.pathname, window.location.search),
  );
  const [aiStatusLabel, setAiStatusLabel] = useState<string>("Gemma 4 E4B (비전)");
  const [timerQueue, setTimerQueue] = useState<DrillConfig[] | undefined>(undefined);
  const [timerContextLabel, setTimerContextLabel] = useState<string | undefined>(undefined);

  const navigate = useCallback((next: RouteState) => {
    setRoute(next);
    const targetPath = routeToPath(next);
    const currentPath = `${window.location.pathname}${window.location.search}`;
    if (currentPath !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
  }, []);

  const refreshAiBadge = useCallback(() => {
    listAiProviders()
      .then((res) => {
        setAiStatusLabel(formatAiBadge(res.configs, res.discovered));
      })
      .catch(() => {
        // Keep current fallback label while server is offline during dev
      });
  }, []);

  useEffect(() => {
    const handlePop = () => {
      setRoute(parseLocation(window.location.pathname, window.location.search));
    };
    window.addEventListener("popstate", handlePop);
    return () => window.removeEventListener("popstate", handlePop);
  }, []);

  useEffect(() => {
    refreshAiBadge();
  }, [refreshAiBadge]);

  const [themePref, setThemePref] = useState<ThemePreference>(() => getStoredThemePreference());

  useEffect(() => {
    applyThemePreference(themePref);
    if (themePref !== "system" || typeof window.matchMedia !== "function") return;
    let mql: MediaQueryList;
    try {
      mql = window.matchMedia("(prefers-color-scheme: light)");
    } catch {
      return;
    }
    if (typeof mql?.addEventListener !== "function") return;
    const onChange = () => applyThemePreference("system");
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, [themePref]);

  const handleThemeChange = useCallback((next: ThemePreference) => {
    storeThemePreference(next);
    setThemePref(next);
  }, []);

  const openSession = useCallback(
    (sessionId: string) => {
      navigate({ view: "analysis", sessionId });
    },
    [navigate],
  );

  const openCompare = useCallback(
    (opts?: { beforeId?: string; afterId?: string }) => {
      navigate({ view: "compare", beforeId: opts?.beforeId, afterId: opts?.afterId });
    },
    [navigate],
  );

  const handleStartDrillTimer = useCallback(
    (drills: DrillPrescription[], contextLabel?: string) => {
      if (drills.length > 0) {
        setTimerQueue(drills.map((d, idx) => drillPrescriptionToConfig(d, idx)));
        setTimerContextLabel(contextLabel);
      }
      navigate({ view: "timer" });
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
            className={`nav-tab ${route.view === "compare" ? "is-active" : ""}`}
            onClick={() => openCompare()}
          >
            Before/After 비교
          </button>
          <button
            type="button"
            className={`nav-tab ${route.view === "timer" ? "is-active" : ""}`}
            onClick={() => navigate({ view: "timer" })}
          >
            드릴 타이머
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
          <label className="theme-switch">
            <span className="sr-only">화면 테마</span>
            <select
              aria-label="화면 테마"
              value={themePref}
              onChange={(e) => handleThemeChange(e.target.value as ThemePreference)}
            >
              {THEME_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.id === "light" ? "☀ " : opt.id === "dark" ? "☾ " : "◐ "}
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
          <span className="ai-nav-pill">AI: {aiStatusLabel}</span>
        </div>
      </nav>

      <main className="app-main">
        {route.view === "calendar" ? (
          <CalendarPage
            onOpenSession={openSession}
            onNavigateUpload={() => navigate({ view: "upload" })}
            onNavigateCompare={openCompare}
            onNavigateSettings={() => navigate({ view: "settings" })}
            aiStatusLabel={aiStatusLabel}
          />
        ) : route.view === "upload" ? (
          <UploadCalibratePage
            onOpenSession={openSession}
            aiStatusLabel={aiStatusLabel}
            onNavigateSettings={() => navigate({ view: "settings" })}
          />
        ) : route.view === "analysis" ? (
          <AnalysisPage
            key={route.sessionId}
            sessionId={route.sessionId}
            onBackToCalendar={() => navigate({ view: "calendar" })}
            onNavigateSettings={() => navigate({ view: "settings" })}
            onCompareWithSession={(sid) => openCompare({ afterId: sid })}
            onStartDrillTimer={handleStartDrillTimer}
          />
        ) : route.view === "compare" ? (
          <ComparePage
            initialBeforeId={route.beforeId}
            initialAfterId={route.afterId}
            onOpenSession={openSession}
            onBackToCalendar={() => navigate({ view: "calendar" })}
          />
        ) : route.view === "timer" ? (
          <DrillTimerPage
            initialQueue={timerQueue}
            contextLabel={timerContextLabel}
            onBackToCalendar={() => navigate({ view: "calendar" })}
          />
        ) : (
          <SettingsPage
            onBackToCalendar={() => navigate({ view: "calendar" })}
            onOpenSession={openSession}
            onNavigateUpload={() => navigate({ view: "upload" })}
            onAiConfigChanged={refreshAiBadge}
          />
        )}
      </main>
    </div>
  );
}

export default App;
