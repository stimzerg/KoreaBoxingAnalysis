#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
#[cfg(not(windows))]
use std::process::{Command, Stdio};
use std::sync::Arc;
#[cfg(windows)]
use std::time::Duration;

#[cfg(windows)]
use boxing_app::should_show_native_error_dialog;
use boxing_app::{
    bind_local_listener, build_app_router, load_catalog, load_runtime_manifest, parse_args,
    resolve_data_dir, AppConfig, CliOutcome,
};
use boxing_server::AppState;
#[cfg(windows)]
use boxing_storage::KeyringSecretStore;
#[cfg(not(windows))]
use boxing_storage::MemorySecretStore;
use boxing_storage::{SecretStore, StorageRepo};

#[cfg(windows)]
mod desktop;

fn default_secret_store() -> Arc<dyn SecretStore> {
    #[cfg(windows)]
    {
        Arc::new(KeyringSecretStore)
    }
    #[cfg(not(windows))]
    {
        eprintln!(
            "Note: OS keyring backend is Windows-only; API secrets are held in memory for this session."
        );
        Arc::new(MemorySecretStore::new())
    }
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn detect_bundled_ffmpeg(data_dir: &Path, exe_dir: Option<&Path>) -> Option<(PathBuf, PathBuf)> {
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let ffmpeg_name = format!("ffmpeg{exe_suffix}");
    let ffprobe_name = format!("ffprobe{exe_suffix}");

    let mut roots = vec![data_dir.join("runtime").join("ffmpeg")];
    if let Some(dir) = exe_dir {
        roots.push(dir.join("runtime").join("ffmpeg"));
    }

    for root in roots {
        let ffmpeg = root.join(&ffmpeg_name);
        let ffprobe = root.join(&ffprobe_name);
        if ffmpeg.is_file() && ffprobe.is_file() {
            return Some((ffmpeg, ffprobe));
        }
    }
    None
}

#[cfg(not(windows))]
fn open_browser(url: &str) {
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = Command::new("open");
        c.arg(url);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };

    if let Err(err) = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        eprintln!("Warning: could not auto-open browser for {url}: {err}");
    }
}

#[cfg(windows)]
fn wait_for_ctrl_c(runtime: &tokio::runtime::Runtime) {
    runtime.block_on(async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            eprintln!("Warning: Ctrl+C listener failed: {err}");
        }
    });
}

#[cfg(windows)]
fn shutdown_server(
    runtime: &tokio::runtime::Runtime,
    shutdown_tx: tokio::sync::oneshot::Sender<()>,
    server_handle: tokio::task::JoinHandle<Result<(), String>>,
) {
    let _ = shutdown_tx.send(());
    runtime.block_on(async {
        let _ = tokio::time::timeout(Duration::from_secs(3), server_handle).await;
    });
}

fn run_app(
    config: AppConfig,
    #[cfg(windows)] has_console: bool,
) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed to initialize async runtime: {e}"))?;

    let (data_dir, url, shutdown_tx, server_handle) = runtime.block_on(async {
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let data_dir = resolve_data_dir(
            &config,
            exe_dir.as_deref(),
            env_path("LOCALAPPDATA").as_deref(),
            env_path("XDG_DATA_HOME").as_deref(),
            env_path("HOME").as_deref(),
        );
        std::fs::create_dir_all(&data_dir).map_err(|e| {
            format!(
                "Failed to create data directory {}: {e}",
                data_dir.display()
            )
        })?;

        let db_path = data_dir.join("app.db");
        let repo = StorageRepo::open_sqlite(&db_path)
            .await
            .map_err(|e| format!("Failed to open SQLite database {}: {e}", db_path.display()))?;

        let catalog = Arc::new(load_catalog(&data_dir, exe_dir.as_deref())?);
        let manifest = load_runtime_manifest(&data_dir, exe_dir.as_deref())?;
        let secrets = default_secret_store();

        let mut state = AppState::new(repo, secrets, data_dir.clone(), catalog)
            .with_runtime_manifest(manifest);
        if let Some((ffmpeg_bin, ffprobe_bin)) = detect_bundled_ffmpeg(&data_dir, exe_dir.as_deref())
        {
            state.ffmpeg_bin = ffmpeg_bin;
            state.ffprobe_bin = ffprobe_bin;
        }

        let router = build_app_router(state);
        let listener = bind_local_listener(config.port, config.port_explicit)
            .await
            .map_err(|e| format!("Failed to bind 127.0.0.1:{}: {e}", config.port))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| format!("Failed to read bound socket address: {e}"))?;
        let url = format!("http://{bound_addr}");

        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
                .map_err(|e| format!("Server error: {e}"))
        });

        Ok::<_, String>((data_dir, url, shutdown_tx, server_handle))
    })?;

    #[cfg(windows)]
    {
        if !config.no_browser && !config.browser {
            let win_res = desktop::run_desktop_window(&url, &data_dir);
            shutdown_server(&runtime, shutdown_tx, server_handle);
            win_res?;
        } else if config.browser && !config.no_browser {
            let _ = desktop::open_external_url(&url);
            if has_console {
                println!("KoreaBoxingAnalysis running at {url}");
                println!("Data directory: {}", data_dir.display());
                println!("Press Ctrl+C to stop.");
                wait_for_ctrl_c(&runtime);
            } else {
                desktop::show_info_dialog(
                    "KoreaBoxingAnalysis",
                    &format!(
                        "브라우저에서 KoreaBoxingAnalysis를 열었습니다.\n주소: {url}\n\n종료하려면 [확인]을 누르세요."
                    ),
                );
            }
            shutdown_server(&runtime, shutdown_tx, server_handle);
        } else {
            println!("KoreaBoxingAnalysis running at {url}");
            println!("Data directory: {}", data_dir.display());
            println!("Press Ctrl+C to stop.");
            wait_for_ctrl_c(&runtime);
            shutdown_server(&runtime, shutdown_tx, server_handle);
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        println!("KoreaBoxingAnalysis running at {url}");
        println!("Data directory: {}", data_dir.display());
        println!("Press Ctrl+C to stop.");

        if !config.no_browser {
            open_browser(&url);
        }

        runtime.block_on(async {
            if let Err(err) = tokio::signal::ctrl_c().await {
                eprintln!("Warning: Ctrl+C listener failed: {err}");
            }
            println!("\nShutting down gracefully...");
            let _ = shutdown_tx.send(());
            match server_handle.await {
                Ok(res) => res,
                Err(err) => Err(format!("Server task failed: {err}")),
            }
        })
    }
}

fn main() -> ExitCode {
    #[cfg(windows)]
    let has_console = desktop::attach_parent_console();

    let args: Vec<String> = env::args().skip(1).collect();
    let config = match parse_args(args) {
        Ok(CliOutcome::Run(cfg)) => cfg,
        Ok(CliOutcome::Help(text)) => {
            print!("{text}");
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("Error: {}", err.message);
            return ExitCode::from(2);
        }
    };

    #[cfg(windows)]
    let no_browser = config.no_browser;

    #[cfg(windows)]
    let res = run_app(config, has_console);
    #[cfg(not(windows))]
    let res = run_app(config);

    if let Err(err) = res {
        eprintln!("Error: {err}");
        #[cfg(windows)]
        if should_show_native_error_dialog(has_console, no_browser, env::var_os("CI").is_some()) {
            desktop::show_error_dialog("KoreaBoxingAnalysis 실행 오류", &err);
        }
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
