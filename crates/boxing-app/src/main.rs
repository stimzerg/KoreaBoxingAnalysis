use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Arc;

use boxing_app::{
    bind_addr, build_app_router, load_catalog, load_runtime_manifest, parse_args, resolve_data_dir,
    AppConfig, CliOutcome,
};
use boxing_server::AppState;
#[cfg(windows)]
use boxing_storage::KeyringSecretStore;
#[cfg(not(windows))]
use boxing_storage::MemorySecretStore;
use boxing_storage::{SecretStore, StorageRepo};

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

fn open_browser(url: &str) {
    let mut cmd = if cfg!(target_os = "windows") {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    } else if cfg!(target_os = "macos") {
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

async fn run(config: AppConfig) -> Result<(), String> {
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
    std::fs::create_dir_all(&data_dir)
        .map_err(|e| format!("Failed to create data directory {}: {e}", data_dir.display()))?;

    let db_path = data_dir.join("app.db");
    let repo = StorageRepo::open_sqlite(&db_path)
        .await
        .map_err(|e| format!("Failed to open SQLite database {}: {e}", db_path.display()))?;

    let catalog = Arc::new(load_catalog(&data_dir, exe_dir.as_deref())?);
    let manifest = load_runtime_manifest(&data_dir, exe_dir.as_deref())?;
    let secrets = default_secret_store();

    let mut state = AppState::new(repo, secrets, data_dir.clone(), catalog)
        .with_runtime_manifest(manifest);
    if let Some((ffmpeg_bin, ffprobe_bin)) = detect_bundled_ffmpeg(&data_dir, exe_dir.as_deref()) {
        state.ffmpeg_bin = ffmpeg_bin;
        state.ffprobe_bin = ffprobe_bin;
    }

    let router = build_app_router(state);
    let addr = bind_addr(config.port);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let bound_addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to read bound socket address: {e}"))?;
    let url = format!("http://{bound_addr}");

    println!("KoreaBoxingAnalysis running at {url}");
    println!("Data directory: {}", data_dir.display());
    println!("Press Ctrl+C to stop.");

    if !config.no_browser {
        open_browser(&url);
    }

    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            if let Err(err) = tokio::signal::ctrl_c().await {
                eprintln!("Warning: Ctrl+C listener failed: {err}");
            }
            println!("\nShutting down gracefully...");
        })
        .await
        .map_err(|e| format!("Server error: {e}"))?;

    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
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

    if let Err(err) = run(config).await {
        eprintln!("Error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
