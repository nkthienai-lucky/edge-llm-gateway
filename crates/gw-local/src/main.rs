use anyhow::{Context, Result};
use axum::serve::ListenerExt;
use clap::Parser;
use gw_local::{
    DEFAULT_IDLE_CHUNK_TIMEOUT_MS, DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL,
    DEFAULT_MAX_REQUEST_BYTES, DEFAULT_SQLITE_PATH, DEFAULT_TTFT_TIMEOUT_MS, LocalConfig,
    build_app,
};
use tokio::net::TcpListener;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Debug, Parser)]
#[command(
    name = "gw-local",
    version,
    about = "Offline-capable native Rust Axum gateway server backed by bundled SQLite"
)]
struct Args {
    #[arg(long, env = "LISTEN_ADDR", default_value = "127.0.0.1:8787")]
    listen: String,

    #[arg(long, env = "LOCAL_SQLITE_PATH", default_value = DEFAULT_SQLITE_PATH)]
    sqlite_path: String,

    #[arg(long, env = "LOCAL_LLM_BASE_URL", default_value = DEFAULT_LLM_BASE_URL)]
    llm_base_url: String,

    #[arg(long, env = "LOCAL_LLM_MODEL", default_value = DEFAULT_LLM_MODEL)]
    llm_model: String,

    #[arg(long, env = "LOCAL_MOCK_UPSTREAM", default_value_t = false)]
    mock_upstream: bool,

    #[arg(long, env = "ADMIN_TOKEN")]
    admin_token: Option<String>,

    #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
    gateway_admin_token: Option<String>,

    #[arg(long, env = "KEY_PEPPER")]
    key_pepper: Option<String>,

    #[arg(long, env = "INTERNAL_TOKEN")]
    internal_token: Option<String>,

    #[arg(long, env = "MAX_REQUEST_BYTES", default_value_t = DEFAULT_MAX_REQUEST_BYTES)]
    max_request_bytes: usize,

    #[arg(long, env = "TTFT_TIMEOUT_MS", default_value_t = DEFAULT_TTFT_TIMEOUT_MS)]
    ttft_timeout_ms: u64,

    #[arg(long, env = "IDLE_CHUNK_TIMEOUT_MS", default_value_t = DEFAULT_IDLE_CHUNK_TIMEOUT_MS)]
    idle_chunk_timeout_ms: u64,
}

fn non_empty(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config = LocalConfig {
        sqlite_path: args.sqlite_path,
        llm_base_url: args.llm_base_url,
        llm_model: args.llm_model,
        mock_upstream: args.mock_upstream,
        admin_token: non_empty(args.admin_token).or_else(|| non_empty(args.gateway_admin_token)),
        key_pepper: non_empty(args.key_pepper),
        internal_token: non_empty(args.internal_token),
        max_request_bytes: args.max_request_bytes.max(1024),
        ttft_timeout_ms: args.ttft_timeout_ms.max(1),
        idle_chunk_timeout_ms: args.idle_chunk_timeout_ms.max(1),
    };

    let (router, state) = build_app(config.clone())?;
    let listener = TcpListener::bind(&args.listen)
        .await
        .with_context(|| format!("failed to bind listener on {}", args.listen))?;

    println!(
        "gw-local listening on http://{} (sqlite={}, mock_upstream={}, model={})",
        listener.local_addr()?,
        config.sqlite_path,
        config.mock_upstream,
        config.llm_model
    );

    let listener = listener.tap_io(|tcp_stream| {
        let _ = tcp_stream.set_nodelay(true);
    });

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("axum server exited with error")?;

    state.db.flush();
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}
