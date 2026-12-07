use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use gw_core::{scrub_pii, scrub_pii_cow};
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::burst::{
    BurstConfig, BurstMethod, format_summary, join_url, redact_secret, run_burst_test,
};
use crate::eval::{
    EvalConfig, FlywheelExportConfig, FlywheelScoreConfig, ModelPromoteConfig, ModelRegisterConfig,
    ModelTargetStatus, run_eval, run_flywheel_export, run_flywheel_score, run_model_promote,
    run_model_register, validate_path_segment,
};
use crate::load_test::{LoadTestConfig, LoadTestMode, run_load_test};

const REQUIRED_MCP_TOOLS: &[&str] = &[
    "gateway_complete",
    "gateway_extract_json",
    "gateway_provider_status",
    "gateway_eval_prompt",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LiveModeArg {
    #[value(name = "live")]
    Live,
    #[value(name = "live_thinking", alias = "live-thinking")]
    LiveThinking,
    #[value(name = "live_translate", alias = "live-translate")]
    LiveTranslate,
    #[value(name = "live_transcribe", alias = "live-transcribe")]
    LiveTranscribe,
}

impl LiveModeArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::LiveThinking => "live_thinking",
            Self::LiveTranslate => "live_translate",
            Self::LiveTranscribe => "live_transcribe",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "gw-cli",
    version,
    about = "CLI for Edge LLM Gateway health checks, virtual key management, prompt/cache control, MCP smoke tests, and concurrent burst testing"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Check gateway health via GET /health
    Health {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
    },
    /// Manage virtual API keys
    Key {
        #[command(subcommand)]
        command: KeyCommands,
    },
    /// Manage prompt registry templates
    Prompt {
        #[command(subcommand)]
        command: PromptCommands,
    },
    /// Manage gateway exact and semantic caches
    Cache {
        #[command(subcommand)]
        command: CacheCommands,
    },
    /// Run a stateless JSON-RPC 2.0 smoke check against POST /mcp
    McpSmoke {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long, default_value_t = false)]
        require_decide: bool,
    },
    /// Fire concurrent requests to verify rate-limiting enforcement
    BurstTest {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long, default_value_t = 25)]
        count: usize,
        #[arg(long, default_value_t = 10)]
        expect_allowed: usize,
        #[arg(long, default_value = "auto:fastest")]
        route: String,
        #[arg(long, default_value = "/v1/chat/completions")]
        path: String,
        #[arg(long, value_enum, ignore_case = true, default_value_t = HttpMethodArg::Post)]
        method: HttpMethodArg,
    },
    /// Manage data flywheel export and scoring
    Flywheel {
        #[command(subcommand)]
        command: FlywheelCommands,
    },
    /// Evaluate a gateway route against a frozen JSONL eval suite
    Eval {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value = "auto:quota")]
        route: String,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long)]
        baseline: Option<PathBuf>,
        #[arg(long, default_value_t = 0.95)]
        min_schema_pass: f64,
        #[arg(long, default_value_t = 1.0)]
        max_p95_multiplier: f64,
        #[arg(long, env = "PROMOTION_MAX_P95_TTFT_MS", allow_negative_numbers = true)]
        max_p95_ms: Option<f64>,
        #[arg(long, default_value_t = 0.90)]
        min_f1_ratio: f64,
        #[arg(long, default_value_t = false)]
        stream: bool,
        #[arg(long)]
        require_provider: Option<String>,
        #[arg(long)]
        out_metrics: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        #[arg(long, default_value_t = 0)]
        max_retries: u32,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
    },
    /// Register and promote distilled student models
    Model {
        #[command(subcommand)]
        command: ModelCommands,
    },
    /// Manage A/B and canary experiments
    Experiment {
        #[command(subcommand)]
        action: ExperimentAction,
    },
    /// Run bounded-concurrency load tests against the gateway
    LoadTest {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long, default_value_t = 10)]
        vus: usize,
        #[arg(long, default_value_t = 40)]
        requests: usize,
        #[arg(long, value_enum, ignore_case = true, default_value_t = LoadTestMode::Mixed)]
        mode: LoadTestMode,
        #[arg(long, default_value = "auto:fastest")]
        route: String,
        #[arg(long, default_value_t = 30.0)]
        timeout_secs: f64,
        #[arg(long, default_value_t = 0.02)]
        max_error_rate: f64,
        #[arg(long, default_value_t = 0.0)]
        max_429_rate: f64,
        #[arg(long)]
        max_p95_ms: Option<f64>,
        #[arg(
            long,
            default_value_t = true,
            action = ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true"
        )]
        fail_on_1102: bool,
    },
    /// Evaluate calibrated binary/choice/rubric questions via POST /v1/decisions
    Decide {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long)]
        input: String,
        #[arg(long)]
        questions_json: String,
        #[arg(long)]
        model: Option<String>,
    },
    /// Mint an ephemeral Gemini Live / Live Translate token via POST /v1/live/token
    LiveToken {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_API_KEY")]
        api_key: String,
        #[arg(long, value_enum, ignore_case = true, default_value_t = LiveModeArg::Live)]
        mode: LiveModeArg,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        target_lang: Option<String>,
        #[arg(long)]
        ttl_sec: Option<u64>,
        #[arg(long, default_value_t = false)]
        show_token: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ExperimentAction {
    /// Roll back an experiment via PATCH /admin/experiments/{id}
    Rollback {
        id: String,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum FlywheelCommands {
    /// Export scrubbed flywheel samples via GET /admin/flywheel/export
    Export {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long, default_value_t = 0.85)]
        min_score: f64,
        #[arg(long)]
        allow_unscored: bool,
        #[arg(long)]
        task_type: Option<String>,
        #[arg(long)]
        split: Option<String>,
        #[arg(long, default_value_t = 500)]
        limit: usize,
    },
    /// Score exported flywheel samples deterministically and/or via Teacher LLM judge
    Score {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        teacher_url: Option<String>,
        #[arg(long)]
        teacher_api_key: Option<String>,
        #[arg(long)]
        teacher_model: Option<String>,
        #[arg(long)]
        push_to_gateway: bool,
        #[arg(long, env = "GATEWAY_URL")]
        url: Option<String>,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: Option<String>,
    },
    /// Score unassigned flywheel samples via Gemini Decision 1 (POST /admin/flywheel/auto-judge)
    AutoJudge {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long, default_value_t = 20)]
        limit: u32,
        #[arg(long)]
        task_type: Option<String>,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value_t = false)]
        include_scored: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ModelCommands {
    /// Register a candidate student model version via POST /admin/models
    Register {
        #[arg(long)]
        id: String,
        #[arg(long)]
        base_model: String,
        #[arg(long)]
        method: String,
        #[arg(long)]
        quantization: String,
        #[arg(long)]
        serving_target: String,
        #[arg(long)]
        artifact_uri: String,
        #[arg(long)]
        artifact_sha256: String,
        #[arg(long)]
        eval_dataset_sha256: String,
        #[arg(long)]
        schema_pass_rate: f64,
        #[arg(long)]
        field_f1: f64,
        #[arg(long)]
        abstention_accuracy: f64,
        #[arg(long)]
        p95_ttft_ms: u64,
        #[arg(long)]
        teacher_field_f1: Option<f64>,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
    },
    /// Promote or transition a registered model version via PATCH /admin/models/:id
    Promote {
        #[arg(long)]
        id: String,
        #[arg(long, value_enum)]
        target: ModelTargetStatus,
        #[arg(long)]
        baseline: Option<PathBuf>,
        #[arg(long)]
        teacher_field_f1: Option<f64>,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum KeyCommands {
    /// Create a new virtual API key via POST /admin/keys
    Create {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long)]
        name: String,
        #[arg(long, default_value_t = 20)]
        rpm: u64,
        #[arg(long, default_value_t = 500)]
        rpd: u64,
        #[arg(long, default_value_t = 40000)]
        tpm: u64,
        #[arg(long, value_delimiter = ',')]
        allowed_routes: Option<Vec<String>>,
    },
    /// Revoke a virtual API key via DELETE /admin/keys/{id}
    Revoke {
        #[arg(value_name = "ID")]
        id: String,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum PromptCommands {
    /// Push a prompt template version via POST /admin/prompts
    Push {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long)]
        slug: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        default_route: Option<String>,
        #[arg(long)]
        schema_file: Option<PathBuf>,
        #[arg(long)]
        version: Option<u32>,
    },
    /// List prompt templates via GET /admin/prompts
    List {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long)]
        slug: Option<String>,
        #[arg(long)]
        active_only: bool,
        #[arg(long, conflicts_with = "active_only")]
        include_inactive: bool,
    },
    /// Roll back a prompt slug to a target version (activates target first, then deactivates other active versions)
    Rollback {
        slug: String,
        #[arg(long, value_name = "VERSION")]
        to: String,
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum CacheCommands {
    /// Purge gateway cache entries via POST /admin/cache/purge
    Purge {
        #[arg(long, env = "GATEWAY_URL")]
        url: String,
        #[arg(long, env = "GATEWAY_ADMIN_TOKEN")]
        admin_token: String,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        cache_key: Option<String>,
        #[arg(long)]
        vectorize: bool,
        #[arg(long)]
        reset_breakers: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "UPPER")]
pub enum HttpMethodArg {
    Get,
    Post,
}

impl From<HttpMethodArg> for BurstMethod {
    fn from(value: HttpMethodArg) -> Self {
        match value {
            HttpMethodArg::Get => Self::Get,
            HttpMethodArg::Post => Self::Post,
        }
    }
}

/// Captured stdout/stderr and pass/fail status from a CLI subcommand execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutcome {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

#[derive(Debug, Clone)]
pub struct PromptPushConfig {
    pub url: String,
    pub admin_token: String,
    pub slug: String,
    pub file: PathBuf,
    pub default_route: Option<String>,
    pub schema_file: Option<PathBuf>,
    pub version: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct PromptListConfig {
    pub url: String,
    pub admin_token: String,
    pub slug: Option<String>,
    pub active_only: bool,
    pub include_inactive: bool,
}

#[derive(Debug, Clone)]
pub struct PromptRollbackConfig {
    pub url: String,
    pub admin_token: String,
    pub slug: String,
    pub to: String,
}

#[derive(Debug, Clone)]
pub struct ExperimentRollbackConfig {
    pub url: String,
    pub admin_token: String,
    pub id: String,
}

#[derive(Debug, Clone)]
pub struct DecideConfig {
    pub url: String,
    pub api_key: String,
    pub input: String,
    pub questions_json: String,
    pub model: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LiveTokenConfig {
    pub url: String,
    pub api_key: String,
    pub mode: String,
    pub model: Option<String>,
    pub target_lang: Option<String>,
    pub ttl_sec: Option<u64>,
    pub show_token: bool,
}

#[derive(Debug, Clone)]
pub struct FlywheelAutoJudgeConfig {
    pub url: String,
    pub admin_token: String,
    pub limit: u32,
    pub task_type: Option<String>,
    pub dry_run: bool,
    pub only_unscored: bool,
}

#[derive(Debug, Clone)]
pub struct CachePurgeConfig {
    pub url: String,
    pub admin_token: String,
    pub tenant_id: Option<String>,
    pub cache_key: Option<String>,
    pub vectorize: bool,
    pub reset_breakers: bool,
}

#[derive(Debug, Serialize)]
struct CreateKeyRequest<'a> {
    name: &'a str,
    rpm_limit: u64,
    rpd_limit: u64,
    tpm_limit: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    allowed_routes: Option<&'a [String]>,
}

#[derive(Debug, Deserialize)]
struct PromptFileJson {
    system_template: String,
    #[serde(default)]
    json_schema: Option<Value>,
    #[serde(default)]
    default_route: Option<String>,
    #[serde(default)]
    version: Option<u32>,
}

#[derive(Debug, Serialize)]
struct PushPromptPayload {
    slug: String,
    system_template: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    json_schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<u32>,
}

#[derive(Debug, Serialize)]
struct CachePurgePayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    tenant_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_key: Option<String>,
    purge_vectorize: bool,
    reset_circuit_breakers: bool,
}

/// Strips embedded `user:pass@` userinfo, query strings, and fragments from a URL before including it in errors.
pub(crate) fn sanitize_url_for_error(raw: &str) -> String {
    if let Ok(mut parsed) = reqwest::Url::parse(raw) {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        parsed.set_query(None);
        parsed.set_fragment(None);
        return parsed.to_string();
    }
    let without_qf = raw.split(['?', '#']).next().unwrap_or(raw);
    if let Some(scheme_end) = without_qf.find("://") {
        let after_scheme = &without_qf[scheme_end + 3..];
        let auth_end = after_scheme.find('/').unwrap_or(after_scheme.len());
        let authority = &after_scheme[..auth_end];
        if let Some(at_pos) = authority.rfind('@') {
            return format!(
                "{}{}{}",
                &without_qf[..scheme_end + 3],
                &authority[at_pos + 1..],
                &after_scheme[auth_end..]
            );
        }
    }
    without_qf.to_string()
}

/// Builds a pure-`rustls` HTTP client with a configurable per-host idle pool size
/// that never follows redirects (preventing token/key leaks).
pub fn build_http_client_with_pool(max_idle_per_host: usize) -> Result<Client> {
    Client::builder()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(max_idle_per_host.max(32))
        .tcp_nodelay(true)
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Some(Duration::from_secs(15)))
        .build()
        .context("failed to build rustls HTTP client")
}

/// Builds a pure-`rustls` HTTP client that never follows redirects (preventing token/key leaks).
pub fn build_http_client() -> Result<Client> {
    build_http_client_with_pool(32)
}

pub(crate) fn scrub_json_strings(val: &mut Value) {
    scrub_json_strings_with_secrets(val, &[]);
}

pub(crate) fn scrub_json_strings_with_secrets(val: &mut Value, secrets: &[&str]) {
    match val {
        Value::String(s) => {
            if let Cow::Owned(next) = scrub_error_text_cow(s, secrets) {
                *s = next;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                scrub_json_strings_with_secrets(item, secrets);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                scrub_json_strings_with_secrets(v, secrets);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

pub(crate) fn scrub_error_text_cow<'a>(body: &'a str, secrets: &[&str]) -> Cow<'a, str> {
    let mut current: Cow<'a, str> = Cow::Borrowed(body);
    for secret in secrets {
        if !secret.trim().is_empty() && current.contains(secret) {
            current = Cow::Owned(current.replace(secret, "[REDACTED]"));
        }
    }
    match scrub_pii_cow(&current) {
        Cow::Borrowed(_) => current,
        Cow::Owned(owned) => Cow::Owned(owned),
    }
}

/// Scrubs PII and any explicit secret values from HTTP error text.
pub(crate) fn scrub_error_text(body: &str, secrets: &[&str]) -> String {
    scrub_error_text_cow(body, secrets).into_owned()
}

pub(crate) fn format_response_outcome_with_secrets(
    action: &str,
    status: StatusCode,
    body: &str,
    pretty_and_scrub_success: bool,
    secrets: &[&str],
) -> CommandOutcome {
    if status.is_success() {
        let stdout = if pretty_and_scrub_success {
            match serde_json::from_str::<Value>(body) {
                Ok(mut v) => {
                    scrub_json_strings_with_secrets(&mut v, secrets);
                    serde_json::to_string_pretty(&v)
                        .unwrap_or_else(|_| scrub_error_text(body, secrets))
                }
                Err(_) => scrub_error_text(body, secrets),
            }
        } else {
            body.to_string()
        };
        CommandOutcome {
            success: true,
            stdout,
            stderr: String::new(),
        }
    } else if body.is_empty() {
        CommandOutcome {
            success: false,
            stdout: String::new(),
            stderr: format!("{action} returned HTTP {}", status.as_u16()),
        }
    } else {
        CommandOutcome {
            success: false,
            stdout: String::new(),
            stderr: format!(
                "{action} failed with HTTP {}: {}",
                status.as_u16(),
                scrub_error_text(body, secrets)
            ),
        }
    }
}

pub(crate) fn format_response_outcome(
    action: &str,
    status: StatusCode,
    body: &str,
    pretty_and_scrub_success: bool,
) -> CommandOutcome {
    format_response_outcome_with_secrets(action, status, body, pretty_and_scrub_success, &[])
}

fn read_schema_file(path: &Path) -> Result<Value> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read schema file {}", path.display()))?;
    let parsed: Value = serde_json::from_str(&raw)
        .with_context(|| format!("schema file {} is not valid JSON", path.display()))?;
    if !parsed.is_object() {
        bail!("schema file {} must contain a JSON object", path.display());
    }
    Ok(parsed)
}

fn parse_prompt_inputs(cfg: &PromptPushConfig) -> Result<PushPromptPayload> {
    let raw = std::fs::read_to_string(&cfg.file)
        .with_context(|| format!("failed to read prompt file {}", cfg.file.display()))?;

    let is_json = cfg
        .file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let (system_template, mut json_schema, mut default_route, mut version) = if is_json {
        let parsed: PromptFileJson = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse JSON prompt file {}", cfg.file.display()))?;
        let schema = match parsed.json_schema {
            None | Some(Value::Null) => None,
            Some(v) if v.is_object() => Some(v),
            Some(_) => bail!(
                "prompt file {} field 'json_schema' must be a JSON object or null",
                cfg.file.display()
            ),
        };
        (
            parsed.system_template,
            schema,
            parsed.default_route,
            parsed.version,
        )
    } else {
        (raw, None, None, None)
    };

    if system_template.trim().is_empty() {
        bail!(
            "prompt system_template in {} must not be empty",
            cfg.file.display()
        );
    }

    if let Some(schema_path) = &cfg.schema_file {
        json_schema = Some(read_schema_file(schema_path)?);
    }
    if let Some(route) = cfg
        .default_route
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        default_route = Some(route.to_string());
    }
    if cfg.version.is_some() {
        version = cfg.version;
    }

    Ok(PushPromptPayload {
        slug: cfg.slug.clone(),
        system_template,
        json_schema,
        default_route,
        version,
    })
}

/// Checks gateway health via `GET /health`.
pub async fn run_health(url: &str) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(url, "/health");
    let safe_target = sanitize_url_for_error(&target);
    let resp = client
        .get(&target)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("GET {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /health body")?;
    Ok(format_response_outcome(
        "health check",
        status,
        &body,
        false,
    ))
}

/// Creates a virtual API key via `POST /admin/keys`.
pub async fn run_key_create(
    url: &str,
    admin_token: &str,
    name: &str,
    rpm: u64,
    rpd: u64,
    tpm: u64,
    allowed_routes: Option<&[String]>,
) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(url, "/admin/keys");
    let safe_target = sanitize_url_for_error(&target);
    let clean_routes: Option<Vec<String>> = match allowed_routes {
        None => None,
        Some(routes) => {
            let filtered: Vec<String> = routes
                .iter()
                .map(|r| r.trim().to_string())
                .filter(|r| !r.is_empty())
                .collect();
            if filtered.is_empty() {
                bail!("--allowed-routes must contain at least one non-empty route");
            }
            Some(filtered)
        }
    };
    let payload = CreateKeyRequest {
        name,
        rpm_limit: rpm,
        rpd_limit: rpd,
        tpm_limit: tpm,
        allowed_routes: clean_routes.as_deref(),
    };

    let resp = client
        .post(&target)
        .bearer_auth(admin_token)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /admin/keys response body")?;
    Ok(format_response_outcome_with_secrets(
        "key create",
        status,
        &body,
        false,
        &[admin_token],
    ))
}

/// Revokes a virtual API key via `DELETE /admin/keys/{id}`.
pub async fn run_key_revoke(url: &str, admin_token: &str, id: &str) -> Result<CommandOutcome> {
    let key_id = validate_path_segment("key id", id)?;
    let client = build_http_client()?;
    let target = join_url(url, &format!("/admin/keys/{key_id}"));
    let safe_target = sanitize_url_for_error(&target);

    let resp = client
        .delete(&target)
        .bearer_auth(admin_token)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("DELETE {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read DELETE {safe_target} response body"))?;

    if !status.is_success() {
        return Ok(format_response_outcome_with_secrets(
            "key revoke",
            status,
            &body,
            true,
            &[admin_token],
        ));
    }

    let response = serde_json::from_str::<Value>(&body)
        .ok()
        .map(|mut v| {
            scrub_json_strings_with_secrets(&mut v, &[admin_token]);
            v
        })
        .unwrap_or(Value::Null);
    let summary = json!({
        "ok": true,
        "id": key_id,
        "status": status.as_u16(),
        "response": response,
    });
    Ok(CommandOutcome {
        success: true,
        stdout: serde_json::to_string_pretty(&summary)?,
        stderr: String::new(),
    })
}

/// Pushes a prompt template version via `POST /admin/prompts`.
pub async fn run_prompt_push(cfg: &PromptPushConfig) -> Result<CommandOutcome> {
    let payload = parse_prompt_inputs(cfg)?;
    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/prompts");
    let safe_target = sanitize_url_for_error(&target);

    let resp = client
        .post(&target)
        .bearer_auth(&cfg.admin_token)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /admin/prompts response body")?;
    Ok(format_response_outcome_with_secrets(
        "prompt push",
        status,
        &body,
        true,
        &[&cfg.admin_token],
    ))
}

/// Lists prompts via `GET /admin/prompts`.
pub async fn run_prompt_list(cfg: &PromptListConfig) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/prompts");
    let safe_target = sanitize_url_for_error(&target);
    let mut query: Vec<(&str, &str)> = Vec::new();
    if let Some(slug) = cfg.slug.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        query.push(("slug", slug));
    }
    if cfg.include_inactive {
        query.push(("active_only", "false"));
    } else if cfg.active_only {
        query.push(("active_only", "true"));
    }

    let resp = client
        .get(&target)
        .bearer_auth(&cfg.admin_token)
        .query(&query)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("GET {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /admin/prompts response body")?;
    Ok(format_response_outcome_with_secrets(
        "prompt list",
        status,
        &body,
        true,
        &[&cfg.admin_token],
    ))
}

#[derive(Debug, Deserialize)]
struct PromptListResponse {
    prompts: Vec<PromptRecordEntry>,
}

#[derive(Debug, Deserialize)]
struct PromptRecordEntry {
    id: String,
    slug: String,
    version: u64,
    #[serde(default)]
    is_active: Value,
}

fn is_prompt_active(val: &Value) -> bool {
    val.as_bool()
        .unwrap_or_else(|| val.as_i64().is_some_and(|n| n != 0))
}

/// Parses a prompt rollback target version (`v1` or `1`) into a positive integer >= 1.
pub fn parse_prompt_version(raw: &str) -> Result<u32> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid target prompt version '{trimmed}'; expected 'v<N>' or '<N>' with N >= 1");
    }
    let parsed: u32 = digits
        .parse()
        .with_context(|| format!("invalid target prompt version '{trimmed}'"))?;
    if parsed < 1 {
        bail!("target prompt version must be >= 1 (got '{trimmed}')");
    }
    Ok(parsed)
}

struct PatchAttemptFailure {
    retryable: bool,
    outcome: CommandOutcome,
    error_message: String,
}

async fn patch_prompt_active_once(
    client: &Client,
    base_url: &str,
    admin_token: &str,
    prompt_id: &str,
    is_active: bool,
    action_label: &str,
) -> std::result::Result<(), PatchAttemptFailure> {
    let patch_url = join_url(base_url, &format!("/admin/prompts/{prompt_id}"));
    let safe_patch_url = sanitize_url_for_error(&patch_url);
    let resp = match client
        .patch(&patch_url)
        .bearer_auth(admin_token)
        .json(&json!({ "is_active": is_active }))
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            let msg = scrub_error_text(
                &format!("PATCH {safe_patch_url} failed: {:#}", err.without_url()),
                &[admin_token],
            );
            return Err(PatchAttemptFailure {
                retryable: true,
                outcome: CommandOutcome {
                    success: false,
                    stdout: String::new(),
                    stderr: msg.clone(),
                },
                error_message: msg,
            });
        }
    };

    let status = resp.status();
    let body = match resp.text().await {
        Ok(b) => b,
        Err(err) => {
            let msg = scrub_error_text(
                &format!(
                    "failed to read PATCH {safe_patch_url} response body: {:#}",
                    err.without_url()
                ),
                &[admin_token],
            );
            return Err(PatchAttemptFailure {
                retryable: true,
                outcome: CommandOutcome {
                    success: false,
                    stdout: String::new(),
                    stderr: msg.clone(),
                },
                error_message: msg,
            });
        }
    };

    if !status.is_success() {
        let outcome =
            format_response_outcome_with_secrets(action_label, status, &body, true, &[admin_token]);
        let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
        let error_message = outcome.stderr.clone();
        return Err(PatchAttemptFailure {
            retryable,
            outcome,
            error_message,
        });
    }
    Ok(())
}

async fn deactivate_prompt_with_retry(
    client: &Client,
    base_url: &str,
    admin_token: &str,
    prompt_id: &str,
) -> std::result::Result<(), String> {
    match patch_prompt_active_once(
        client,
        base_url,
        admin_token,
        prompt_id,
        false,
        "prompt rollback deactivate",
    )
    .await
    {
        Ok(()) => Ok(()),
        Err(first_err) if first_err.retryable => {
            tokio::time::sleep(Duration::from_millis(200)).await;
            patch_prompt_active_once(
                client,
                base_url,
                admin_token,
                prompt_id,
                false,
                "prompt rollback deactivate",
            )
            .await
            .map_err(|retry_err| retry_err.error_message)
        }
        Err(first_err) => Err(first_err.error_message),
    }
}

/// Rolls back a prompt slug to `cfg.to`, activating the target version FIRST and then
/// deactivating all other active versions of the same slug.
pub async fn run_prompt_rollback(cfg: &PromptRollbackConfig) -> Result<CommandOutcome> {
    let slug = validate_path_segment("prompt slug", &cfg.slug)?;
    if slug.contains('@') {
        bail!("prompt slug '{slug}' must not include '@vN'; pass version via --to");
    }
    let target_version = parse_prompt_version(&cfg.to)?;
    let started = Instant::now();

    let client = build_http_client()?;
    let list_url = join_url(&cfg.url, "/admin/prompts");
    let safe_list_url = sanitize_url_for_error(&list_url);
    let resp = client
        .get(&list_url)
        .bearer_auth(&cfg.admin_token)
        .query(&[("active_only", "false"), ("slug", slug)])
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("GET {safe_list_url} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read GET {safe_list_url} response body"))?;
    if !status.is_success() {
        return Ok(format_response_outcome_with_secrets(
            "prompt rollback list",
            status,
            &body,
            true,
            &[&cfg.admin_token],
        ));
    }

    let parsed: PromptListResponse = serde_json::from_str(&body)
        .context("GET /admin/prompts response must be JSON containing 'prompts' array")?;

    let matching: Vec<PromptRecordEntry> = parsed
        .prompts
        .into_iter()
        .filter(|entry| entry.slug == slug)
        .collect();
    if matching.is_empty() {
        bail!("prompt slug '{slug}' not found");
    }

    let target_entry = matching
        .iter()
        .find(|entry| entry.version == u64::from(target_version))
        .with_context(|| format!("prompt '{slug}@v{target_version}' not found"))?;
    let target_id = validate_path_segment("prompt id", &target_entry.id)?.to_string();

    let mut other_active_ids = Vec::new();
    for entry in &matching {
        if entry.id != target_id && is_prompt_active(&entry.is_active) {
            let valid_id = validate_path_segment("prompt id", &entry.id)?.to_string();
            other_active_ids.push(valid_id);
        }
    }

    // Activate the target version FIRST so traffic never hits a window with zero active versions.
    if let Err(err) = patch_prompt_active_once(
        &client,
        &cfg.url,
        &cfg.admin_token,
        &target_id,
        true,
        "prompt rollback activate",
    )
    .await
    {
        return Ok(err.outcome);
    }

    let mut deactivated_ids = Vec::with_capacity(other_active_ids.len());
    let mut failed_deactivations = Vec::new();
    for other_id in other_active_ids {
        match deactivate_prompt_with_retry(&client, &cfg.url, &cfg.admin_token, &other_id).await {
            Ok(()) => deactivated_ids.push(other_id),
            Err(err_msg) => {
                failed_deactivations.push(json!({
                    "id": other_id,
                    "error": err_msg,
                }));
            }
        }
    }

    let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    if !failed_deactivations.is_empty() {
        let summary = json!({
            "ok": false,
            "slug": slug,
            "target_version": target_version,
            "activated_id": target_id,
            "deactivated_ids": deactivated_ids,
            "failed_deactivations": failed_deactivations,
            "warning": "higher prompt versions remain active and take precedence via ORDER BY version DESC",
            "elapsed_ms": elapsed_ms,
        });
        return Ok(CommandOutcome {
            success: false,
            stdout: serde_json::to_string_pretty(&summary)?,
            stderr: format!(
                "prompt rollback partially failed: {} deactivation(s) failed; higher prompt versions remain active and take precedence via ORDER BY version DESC",
                failed_deactivations.len()
            ),
        });
    }

    let summary = json!({
        "ok": true,
        "slug": slug,
        "target_version": target_version,
        "activated_id": target_id,
        "deactivated_ids": deactivated_ids,
        "elapsed_ms": elapsed_ms,
    });

    Ok(CommandOutcome {
        success: true,
        stdout: serde_json::to_string_pretty(&summary)?,
        stderr: String::new(),
    })
}

/// Rolls back an experiment via `PATCH /admin/experiments/{id}` with `{"status": "rolled_back", "traffic_pct": 0}`.
pub async fn run_experiment_rollback(cfg: &ExperimentRollbackConfig) -> Result<CommandOutcome> {
    let exp_id = validate_path_segment("experiment id", &cfg.id)?;
    let client = build_http_client()?;
    let target = join_url(&cfg.url, &format!("/admin/experiments/{exp_id}"));
    let safe_target = sanitize_url_for_error(&target);

    let resp = client
        .patch(&target)
        .bearer_auth(&cfg.admin_token)
        .json(&json!({
            "status": "rolled_back",
            "traffic_pct": 0,
        }))
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("PATCH {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read PATCH {safe_target} response body"))?;
    Ok(format_response_outcome_with_secrets(
        "experiment rollback",
        status,
        &body,
        true,
        &[&cfg.admin_token],
    ))
}

/// Purges gateway exact/semantic caches via `POST /admin/cache/purge`.
pub async fn run_cache_purge(cfg: &CachePurgeConfig) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/cache/purge");
    let safe_target = sanitize_url_for_error(&target);
    let payload = CachePurgePayload {
        tenant_id: cfg
            .tenant_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        cache_key: cfg
            .cache_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        purge_vectorize: cfg.vectorize,
        reset_circuit_breakers: cfg.reset_breakers,
    };

    let resp = client
        .post(&target)
        .bearer_auth(&cfg.admin_token)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /admin/cache/purge response body")?;
    Ok(format_response_outcome_with_secrets(
        "cache purge",
        status,
        &body,
        true,
        &[&cfg.admin_token],
    ))
}

fn mcp_fail(target: &str, redacted_key: &str, step: &str, detail: &str) -> CommandOutcome {
    let safe_target = sanitize_url_for_error(target);
    CommandOutcome {
        success: false,
        stdout: String::new(),
        stderr: format!(
            "[FAIL] POST {safe_target} (step={step}, key={redacted_key}): {}",
            scrub_pii(detail)
        ),
    }
}

async fn post_mcp_rpc(
    client: &Client,
    target: &str,
    api_key: &str,
    redacted_key: &str,
    step: &str,
    payload: &Value,
) -> std::result::Result<(StatusCode, String), CommandOutcome> {
    let resp = client
        .post(target)
        .bearer_auth(api_key)
        .json(payload)
        .send()
        .await
        .map_err(|e| {
            mcp_fail(
                target,
                redacted_key,
                step,
                &format!("{:#}", e.without_url()),
            )
        })?;

    let status = resp.status();
    let body = resp.text().await.map_err(|e| {
        mcp_fail(
            target,
            redacted_key,
            step,
            &format!("read body failed: {:#}", e.without_url()),
        )
    })?;
    Ok((status, body))
}

fn parse_mcp_rpc_result(
    target: &str,
    redacted_key: &str,
    step: &str,
    status: StatusCode,
    body: &str,
) -> std::result::Result<Value, CommandOutcome> {
    if status != StatusCode::OK {
        return Err(mcp_fail(
            target,
            redacted_key,
            step,
            &format!("expected HTTP 200, got {}: {}", status.as_u16(), body),
        ));
    }
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| mcp_fail(target, redacted_key, step, &format!("invalid JSON: {e}")))?;
    if let Some(err_obj) = parsed.get("error").filter(|v| !v.is_null()) {
        return Err(mcp_fail(
            target,
            redacted_key,
            step,
            &format!("JSON-RPC error: {err_obj}"),
        ));
    }
    parsed
        .get("result")
        .cloned()
        .ok_or_else(|| mcp_fail(target, redacted_key, step, "missing JSON-RPC 'result'"))
}

/// Executes the 4-step Stateless MCP Streamable HTTP smoke check against `POST /mcp`.
pub async fn run_mcp_smoke(url: &str, api_key: &str) -> Result<CommandOutcome> {
    run_mcp_smoke_with_options(url, api_key, false).await
}

/// Executes the 4-step Stateless MCP smoke check, optionally enforcing `gateway_decide`.
pub async fn run_mcp_smoke_with_options(
    url: &str,
    api_key: &str,
    require_decide: bool,
) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(url, "/mcp");
    let redacted_key = redact_secret(api_key);

    // 1. initialize
    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "gw-cli", "version": env!("CARGO_PKG_VERSION") }
        }
    });
    let (status, body) = match post_mcp_rpc(
        &client,
        &target,
        api_key,
        &redacted_key,
        "initialize",
        &init_req,
    )
    .await
    {
        Ok(v) => v,
        Err(outcome) => return Ok(outcome),
    };
    let init_res = match parse_mcp_rpc_result(&target, &redacted_key, "initialize", status, &body) {
        Ok(r) => r,
        Err(outcome) => return Ok(outcome),
    };
    let Some(protocol_version) = init_res
        .get("protocolVersion")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "initialize",
            "missing result.protocolVersion",
        ));
    };
    if !init_res.get("capabilities").is_some_and(Value::is_object) {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "initialize",
            "missing result.capabilities object",
        ));
    }
    let Some(server_info) = init_res.get("serverInfo").and_then(Value::as_object) else {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "initialize",
            "missing result.serverInfo object",
        ));
    };
    let server_name = server_info
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("unknown");

    // 2. notifications/initialized -> expects HTTP 202
    let notif_req = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    let (status, body) = match post_mcp_rpc(
        &client,
        &target,
        api_key,
        &redacted_key,
        "notifications/initialized",
        &notif_req,
    )
    .await
    {
        Ok(v) => v,
        Err(outcome) => return Ok(outcome),
    };
    if status != StatusCode::ACCEPTED {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "notifications/initialized",
            &format!("expected HTTP 202, got {}: {}", status.as_u16(), body),
        ));
    }

    // 3. tools/list -> assert all 4 gateway tools exist
    let tools_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    });
    let (status, body) = match post_mcp_rpc(
        &client,
        &target,
        api_key,
        &redacted_key,
        "tools/list",
        &tools_req,
    )
    .await
    {
        Ok(v) => v,
        Err(outcome) => return Ok(outcome),
    };
    let tools_res = match parse_mcp_rpc_result(&target, &redacted_key, "tools/list", status, &body)
    {
        Ok(r) => r,
        Err(outcome) => return Ok(outcome),
    };
    let Some(tools) = tools_res.get("tools").and_then(Value::as_array) else {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "tools/list",
            "missing result.tools array",
        ));
    };
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    for required in REQUIRED_MCP_TOOLS {
        if !tool_names.contains(required) {
            return Ok(mcp_fail(
                &target,
                &redacted_key,
                "tools/list",
                &format!("missing required tool '{required}'"),
            ));
        }
    }
    if require_decide && !tool_names.contains(&"gateway_decide") {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "tools/list",
            "missing required tool 'gateway_decide'",
        ));
    }

    // 4. tools/call on gateway_provider_status
    let call_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "gateway_provider_status",
            "arguments": {}
        }
    });
    let (status, body) = match post_mcp_rpc(
        &client,
        &target,
        api_key,
        &redacted_key,
        "tools/call",
        &call_req,
    )
    .await
    {
        Ok(v) => v,
        Err(outcome) => return Ok(outcome),
    };
    let call_res = match parse_mcp_rpc_result(&target, &redacted_key, "tools/call", status, &body) {
        Ok(r) => r,
        Err(outcome) => return Ok(outcome),
    };
    if call_res.get("isError").and_then(Value::as_bool) == Some(true) {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "tools/call",
            &format!("gateway_provider_status returned isError=true: {call_res}"),
        ));
    }

    let providers_from_structured = call_res
        .get("structuredContent")
        .and_then(|sc| sc.get("providers"))
        .and_then(Value::as_array)
        .map(Vec::len);
    let providers_from_text = call_res
        .get("content")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .and_then(|txt| serde_json::from_str::<Value>(txt).ok())
        .and_then(|v| v.get("providers").and_then(Value::as_array).map(Vec::len));

    let Some(provider_count) = providers_from_structured.or(providers_from_text) else {
        return Ok(mcp_fail(
            &target,
            &redacted_key,
            "tools/call",
            "gateway_provider_status response missing 'providers' payload",
        ));
    };

    let safe_target = sanitize_url_for_error(&target);
    let has_decide_tool = tool_names.contains(&"gateway_decide");
    Ok(CommandOutcome {
        success: true,
        stdout: format!(
            "[PASS] POST {safe_target} (key={redacted_key})\n  initialize=ok (protocol={protocol_version}, server={server_name}) initialized=202 tools/list={}/{} (decide={has_decide_tool}) tools/call(gateway_provider_status)=ok (providers={provider_count})",
            REQUIRED_MCP_TOOLS.len(),
            REQUIRED_MCP_TOOLS.len()
        ),
        stderr: String::new(),
    })
}

/// Evaluates calibrated questions via `POST /v1/decisions`.
pub async fn run_decide(cfg: &DecideConfig) -> Result<CommandOutcome> {
    if cfg.url.trim().is_empty() {
        bail!("--url / GATEWAY_URL must not be empty");
    }
    if cfg.api_key.trim().is_empty() {
        bail!("--api-key / GATEWAY_API_KEY must not be empty");
    }
    if cfg.input.trim().is_empty() {
        bail!("--input must not be empty");
    }
    let questions: Value = serde_json::from_str(&cfg.questions_json)
        .context("failed to parse --questions-json as JSON object")?;
    let Some(q_map) = questions.as_object() else {
        bail!("--questions-json must decode to a JSON object");
    };
    if q_map.is_empty() || q_map.len() > 1000 {
        bail!("--questions-json must contain between 1 and 1000 question objects");
    }
    for (q_id, spec) in q_map {
        let Some(spec_obj) = spec.as_object() else {
            bail!("question '{q_id}' must be a JSON object");
        };
        let has_type = spec_obj
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let has_instructions = spec_obj
            .get("instructions")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_type || !has_instructions {
            bail!("question '{q_id}' must define non-empty string 'type' and 'instructions'");
        }
    }
    if let Some(m) = &cfg.model {
        let trimmed_model = m.trim();
        if trimmed_model.is_empty() || !trimmed_model.starts_with("gemini-decision-") {
            bail!("--model on decide must start with 'gemini-decision-'");
        }
    }

    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/v1/decisions");
    let safe_target = sanitize_url_for_error(&target);

    let mut payload = json!({
        "input": cfg.input,
        "questions": questions,
    });
    if let Some(m) = &cfg.model {
        payload["model"] = json!(m.trim());
    }

    let resp = client
        .post(&target)
        .bearer_auth(&cfg.api_key)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let cache_hdr = resp
        .headers()
        .get("X-GW-Cache-Status")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("NONE")
        .to_string();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read POST {safe_target} response body"))?;

    if !status.is_success() {
        return Ok(format_response_outcome_with_secrets(
            "decide",
            status,
            &body,
            true,
            &[&cfg.api_key],
        ));
    }

    let mut val: Value =
        serde_json::from_str(&body).context("POST /v1/decisions response was not valid JSON")?;
    scrub_json_strings_with_secrets(&mut val, &[&cfg.api_key]);

    Ok(CommandOutcome {
        success: true,
        stdout: serde_json::to_string_pretty(&val)?,
        stderr: format!("cache_status={cache_hdr}"),
    })
}

/// Mints a short-lived ephemeral Gemini Live / Live Translate token via `POST /v1/live/token`.
pub async fn run_live_token(cfg: &LiveTokenConfig) -> Result<CommandOutcome> {
    if cfg.url.trim().is_empty() {
        bail!("--url / GATEWAY_URL must not be empty");
    }
    if cfg.api_key.trim().is_empty() {
        bail!("--api-key / GATEWAY_API_KEY must not be empty");
    }
    let normalized_mode = cfg.mode.trim().to_ascii_lowercase().replace('-', "_");
    if !matches!(
        normalized_mode.as_str(),
        "live" | "live_thinking" | "live_translate" | "live_transcribe"
    ) {
        bail!("--mode must be one of live, live_thinking, live_translate, live_transcribe");
    }
    if let Some(m) = &cfg.model
        && m.trim().is_empty()
    {
        bail!("--model must not be blank when provided");
    }
    if cfg.ttl_sec == Some(0) {
        bail!("--ttl-sec must be greater than 0");
    }
    if normalized_mode == "live_translate"
        && cfg
            .target_lang
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
    {
        bail!("--target-lang is required when --mode is live_translate");
    }

    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/v1/live/token");
    let safe_target = sanitize_url_for_error(&target);

    let mut payload = json!({
        "mode": normalized_mode,
    });
    if let Some(m) = &cfg.model {
        payload["model"] = json!(m.trim());
    }
    if let Some(lang) = &cfg.target_lang {
        let trimmed = lang.trim();
        if !trimmed.is_empty() {
            payload["target_language_code"] = json!(trimmed);
        }
    }
    if let Some(ttl) = cfg.ttl_sec {
        payload["ttl_sec"] = json!(ttl);
    }

    let resp = client
        .post(&target)
        .bearer_auth(&cfg.api_key)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read POST {safe_target} response body"))?;

    if !status.is_success() {
        return Ok(format_response_outcome_with_secrets(
            "live-token",
            status,
            &body,
            true,
            &[&cfg.api_key],
        ));
    }

    let mut val: Value =
        serde_json::from_str(&body).context("POST /v1/live/token response was not valid JSON")?;
    let raw_tok = val.get("token").and_then(Value::as_str).map(str::to_string);
    if let Some(tok) = raw_tok {
        if !cfg.show_token {
            val["token"] = if tok.chars().count() <= 16 {
                json!("[REDACTED]")
            } else {
                let prefix: String = tok.chars().take(12).collect();
                json!(format!("{prefix}...[REDACTED len={}]", tok.len()))
            };
            scrub_json_strings_with_secrets(&mut val, &[&cfg.api_key, tok.as_str()]);
        } else {
            let preserved = val.as_object_mut().and_then(|obj| obj.remove("token"));
            scrub_json_strings_with_secrets(&mut val, &[&cfg.api_key]);
            if let (Some(obj), Some(mut tok_val)) = (val.as_object_mut(), preserved) {
                if let Some(s) = tok_val.as_str()
                    && !cfg.api_key.trim().is_empty()
                    && s.contains(&cfg.api_key)
                {
                    tok_val = json!(s.replace(&cfg.api_key, "[REDACTED]"));
                }
                obj.insert("token".to_string(), tok_val);
            }
        }
    } else {
        scrub_json_strings_with_secrets(&mut val, &[&cfg.api_key]);
    }

    Ok(CommandOutcome {
        success: true,
        stdout: serde_json::to_string_pretty(&val)?,
        stderr: String::new(),
    })
}

/// Triggers Decision-1 flywheel rubric auto-judging via `POST /admin/flywheel/auto-judge`.
pub async fn run_flywheel_auto_judge(cfg: &FlywheelAutoJudgeConfig) -> Result<CommandOutcome> {
    if cfg.url.trim().is_empty() {
        bail!("--url / GATEWAY_URL must not be empty");
    }
    if cfg.admin_token.trim().is_empty() {
        bail!("--admin-token / GATEWAY_ADMIN_TOKEN must not be empty");
    }
    if !(1..=50).contains(&cfg.limit) {
        bail!("--limit must be between 1 and 50");
    }
    if let Some(t) = &cfg.task_type
        && t.trim().is_empty()
    {
        bail!("--task-type must not be blank when provided");
    }

    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/flywheel/auto-judge");
    let safe_target = sanitize_url_for_error(&target);

    let mut payload = json!({
        "limit": cfg.limit,
        "dry_run": cfg.dry_run,
        "only_unscored": cfg.only_unscored,
    });
    if let Some(t) = &cfg.task_type {
        payload["task_type"] = json!(t.trim());
    }

    let resp = client
        .post(&target)
        .bearer_auth(&cfg.admin_token)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("failed to read POST {safe_target} response body"))?;

    if !status.is_success() {
        return Ok(format_response_outcome_with_secrets(
            "flywheel auto-judge",
            status,
            &body,
            true,
            &[&cfg.admin_token],
        ));
    }

    let mut val: Value = serde_json::from_str(&body)
        .context("POST /admin/flywheel/auto-judge response was not valid JSON")?;
    scrub_json_strings_with_secrets(&mut val, &[&cfg.admin_token]);

    Ok(CommandOutcome {
        success: true,
        stdout: serde_json::to_string_pretty(&val)?,
        stderr: String::new(),
    })
}

/// Dispatches any parsed `Commands` variant and returns a uniform `CommandOutcome`.
pub async fn execute_command(command: Commands) -> Result<CommandOutcome> {
    match command {
        Commands::Health { url } => run_health(&url).await,
        Commands::Key { command } => match command {
            KeyCommands::Create {
                url,
                admin_token,
                name,
                rpm,
                rpd,
                tpm,
                allowed_routes,
            } => {
                run_key_create(
                    &url,
                    &admin_token,
                    &name,
                    rpm,
                    rpd,
                    tpm,
                    allowed_routes.as_deref(),
                )
                .await
            }
            KeyCommands::Revoke {
                id,
                url,
                admin_token,
            } => run_key_revoke(&url, &admin_token, &id).await,
        },
        Commands::Prompt { command } => match command {
            PromptCommands::Push {
                url,
                admin_token,
                slug,
                file,
                default_route,
                schema_file,
                version,
            } => {
                run_prompt_push(&PromptPushConfig {
                    url,
                    admin_token,
                    slug,
                    file,
                    default_route,
                    schema_file,
                    version,
                })
                .await
            }
            PromptCommands::List {
                url,
                admin_token,
                slug,
                active_only,
                include_inactive,
            } => {
                run_prompt_list(&PromptListConfig {
                    url,
                    admin_token,
                    slug,
                    active_only,
                    include_inactive,
                })
                .await
            }
            PromptCommands::Rollback {
                slug,
                to,
                url,
                admin_token,
            } => {
                run_prompt_rollback(&PromptRollbackConfig {
                    url,
                    admin_token,
                    slug,
                    to,
                })
                .await
            }
        },
        Commands::Cache { command } => match command {
            CacheCommands::Purge {
                url,
                admin_token,
                tenant_id,
                cache_key,
                vectorize,
                reset_breakers,
            } => {
                run_cache_purge(&CachePurgeConfig {
                    url,
                    admin_token,
                    tenant_id,
                    cache_key,
                    vectorize,
                    reset_breakers,
                })
                .await
            }
        },
        Commands::McpSmoke {
            url,
            api_key,
            require_decide,
        } => run_mcp_smoke_with_options(&url, &api_key, require_decide).await,
        Commands::BurstTest {
            url,
            api_key,
            count,
            expect_allowed,
            route,
            path,
            method,
        } => {
            let config = BurstConfig {
                url,
                api_key,
                count,
                expect_allowed,
                route,
                path,
                method: method.into(),
            };
            let summary = run_burst_test(&config).await?;
            Ok(CommandOutcome {
                success: summary.passed,
                stdout: format_summary(&summary, &config),
                stderr: String::new(),
            })
        }
        Commands::Flywheel { command } => match command {
            FlywheelCommands::Export {
                out,
                url,
                admin_token,
                min_score,
                allow_unscored,
                task_type,
                split,
                limit,
            } => {
                run_flywheel_export(&FlywheelExportConfig {
                    out,
                    url,
                    admin_token,
                    min_score,
                    allow_unscored,
                    task_type,
                    split,
                    limit,
                })
                .await
            }
            FlywheelCommands::Score {
                input,
                out,
                teacher_url,
                teacher_api_key,
                teacher_model,
                push_to_gateway,
                url,
                admin_token,
            } => {
                run_flywheel_score(&FlywheelScoreConfig {
                    input,
                    out,
                    teacher_url,
                    teacher_api_key,
                    teacher_model,
                    push_to_gateway,
                    url,
                    admin_token,
                })
                .await
            }
            FlywheelCommands::AutoJudge {
                url,
                admin_token,
                limit,
                task_type,
                dry_run,
                include_scored,
            } => {
                run_flywheel_auto_judge(&FlywheelAutoJudgeConfig {
                    url,
                    admin_token,
                    limit,
                    task_type,
                    dry_run,
                    only_unscored: !include_scored,
                })
                .await
            }
        },
        Commands::Eval {
            dataset,
            limit,
            route,
            url,
            api_key,
            baseline,
            min_schema_pass,
            max_p95_multiplier,
            max_p95_ms,
            min_f1_ratio,
            stream,
            require_provider,
            out_metrics,
            delay_ms,
            max_retries,
            concurrency,
        } => {
            run_eval(&EvalConfig {
                dataset,
                limit,
                route,
                url,
                api_key,
                baseline,
                min_schema_pass,
                max_p95_multiplier,
                max_p95_ms,
                min_f1_ratio,
                stream,
                require_provider,
                out_metrics,
                delay_ms,
                max_retries,
                concurrency,
            })
            .await
        }
        Commands::Model { command } => match command {
            ModelCommands::Register {
                id,
                base_model,
                method,
                quantization,
                serving_target,
                artifact_uri,
                artifact_sha256,
                eval_dataset_sha256,
                schema_pass_rate,
                field_f1,
                abstention_accuracy,
                p95_ttft_ms,
                teacher_field_f1,
                url,
                admin_token,
            } => {
                run_model_register(&ModelRegisterConfig {
                    id,
                    base_model,
                    method,
                    quantization,
                    serving_target,
                    artifact_uri,
                    artifact_sha256,
                    eval_dataset_sha256,
                    schema_pass_rate,
                    field_f1,
                    abstention_accuracy,
                    p95_ttft_ms,
                    teacher_field_f1,
                    url,
                    admin_token,
                })
                .await
            }
            ModelCommands::Promote {
                id,
                target,
                baseline,
                teacher_field_f1,
                url,
                admin_token,
            } => {
                run_model_promote(&ModelPromoteConfig {
                    id,
                    target,
                    baseline,
                    teacher_field_f1,
                    url,
                    admin_token,
                })
                .await
            }
        },
        Commands::Experiment { action } => match action {
            ExperimentAction::Rollback {
                id,
                url,
                admin_token,
            } => {
                run_experiment_rollback(&ExperimentRollbackConfig {
                    url,
                    admin_token,
                    id,
                })
                .await
            }
        },
        Commands::LoadTest {
            url,
            api_key,
            vus,
            requests,
            mode,
            route,
            timeout_secs,
            max_error_rate,
            max_429_rate,
            max_p95_ms,
            fail_on_1102,
        } => {
            run_load_test(&LoadTestConfig {
                url,
                api_key,
                vus,
                requests,
                mode,
                route,
                timeout_secs,
                max_error_rate,
                max_429_rate,
                max_p95_ms,
                fail_on_1102,
            })
            .await
        }
        Commands::Decide {
            url,
            api_key,
            input,
            questions_json,
            model,
        } => {
            run_decide(&DecideConfig {
                url,
                api_key,
                input,
                questions_json,
                model,
            })
            .await
        }
        Commands::LiveToken {
            url,
            api_key,
            mode,
            model,
            target_lang,
            ttl_sec,
            show_token,
        } => {
            run_live_token(&LiveTokenConfig {
                url,
                api_key,
                mode: mode.as_str().to_string(),
                model,
                target_lang,
                ttl_sec,
                show_token,
            })
            .await
        }
    }
}
