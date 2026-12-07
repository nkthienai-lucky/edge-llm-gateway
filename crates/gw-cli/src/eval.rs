use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use gw_core::{scrub_pii, scrub_pii_cow};
use reqwest::Client;
use reqwest::header::{AUTHORIZATION, CACHE_CONTROL, HeaderName, HeaderValue};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use unicode_normalization::UnicodeNormalization;

use crate::burst::join_url;
use crate::control::{
    CommandOutcome, build_http_client, build_http_client_with_pool, format_response_outcome,
    sanitize_url_for_error, scrub_error_text, scrub_json_strings,
};

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_SSE_BUFFER_BYTES: usize = 1024 * 1024;
const MAX_RETRY_AFTER_SECS: u64 = 65;
const MAX_RETRY_SLEEP_MS: u64 = 65_000;
const MAX_ERROR_PREFIX_BYTES: usize = 1024;
const PROMOTION_MIN_ABSTENTION_ACCURACY: f64 = 0.90;
const PROMOTION_MAX_P95_TTFT_MS: f64 = 1200.0;
/// IEEE-754 comparison tolerance matching `worker/src/admin-flywheel.ts`.
const GATE_FLOAT_EPSILON: f64 = 1e-12;

static HDR_X_GW_CACHE: HeaderName = HeaderName::from_static("x-gw-cache");
static VAL_CACHE_BYPASS: HeaderValue = HeaderValue::from_static("bypass");
static VAL_CACHE_NO_STORE: HeaderValue = HeaderValue::from_static("no-store");

/// Target lifecycle status for `gw-cli model promote`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "lowercase")]
pub enum ModelTargetStatus {
    Candidate,
    Canary,
    Active,
    Archived,
}

impl ModelTargetStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Canary => "canary",
            Self::Active => "active",
            Self::Archived => "archived",
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlywheelExportConfig {
    pub out: PathBuf,
    pub url: String,
    pub admin_token: String,
    pub min_score: f64,
    pub allow_unscored: bool,
    pub task_type: Option<String>,
    pub split: Option<String>,
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct FlywheelScoreConfig {
    pub input: PathBuf,
    pub out: PathBuf,
    pub teacher_url: Option<String>,
    pub teacher_api_key: Option<String>,
    pub teacher_model: Option<String>,
    pub push_to_gateway: bool,
    pub url: Option<String>,
    pub admin_token: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EvalConfig {
    pub dataset: PathBuf,
    pub limit: Option<usize>,
    pub route: String,
    pub url: String,
    pub api_key: String,
    pub baseline: Option<PathBuf>,
    pub min_schema_pass: f64,
    pub max_p95_multiplier: f64,
    pub max_p95_ms: Option<f64>,
    pub min_f1_ratio: f64,
    pub stream: bool,
    pub require_provider: Option<String>,
    pub out_metrics: Option<PathBuf>,
    pub delay_ms: u64,
    pub max_retries: u32,
    pub concurrency: usize,
}

#[derive(Debug, Clone)]
pub struct ModelRegisterConfig {
    pub id: String,
    pub base_model: String,
    pub method: String,
    pub quantization: String,
    pub serving_target: String,
    pub artifact_uri: String,
    pub artifact_sha256: String,
    pub eval_dataset_sha256: String,
    pub schema_pass_rate: f64,
    pub field_f1: f64,
    pub abstention_accuracy: f64,
    pub p95_ttft_ms: u64,
    pub teacher_field_f1: Option<f64>,
    pub url: String,
    pub admin_token: String,
}

#[derive(Debug, Clone)]
pub struct ModelPromoteConfig {
    pub id: String,
    pub target: ModelTargetStatus,
    pub baseline: Option<PathBuf>,
    pub teacher_field_f1: Option<f64>,
    pub url: String,
    pub admin_token: String,
}

/// Teacher baseline metrics loaded from `eval/baseline.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BaselineMetrics {
    #[serde(default)]
    pub teacher_provider: Option<String>,
    #[serde(default)]
    pub teacher_model: Option<String>,
    #[serde(default)]
    pub dataset: Option<String>,
    #[serde(default)]
    pub sample_count: Option<usize>,
    #[serde(default)]
    pub schema_pass_rate: Option<f64>,
    pub teacher_field_f1: f64,
    #[serde(default)]
    pub abstention_accuracy: Option<f64>,
    pub p95_ttft_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct EvalRow {
    id: String,
    task_type: String,
    messages: Vec<Value>,
    #[serde(default)]
    json_schema: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    expected_json: Option<Value>,
    #[serde(default)]
    expected_tool_call: Option<ExpectedToolCall>,
    #[serde(default)]
    should_abstain: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct ExpectedToolCall {
    name: String,
    #[serde(default)]
    arguments: Value,
}

/// Aggregated evaluation metrics printed to stdout and optionally saved via `--out-metrics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub dataset: String,
    pub route: String,
    pub stream: bool,
    pub sample_count: usize,
    pub schema_pass_rate: f64,
    pub field_f1: f64,
    pub tool_accuracy: f64,
    pub abstention_accuracy: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub p50_wall_ms: f64,
    pub p95_wall_ms: f64,
    pub provider_counts: BTreeMap<String, usize>,
    pub provider_mismatches: usize,
    #[serde(default)]
    pub retries: usize,
    pub errors: usize,
    pub passed: bool,
    pub failures: Vec<String>,
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent directory {}", parent.display()))?;
    }
    Ok(())
}

fn write_jsonl_lines(path: &Path, lines: &[String]) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to write {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for line in lines {
        writer
            .write_all(line.as_bytes())
            .with_context(|| format!("failed to write {}", path.display()))?;
        writer
            .write_all(b"\n")
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    writer
        .flush()
        .with_context(|| format!("failed to write {}", path.display()))
}

fn read_baseline_file(path: &Path) -> Result<BaselineMetrics> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read baseline file {}", path.display()))?;
    let baseline: BaselineMetrics = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse baseline JSON {}", path.display()))?;
    if !baseline.p95_ttft_ms.is_finite() || baseline.p95_ttft_ms <= 0.0 {
        bail!(
            "baseline file {} has invalid p95_ttft_ms ({}); expected finite value > 0",
            path.display(),
            baseline.p95_ttft_ms
        );
    }
    if !baseline.teacher_field_f1.is_finite()
        || baseline.teacher_field_f1 <= 0.0
        || baseline.teacher_field_f1 > 1.0
    {
        bail!(
            "baseline file {} has invalid teacher_field_f1 ({}); expected finite value in (0.0, 1.0]",
            path.display(),
            baseline.teacher_field_f1
        );
    }
    Ok(baseline)
}

fn scrub_json_field(obj: &mut Map<String, Value>, key: &str) -> Result<()> {
    let Some(val) = obj.get_mut(key) else {
        return Ok(());
    };
    scrub_json_strings(val);
    Ok(())
}

fn matches_single_type(value: &Value, expected: &str) -> bool {
    match expected {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "string" => value.is_string(),
        "number" => value.as_f64().is_some_and(f64::is_finite),
        "integer" => {
            value.as_i64().is_some()
                || value.as_u64().is_some()
                || value
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y || x.nfc().eq(y.nfc()),
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(fx), Some(fy)) => (fx - fy).abs() <= 1e-9,
            _ => x == y,
        },
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(lx, ly)| json_values_equal(lx, ly))
        }
        (Value::Object(ox), Value::Object(oy)) => {
            ox.len() == oy.len()
                && ox
                    .iter()
                    .all(|(k, vx)| oy.get(k).is_some_and(|vy| json_values_equal(vx, vy)))
        }
        _ => false,
    }
}

/// Validates a JSON value against a JSON Schema subset (`type`, `required`,
/// `properties`, `items`, `enum`, `additionalProperties`).
pub fn validate_json_against_schema(
    value: &Value,
    schema: &Map<String, Value>,
    depth: usize,
) -> std::result::Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!(
            "Schema nesting depth exceeds maximum of {MAX_SCHEMA_DEPTH}."
        ));
    }

    if let Some(type_val) = schema.get("type") {
        match type_val {
            Value::String(expected) => {
                if !matches_single_type(value, expected) {
                    return Err(format!("Expected type '{expected}'."));
                }
            }
            Value::Array(items) if !items.is_empty() && items.iter().all(Value::is_string) => {
                let matched = items
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|expected| matches_single_type(value, expected));
                if !matched {
                    return Err("Value does not match any allowed schema union type.".to_string());
                }
            }
            _ => return Err("Invalid 'type' constraint in schema.".to_string()),
        }
    }

    if let Some(enum_val) = schema.get("enum") {
        let Some(candidates) = enum_val.as_array() else {
            return Err("Invalid 'enum' constraint in schema.".to_string());
        };
        if !candidates.iter().any(|c| json_values_equal(value, c)) {
            return Err("Value is not included in allowed enum values.".to_string());
        }
    }

    if let Some(obj) = value.as_object() {
        if let Some(req_val) = schema.get("required") {
            let Some(req_arr) = req_val.as_array() else {
                return Err("Invalid 'required' constraint in schema.".to_string());
            };
            for item in req_arr {
                let Some(key) = item.as_str() else {
                    return Err("Invalid non-string entry in 'required'.".to_string());
                };
                if !obj.contains_key(key) {
                    return Err(format!("Missing required property '{key}'."));
                }
            }
        }

        let props = match schema.get("properties") {
            Some(Value::Object(map)) => {
                for (prop_key, prop_schema_val) in map {
                    if let Some(prop_val) = obj.get(prop_key) {
                        let Some(prop_schema) = prop_schema_val.as_object() else {
                            return Err(format!("Invalid schema for property '{prop_key}'."));
                        };
                        validate_json_against_schema(prop_val, prop_schema, depth + 1)
                            .map_err(|reason| format!("Property '{prop_key}': {reason}"))?;
                    }
                }
                Some(map)
            }
            Some(_) => return Err("Invalid 'properties' definition in schema.".to_string()),
            None => None,
        };

        if schema.get("additionalProperties").and_then(Value::as_bool) == Some(false) {
            for key in obj.keys() {
                if props.is_none_or(|p| !p.contains_key(key)) {
                    return Err(format!("Additional property '{key}' is not allowed."));
                }
            }
        }
    }

    if let Some(arr) = value.as_array()
        && let Some(items_val) = schema.get("items")
    {
        let Some(item_schema) = items_val.as_object() else {
            return Err("Invalid 'items' definition in schema.".to_string());
        };
        for (idx, item) in arr.iter().enumerate() {
            validate_json_against_schema(item, item_schema, depth + 1)
                .map_err(|reason| format!("Item [{idx}]: {reason}"))?;
        }
    }

    Ok(())
}

fn flatten_json_fields(value: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(map) => {
            if map.is_empty() && !prefix.is_empty() {
                out.insert(prefix.to_string(), Value::Object(Map::new()));
                return;
            }
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.nfc().collect::<String>()
                } else {
                    format!("{prefix}.{}", k.nfc().collect::<String>())
                };
                flatten_json_fields(v, &next, out);
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                out.insert(prefix.to_string(), Value::Array(Vec::new()));
                return;
            }
            for (idx, item) in arr.iter().enumerate() {
                let next = format!("{prefix}[{idx}]");
                flatten_json_fields(item, &next, out);
            }
        }
        scalar => {
            out.insert(prefix.to_string(), scalar.clone());
        }
    }
}

/// Computes flattened leaf Field F1 between `expected` and `predicted` JSON values.
pub fn compute_field_f1(expected: &Value, predicted: &Value) -> f64 {
    let mut exp_fields = BTreeMap::new();
    let mut pred_fields = BTreeMap::new();
    flatten_json_fields(expected, "", &mut exp_fields);
    flatten_json_fields(predicted, "", &mut pred_fields);

    if exp_fields.is_empty() && pred_fields.is_empty() {
        return 1.0;
    }
    if exp_fields.is_empty() || pred_fields.is_empty() {
        return 0.0;
    }

    let tp = exp_fields
        .iter()
        .filter(|(k, ev)| {
            pred_fields
                .get(*k)
                .is_some_and(|pv| json_values_equal(ev, pv))
        })
        .count();

    if tp == 0 {
        return 0.0;
    }
    let precision = tp as f64 / pred_fields.len() as f64;
    let recall = tp as f64 / exp_fields.len() as f64;
    (2.0 * precision * recall) / (precision + recall)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (sorted.len() as f64 * p).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

fn sanitize_schema_name(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "eval_schema".to_string()
    } else {
        cleaned
    }
}

fn unwrap_sample_output(raw: &Value) -> std::result::Result<(Option<Value>, bool), ()> {
    let parsed = match raw {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(());
            }
            serde_json::from_str::<Value>(trimmed).map_err(|_| ())?
        }
        Value::Null => return Err(()),
        other => other.clone(),
    };

    if let Some(msg) = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object)
    {
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array)
            && !tcs.is_empty()
        {
            return Ok((Some(Value::Array(tcs.clone())), true));
        }
        if let Some(content) = msg.get("content").and_then(Value::as_str) {
            let trimmed = content.trim();
            if trimmed.is_empty() {
                return Err(());
            }
            let inner = serde_json::from_str::<Value>(trimmed).map_err(|_| ())?;
            return Ok((Some(inner), false));
        }
        return Err(());
    }

    Ok((Some(parsed), false))
}

fn deterministic_score_sample(row: &Value) -> (f64, i64) {
    if row.get("schema_valid").and_then(Value::as_i64) == Some(0) {
        return (0.0, 0);
    }

    let task_type = row
        .get("task_type")
        .and_then(Value::as_str)
        .unwrap_or("json_extract");
    let Some(output_val) = row.get("output_json") else {
        return (0.0, 0);
    };

    let Ok((Some(parsed), is_tool_calls)) = unwrap_sample_output(output_val) else {
        return (0.0, 0);
    };

    if task_type == "tool_call" {
        if is_tool_calls {
            let valid_tc = parsed.as_array().is_some_and(|arr| {
                !arr.is_empty()
                    && arr.iter().all(|tc| {
                        tc.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .is_some_and(|n| !n.trim().is_empty())
                    })
            });
            return if valid_tc { (0.90, 1) } else { (0.0, 0) };
        }
        let has_tool_fields = parsed
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|n| !n.trim().is_empty())
            || parsed
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
        return if has_tool_fields { (0.90, 1) } else { (0.0, 0) };
    }

    let non_empty = match &parsed {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Object(m) => !m.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    };
    if !non_empty {
        return (0.0, 0);
    }

    if let Some(schema) = row.get("json_schema").and_then(Value::as_object) {
        return match validate_json_against_schema(&parsed, schema, 0) {
            Ok(()) => (0.95, 1),
            Err(_) => (0.0, 0),
        };
    }

    (0.90, 1)
}

fn teacher_chat_url(base_or_full: &str) -> String {
    let trimmed = base_or_full.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        join_url(trimmed, "/chat/completions")
    }
}

pub(crate) fn validate_path_segment<'a>(label: &str, raw: &'a str) -> Result<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, '/' | '\\' | '?' | '#' | '%')
        })
    {
        anyhow::bail!("invalid {label} path segment: '{trimmed}'");
    }
    Ok(trimmed)
}

async fn call_teacher_judge(
    client: &Client,
    teacher_url: &str,
    teacher_api_key: Option<&str>,
    teacher_model: Option<&str>,
    sample: &Value,
) -> Result<f64> {
    let target = teacher_chat_url(teacher_url);
    let model = teacher_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("gemini-3.5-flash-lite");

    let input_preview = sample
        .get("input_redacted_json")
        .cloned()
        .unwrap_or(Value::Null);
    let output_preview = sample.get("output_json").cloned().unwrap_or(Value::Null);

    let payload = json!({
        "model": model,
        "temperature": 0,
        "response_format": { "type": "json_object" },
        "messages": [
            {
                "role": "system",
                "content": "Score the assistant output quality from 0.0 to 1.0. Respond with JSON: {\"score\": <number>}."
            },
            {
                "role": "user",
                "content": json!({
                    "task_type": sample.get("task_type"),
                    "input": input_preview,
                    "output": output_preview
                }).to_string()
            }
        ]
    });

    let mut req = client.post(&target).json(&payload);
    if let Some(key) = teacher_api_key.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(key);
    }

    let safe_target = sanitize_url_for_error(&target);
    let resp = req
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("POST {safe_target} teacher judge failed"))?;
    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read teacher judge response")?;
    if !status.is_success() {
        bail!(
            "teacher judge returned HTTP {}: {}",
            status.as_u16(),
            scrub_pii(&body)
        );
    }

    let parsed: Value =
        serde_json::from_str(&body).context("teacher judge returned invalid JSON")?;
    let content = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .context("teacher judge response missing choices[0].message.content")?;

    let judge_obj: Value =
        serde_json::from_str(content).context("teacher judge content is not valid JSON")?;
    let raw_score = judge_obj
        .get("score")
        .and_then(Value::as_f64)
        .context("teacher judge JSON missing numeric 'score'")?;
    if !raw_score.is_finite() {
        bail!("teacher judge returned non-finite score");
    }
    Ok(raw_score.clamp(0.0, 1.0))
}

/// Executes `gw-cli flywheel export`, scrubbing `input_redacted_json` and `output_json` with `gw_core::scrub_pii`.
pub async fn run_flywheel_export(cfg: &FlywheelExportConfig) -> Result<CommandOutcome> {
    if !cfg.min_score.is_finite() || !(0.0..=1.0).contains(&cfg.min_score) {
        bail!("--min-score must be a finite number between 0.0 and 1.0");
    }
    if cfg.limit == 0 {
        bail!("--limit must be >= 1");
    }

    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/flywheel/export");
    let min_score_str = cfg.min_score.to_string();
    let allow_unscored_str = if cfg.allow_unscored { "true" } else { "false" };
    let limit_str = cfg.limit.to_string();

    let mut query: Vec<(&str, &str)> = vec![
        ("min_score", &min_score_str),
        ("allow_unscored", allow_unscored_str),
        ("limit", &limit_str),
    ];
    if let Some(tt) = cfg
        .task_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        query.push(("task_type", tt));
    }
    if let Some(sp) = cfg
        .split
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        query.push(("split", sp));
    }

    let safe_target = sanitize_url_for_error(&target);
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
        .context("failed to read /admin/flywheel/export response body")?;
    if !status.is_success() {
        return Ok(format_response_outcome(
            "flywheel export",
            status,
            &body,
            true,
        ));
    }

    let mut clean_lines = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut row: Value = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid JSON on NDJSON line {} from /admin/flywheel/export",
                idx + 1
            )
        })?;
        let Some(obj) = row.as_object_mut() else {
            bail!(
                "NDJSON line {} from /admin/flywheel/export must be a JSON object",
                idx + 1
            );
        };
        scrub_json_field(obj, "input_redacted_json")?;
        scrub_json_field(obj, "output_json")?;
        clean_lines.push(serde_json::to_string(&row)?);
    }

    write_jsonl_lines(&cfg.out, &clean_lines)?;

    Ok(CommandOutcome {
        success: true,
        stdout: json!({
            "exported": clean_lines.len(),
            "out": cfg.out.display().to_string(),
        })
        .to_string(),
        stderr: String::new(),
    })
}

enum PatchPushFailure {
    Transport {
        sample_id: String,
        safe_url: String,
        detail: String,
    },
    ReadBody {
        sample_id: String,
        safe_url: String,
        detail: String,
    },
    HttpStatus {
        sample_id: String,
        status: reqwest::StatusCode,
        body: String,
    },
}

/// Executes `gw-cli flywheel score`, scoring rows offline or via Teacher LLM judge and optionally pushing to gateway.
pub async fn run_flywheel_score(cfg: &FlywheelScoreConfig) -> Result<CommandOutcome> {
    const FLYWHEEL_CONCURRENCY: usize = 8;

    let raw = std::fs::read_to_string(&cfg.input)
        .with_context(|| format!("failed to read input file {}", cfg.input.display()))?;

    let gateway_auth = if cfg.push_to_gateway {
        let url = cfg
            .url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("--url (or GATEWAY_URL) is required when --push-to-gateway is set")?;
        let token = cfg
            .admin_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context(
                "--admin-token (or GATEWAY_ADMIN_TOKEN) is required when --push-to-gateway is set",
            )?;
        Some((url.to_string(), token.to_string()))
    } else {
        None
    };

    let teacher_url = cfg
        .teacher_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let client = if teacher_url.is_some() || cfg.push_to_gateway {
        Some(build_http_client()?)
    } else {
        None
    };

    struct ParsedScoreRow {
        row: Value,
        det_score: f64,
        schema_valid_int: i64,
        sample_id: Option<String>,
    }

    let mut parsed_rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid JSON on line {} in {}",
                idx + 1,
                cfg.input.display()
            )
        })?;
        let Some(obj) = row.as_object() else {
            bail!(
                "line {} in {} must be a JSON object",
                idx + 1,
                cfg.input.display()
            );
        };
        let (det_score, schema_valid_int) = deterministic_score_sample(&row);
        let sample_id = if gateway_auth.is_some() {
            let raw_sample_id = obj
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .with_context(|| {
                    format!(
                        "row {} in {} missing 'id' required for --push-to-gateway",
                        idx + 1,
                        cfg.input.display()
                    )
                })?;
            Some(validate_path_segment("sample id", raw_sample_id)?.to_string())
        } else {
            None
        };
        parsed_rows.push(ParsedScoreRow {
            row,
            det_score,
            schema_valid_int,
            sample_id,
        });
    }

    let mut teacher_scores: Vec<Option<Result<f64>>> =
        (0..parsed_rows.len()).map(|_| None).collect();
    if let Some(ref t_url) = teacher_url {
        let c = client.as_ref().expect("http client built").clone();
        let sem = Arc::new(Semaphore::new(FLYWHEEL_CONCURRENCY));
        let mut set = JoinSet::new();
        for (idx, item) in parsed_rows.iter().enumerate() {
            if item.schema_valid_int == 0 {
                teacher_scores[idx] = Some(Ok(0.0));
                continue;
            }
            let permit = Arc::clone(&sem)
                .acquire_owned()
                .await
                .context("teacher judge semaphore closed")?;
            let c = c.clone();
            let t_url = t_url.clone();
            let t_key = cfg.teacher_api_key.clone();
            let t_model = cfg.teacher_model.clone();
            let sample = item.row.clone();
            set.spawn(async move {
                let _permit = permit;
                let res =
                    call_teacher_judge(&c, &t_url, t_key.as_deref(), t_model.as_deref(), &sample)
                        .await;
                (idx, res)
            });
        }
        while let Some(joined) = set.join_next().await {
            let (idx, res) = joined.context("teacher judge task panicked")?;
            teacher_scores[idx] = Some(res);
        }
    }

    let mut out_lines = Vec::with_capacity(parsed_rows.len());
    let mut push_items: Vec<(String, f64, i64)> = Vec::new();
    let mut score_sum = 0.0f64;

    for (idx, mut item) in parsed_rows.into_iter().enumerate() {
        let final_score = match teacher_scores[idx].take() {
            Some(res) => res?,
            None => item.det_score,
        };
        let obj = item.row.as_object_mut().expect("verified object");
        obj.insert("judge_score".to_string(), json!(final_score));
        obj.insert("schema_valid".to_string(), json!(item.schema_valid_int));
        score_sum += final_score;
        if let Some(sample_id) = item.sample_id {
            push_items.push((sample_id, final_score, item.schema_valid_int));
        }
        out_lines.push(serde_json::to_string(&item.row)?);
    }

    // Persist scored JSONL before remote PATCHes so partial push failures never lose scored output.
    write_jsonl_lines(&cfg.out, &out_lines)?;

    let mut pushed = 0usize;
    if let Some((ref gw_url, ref admin_token)) = gateway_auth {
        let c = client.as_ref().expect("http client built");
        let total = push_items.len();
        for chunk in push_items.chunks(FLYWHEEL_CONCURRENCY) {
            let mut set = JoinSet::new();
            for (chunk_idx, (sample_id, final_score, schema_valid_int)) in chunk.iter().enumerate()
            {
                let c = c.clone();
                let gw_url = gw_url.clone();
                let admin_token = admin_token.clone();
                let sample_id = sample_id.clone();
                let final_score = *final_score;
                let schema_valid_int = *schema_valid_int;
                set.spawn(async move {
                    let patch_url =
                        join_url(&gw_url, &format!("/admin/flywheel/samples/{sample_id}"));
                    let safe_patch_url = sanitize_url_for_error(&patch_url);
                    let resp = match c
                        .patch(&patch_url)
                        .bearer_auth(&admin_token)
                        .json(&json!({
                            "judge_score": final_score,
                            "schema_valid": schema_valid_int,
                        }))
                        .send()
                        .await
                    {
                        Ok(r) => r,
                        Err(err) => {
                            return (
                                chunk_idx,
                                Err(PatchPushFailure::Transport {
                                    sample_id,
                                    safe_url: safe_patch_url,
                                    detail: format!("{:#}", err.without_url()),
                                }),
                            );
                        }
                    };
                    let status = resp.status();
                    let body = match resp.text().await {
                        Ok(b) => b,
                        Err(err) => {
                            return (
                                chunk_idx,
                                Err(PatchPushFailure::ReadBody {
                                    sample_id,
                                    safe_url: safe_patch_url,
                                    detail: format!("{:#}", err.without_url()),
                                }),
                            );
                        }
                    };
                    if !status.is_success() {
                        return (
                            chunk_idx,
                            Err(PatchPushFailure::HttpStatus {
                                sample_id,
                                status,
                                body,
                            }),
                        );
                    }
                    (chunk_idx, Ok(()))
                });
            }

            let mut results: Vec<Option<std::result::Result<(), PatchPushFailure>>> =
                (0..chunk.len()).map(|_| None).collect();
            while let Some(joined) = set.join_next().await {
                let (chunk_idx, res) = joined.context("flywheel push task panicked")?;
                results[chunk_idx] = Some(res);
            }

            for res in results.into_iter().flatten() {
                match res {
                    Ok(()) => pushed += 1,
                    Err(PatchPushFailure::Transport {
                        sample_id,
                        safe_url,
                        detail,
                    }) => {
                        bail!(
                            "Failed pushing sample '{sample_id}' to {safe_url} (already pushed {pushed} of {total} samples; output saved to {}): {detail}",
                            cfg.out.display()
                        );
                    }
                    Err(PatchPushFailure::ReadBody {
                        sample_id,
                        safe_url,
                        detail,
                    }) => {
                        bail!(
                            "Failed reading PATCH response for sample '{sample_id}' from {safe_url} (already pushed {pushed} of {total} samples; output saved to {}): {detail}",
                            cfg.out.display()
                        );
                    }
                    Err(PatchPushFailure::HttpStatus {
                        sample_id,
                        status,
                        body,
                    }) => {
                        let mut outcome =
                            format_response_outcome("flywheel score push", status, &body, true);
                        outcome.stderr = format!(
                            "{} (sample '{sample_id}'; already pushed {pushed} of {total} samples; output saved to {})",
                            outcome.stderr,
                            cfg.out.display()
                        );
                        return Ok(outcome);
                    }
                }
            }
        }
    }

    let avg = if out_lines.is_empty() {
        0.0
    } else {
        score_sum / out_lines.len() as f64
    };

    Ok(CommandOutcome {
        success: true,
        stdout: json!({
            "scored": out_lines.len(),
            "pushed": pushed,
            "avg_judge_score": (avg * 10000.0).round() / 10000.0,
            "out": cfg.out.display().to_string(),
        })
        .to_string(),
        stderr: String::new(),
    })
}

#[derive(Serialize)]
struct EvalJsonSchemaSpec<'a> {
    name: String,
    strict: bool,
    schema: &'a Value,
}

#[derive(Serialize)]
struct EvalResponseFormatRef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    json_schema: EvalJsonSchemaSpec<'a>,
}

#[derive(Serialize)]
struct EvalPayloadRef<'a> {
    model: &'a str,
    messages: &'a [Value],
    temperature: u8,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<EvalResponseFormatRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
}

fn build_eval_payload_ref<'a>(
    row: &'a EvalRow,
    route: &'a str,
    stream: bool,
) -> EvalPayloadRef<'a> {
    let response_format = if row.task_type == "json_extract"
        && let Some(schema) = &row.json_schema
    {
        Some(EvalResponseFormatRef {
            kind: "json_schema",
            json_schema: EvalJsonSchemaSpec {
                name: sanitize_schema_name(&row.id),
                strict: true,
                schema,
            },
        })
    } else {
        None
    };
    let tools = if row.task_type == "tool_call" {
        row.tools.as_deref()
    } else {
        None
    };
    EvalPayloadRef {
        model: route,
        messages: &row.messages,
        temperature: 0,
        stream,
        response_format,
        tools,
    }
}

fn find_tool_parameters<'a>(tools: &'a [Value], name: &str) -> Option<&'a Map<String, Value>> {
    for tool in tools {
        let Some(func) = tool.get("function") else {
            continue;
        };
        if func.get("name").and_then(Value::as_str) == Some(name) {
            return func.get("parameters").and_then(Value::as_object);
        }
    }
    None
}

fn evaluate_json_extract_response(row: &EvalRow, msg: &Map<String, Value>) -> (bool, f64, bool) {
    let refusal_abstained = msg
        .get("refusal")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());

    let Some(content) = msg.get("content").and_then(Value::as_str) else {
        return (false, 0.0, refusal_abstained == row.should_abstain);
    };

    let Ok(parsed) = serde_json::from_str::<Value>(content.trim()) else {
        return (false, 0.0, refusal_abstained == row.should_abstain);
    };

    let schema_ok = match row.json_schema.as_ref().and_then(Value::as_object) {
        Some(schema) => validate_json_against_schema(&parsed, schema, 0).is_ok(),
        None => parsed.is_object(),
    };

    let json_abstained = parsed
        .get("abstain")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || parsed
            .get("missing_fields")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty());
    let model_abstained = refusal_abstained || json_abstained;
    let abstention_ok = model_abstained == row.should_abstain;

    let f1 = match &row.expected_json {
        Some(expected) => compute_field_f1(expected, &parsed),
        None => {
            if row.should_abstain && model_abstained {
                1.0
            } else {
                0.0
            }
        }
    };

    (schema_ok, f1, abstention_ok)
}

fn evaluate_tool_call_response(
    row: &EvalRow,
    msg: &Map<String, Value>,
) -> (bool, f64, bool, Option<bool>) {
    let tool_calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if row.should_abstain {
        let abstained = tool_calls.is_empty();
        let f1 = if abstained { 1.0 } else { 0.0 };
        return (abstained, f1, abstained, None);
    }

    let Some(first_tc) = tool_calls.first() else {
        return (false, 0.0, false, Some(false));
    };
    let Some(func) = first_tc.get("function") else {
        return (false, 0.0, true, Some(false));
    };
    let Some(fn_name) = func.get("name").and_then(Value::as_str) else {
        return (false, 0.0, true, Some(false));
    };

    let parsed_args = match func.get("arguments") {
        Some(Value::String(raw)) => match serde_json::from_str::<Value>(raw) {
            Ok(v) if v.is_object() => v,
            _ => return (false, 0.0, true, Some(false)),
        },
        Some(v @ Value::Object(_)) => v.clone(),
        _ => return (false, 0.0, true, Some(false)),
    };

    let schema_ok = match row.tools.as_deref() {
        Some(tools) => match find_tool_parameters(tools, fn_name) {
            Some(param_schema) => {
                validate_json_against_schema(&parsed_args, param_schema, 0).is_ok()
            }
            None => false,
        },
        None => false,
    };

    let (name_match, f1) = match &row.expected_tool_call {
        Some(expected) if expected.name == fn_name => {
            let exp_args = if expected.arguments.is_null() {
                json!({})
            } else {
                expected.arguments.clone()
            };
            (true, compute_field_f1(&exp_args, &parsed_args))
        }
        _ => (false, 0.0),
    };

    (schema_ok, f1, true, Some(name_match))
}

fn extract_provider_header(headers: &reqwest::header::HeaderMap) -> String {
    headers
        .get("x-gw-provider")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn extract_server_ttft_ms(headers: &reqwest::header::HeaderMap) -> Option<f64> {
    headers
        .get("x-gw-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

#[derive(Default)]
struct StreamToolCallAcc {
    id: Option<String>,
    kind: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct SseAccumulator {
    role: Option<String>,
    content: String,
    refusal: String,
    tool_calls: BTreeMap<usize, StreamToolCallAcc>,
    first_delta_ms: Option<f64>,
    saw_choice: bool,
    done: bool,
    event_name: Option<String>,
    frame_data: String,
    pending_single: Option<(usize, usize)>,
    has_data_line: bool,
    frame_bytes: usize,
}

impl SseAccumulator {
    #[inline]
    fn materialize_pending(&mut self, buf: &[u8]) {
        if let Some((start, end)) = self.pending_single.take()
            && let Ok(s) = std::str::from_utf8(&buf[start..end])
        {
            self.frame_data.clear();
            self.frame_data.push_str(s);
        }
    }
}

#[derive(Deserialize)]
struct SseFunctionBorrowed<'a> {
    #[serde(borrow, default)]
    name: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    arguments: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SseToolCallBorrowed<'a> {
    #[serde(default)]
    index: Option<u64>,
    #[serde(borrow, default)]
    id: Option<Cow<'a, str>>,
    #[serde(borrow, default, rename = "type")]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    function: Option<SseFunctionBorrowed<'a>>,
}

#[derive(Deserialize)]
struct SseDeltaBorrowed<'a> {
    #[serde(borrow, default)]
    role: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    content: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    refusal: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    tool_calls: Option<Vec<Option<SseToolCallBorrowed<'a>>>>,
}

#[derive(Deserialize)]
struct SseChoiceBorrowed<'a> {
    #[serde(borrow, default)]
    delta: Option<SseDeltaBorrowed<'a>>,
}

#[derive(Deserialize)]
struct SseChunkBorrowed<'a> {
    #[serde(default)]
    error: Option<IgnoredAny>,
    #[serde(borrow, default)]
    choices: Option<Vec<Option<SseChoiceBorrowed<'a>>>>,
}

#[derive(Default)]
struct SseByteCursor {
    buf: Vec<u8>,
    cursor: usize,
}

impl SseByteCursor {
    fn unconsumed_len(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    fn compact_if_needed(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if self.cursor >= self.buf.len() {
            self.buf.clear();
            self.cursor = 0;
        } else if self.cursor >= 4096 && self.cursor.saturating_mul(2) >= self.buf.len() {
            self.buf.copy_within(self.cursor.., 0);
            self.buf.truncate(self.buf.len() - self.cursor);
            self.cursor = 0;
        }
    }

    fn pop_line_range(&mut self, eof: bool) -> Option<(usize, usize)> {
        let slice = &self.buf[self.cursor..];
        if let Some(rel_pos) = memchr::memchr2(b'\n', b'\r', slice) {
            let start = self.cursor;
            let line_end = start + rel_pos;
            if slice[rel_pos] == b'\n' {
                self.cursor = line_end + 1;
                return Some((start, line_end));
            }
            // `slice[rel_pos] == b'\r'`: do not split `\r\n` if `\r` is the last byte before EOF.
            if rel_pos + 1 < slice.len() {
                let consume = if slice[rel_pos + 1] == b'\n' {
                    rel_pos + 2
                } else {
                    rel_pos + 1
                };
                self.cursor = start + consume;
                return Some((start, line_end));
            }
            if eof {
                self.cursor = line_end + 1;
                return Some((start, line_end));
            }
            return None;
        }

        if eof && self.cursor < self.buf.len() {
            let start = self.cursor;
            let end = self.buf.len();
            self.cursor = end;
            return Some((start, end));
        }
        None
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SseConsumeError {
    Transport(String),
    Protocol(String),
}

fn dispatch_sse_frame(
    acc: &mut SseAccumulator,
    buf: &[u8],
    started: Instant,
) -> std::result::Result<(), String> {
    let event_name = acc.event_name.take();
    let has_data = acc.has_data_line;
    let pending_single = acc.pending_single.take();
    acc.has_data_line = false;
    acc.frame_bytes = 0;

    if event_name
        .as_deref()
        .is_some_and(|name| name.eq_ignore_ascii_case("error"))
    {
        acc.frame_data.clear();
        return Err("SSE event: error".to_string());
    }

    if !has_data {
        acc.frame_data.clear();
        return Ok(());
    }

    let data = if let Some((start, end)) = pending_single {
        std::str::from_utf8(&buf[start..end])
            .map_err(|_| "invalid UTF-8 in SSE stream".to_string())?
            .trim()
    } else {
        acc.frame_data.trim()
    };
    if data.is_empty() {
        acc.frame_data.clear();
        return Ok(());
    }
    if data == "[DONE]" {
        acc.done = true;
        acc.frame_data.clear();
        return Ok(());
    }

    let event: SseChunkBorrowed<'_> =
        serde_json::from_str(data).map_err(|e| format!("invalid SSE JSON chunk: {e}"))?;
    if event.error.is_some() {
        acc.frame_data.clear();
        return Err("SSE payload contained error object".to_string());
    }
    let Some(choice) = event
        .choices
        .as_ref()
        .and_then(|c| c.first())
        .and_then(Option::as_ref)
    else {
        acc.frame_data.clear();
        return Ok(());
    };
    acc.saw_choice = true;

    let Some(delta) = choice.delta.as_ref() else {
        acc.frame_data.clear();
        return Ok(());
    };
    if let Some(r) = delta.role.as_deref()
        && !r.is_empty()
        && acc.role.is_none()
    {
        acc.role = Some(r.to_string());
    }

    let delta_content = delta.content.as_deref();
    let delta_refusal = delta.refusal.as_deref();
    let delta_tool_calls = delta.tool_calls.as_deref();

    let has_first_token = delta_content.is_some_and(|s| !s.is_empty())
        || delta_refusal.is_some_and(|s| !s.is_empty())
        || delta_tool_calls.is_some_and(|tcs| tcs.iter().any(Option::is_some));
    if has_first_token && acc.first_delta_ms.is_none() {
        acc.first_delta_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
    }

    if let Some(s) = delta_content {
        acc.content.push_str(s);
    }
    if let Some(s) = delta_refusal {
        acc.refusal.push_str(s);
    }
    if let Some(tcs) = delta_tool_calls {
        for raw_tc in tcs {
            let Some(tc) = raw_tc.as_ref() else {
                continue;
            };
            let idx_u64 = tc.index.unwrap_or(0);
            let idx = usize::try_from(idx_u64).unwrap_or(0);
            let entry = acc.tool_calls.entry(idx).or_default();
            if let Some(id) = tc.id.as_deref()
                && !id.is_empty()
            {
                entry.id = Some(id.to_string());
            }
            if let Some(kind) = tc.kind.as_deref()
                && !kind.is_empty()
            {
                entry.kind = Some(kind.to_string());
            }
            if let Some(func) = tc.function.as_ref() {
                if let Some(name) = func.name.as_deref() {
                    entry.name.push_str(name);
                }
                if let Some(args) = func.arguments.as_deref() {
                    entry.arguments.push_str(args);
                }
            }
        }
    }

    acc.frame_data.clear();
    Ok(())
}

fn process_sse_line_bytes(
    acc: &mut SseAccumulator,
    buf: &[u8],
    start: usize,
    end: usize,
    started: Instant,
) -> std::result::Result<(), String> {
    let line = std::str::from_utf8(&buf[start..end])
        .map_err(|_| "invalid UTF-8 in SSE stream".to_string())?;
    if line.is_empty() {
        return dispatch_sse_frame(acc, buf, started);
    }
    if line.starts_with(':') {
        return Ok(());
    }
    if let Some(raw_event) = line.strip_prefix("event:") {
        let trimmed = raw_event.trim();
        acc.frame_bytes = acc.frame_bytes.saturating_add(trimmed.len());
        if acc.frame_bytes > MAX_SSE_BUFFER_BYTES {
            return Err(format!("SSE event exceeded {MAX_SSE_BUFFER_BYTES} bytes"));
        }
        acc.event_name = Some(trimmed.to_string());
        return Ok(());
    }
    if let Some(raw_data) = line.strip_prefix("data:") {
        let data = raw_data.trim();
        if data == "[DONE]" {
            if acc.has_data_line {
                dispatch_sse_frame(acc, buf, started)?;
            }
            if acc
                .event_name
                .as_deref()
                .is_some_and(|name| name.eq_ignore_ascii_case("error"))
            {
                return Err("SSE event: error".to_string());
            }
            acc.event_name = None;
            acc.done = true;
            return Ok(());
        }
        acc.frame_bytes = acc.frame_bytes.saturating_add(data.len());
        if acc.frame_bytes > MAX_SSE_BUFFER_BYTES {
            return Err(format!("SSE frame exceeded {MAX_SSE_BUFFER_BYTES} bytes"));
        }
        if !acc.has_data_line && acc.pending_single.is_none() {
            let (data_start, data_end) = if data.is_empty() {
                (end, end)
            } else {
                let leading = raw_data.len() - raw_data.trim_start().len();
                let trailing = raw_data.len() - raw_data.trim_end().len();
                (start + 5 + leading, end - trailing)
            };
            acc.pending_single = Some((data_start, data_end));
            acc.has_data_line = true;
        } else {
            acc.materialize_pending(buf);
            if acc.has_data_line {
                acc.frame_data.push('\n');
            }
            acc.frame_data.push_str(data);
            acc.has_data_line = true;
        }
    }
    Ok(())
}

async fn consume_sse_response(
    mut resp: reqwest::Response,
    started: Instant,
) -> std::result::Result<(Map<String, Value>, Option<f64>), SseConsumeError> {
    let mut byte_cursor = SseByteCursor::default();
    let mut acc = SseAccumulator::default();

    while !acc.done {
        let maybe_chunk = resp.chunk().await.map_err(|err| {
            SseConsumeError::Transport(format!("SSE chunk read error: {:#}", err.without_url()))
        })?;
        let Some(chunk) = maybe_chunk else {
            break;
        };
        acc.materialize_pending(&byte_cursor.buf);
        byte_cursor.compact_if_needed();
        if byte_cursor.unconsumed_len().saturating_add(chunk.len()) > MAX_SSE_BUFFER_BYTES {
            return Err(SseConsumeError::Protocol(format!(
                "SSE buffer exceeded {MAX_SSE_BUFFER_BYTES} bytes"
            )));
        }
        byte_cursor.buf.extend_from_slice(&chunk);
        while let Some((start, end)) = byte_cursor.pop_line_range(false) {
            process_sse_line_bytes(&mut acc, &byte_cursor.buf, start, end, started)
                .map_err(SseConsumeError::Protocol)?;
            if acc.done {
                break;
            }
        }
    }

    if !acc.done {
        while let Some((start, end)) = byte_cursor.pop_line_range(true) {
            process_sse_line_bytes(&mut acc, &byte_cursor.buf, start, end, started)
                .map_err(SseConsumeError::Protocol)?;
            if acc.done {
                break;
            }
        }
        if !acc.done {
            dispatch_sse_frame(&mut acc, &byte_cursor.buf, started)
                .map_err(SseConsumeError::Protocol)?;
        }
    }

    if !acc.saw_choice || !acc.done {
        return Err(SseConsumeError::Protocol(
            "incomplete SSE stream (missing [DONE] or choices)".to_string(),
        ));
    }

    let mut msg = Map::new();
    msg.insert(
        "role".to_string(),
        Value::String(acc.role.unwrap_or_else(|| "assistant".to_string())),
    );
    msg.insert(
        "content".to_string(),
        if acc.content.is_empty() {
            Value::Null
        } else {
            Value::String(acc.content)
        },
    );
    if !acc.refusal.is_empty() {
        msg.insert("refusal".to_string(), Value::String(acc.refusal));
    }
    if !acc.tool_calls.is_empty() {
        let assembled_tcs: Vec<Value> = acc
            .tool_calls
            .into_values()
            .map(|tc| {
                json!({
                    "id": tc.id.unwrap_or_else(|| "call_stream".to_string()),
                    "type": tc.kind.unwrap_or_else(|| "function".to_string()),
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".to_string(), Value::Array(assembled_tcs));
    }

    Ok((msg, acc.first_delta_ms))
}

fn is_transient_eval_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 502 | 503 | 504)
}

fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())?;
    let secs = raw.trim().parse::<u64>().ok()?;
    Some(secs.min(MAX_RETRY_AFTER_SECS).saturating_mul(1000))
}

fn compute_retry_sleep_ms(attempt: u32, retry_after_ms: Option<u64>) -> u64 {
    let backoff_ms = 2000_u64.saturating_mul(u64::from(attempt + 1));
    backoff_ms
        .max(retry_after_ms.unwrap_or(0))
        .min(MAX_RETRY_SLEEP_MS)
}

async fn read_bounded_error_prefix(mut resp: reqwest::Response, max_bytes: usize) -> String {
    let mut buf = Vec::with_capacity(max_bytes.min(MAX_ERROR_PREFIX_BYTES));
    while buf.len() < max_bytes {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = max_bytes - buf.len();
                let take = chunk.len().min(remaining);
                buf.extend_from_slice(&chunk[..take]);
                if chunk.len() >= remaining {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf)
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string()
}

struct EvalAttemptResult {
    provider: Option<String>,
    ttft_ms: f64,
    msg: Option<Map<String, Value>>,
    retryable: bool,
    retry_after_ms: Option<u64>,
    failure_reason: Option<String>,
}

async fn fetch_eval_row_once(
    client: &Client,
    target: &str,
    api_key: &str,
    auth_header: Option<&HeaderValue>,
    payload: &EvalPayloadRef<'_>,
    stream: bool,
) -> EvalAttemptResult {
    let started = Instant::now();
    let req = client
        .post(target)
        .header(&HDR_X_GW_CACHE, VAL_CACHE_BYPASS.clone())
        .header(CACHE_CONTROL, VAL_CACHE_NO_STORE.clone())
        .json(payload);
    let req = if let Some(auth) = auth_header {
        req.header(AUTHORIZATION, auth.clone())
    } else {
        req.bearer_auth(api_key)
    };
    let resp = match req.send().await {
        Ok(r) => r,
        Err(err) => {
            let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
            return EvalAttemptResult {
                provider: None,
                ttft_ms: wall_ms,
                msg: None,
                retryable: true,
                retry_after_ms: None,
                failure_reason: Some(format!("request failed: {:#}", err.without_url())),
            };
        }
    };

    let status = resp.status();
    let provider = extract_provider_header(resp.headers());
    let server_ttft_ms = extract_server_ttft_ms(resp.headers());
    let retry_after_ms = if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        parse_retry_after_ms(resp.headers())
    } else {
        None
    };

    if !status.is_success() {
        let retryable = is_transient_eval_status(status);
        let prefix = read_bounded_error_prefix(resp, MAX_ERROR_PREFIX_BYTES).await;
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let reason = if prefix.is_empty() {
            format!("HTTP {}", status.as_u16())
        } else {
            format!("HTTP {}: {}", status.as_u16(), prefix)
        };
        return EvalAttemptResult {
            provider: Some(provider),
            ttft_ms: server_ttft_ms.unwrap_or(wall_ms),
            msg: None,
            retryable,
            retry_after_ms,
            failure_reason: Some(reason),
        };
    }

    if stream {
        let sse_res = consume_sse_response(resp, started).await;
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        return match sse_res {
            Ok((msg, first_delta_ms)) => {
                let ttft_ms = first_delta_ms.unwrap_or_else(|| server_ttft_ms.unwrap_or(wall_ms));
                EvalAttemptResult {
                    provider: Some(provider),
                    ttft_ms,
                    msg: Some(msg),
                    retryable: false,
                    retry_after_ms: None,
                    failure_reason: None,
                }
            }
            Err(SseConsumeError::Transport(reason)) => EvalAttemptResult {
                provider: Some(provider),
                ttft_ms: server_ttft_ms.unwrap_or(wall_ms),
                msg: None,
                retryable: true,
                retry_after_ms: None,
                failure_reason: Some(reason),
            },
            Err(SseConsumeError::Protocol(reason)) => EvalAttemptResult {
                provider: Some(provider),
                ttft_ms: server_ttft_ms.unwrap_or(wall_ms),
                msg: None,
                retryable: false,
                retry_after_ms: None,
                failure_reason: Some(reason),
            },
        };
    }

    let body = match resp.bytes().await {
        Ok(b) => b,
        Err(err) => {
            let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
            return EvalAttemptResult {
                provider: Some(provider),
                ttft_ms: server_ttft_ms.unwrap_or(wall_ms),
                msg: None,
                retryable: true,
                retry_after_ms: None,
                failure_reason: Some(format!("response body read error: {:#}", err.without_url())),
            };
        }
    };
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = server_ttft_ms.unwrap_or(wall_ms);

    let parsed_resp = match serde_json::from_slice::<Value>(&body) {
        Ok(v) => v,
        Err(err) => {
            return EvalAttemptResult {
                provider: Some(provider),
                ttft_ms,
                msg: None,
                retryable: false,
                retry_after_ms: None,
                failure_reason: Some(format!("invalid JSON response: {err}")),
            };
        }
    };
    let msg = parsed_resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object)
        .cloned();
    let failure_reason = if msg.is_none() {
        Some("response missing choices[0].message".to_string())
    } else {
        None
    };
    EvalAttemptResult {
        provider: Some(provider),
        ttft_ms,
        msg,
        retryable: false,
        retry_after_ms: None,
        failure_reason,
    }
}

type RowEvalOutcome = (Option<String>, f64, f64, Option<Map<String, Value>>, usize);

#[allow(clippy::too_many_arguments)]
async fn fetch_eval_row_with_retries(
    client: &Client,
    target: &str,
    api_key: &str,
    auth_header: Option<&HeaderValue>,
    row_id: &str,
    payload: &EvalPayloadRef<'_>,
    stream: bool,
    max_retries: u32,
) -> RowEvalOutcome {
    let row_started = Instant::now();
    let mut attempt = 0u32;
    loop {
        let res = fetch_eval_row_once(client, target, api_key, auth_header, payload, stream).await;
        if let Some(reason) = res.failure_reason.as_deref() {
            let scrubbed_reason = scrub_error_text(reason, &[api_key]).replace(['\r', '\n'], " ");
            let scrubbed_row_id = scrub_error_text(row_id, &[api_key]).replace(['\r', '\n'], " ");
            if res.retryable && attempt < max_retries {
                let sleep_ms = compute_retry_sleep_ms(attempt, res.retry_after_ms);
                eprintln!(
                    "eval warning: row='{scrubbed_row_id}' attempt={} failed ({scrubbed_reason}); retrying in {sleep_ms}ms ({}/{})",
                    attempt + 1,
                    attempt + 1,
                    max_retries
                );
                tokio::time::sleep(std::time::Duration::from_millis(sleep_ms)).await;
                attempt += 1;
                continue;
            }
            eprintln!(
                "eval warning: row='{scrubbed_row_id}' attempt={} failed ({scrubbed_reason}); not retrying",
                attempt + 1
            );
        }
        let total_wall_ms = row_started.elapsed().as_secs_f64() * 1000.0;
        return (
            res.provider,
            total_wall_ms,
            res.ttft_ms,
            res.msg,
            attempt as usize,
        );
    }
}

/// Executes `gw-cli eval`, measuring schema pass rate, Field F1, abstention accuracy,
/// and P50/P95 latency against optional `baseline.json` regression gates.
pub async fn run_eval(cfg: &EvalConfig) -> Result<CommandOutcome> {
    if cfg.limit == Some(0) {
        bail!("--limit must be >= 1");
    }
    if cfg.delay_ms > 60_000 {
        bail!("--delay-ms must be between 0 and 60000");
    }
    if cfg.max_retries > 5 {
        bail!("--max-retries must be between 0 and 5");
    }
    if !(1..=32).contains(&cfg.concurrency) {
        bail!("--concurrency must be between 1 and 32");
    }
    if cfg.concurrency > 1 && cfg.delay_ms > 0 {
        bail!("--concurrency > 1 cannot be combined with --delay-ms > 0");
    }
    if !cfg.min_schema_pass.is_finite() || !(0.0..=1.0).contains(&cfg.min_schema_pass) {
        bail!("--min-schema-pass must be a finite number between 0.0 and 1.0");
    }
    if !cfg.max_p95_multiplier.is_finite() || cfg.max_p95_multiplier <= 0.0 {
        bail!("--max-p95-multiplier must be a finite number > 0.0");
    }
    if let Some(cap) = cfg.max_p95_ms
        && (!cap.is_finite() || !(1.0..=60_000.0).contains(&cap))
    {
        bail!("--max-p95-ms must be a finite number between 1.0 and 60000.0");
    }
    if !cfg.min_f1_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.min_f1_ratio) {
        bail!("--min-f1-ratio must be a finite number between 0.0 and 1.0");
    }
    let expected_provider = match cfg.require_provider.as_deref() {
        Some(raw) => {
            let norm = raw.trim().to_lowercase();
            if norm.is_empty() {
                bail!("--require-provider must not be empty or whitespace-only");
            }
            Some(norm)
        }
        None => None,
    };

    let raw = std::fs::read_to_string(&cfg.dataset)
        .with_context(|| format!("failed to read dataset {}", cfg.dataset.display()))?;

    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: EvalRow = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid eval JSONL row on line {} in {}",
                idx + 1,
                cfg.dataset.display()
            )
        })?;
        rows.push(row);
        if let Some(limit) = cfg.limit
            && rows.len() >= limit
        {
            break;
        }
    }

    if rows.is_empty() {
        bail!("eval dataset {} contained zero rows", cfg.dataset.display());
    }

    let baseline = match &cfg.baseline {
        Some(path) => Some(read_baseline_file(path)?),
        None => None,
    };

    let client = build_http_client_with_pool(32.max(cfg.concurrency))?;
    let target = join_url(&cfg.url, "/v1/chat/completions");
    let auth_header = HeaderValue::from_str(&format!("Bearer {}", cfg.api_key)).ok();

    let mut row_outcomes: Vec<Option<RowEvalOutcome>> = (0..rows.len()).map(|_| None).collect();

    if cfg.concurrency == 1 {
        for (idx, row) in rows.iter().enumerate() {
            if idx > 0 && cfg.delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(cfg.delay_ms)).await;
            }
            let payload = build_eval_payload_ref(row, &cfg.route, cfg.stream);
            let res = fetch_eval_row_with_retries(
                &client,
                &target,
                &cfg.api_key,
                auth_header.as_ref(),
                &row.id,
                &payload,
                cfg.stream,
                cfg.max_retries,
            )
            .await;
            row_outcomes[idx] = Some(res);
        }
    } else {
        let rows_arc = Arc::new(rows);
        let target_arc: Arc<str> = Arc::from(target.as_str());
        let api_key_arc: Arc<str> = Arc::from(cfg.api_key.as_str());
        let route_arc: Arc<str> = Arc::from(cfg.route.as_str());
        let sem = Arc::new(Semaphore::new(cfg.concurrency));
        let mut set = JoinSet::new();

        for idx in 0..rows_arc.len() {
            let permit = Arc::clone(&sem)
                .acquire_owned()
                .await
                .context("eval concurrency semaphore closed")?;
            let client = client.clone();
            let rows_ref = Arc::clone(&rows_arc);
            let target_ref = Arc::clone(&target_arc);
            let api_key_ref = Arc::clone(&api_key_arc);
            let auth_header_ref = auth_header.clone();
            let route_ref = Arc::clone(&route_arc);
            let stream = cfg.stream;
            let max_retries = cfg.max_retries;

            set.spawn(async move {
                let _permit = permit;
                let row = &rows_ref[idx];
                let payload = build_eval_payload_ref(row, &route_ref, stream);
                let res = fetch_eval_row_with_retries(
                    &client,
                    &target_ref,
                    &api_key_ref,
                    auth_header_ref.as_ref(),
                    &row.id,
                    &payload,
                    stream,
                    max_retries,
                )
                .await;
                (idx, res)
            });
        }

        while let Some(joined) = set.join_next().await {
            let (idx, res) = joined.context("eval worker task panicked")?;
            row_outcomes[idx] = Some(res);
        }
        // Recover `rows` without cloning since all JoinSet tasks have finished.
        rows = Arc::try_unwrap(rows_arc).unwrap_or_else(|arc| (*arc).clone());
    }

    let mut ttft_latencies_ms = Vec::with_capacity(rows.len());
    let mut wall_latencies_ms = Vec::with_capacity(rows.len());
    let mut provider_counts = BTreeMap::<String, usize>::new();
    let mut provider_mismatches = 0usize;
    let mut schema_passes = 0usize;
    let mut f1_sum = 0.0f64;
    let mut abstention_corrects = 0usize;
    let mut tool_total = 0usize;
    let mut tool_matches = 0usize;
    let mut retries = 0usize;
    let mut errors = 0usize;

    for (idx, row) in rows.iter().enumerate() {
        let (maybe_provider, wall_ms, ttft_ms, maybe_msg, row_retries) =
            row_outcomes[idx].take().expect("all eval rows completed");
        retries += row_retries;

        wall_latencies_ms.push(wall_ms);
        ttft_latencies_ms.push(ttft_ms);

        match maybe_provider {
            Some(provider) => {
                *provider_counts.entry(provider.clone()).or_insert(0) += 1;
                if let Some(ref expected) = expected_provider
                    && &provider != expected
                {
                    provider_mismatches += 1;
                }
            }
            None => {
                *provider_counts.entry("unknown".to_string()).or_insert(0) += 1;
                if expected_provider.is_some() {
                    provider_mismatches += 1;
                }
            }
        }

        let Some(ref msg) = maybe_msg else {
            errors += 1;
            if row.task_type == "tool_call" && !row.should_abstain {
                tool_total += 1;
            }
            continue;
        };

        if row.task_type == "tool_call" {
            let (schema_ok, f1, abstention_ok, maybe_tool_match) =
                evaluate_tool_call_response(row, msg);
            if schema_ok {
                schema_passes += 1;
            }
            if abstention_ok {
                abstention_corrects += 1;
            }
            if let Some(tm) = maybe_tool_match {
                tool_total += 1;
                if tm {
                    tool_matches += 1;
                }
            }
            f1_sum += f1;
        } else {
            let (schema_ok, f1, abstention_ok) = evaluate_json_extract_response(row, msg);
            if schema_ok {
                schema_passes += 1;
            }
            if abstention_ok {
                abstention_corrects += 1;
            }
            f1_sum += f1;
        }
    }

    ttft_latencies_ms.sort_by(f64::total_cmp);
    wall_latencies_ms.sort_by(f64::total_cmp);
    let n = rows.len() as f64;
    let schema_pass_rate = schema_passes as f64 / n;
    let field_f1 = f1_sum / n;
    let abstention_accuracy = abstention_corrects as f64 / n;
    let tool_accuracy = if tool_total == 0 {
        1.0
    } else {
        tool_matches as f64 / tool_total as f64
    };
    let p50_ttft_ms = (percentile(&ttft_latencies_ms, 0.50) * 100.0).round() / 100.0;
    let p95_ttft_ms = (percentile(&ttft_latencies_ms, 0.95) * 100.0).round() / 100.0;
    let p50_wall_ms = (percentile(&wall_latencies_ms, 0.50) * 100.0).round() / 100.0;
    let p95_wall_ms = (percentile(&wall_latencies_ms, 0.95) * 100.0).round() / 100.0;

    // All float gate comparisons use `GATE_FLOAT_EPSILON` (1e-12) consistently to avoid
    // IEEE-754 representation artifacts while matching `worker/src/admin-flywheel.ts`.
    let mut failures = Vec::new();
    if errors > 0 {
        failures.push(format!("errors ({errors}) > 0"));
    }
    if provider_mismatches > 0
        && let Some(ref expected_norm) = expected_provider
    {
        failures.push(format!(
            "{provider_mismatches} responses did not match --require-provider '{expected_norm}'"
        ));
    }
    if schema_pass_rate + GATE_FLOAT_EPSILON < cfg.min_schema_pass {
        failures.push(format!(
            "schema_pass_rate ({schema_pass_rate:.6}) < min_schema_pass ({:.6})",
            cfg.min_schema_pass
        ));
    }
    if abstention_accuracy + GATE_FLOAT_EPSILON < PROMOTION_MIN_ABSTENTION_ACCURACY {
        failures.push(format!(
            "abstention_accuracy ({abstention_accuracy:.6}) < {PROMOTION_MIN_ABSTENTION_ACCURACY:.6}"
        ));
    }
    let max_p95 = if let Some(cap) = cfg.max_p95_ms {
        cap * cfg.max_p95_multiplier
    } else if let Some(ref base) = baseline {
        let scaled = base.p95_ttft_ms * cfg.max_p95_multiplier;
        if cfg.max_p95_multiplier <= 1.0 {
            scaled.min(PROMOTION_MAX_P95_TTFT_MS)
        } else {
            scaled
        }
    } else {
        PROMOTION_MAX_P95_TTFT_MS * cfg.max_p95_multiplier
    };
    if p95_ttft_ms > max_p95 + GATE_FLOAT_EPSILON {
        failures.push(format!(
            "p95_ttft_ms ({p95_ttft_ms:.2}) > max ({max_p95:.2})"
        ));
    }
    if let Some(ref base) = baseline {
        let min_f1 = base.teacher_field_f1 * cfg.min_f1_ratio;
        if field_f1 + GATE_FLOAT_EPSILON < min_f1 {
            failures.push(format!(
                "field_f1 ({field_f1:.6}) < min_f1_ratio * teacher_field_f1 ({min_f1:.6})"
            ));
        }
    }

    let passed = failures.is_empty();
    let summary = EvalSummary {
        dataset: cfg.dataset.display().to_string(),
        route: cfg.route.clone(),
        stream: cfg.stream,
        sample_count: rows.len(),
        schema_pass_rate: (schema_pass_rate * 10000.0).round() / 10000.0,
        field_f1: (field_f1 * 10000.0).round() / 10000.0,
        tool_accuracy: (tool_accuracy * 10000.0).round() / 10000.0,
        abstention_accuracy: (abstention_accuracy * 10000.0).round() / 10000.0,
        p50_ttft_ms,
        p95_ttft_ms,
        p50_wall_ms,
        p95_wall_ms,
        provider_counts,
        provider_mismatches,
        retries,
        errors,
        passed,
        failures: failures.clone(),
    };

    let raw_summary = serde_json::to_string_pretty(&summary)?;
    let summary_json = scrub_pii_cow(&raw_summary).into_owned();
    if let Some(out_path) = &cfg.out_metrics {
        ensure_parent_dir(out_path)?;
        std::fs::write(out_path, format!("{summary_json}\n"))
            .with_context(|| format!("failed to write metrics {}", out_path.display()))?;
    }

    let stderr = if passed {
        String::new()
    } else {
        scrub_pii_cow(&format!("eval gate failed: {}", failures.join("; "))).into_owned()
    };

    Ok(CommandOutcome {
        success: passed,
        stdout: summary_json,
        stderr,
    })
}

/// Registers a candidate student model version via `POST /admin/models`.
pub async fn run_model_register(cfg: &ModelRegisterConfig) -> Result<CommandOutcome> {
    let client = build_http_client()?;
    let target = join_url(&cfg.url, "/admin/models");

    let mut payload = json!({
        "id": cfg.id,
        "base_model": cfg.base_model,
        "method": cfg.method,
        "quantization": cfg.quantization,
        "serving_target": cfg.serving_target,
        "artifact_uri": cfg.artifact_uri,
        "artifact_sha256": cfg.artifact_sha256,
        "eval_dataset_sha256": cfg.eval_dataset_sha256,
        "schema_pass_rate": cfg.schema_pass_rate,
        "field_f1": cfg.field_f1,
        "abstention_accuracy": cfg.abstention_accuracy,
        "p95_ttft_ms": cfg.p95_ttft_ms,
    });
    if let Some(tf1) = cfg.teacher_field_f1 {
        payload
            .as_object_mut()
            .expect("object")
            .insert("teacher_field_f1".to_string(), json!(tf1));
    }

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
        .context("failed to read /admin/models response body")?;
    Ok(format_response_outcome(
        "model register",
        status,
        &body,
        true,
    ))
}

/// Promotes or transitions a registered model version via `PATCH /admin/models/:id`.
pub async fn run_model_promote(cfg: &ModelPromoteConfig) -> Result<CommandOutcome> {
    let resolved_teacher_f1 = match (cfg.teacher_field_f1, &cfg.baseline) {
        (Some(v), _) => Some(v),
        (None, Some(path)) => Some(read_baseline_file(path)?.teacher_field_f1),
        (None, None) => None,
    };

    let model_id = validate_path_segment("model id", &cfg.id)?;
    let client = build_http_client()?;
    let target = join_url(&cfg.url, &format!("/admin/models/{model_id}"));

    let mut payload = json!({
        "status": cfg.target.as_str(),
    });
    if let Some(tf1) = resolved_teacher_f1 {
        payload
            .as_object_mut()
            .expect("object")
            .insert("teacher_field_f1".to_string(), json!(tf1));
    }

    let safe_target = sanitize_url_for_error(&target);
    let resp = client
        .patch(&target)
        .bearer_auth(&cfg.admin_token)
        .json(&payload)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("PATCH {safe_target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(reqwest::Error::without_url)
        .context("failed to read /admin/models/:id response body")?;
    Ok(format_response_outcome(
        "model promote",
        status,
        &body,
        true,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_path_segment_rejects_traversal_percent_and_delimiters() {
        for bad in [
            "", "   ", ".", "..", "mv%2f1", "a/b", "a\\b", "a?b=1", "a#frag", "a b", "a\nb",
        ] {
            assert!(
                validate_path_segment("model id", bad).is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        assert_eq!(
            validate_path_segment("model id", " mv_qwen3.5_4b-v1 ").unwrap(),
            "mv_qwen3.5_4b-v1"
        );
    }

    #[test]
    fn sanitize_url_for_error_strips_userinfo_query_and_fragment() {
        assert_eq!(
            sanitize_url_for_error(
                "https://alice:secret123@gw.example.com:8443/admin/keys?token=abc#frag"
            ),
            "https://gw.example.com:8443/admin/keys"
        );
        assert_eq!(
            sanitize_url_for_error("http://user@127.0.0.1:8787/health?x=1"),
            "http://127.0.0.1:8787/health"
        );
        // Malformed URL fallback also strips userinfo, query, and fragment
        assert_eq!(
            sanitize_url_for_error("http://user:pass@[bad/path?tok=1#f"),
            "http://[bad/path"
        );
    }

    #[test]
    fn read_baseline_file_validates_bounds() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gw_eval_baseline_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();

        let valid_path = dir.join("valid.json");
        std::fs::write(
            &valid_path,
            r#"{"teacher_field_f1": 0.92, "p95_ttft_ms": 420.5}"#,
        )
        .unwrap();
        let parsed = read_baseline_file(&valid_path).expect("valid baseline");
        assert_eq!(parsed.teacher_field_f1, 0.92);
        assert_eq!(parsed.p95_ttft_ms, 420.5);

        for (idx, payload) in [
            r#"{"teacher_field_f1": 0.9, "p95_ttft_ms": 0.0}"#,
            r#"{"teacher_field_f1": 0.9, "p95_ttft_ms": -10.0}"#,
            r#"{"teacher_field_f1": 0.0, "p95_ttft_ms": 100.0}"#,
            r#"{"teacher_field_f1": -0.2, "p95_ttft_ms": 100.0}"#,
            r#"{"teacher_field_f1": 1.05, "p95_ttft_ms": 100.0}"#,
        ]
        .into_iter()
        .enumerate()
        {
            let bad_path = dir.join(format!("bad_{idx}.json"));
            std::fs::write(&bad_path, payload).unwrap();
            assert!(
                read_baseline_file(&bad_path).is_err(),
                "expected '{payload}' to fail validation"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pop_sse_line_preserves_split_crlf_and_handles_lone_cr() {
        let mut cursor = SseByteCursor {
            buf: b"data: one\r".to_vec(),
            cursor: 0,
        };
        // Trailing `\r` before EOF must wait in case `\n` arrives in the next chunk.
        assert_eq!(cursor.pop_line_range(false), None);
        cursor.buf.extend_from_slice(b"\ndata: two\r\r");
        let r1 = cursor.pop_line_range(false).unwrap();
        assert_eq!(&cursor.buf[r1.0..r1.1], b"data: one");
        let r2 = cursor.pop_line_range(false).unwrap();
        assert_eq!(&cursor.buf[r2.0..r2.1], b"data: two");
        assert_eq!(cursor.pop_line_range(false), None);
        let r3 = cursor.pop_line_range(true).unwrap();
        assert_eq!(&cursor.buf[r3.0..r3.1], b"");
        assert_eq!(cursor.unconsumed_len(), 0);
    }

    #[tokio::test]
    async fn consume_sse_response_enforces_max_buffer_and_reassembles_multi_tool_calls() {
        use tokio::io::AsyncWriteExt;

        // 1. Oversized incomplete SSE event fails cleanly without unbounded buffering.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 512];
            let _ = tokio::io::AsyncReadExt::read(&mut socket, &mut req_buf).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            let payload = vec![b'a'; MAX_SSE_BUFFER_BYTES + 128];
            let _ = socket.write_all(b"data: ").await;
            let _ = socket.write_all(&payload).await;
        });

        let client = build_http_client().unwrap();
        let resp = client.get(format!("http://{addr}")).send().await.unwrap();
        let err = consume_sse_response(resp, Instant::now())
            .await
            .unwrap_err();
        assert!(matches!(err, SseConsumeError::Protocol(_)));

        // 2. `tool_calls: [null]` is ignored and `index: 0, 1` with `null` fields reassemble cleanly.
        let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener2.accept().await.unwrap();
            let mut req_buf = [0u8; 512];
            let _ = tokio::io::AsyncReadExt::read(&mut socket, &mut req_buf).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            socket
                .write_all(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[null]}}]}\n\n")
                .await
                .unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            socket
                .write_all(
                    concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"second_fn\",\"arguments\":null}},{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"name\":\"first_fn\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"name\":null,\"arguments\":\"1}\"}},{\"index\":1,\"id\":null,\"type\":null,\"function\":{\"name\":null,\"arguments\":\"{\\\"b\\\":2}\"}}]}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        });

        let resp2 = client.get(format!("http://{addr2}")).send().await.unwrap();
        let (msg, first_delta_ms) = consume_sse_response(resp2, Instant::now())
            .await
            .expect("multi tool call SSE succeeds");
        assert!(
            first_delta_ms.is_some_and(|ms| ms >= 20.0),
            "tool_calls: [null] must not trigger first_delta_ms early: {first_delta_ms:?}"
        );
        let tcs = msg["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["id"], "call_stream");
        assert_eq!(tcs[0]["function"]["name"], "first_fn");
        assert_eq!(tcs[0]["function"]["arguments"], "{\"a\":1}");
        assert_eq!(tcs[1]["id"], "call_1");
        assert_eq!(tcs[1]["function"]["name"], "second_fn");
        assert_eq!(tcs[1]["function"]["arguments"], "{\"b\":2}");
    }

    #[test]
    fn retry_after_parsing_and_sleep_bounds() {
        use reqwest::header::{HeaderMap, HeaderValue, RETRY_AFTER};

        let mut headers = HeaderMap::new();
        assert_eq!(parse_retry_after_ms(&headers), None);

        headers.insert(RETRY_AFTER, HeaderValue::from_static("0"));
        assert_eq!(parse_retry_after_ms(&headers), Some(0));
        assert_eq!(compute_retry_sleep_ms(0, Some(0)), 2_000);

        headers.insert(RETRY_AFTER, HeaderValue::from_static(" 4 "));
        assert_eq!(parse_retry_after_ms(&headers), Some(4_000));
        assert_eq!(compute_retry_sleep_ms(0, Some(4_000)), 4_000);
        assert_eq!(compute_retry_sleep_ms(2, Some(4_000)), 6_000);

        headers.insert(RETRY_AFTER, HeaderValue::from_static("120"));
        assert_eq!(parse_retry_after_ms(&headers), Some(65_000));
        assert_eq!(compute_retry_sleep_ms(0, Some(120_000)), 65_000);

        headers.insert(RETRY_AFTER, HeaderValue::from_static("-3"));
        assert_eq!(parse_retry_after_ms(&headers), None);

        headers.insert(
            RETRY_AFTER,
            HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(parse_retry_after_ms(&headers), None);
    }

    #[test]
    fn sse_byte_cursor_compacts_after_large_reads_without_losing_remainder() {
        let mut cursor = SseByteCursor::default();
        let pad = "x".repeat(5000);
        cursor
            .buf
            .extend_from_slice(format!("data: {pad}\n\ndata: tail").as_bytes());
        let r1 = cursor.pop_line_range(false).unwrap();
        assert_eq!(&cursor.buf[r1.0..r1.1], format!("data: {pad}").as_bytes());
        let r2 = cursor.pop_line_range(false).unwrap();
        assert_eq!(&cursor.buf[r2.0..r2.1], b"");
        assert!(cursor.cursor >= 4096);
        cursor.compact_if_needed();
        assert_eq!(cursor.cursor, 0);
        assert_eq!(&cursor.buf, b"data: tail");
        let r3 = cursor.pop_line_range(true).unwrap();
        assert_eq!(&cursor.buf[r3.0..r3.1], b"data: tail");
        assert_eq!(cursor.unconsumed_len(), 0);
    }
}
