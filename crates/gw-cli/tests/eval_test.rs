use std::collections::{HashMap, HashSet};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::extract::{Path, Query};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Redirect};
use axum::routing::{get, patch, post};
use clap::Parser;
use gw_cli::control::{Cli, Commands, execute_command};
use gw_cli::eval::{
    EvalConfig, FlywheelExportConfig, FlywheelScoreConfig, ModelPromoteConfig, ModelRegisterConfig,
    ModelTargetStatus, run_eval, run_flywheel_export, run_flywheel_score, run_model_promote,
    run_model_register, validate_json_against_schema,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use unicode_normalization::UnicodeNormalization;

fn temp_path(label: &str, ext: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "gw_cli_eval_{label}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn normalize_user_prompt(messages: &[Value]) -> String {
    let joined: String = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(|m| m.get("content").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join(" ");
    let nfc: String = joined.nfc().collect::<String>().to_lowercase();
    let cleaned: String = nfc
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn frozen_eval_corpus_has_expected_counts_zero_overlap_and_valid_schemas() {
    let root = repo_root();
    let dev_raw =
        std::fs::read_to_string(root.join("eval/dev.jsonl")).expect("read eval/dev.jsonl");
    let held_raw = std::fs::read_to_string(root.join("eval/held_out.jsonl"))
        .expect("read eval/held_out.jsonl");
    let baseline_raw =
        std::fs::read_to_string(root.join("eval/baseline.json")).expect("read eval/baseline.json");

    let baseline: Value = serde_json::from_str(&baseline_raw).expect("parse baseline.json");
    assert_eq!(baseline["dataset"], "eval/dev.jsonl");
    assert_eq!(baseline["sample_count"], 64);
    assert_eq!(baseline["schema_pass_rate"], 0.96);
    assert_eq!(baseline["teacher_field_f1"], 0.90);
    assert_eq!(baseline["abstention_accuracy"], 0.95);
    assert_eq!(baseline["p95_ttft_ms"], 1200);

    let mut dev_prompts = HashSet::new();
    let mut dev_abstain = 0usize;
    let mut dev_count = 0usize;
    for line in dev_raw.lines().filter(|l| !l.trim().is_empty()) {
        dev_count += 1;
        let row: Value = serde_json::from_str(line).expect("valid dev JSONL row");
        assert!(row["id"].is_string());
        let tt = row["task_type"].as_str().expect("task_type");
        assert!(tt == "json_extract" || tt == "tool_call");
        let msgs = row["messages"].as_array().expect("messages array");
        assert!(dev_prompts.insert(normalize_user_prompt(msgs)));
        if row["should_abstain"] == true {
            dev_abstain += 1;
        }
        if tt == "json_extract" {
            let schema = row["json_schema"].as_object().expect("json_schema object");
            let expected = &row["expected_json"];
            validate_json_against_schema(expected, schema, 0)
                .expect("expected_json matches schema");
        } else if row["should_abstain"] == false {
            let tc = row["expected_tool_call"]
                .as_object()
                .expect("expected_tool_call");
            let fn_name = tc["name"].as_str().expect("tool name");
            let tools = row["tools"].as_array().expect("tools array");
            let params = tools
                .iter()
                .find(|t| t["function"]["name"].as_str() == Some(fn_name))
                .and_then(|t| t["function"]["parameters"].as_object())
                .expect("matching tool parameters");
            validate_json_against_schema(&tc["arguments"], params, 0)
                .expect("expected_tool_call arguments match tool schema");
        }
    }
    assert_eq!(dev_count, 64);
    assert!(dev_abstain >= 8);

    let mut held_prompts = HashSet::new();
    let mut held_abstain = 0usize;
    let mut held_count = 0usize;
    for line in held_raw.lines().filter(|l| !l.trim().is_empty()) {
        held_count += 1;
        let row: Value = serde_json::from_str(line).expect("valid held_out JSONL row");
        let tt = row["task_type"].as_str().expect("task_type");
        assert!(tt == "json_extract" || tt == "tool_call");
        let msgs = row["messages"].as_array().expect("messages array");
        let norm = normalize_user_prompt(msgs);
        assert!(
            !dev_prompts.contains(&norm),
            "overlap with dev.jsonl: {norm}"
        );
        assert!(held_prompts.insert(norm));
        if row["should_abstain"] == true {
            held_abstain += 1;
        }
        if tt == "json_extract" {
            let schema = row["json_schema"].as_object().expect("json_schema object");
            validate_json_against_schema(&row["expected_json"], schema, 0)
                .expect("held_out expected_json matches schema");
        } else if row["should_abstain"] == false {
            let tc = row["expected_tool_call"]
                .as_object()
                .expect("expected_tool_call");
            let fn_name = tc["name"].as_str().expect("tool name");
            let tools = row["tools"].as_array().expect("tools array");
            let params = tools
                .iter()
                .find(|t| t["function"]["name"].as_str() == Some(fn_name))
                .and_then(|t| t["function"]["parameters"].as_object())
                .expect("matching tool parameters");
            validate_json_against_schema(&tc["arguments"], params, 0)
                .expect("held_out expected_tool_call arguments match schema");
        }
    }
    assert_eq!(held_count, 44);
    assert!(held_abstain >= 6);
}

#[tokio::test]
async fn flywheel_export_applies_double_layer_scrub_pii_and_writes_clean_jsonl() {
    let seen_query = Arc::new(Mutex::new(HashMap::<String, String>::new()));
    let query_clone = Arc::clone(&seen_query);

    let app = Router::new().route(
        "/admin/flywheel/export",
        get(
            move |headers: HeaderMap, Query(params): Query<HashMap<String, String>>| {
                let q_store = Arc::clone(&query_clone);
                async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != "Bearer adm_secret_export" {
                        return (StatusCode::UNAUTHORIZED, "bad token").into_response();
                    }
                    *q_store.lock().unwrap() = params;
                    let row1 = json!({
                        "id": "flw_1",
                        "request_id": "req_1",
                        "tenant_id": "ten_default",
                        "task_type": "json_extract",
                        "prompt_slug": "invoice",
                        "teacher_provider": "gemini",
                        "teacher_model": "gemini-3.5-flash-lite",
                        "input_redacted_json": "[{\"role\":\"user\",\"content\":\"Khách Nguyễn Văn An SĐT 0912345678 email an@example.com CCCD 079201001234\"}]",
                        "output_json": "{\"name\":\"Nguyễn Văn An\",\"token\":\"gw_live_leak_1234567890\"}",
                        "schema_valid": 1,
                        "judge_score": 0.92,
                        "split": "train",
                        "created_at": 1700000000
                    });
                    let row2 = json!({
                        "id": "flw_2",
                        "request_id": "req_2",
                        "tenant_id": "ten_default",
                        "task_type": "tool_call",
                        "prompt_slug": null,
                        "teacher_provider": "groq",
                        "teacher_model": "qwen3.8",
                        "input_redacted_json": "[{\"role\":\"user\",\"content\":\"Bearer top_secret_tok_98765\"}]",
                        "output_json": "{\"name\":\"lookup\",\"arguments\":{\"city\":\"Đà Nẵng\"}}",
                        "schema_valid": 1,
                        "judge_score": null,
                        "split": "unassigned",
                        "created_at": 1700000001
                    });
                    let ndjson = format!("{row1}\n{row2}\n");
                    (
                        StatusCode::OK,
                        [("content-type", "application/x-ndjson")],
                        ndjson,
                    )
                        .into_response()
                }
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let out_path = temp_path("flywheel_export", "jsonl");
    let outcome = run_flywheel_export(&FlywheelExportConfig {
        out: out_path.clone(),
        url: format!("http://{addr}"),
        admin_token: "adm_secret_export".to_string(),
        min_score: 0.85,
        allow_unscored: true,
        task_type: Some("json_extract".to_string()),
        split: Some("train".to_string()),
        limit: 120,
    })
    .await
    .expect("run_flywheel_export");

    assert!(outcome.success, "export failed: {}", outcome.stderr);
    let summary: Value = serde_json::from_str(&outcome.stdout).unwrap();
    assert_eq!(summary["exported"], 2);

    let q = seen_query.lock().unwrap().clone();
    assert_eq!(q.get("min_score").map(String::as_str), Some("0.85"));
    assert_eq!(q.get("allow_unscored").map(String::as_str), Some("true"));
    assert_eq!(q.get("limit").map(String::as_str), Some("120"));
    assert_eq!(q.get("task_type").map(String::as_str), Some("json_extract"));
    assert_eq!(q.get("split").map(String::as_str), Some("train"));

    let exported = std::fs::read_to_string(&out_path).unwrap();
    assert!(!exported.contains("0912345678"));
    assert!(!exported.contains("an@example.com"));
    assert!(!exported.contains("079201001234"));
    assert!(!exported.contains("gw_live_leak_1234567890"));
    assert!(!exported.contains("top_secret_tok_98765"));
    assert!(exported.contains("[REDACTED_PHONE]"));
    assert!(exported.contains("[REDACTED_EMAIL]"));
    assert!(exported.contains("[REDACTED_CCCD]"));
    assert!(exported.contains("[REDACTED_API_KEY]"));
    assert!(exported.contains("[REDACTED_TOKEN]"));
    assert!(exported.contains("Nguyễn Văn An"));
    assert!(exported.contains("Đà Nẵng"));

    let _ = std::fs::remove_file(&out_path);
}

#[tokio::test]
async fn flywheel_score_offline_and_teacher_judge_with_gateway_push() {
    let in_path = temp_path("score_in", "ndjson");
    let out_offline = temp_path("score_offline", "jsonl");
    let out_online = temp_path("score_online", "jsonl");

    let row_valid = json!({
        "id": "flw_valid",
        "task_type": "json_extract",
        "input_redacted_json": "[{\"role\":\"user\",\"content\":\"Extract item\"}]",
        "output_json": "{\"item\":\"Cà phê sữa đá\"}",
        "json_schema": {
            "type": "object",
            "properties": { "item": { "type": "string" } },
            "required": ["item"],
            "additionalProperties": false
        },
        "schema_valid": null,
        "judge_score": null
    });
    let row_bad_json = json!({
        "id": "flw_bad",
        "task_type": "json_extract",
        "input_redacted_json": "[{\"role\":\"user\",\"content\":\"Extract item\"}]",
        "output_json": "{not-valid-json",
        "schema_valid": null,
        "judge_score": null
    });
    std::fs::write(&in_path, format!("{row_valid}\n{row_bad_json}\n")).unwrap();

    // 1. Offline deterministic scoring
    let offline_out = run_flywheel_score(&FlywheelScoreConfig {
        input: in_path.clone(),
        out: out_offline.clone(),
        teacher_url: None,
        teacher_api_key: None,
        teacher_model: None,
        push_to_gateway: false,
        url: None,
        admin_token: None,
    })
    .await
    .expect("offline flywheel score");
    assert!(offline_out.success);
    let offline_lines: Vec<Value> = std::fs::read_to_string(&out_offline)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(offline_lines.len(), 2);
    assert_eq!(offline_lines[0]["judge_score"], 0.95);
    assert_eq!(offline_lines[0]["schema_valid"], 1);
    assert_eq!(offline_lines[1]["judge_score"], 0.0);
    assert_eq!(offline_lines[1]["schema_valid"], 0);

    // 2. Teacher LLM judge + push to gateway
    let patched_ids = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let patched_clone = Arc::clone(&patched_ids);

    let mock_server = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "{\"score\": 0.88}" }
                        }]
                    })),
                )
            }),
        )
        .route(
            "/admin/flywheel/samples/{id}",
            patch(
                move |Path(id): Path<String>, axum::Json(body): axum::Json<Value>| {
                    let store = Arc::clone(&patched_clone);
                    async move {
                        store.lock().unwrap().push((id.clone(), body.clone()));
                        (StatusCode::OK, axum::Json(json!({ "id": id, "ok": true })))
                    }
                },
            ),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, mock_server).await.unwrap() });

    let online_out = run_flywheel_score(&FlywheelScoreConfig {
        input: in_path.clone(),
        out: out_online.clone(),
        teacher_url: Some(format!("http://{addr}/v1")),
        teacher_api_key: Some("sk-teacher-secret-123456".to_string()),
        teacher_model: Some("teacher-judge-v1".to_string()),
        push_to_gateway: true,
        url: Some(format!("http://{addr}")),
        admin_token: Some("adm_tok".to_string()),
    })
    .await
    .expect("online flywheel score");
    assert!(
        online_out.success,
        "online score failed: {}",
        online_out.stderr
    );
    let summary: Value = serde_json::from_str(&online_out.stdout).unwrap();
    assert_eq!(summary["scored"], 2);
    assert_eq!(summary["pushed"], 2);

    let patches = patched_ids.lock().unwrap().clone();
    assert_eq!(patches.len(), 2);
    assert_eq!(patches[0].0, "flw_valid");
    assert_eq!(patches[0].1["judge_score"], 0.88);
    assert_eq!(patches[1].0, "flw_bad");
    assert_eq!(patches[1].1["judge_score"], 0.0);

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_offline);
    let _ = std::fs::remove_file(&out_online);
}

#[derive(Clone, Copy)]
enum MockEvalBehavior {
    Compliant,
    BadSchemaOnRow(usize),
    SlowDelayMs(u64),
    WrongFieldValues,
    HttpErrorOnRow(usize),
    SkipAbstention,
}

async fn spawn_eval_mock_server(behavior: MockEvalBehavior) -> String {
    let root = repo_root();
    let mut answer_map = HashMap::<String, Value>::new();
    for file in ["eval/dev.jsonl", "eval/held_out.jsonl"] {
        let raw = std::fs::read_to_string(root.join(file)).unwrap();
        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let row: Value = serde_json::from_str(line).unwrap();
            let user = row["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["role"] == "user")
                .unwrap()["content"]
                .as_str()
                .unwrap()
                .to_string();
            answer_map.insert(user, row);
        }
    }

    let counter = Arc::new(AtomicUsize::new(0));
    let shared_map = Arc::new(answer_map);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |axum::Json(req): axum::Json<Value>| {
            let map = Arc::clone(&shared_map);
            let cnt = Arc::clone(&counter);
            async move {
                let idx = cnt.fetch_add(1, Ordering::SeqCst);
                if let MockEvalBehavior::SlowDelayMs(ms) = behavior {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }

                let user = req["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .rev()
                    .find(|m| m["role"] == "user")
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("");
                let row = map.get(user).expect("dataset row exists in mock map");
                let tt = row["task_type"].as_str().unwrap();

                if let MockEvalBehavior::HttpErrorOnRow(bad_idx) = behavior
                    && idx == bad_idx
                {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({ "error": { "message": "upstream failure" } })),
                    );
                }

                if let MockEvalBehavior::BadSchemaOnRow(bad_idx) = behavior
                    && idx % 10 == bad_idx
                {
                    return (
                        StatusCode::OK,
                        axum::Json(json!({
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "NOT_JSON_AT_ALL" }
                            }]
                        })),
                    );
                }

                if tt == "json_extract" {
                    assert!(req.get("response_format").is_some());
                    let mut reply = row["expected_json"].clone();
                    if matches!(behavior, MockEvalBehavior::SkipAbstention)
                        && row["should_abstain"] == true
                        && let Some(obj) = reply.as_object_mut()
                    {
                        obj.insert("abstain".to_string(), json!(false));
                        obj.insert("missing_fields".to_string(), json!([]));
                    }
                    if matches!(behavior, MockEvalBehavior::WrongFieldValues)
                        && let Some(obj) = reply.as_object_mut()
                    {
                        for (k, v) in obj.iter_mut() {
                            if k == "abstain" || k == "missing_fields" {
                                continue;
                            }
                            if v.is_string() {
                                *v = json!("WRONG_VALUE");
                            } else if v.is_i64() {
                                *v = json!(999999);
                            } else if v.is_f64() {
                                *v = json!(999.9);
                            } else if v.is_boolean() {
                                let b = v.as_bool().unwrap();
                                *v = json!(!b);
                            }
                        }
                    }
                    return (
                        StatusCode::OK,
                        axum::Json(json!({
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": serde_json::to_string(&reply).unwrap()
                                }
                            }]
                        })),
                    );
                }

                // tool_call
                assert!(req.get("tools").is_some());
                if row["should_abstain"] == true {
                    if matches!(behavior, MockEvalBehavior::SkipAbstention) {
                        return (
                            StatusCode::OK,
                            axum::Json(json!({
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": null,
                                        "tool_calls": [{
                                            "id": "call_wrong_abstain",
                                            "type": "function",
                                            "function": {
                                                "name": "hallucinated_tool",
                                                "arguments": "{}"
                                            }
                                        }]
                                    }
                                }]
                            })),
                        );
                    }
                    return (
                        StatusCode::OK,
                        axum::Json(json!({
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "Cannot call tool without required parameters."
                                }
                            }]
                        })),
                    );
                }
                let tc = &row["expected_tool_call"];
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_mock_1",
                                    "type": "function",
                                    "function": {
                                        "name": tc["name"],
                                        "arguments": serde_json::to_string(&tc["arguments"]).unwrap()
                                    }
                                }]
                            }
                        }]
                    })),
                )
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn eval_passes_on_compliant_mock_server_and_writes_metrics() {
    let base_url = spawn_eval_mock_server(MockEvalBehavior::Compliant).await;
    let root = repo_root();
    let out_metrics = temp_path("eval_pass", "json");

    let outcome = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: None,
        route: "auto:quota".to_string(),
        url: base_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: Some(root.join("eval/baseline.json")),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: Some(out_metrics.clone()),
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .expect("run_eval compliant");

    assert!(outcome.success, "eval should pass: {}", outcome.stderr);
    let summary: Value = serde_json::from_str(&outcome.stdout).unwrap();
    assert_eq!(summary["sample_count"], 64);
    assert_eq!(summary["schema_pass_rate"], 1.0);
    assert_eq!(summary["field_f1"], 1.0);
    assert_eq!(summary["tool_accuracy"], 1.0);
    assert_eq!(summary["abstention_accuracy"], 1.0);
    assert_eq!(summary["retries"], 0);
    assert_eq!(summary["passed"], true);

    let persisted: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_metrics).unwrap()).unwrap();
    assert_eq!(persisted["sample_count"], 64);
    assert_eq!(persisted["passed"], true);

    let _ = std::fs::remove_file(&out_metrics);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_fails_on_schema_pass_below_95_and_baseline_regressions_and_exits_nonzero() {
    let root = repo_root();

    // 1. < 95% schema pass (1 bad out of 10 -> 0.90 < 0.95)
    let bad_schema_url = spawn_eval_mock_server(MockEvalBehavior::BadSchemaOnRow(2)).await;
    let schema_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(10),
        route: "auto:quota".to_string(),
        url: bad_schema_url.clone(),
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.2,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!schema_fail.success);
    assert!(schema_fail.stderr.contains("schema_pass_rate"));

    // Verify actual CLI binary exits with non-zero status code
    let bin = env!("CARGO_BIN_EXE_gw-cli");
    let output = Command::new(bin)
        .env_remove("PROMOTION_MAX_P95_TTFT_MS")
        .args([
            "eval",
            "--dataset",
            root.join("eval/dev.jsonl").to_str().unwrap(),
            "--limit",
            "10",
            "--url",
            &bad_schema_url,
            "--api-key",
            "gw_live_eval_key_12345",
        ])
        .output()
        .expect("spawn gw-cli binary");
    assert!(
        !output.status.success(),
        "gw-cli eval must exit non-zero on failure"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("schema_pass_rate"),
        "stderr should report schema_pass_rate failure"
    );

    // 2. > 20% P95 regression vs baseline
    let tight_baseline = temp_path("tight_baseline", "json");
    std::fs::write(
        &tight_baseline,
        json!({
            "teacher_provider": "gemini",
            "teacher_model": "gemini-3.5-flash-lite",
            "dataset": "eval/dev.jsonl",
            "sample_count": 64,
            "schema_pass_rate": 0.96,
            "teacher_field_f1": 0.90,
            "abstention_accuracy": 0.95,
            "p95_ttft_ms": 5.0
        })
        .to_string(),
    )
    .unwrap();
    let slow_url = spawn_eval_mock_server(MockEvalBehavior::SlowDelayMs(20)).await;
    let p95_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(5),
        route: "auto:quota".to_string(),
        url: slow_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: Some(tight_baseline.clone()),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.2,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!p95_fail.success);
    assert!(p95_fail.stderr.contains("p95_ttft_ms"));

    // 3. Field F1 regression vs baseline
    let wrong_f1_url = spawn_eval_mock_server(MockEvalBehavior::WrongFieldValues).await;
    let f1_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(5),
        route: "auto:quota".to_string(),
        url: wrong_f1_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: Some(root.join("eval/baseline.json")),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!f1_fail.success);
    assert!(f1_fail.stderr.contains("field_f1"));

    // 4. errors > 0 fails even when schema_pass_rate >= 0.95 (1/25 error -> 0.96 schema pass)
    let err_url = spawn_eval_mock_server(MockEvalBehavior::HttpErrorOnRow(0)).await;
    let err_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(25),
        route: "auto:quota".to_string(),
        url: err_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.2,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!err_fail.success);
    assert!(err_fail.stderr.contains("errors (1) > 0"));

    // 5. abstention_accuracy < 0.90 fails even when schema_pass_rate == 1.0
    let abstain_url = spawn_eval_mock_server(MockEvalBehavior::SkipAbstention).await;
    let abstain_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: None,
        route: "auto:quota".to_string(),
        url: abstain_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.2,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!abstain_fail.success);
    assert!(abstain_fail.stderr.contains("abstention_accuracy"));

    let _ = std::fs::remove_file(&tight_baseline);
}

#[tokio::test]
async fn model_register_and_promote_including_400_gate_rejection_without_secret_leaks() {
    let seen_register = Arc::new(Mutex::new(None::<Value>));
    let seen_promote = Arc::new(Mutex::new(None::<Value>));
    let redirect_hits = Arc::new(AtomicUsize::new(0));

    let reg_clone = Arc::clone(&seen_register);
    let prom_clone = Arc::clone(&seen_promote);
    let redir_clone = Arc::clone(&redirect_hits);

    let app = Router::new()
        .route(
            "/admin/models",
            post(move |axum::Json(body): axum::Json<Value>| {
                let store = Arc::clone(&reg_clone);
                async move {
                    *store.lock().unwrap() = Some(body.clone());
                    (StatusCode::CREATED, axum::Json(body))
                }
            }),
        )
        .route(
            "/admin/models/mv_qwen35_4b_v1",
            patch(move |axum::Json(body): axum::Json<Value>| {
                let store = Arc::clone(&prom_clone);
                async move {
                    *store.lock().unwrap() = Some(body.clone());
                    (
                        StatusCode::OK,
                        axum::Json(json!({ "id": "mv_qwen35_4b_v1", "status": body["status"] })),
                    )
                }
            }),
        )
        .route(
            "/admin/models/mv_gate_fail",
            patch(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    json!({
                        "error": {
                            "code": "invalid_request",
                            "message": "Promotion gate failed for status 'canary': schema_pass_rate (0.89) must be >= 0.95 (leak check Bearer adm_tok_secret_xyz gw_live_leak_9876543210)"
                        }
                    })
                    .to_string(),
                )
            }),
        )
        .route(
            "/redir/admin/models/mv_qwen35_4b_v1",
            patch(|| async { Redirect::temporary("/redir-target") }),
        )
        .route(
            "/redir-target",
            patch(move || {
                let hits = Arc::clone(&redir_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    // 1. Register
    let reg_out = run_model_register(&ModelRegisterConfig {
        id: "mv_qwen35_4b_v1".to_string(),
        base_model: "Qwen/Qwen3.5-4B".to_string(),
        method: "bf16_lora_sft".to_string(),
        quantization: "fp8".to_string(),
        serving_target: "modal-vllm".to_string(),
        artifact_uri: "hf://owner/qwen35-4b-gw@main".to_string(),
        artifact_sha256: "abc123".to_string(),
        eval_dataset_sha256: "def456".to_string(),
        schema_pass_rate: 0.97,
        field_f1: 0.88,
        abstention_accuracy: 0.95,
        p95_ttft_ms: 420,
        teacher_field_f1: Some(0.90),
        url: base_url.clone(),
        admin_token: "adm_tok_secret_xyz".to_string(),
    })
    .await
    .expect("run_model_register");
    assert!(reg_out.success, "register failed: {}", reg_out.stderr);
    let captured_reg = seen_register.lock().unwrap().clone().unwrap();
    assert_eq!(captured_reg["id"], "mv_qwen35_4b_v1");
    assert_eq!(captured_reg["p95_ttft_ms"], 420);
    assert_eq!(captured_reg["teacher_field_f1"], 0.90);

    // 2. Promote reading teacher_field_f1 from eval/baseline.json
    let prom_out = run_model_promote(&ModelPromoteConfig {
        id: "mv_qwen35_4b_v1".to_string(),
        target: ModelTargetStatus::Canary,
        baseline: Some(repo_root().join("eval/baseline.json")),
        teacher_field_f1: None,
        url: base_url.clone(),
        admin_token: "adm_tok_secret_xyz".to_string(),
    })
    .await
    .expect("run_model_promote");
    assert!(prom_out.success, "promote failed: {}", prom_out.stderr);
    let captured_prom = seen_promote.lock().unwrap().clone().unwrap();
    assert_eq!(captured_prom["status"], "canary");
    assert_eq!(captured_prom["teacher_field_f1"], 0.90);

    // 3. 400 promotion gate rejection propagates failure without leaking secrets
    let fail_cli = Cli::try_parse_from([
        "gw-cli",
        "model",
        "promote",
        "--id",
        "mv_gate_fail",
        "--target",
        "canary",
        "--url",
        &base_url,
        "--admin-token",
        "adm_tok_secret_xyz",
    ])
    .unwrap();
    assert!(matches!(fail_cli.command, Commands::Model { .. }));
    let fail_out = execute_command(fail_cli.command).await.unwrap();
    assert!(!fail_out.success);
    assert!(fail_out.stderr.contains("HTTP 400"));
    assert!(fail_out.stderr.contains("Promotion gate failed"));
    assert!(!fail_out.stderr.contains("adm_tok_secret_xyz"));
    assert!(!fail_out.stderr.contains("gw_live_leak_9876543210"));
    assert!(fail_out.stderr.contains("[REDACTED_TOKEN]"));
    assert!(fail_out.stderr.contains("[REDACTED_API_KEY]"));

    // 4. Policy::none() blocks redirects
    let redir_out = run_model_promote(&ModelPromoteConfig {
        id: "mv_qwen35_4b_v1".to_string(),
        target: ModelTargetStatus::Active,
        baseline: None,
        teacher_field_f1: None,
        url: format!("{base_url}/redir"),
        admin_token: "adm_tok_secret_xyz".to_string(),
    })
    .await
    .unwrap();
    assert!(!redir_out.success);
    assert_eq!(redirect_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn eval_rejects_limit_zero_and_enforces_1200ms_p95_cap_without_baseline() {
    let root = repo_root();
    let limit_zero = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(0),
        route: "auto:quota".to_string(),
        url: "http://127.0.0.1:1".to_string(),
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await;
    assert!(limit_zero.is_err());
    assert!(limit_zero.unwrap_err().to_string().contains("--limit"));

    // Baseline omitted still enforces p95_ttft_ms <= 1200.0
    let slow_url = spawn_eval_mock_server(MockEvalBehavior::SlowDelayMs(1250)).await;
    let p95_no_baseline_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(1),
        route: "auto:quota".to_string(),
        url: slow_url,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!p95_no_baseline_fail.success);
    assert!(p95_no_baseline_fail.stderr.contains("p95_ttft_ms"));
    assert!(p95_no_baseline_fail.stderr.contains("1200.00"));

    // Baseline > 1200 ms is capped at 1200.0 ms when max_p95_multiplier == 1.0
    let relaxed_baseline = temp_path("high_p95_baseline", "json");
    std::fs::write(
        &relaxed_baseline,
        json!({
            "teacher_field_f1": 0.90,
            "p95_ttft_ms": 2000.0
        })
        .to_string(),
    )
    .unwrap();
    let slow_url_2 = spawn_eval_mock_server(MockEvalBehavior::SlowDelayMs(1250)).await;
    let capped_fail = run_eval(&EvalConfig {
        dataset: root.join("eval/dev.jsonl"),
        limit: Some(1),
        route: "auto:quota".to_string(),
        url: slow_url_2,
        api_key: "gw_live_eval_key_12345".to_string(),
        baseline: Some(relaxed_baseline.clone()),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!capped_fail.success);
    assert!(capped_fail.stderr.contains("1200.00"));
    let _ = std::fs::remove_file(&relaxed_baseline);
}

#[tokio::test]
async fn flywheel_score_writes_out_before_push_and_reports_partial_push_count_on_error() {
    let in_path = temp_path("partial_push_in", "ndjson");
    let out_path = temp_path("partial_push_out", "jsonl");

    let row1 = json!({
        "id": "flw_1",
        "task_type": "json_extract",
        "input_redacted_json": "[]",
        "output_json": "{\"ok\":true}",
        "schema_valid": 1
    });
    let row2 = json!({
        "id": "flw_2",
        "task_type": "json_extract",
        "input_redacted_json": "[]",
        "output_json": "{\"ok\":false}",
        "schema_valid": 1
    });
    std::fs::write(&in_path, format!("{row1}\n{row2}\n")).unwrap();

    let app = Router::new().route(
        "/admin/flywheel/samples/{id}",
        patch(|Path(id): Path<String>| async move {
            if id == "flw_1" {
                (StatusCode::OK, axum::Json(json!({ "id": id, "ok": true }))).into_response()
            } else {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "db write failed for gw_live_secret_123456",
                )
                    .into_response()
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let outcome = run_flywheel_score(&FlywheelScoreConfig {
        input: in_path.clone(),
        out: out_path.clone(),
        teacher_url: None,
        teacher_api_key: None,
        teacher_model: None,
        push_to_gateway: true,
        url: Some(format!("http://{addr}")),
        admin_token: Some("adm_tok".to_string()),
    })
    .await
    .expect("run_flywheel_score returns CommandOutcome on HTTP 500");

    assert!(!outcome.success);
    assert!(outcome.stderr.contains("already pushed 1 of 2 samples"));
    assert!(outcome.stderr.contains(&out_path.display().to_string()));
    assert!(!outcome.stderr.contains("gw_live_secret_123456"));

    // Output file must already exist with both scored rows even though 2nd PATCH failed
    let saved_lines: Vec<Value> = std::fs::read_to_string(&out_path)
        .expect("out_path written before remote push")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(saved_lines.len(), 2);
    assert_eq!(saved_lines[0]["id"], "flw_1");
    assert_eq!(saved_lines[1]["id"], "flw_2");

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}

#[tokio::test]
async fn url_userinfo_and_query_are_stripped_from_cli_error_context() {
    let err =
        gw_cli::control::run_health("http://alice:supersecret@127.0.0.1:1/?api_key=leak#frag")
            .await
            .expect_err("unreachable port must error");
    let msg = format!("{err:#}");
    assert!(!msg.contains("alice"));
    assert!(!msg.contains("supersecret"));
    assert!(!msg.contains("api_key=leak"));
    assert!(!msg.contains("#frag"));
    assert!(msg.contains("127.0.0.1:1"));
}

async fn read_http_request_body(stream: &mut tokio::net::TcpStream) -> Value {
    use tokio::io::AsyncReadExt;

    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let header_end = loop {
        let n = stream.read(&mut tmp).await.expect("read request");
        assert!(n > 0, "unexpected EOF before headers");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let headers_str = String::from_utf8_lossy(&buf[..header_end]);
    let content_length = headers_str
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp).await.expect("read request body");
        assert!(n > 0, "unexpected EOF reading body");
        buf.extend_from_slice(&tmp[..n]);
    }

    serde_json::from_slice(&buf[header_end..header_end + content_length])
        .expect("valid JSON request body")
}

#[tokio::test]
async fn eval_stream_sse_reassembles_split_chunks_tool_calls_and_measures_first_delta_ttft() {
    use tokio::io::AsyncWriteExt;

    let dataset_path = temp_path("stream_sse_dataset", "jsonl");
    let row_json = json!({
        "id": "stream_json_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Extract customer Nguyễn Văn An"}],
        "json_schema": {
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "abstain": { "type": "boolean" }
            },
            "required": ["name", "abstain"],
            "additionalProperties": false
        },
        "expected_json": { "name": "Nguyễn Văn An", "abstain": false },
        "should_abstain": false
    });
    let row_tool = json!({
        "id": "stream_tool_1",
        "task_type": "tool_call",
        "messages": [{"role": "user", "content": "Weather in Đà Nẵng for 3 days"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    },
                    "required": ["city", "days"],
                    "additionalProperties": false
                }
            }
        }],
        "expected_tool_call": {
            "name": "get_weather",
            "arguments": { "city": "Đà Nẵng", "days": 3 }
        },
        "should_abstain": false
    });
    std::fs::write(&dataset_path, format!("{row_json}\n{row_tool}\n")).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_idx = Arc::new(AtomicUsize::new(0));
    let req_idx_srv = Arc::clone(&req_idx);

    tokio::spawn(async move {
        for _ in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let idx = req_idx_srv.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let req = read_http_request_body(&mut socket).await;
                assert_eq!(req["stream"], json!(true));

                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-GW-Provider: Modal-VLLM\r\nConnection: close\r\n\r\n",
                    )
                    .await
                    .unwrap();
                socket.flush().await.unwrap();

                // Role-only empty chunk must not trigger first_delta_ms.
                tokio::time::sleep(Duration::from_millis(5)).await;
                socket
                    .write_all(
                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
                    )
                    .await
                    .unwrap();
                socket.flush().await.unwrap();

                tokio::time::sleep(Duration::from_millis(5)).await;
                if idx == 0 {
                    // First non-empty content delta triggers first_delta_ms (~10ms).
                    socket
                        .write_all(
                            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"name\\\":\"}}]}\n\n",
                        )
                        .await
                        .unwrap();
                    socket.flush().await.unwrap();

                    // Delay remaining stream chunks so wall_ms >> ttft_ms.
                    tokio::time::sleep(Duration::from_millis(70)).await;

                    // Deliberately split across `data:` prefix, UTF-8 multi-byte chars, and `\r\n`.
                    let tail = concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\\"Nguyễn \"}}]}\r\n\r\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Văn An\\\",\\\"abstain\\\":false}\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    for piece in tail.as_bytes().chunks(5) {
                        socket.write_all(piece).await.unwrap();
                        socket.flush().await.unwrap();
                    }
                } else {
                    // First non-empty tool_calls delta triggers first_delta_ms (~10ms).
                    socket
                        .write_all(
                            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_stream_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}\n\n",
                        )
                        .await
                        .unwrap();
                    socket.flush().await.unwrap();

                    tokio::time::sleep(Duration::from_millis(70)).await;

                    // Multi-chunk tool call arguments split across `data:` and UTF-8 bytes.
                    let tail = concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\\\"Đà \"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"Nẵng\\\",\\\"days\\\":3}\"}}]}}]}\r\n\r\n",
                        "data: [DONE]\n\n"
                    );
                    for piece in tail.as_bytes().chunks(4) {
                        socket.write_all(piece).await.unwrap();
                        socket.flush().await.unwrap();
                    }
                }
            });
        }
    });

    let outcome = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: format!("http://{addr}"),
        api_key: "gw_live_stream_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: Some("modal-vllm".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .expect("run_eval streaming SSE");

    assert!(outcome.success, "streaming eval failed: {}", outcome.stderr);
    let summary: Value = serde_json::from_str(&outcome.stdout).unwrap();
    assert_eq!(summary["stream"], true);
    assert_eq!(summary["sample_count"], 2);
    assert_eq!(summary["schema_pass_rate"], 1.0);
    assert_eq!(summary["field_f1"], 1.0);
    assert_eq!(summary["tool_accuracy"], 1.0);
    assert_eq!(summary["abstention_accuracy"], 1.0);
    assert_eq!(summary["provider_counts"], json!({ "modal-vllm": 2 }));
    assert_eq!(summary["provider_mismatches"], 0);

    let p95_ttft = summary["p95_ttft_ms"].as_f64().unwrap();
    let p95_wall = summary["p95_wall_ms"].as_f64().unwrap();
    assert!(
        p95_ttft < p95_wall,
        "expected p95_ttft_ms ({p95_ttft}) < p95_wall_ms ({p95_wall})"
    );
    assert!(
        p95_wall >= 70.0,
        "expected p95_wall_ms ({p95_wall}) >= 70ms"
    );

    let _ = std::fs::remove_file(&dataset_path);
}

#[tokio::test]
async fn eval_require_provider_enforces_header_match_and_rejects_empty() {
    let dataset_path = temp_path("require_provider_ds", "jsonl");
    let row = json!({
        "id": "rp_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Extract ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" }, "abstain": { "type": "boolean" } },
            "required": ["ok", "abstain"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true, "abstain": false },
        "should_abstain": false
    });
    std::fs::write(&dataset_path, format!("{row}\n{row}\n")).unwrap();

    // Reject empty/whitespace-only --require-provider cleanly
    let empty_err = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: "http://127.0.0.1:1".to_string(),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some("   ".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await;
    assert!(empty_err.is_err());
    assert!(
        empty_err
            .unwrap_err()
            .to_string()
            .contains("--require-provider")
    );

    // Mock server with configurable provider header sequence
    let mode = Arc::new(AtomicUsize::new(0)); // 0=all modal-vllm, 1=mixed groq, 2=missing header
    let counter = Arc::new(AtomicUsize::new(0));
    let mode_srv = Arc::clone(&mode);
    let cnt_srv = Arc::clone(&counter);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let m = mode_srv.load(Ordering::SeqCst);
            let idx = cnt_srv.fetch_add(1, Ordering::SeqCst);
            async move {
                let body = axum::Json(json!({
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{\"ok\":true,\"abstain\":false}"
                        }
                    }]
                }));
                match (m, idx % 2) {
                    (0, _) | (1, 0) | (2, 0) => {
                        (StatusCode::OK, [("x-gw-provider", "modal-vllm")], body).into_response()
                    }
                    (1, _) => (StatusCode::OK, [("x-gw-provider", "groq")], body).into_response(),
                    _ => (StatusCode::OK, body).into_response(),
                }
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    // 1. All match (testing whitespace + case normalization)
    let pass_out = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: base_url.clone(),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some(" Modal-VLLM ".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(pass_out.success, "expected pass: {}", pass_out.stderr);
    let pass_json: Value = serde_json::from_str(&pass_out.stdout).unwrap();
    assert_eq!(pass_json["provider_counts"], json!({ "modal-vllm": 2 }));
    assert_eq!(pass_json["provider_mismatches"], 0);

    // 2. One row returns groq -> must fail
    mode.store(1, Ordering::SeqCst);
    counter.store(0, Ordering::SeqCst);
    let groq_fail = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: base_url.clone(),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some("modal-vllm".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!groq_fail.success);
    assert!(
        groq_fail
            .stderr
            .contains("1 responses did not match --require-provider 'modal-vllm'")
    );
    let groq_json: Value = serde_json::from_str(&groq_fail.stdout).unwrap();
    assert_eq!(
        groq_json["provider_counts"],
        json!({ "groq": 1, "modal-vllm": 1 })
    );
    assert_eq!(groq_json["provider_mismatches"], 1);

    // 3. One row omits X-GW-Provider -> recorded as "unknown" and fails
    mode.store(2, Ordering::SeqCst);
    counter.store(0, Ordering::SeqCst);
    let missing_fail = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: base_url,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some("modal-vllm".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!missing_fail.success);
    assert!(
        missing_fail
            .stderr
            .contains("1 responses did not match --require-provider 'modal-vllm'")
    );
    let missing_json: Value = serde_json::from_str(&missing_fail.stdout).unwrap();
    assert_eq!(
        missing_json["provider_counts"],
        json!({ "modal-vllm": 1, "unknown": 1 })
    );
    assert_eq!(missing_json["provider_mismatches"], 1);

    let _ = std::fs::remove_file(&dataset_path);
}

#[tokio::test]
async fn eval_non_streaming_uses_server_ttft_header_while_preserving_wall_ms() {
    let dataset_path = temp_path("server_ttft_ds", "jsonl");
    let row = json!({
        "id": "ttft_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Extract ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" }, "abstain": { "type": "boolean" } },
            "required": ["ok", "abstain"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true, "abstain": false },
        "should_abstain": false
    });
    std::fs::write(&dataset_path, format!("{row}\n")).unwrap();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            tokio::time::sleep(Duration::from_millis(60)).await;
            (
                StatusCode::OK,
                [("x-gw-provider", "groq"), ("x-gw-ttft-ms", "14.25")],
                axum::Json(json!({
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{\"ok\":true,\"abstain\":false}"
                        }
                    }]
                })),
            )
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let outcome = run_eval(&EvalConfig {
        dataset: dataset_path.clone(),
        limit: None,
        route: "auto:quota".to_string(),
        url: format!("http://{addr}"),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();

    assert!(outcome.success, "expected pass: {}", outcome.stderr);
    let summary: Value = serde_json::from_str(&outcome.stdout).unwrap();
    assert_eq!(summary["stream"], false);
    assert_eq!(summary["p50_ttft_ms"], 14.25);
    assert_eq!(summary["p95_ttft_ms"], 14.25);
    let p50_wall = summary["p50_wall_ms"].as_f64().unwrap();
    let p95_wall = summary["p95_wall_ms"].as_f64().unwrap();
    assert!(p50_wall >= 55.0, "expected p50_wall_ms ({p50_wall}) >= 55");
    assert!(p95_wall >= 55.0, "expected p95_wall_ms ({p95_wall}) >= 55");
    assert_eq!(summary["provider_counts"], json!({ "groq": 1 }));

    let _ = std::fs::remove_file(&dataset_path);
}

type RawSseChunk = (u64, Vec<u8>);
type RawSseResponse = (String, Vec<RawSseChunk>);

async fn spawn_raw_sse_server(responses: Vec<RawSseResponse>) -> String {
    use tokio::io::AsyncWriteExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for (head, chunks) in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            tokio::spawn(async move {
                let _ = read_http_request_body(&mut socket).await;
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.flush().await.unwrap();
                for (delay_ms, bytes) in chunks {
                    if delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                    socket.write_all(&bytes).await.unwrap();
                    socket.flush().await.unwrap();
                }
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn eval_stream_sse_error_framing_truncation_ttft_tool_calls_and_transport_errors() {
    let ok_row = json!({
        "id": "sse_ok_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Extract ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" }, "abstain": { "type": "boolean" } },
            "required": ["ok", "abstain"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true, "abstain": false },
        "should_abstain": false
    });
    let abstain_row = json!({
        "id": "sse_abstain_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Abstain on missing fields"}],
        "json_schema": {
            "type": "object",
            "properties": { "abstain": { "type": "boolean" } },
            "required": ["abstain"],
            "additionalProperties": false
        },
        "expected_json": { "abstain": true },
        "should_abstain": true
    });
    let tool_abstain_row = json!({
        "id": "sse_tool_abstain_1",
        "task_type": "tool_call",
        "messages": [{"role": "user", "content": "Missing parameters"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] }
            }
        }],
        "should_abstain": true
    });
    let tool_row = json!({
        "id": "sse_tool_multi_1",
        "task_type": "tool_call",
        "messages": [{"role": "user", "content": "Weather in Hue"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }],
        "expected_tool_call": {
            "name": "get_weather",
            "arguments": { "city": "Hue" }
        },
        "should_abstain": false
    });

    let ok_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-GW-Provider: modal-vllm\r\nConnection: close\r\n\r\n".to_string();

    // 1. SSE "error" event with "choices": [] fails even on should_abstain: true rows
    let ds_err_choices = temp_path("sse_err_choices", "jsonl");
    std::fs::write(&ds_err_choices, format!("{abstain_row}\n")).unwrap();
    let url_err_choices = spawn_raw_sse_server(vec![(
        ok_head.clone(),
        vec![(
            0,
            b"data: {\"error\":{\"message\":\"upstream failure\"},\"choices\":[]}\n\ndata: [DONE]\n\n".to_vec(),
        )],
    )])
    .await;
    let out_err_choices = run_eval(&EvalConfig {
        dataset: ds_err_choices.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_err_choices,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!out_err_choices.success);
    let json_err_choices: Value = serde_json::from_str(&out_err_choices.stdout).unwrap();
    assert_eq!(json_err_choices["errors"], 1);
    assert_eq!(json_err_choices["passed"], false);
    let _ = std::fs::remove_file(&ds_err_choices);

    // 2. Multi-line `data:` block in one `\n\n` frame succeeds, `event: error` flat JSON fails,
    //    and lone `\r` delimited SSE frames succeed.
    let ds_frames = temp_path("sse_frames", "jsonl");
    std::fs::write(&ds_frames, format!("{ok_row}\n{ok_row}\n")).unwrap();
    let url_frames = spawn_raw_sse_server(vec![
        (
            ok_head.clone(),
            vec![(
                0,
                concat!(
                    ": keep-alive comment\n",
                    "event: message\n",
                    "data: {\n",
                    "data:   \"choices\": [{\n",
                    "data:     \"index\": 0,\n",
                    "data:     \"delta\": {\"content\": \"{\\\"ok\\\":true,\\\"abstain\\\":false}\"}\n",
                    "data:   }]\n",
                    "data: }\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes()
                .to_vec(),
            )],
        ),
        (
            ok_head.clone(),
            vec![(
                0,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true,\\\"abstain\\\":false}\"}}]}\r\rdata: [DONE]\r\r".to_vec(),
            )],
        ),
    ])
    .await;
    let out_frames = run_eval(&EvalConfig {
        dataset: ds_frames.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_frames,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(
        out_frames.success,
        "expected multi-line and lone-CR frames to pass: {}",
        out_frames.stderr
    );
    let json_frames: Value = serde_json::from_str(&out_frames.stdout).unwrap();
    assert_eq!(json_frames["schema_pass_rate"], 1.0);
    assert_eq!(json_frames["errors"], 0);
    let _ = std::fs::remove_file(&ds_frames);

    // 2b. `event: error` with flat JSON payload (no `"error"` key) fails cleanly.
    let ds_evt_err = temp_path("sse_evt_err", "jsonl");
    std::fs::write(&ds_evt_err, format!("{ok_row}\n")).unwrap();
    let url_evt_err = spawn_raw_sse_server(vec![(
        ok_head.clone(),
        vec![(
            0,
            b"event: error\ndata: {\"message\":\"upstream overload\"}\n\n".to_vec(),
        )],
    )])
    .await;
    let out_evt_err = run_eval(&EvalConfig {
        dataset: ds_evt_err.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_evt_err,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!out_evt_err.success);
    let json_evt_err: Value = serde_json::from_str(&out_evt_err.stdout).unwrap();
    assert_eq!(json_evt_err["errors"], 1);
    let _ = std::fs::remove_file(&ds_evt_err);

    // 3. Truncated SSE stream missing [DONE] fails (`errors == 1`).
    let ds_trunc = temp_path("sse_trunc", "jsonl");
    std::fs::write(&ds_trunc, format!("{ok_row}\n")).unwrap();
    let url_trunc = spawn_raw_sse_server(vec![(
        ok_head.clone(),
        vec![(
            0,
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true,\\\"abstain\\\":false}\"}}]}\n\n".to_vec(),
        )],
    )])
    .await;
    let out_trunc = run_eval(&EvalConfig {
        dataset: ds_trunc.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_trunc,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!out_trunc.success);
    let json_trunc: Value = serde_json::from_str(&out_trunc.stdout).unwrap();
    assert_eq!(json_trunc["errors"], 1);
    let _ = std::fs::remove_file(&ds_trunc);

    // 4. --stream prefers client-measured first_delta_ms over X-GW-TTFT-Ms (delayed delta trips gate).
    let ds_ttft = temp_path("sse_ttft_prio", "jsonl");
    let tight_baseline = temp_path("sse_ttft_baseline", "json");
    std::fs::write(&ds_ttft, format!("{ok_row}\n")).unwrap();
    std::fs::write(
        &tight_baseline,
        json!({ "teacher_field_f1": 0.90, "p95_ttft_ms": 20.0 }).to_string(),
    )
    .unwrap();
    let ttft_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-GW-Provider: modal-vllm\r\nX-GW-TTFT-Ms: 4.0\r\nConnection: close\r\n\r\n".to_string();
    let url_ttft = spawn_raw_sse_server(vec![(
        ttft_head,
        vec![
            (
                0,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n".to_vec(),
            ),
            (
                60,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true,\\\"abstain\\\":false}\"}}]}\n\ndata: [DONE]\n\n".to_vec(),
            ),
        ],
    )])
    .await;
    let out_ttft = run_eval(&EvalConfig {
        dataset: ds_ttft.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_ttft,
        api_key: "gw_live_test_12345".to_string(),
        baseline: Some(tight_baseline.clone()),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!out_ttft.success);
    assert!(out_ttft.stderr.contains("p95_ttft_ms"));
    let json_ttft: Value = serde_json::from_str(&out_ttft.stdout).unwrap();
    assert!(json_ttft["p95_ttft_ms"].as_f64().unwrap() >= 50.0);
    let _ = std::fs::remove_file(&ds_ttft);
    let _ = std::fs::remove_file(&tight_baseline);

    // 5. `tool_calls: [null]` ignored without phantom tool call, and multiple `tool_calls`
    //    (`index: 0, 1`) with `null` fields reassembled cleanly.
    let ds_tcs = temp_path("sse_tcs", "jsonl");
    std::fs::write(&ds_tcs, format!("{tool_abstain_row}\n{tool_row}\n")).unwrap();
    let url_tcs = spawn_raw_sse_server(vec![
        (
            ok_head.clone(),
            vec![(
                0,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Cannot call tool.\",\"tool_calls\":[null]}}]}\n\ndata: [DONE]\n\n".to_vec(),
            )],
        ),
        (
            ok_head,
            vec![(
                0,
                concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[null,{\"index\":1,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":null}},{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"name\":null,\"arguments\":\"\\\"Hue\\\"}\"}},{\"index\":1,\"id\":null,\"type\":null,\"function\":{\"name\":null,\"arguments\":\"{\\\"city\\\":\\\"Da Nang\\\"}\"}}]}}]}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes()
                .to_vec(),
            )],
        ),
    ])
    .await;
    let out_tcs = run_eval(&EvalConfig {
        dataset: ds_tcs.clone(),
        limit: None,
        route: "auto:distilled".to_string(),
        url: url_tcs,
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: true,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(
        out_tcs.success,
        "expected tool_calls null handling to pass: {}",
        out_tcs.stderr
    );
    let json_tcs: Value = serde_json::from_str(&out_tcs.stdout).unwrap();
    assert_eq!(json_tcs["schema_pass_rate"], 1.0);
    assert_eq!(json_tcs["tool_accuracy"], 1.0);
    assert_eq!(json_tcs["abstention_accuracy"], 1.0);
    let _ = std::fs::remove_file(&ds_tcs);

    // 6. Transport error under `--require-provider` records `"unknown"`, increments
    //    `provider_mismatches`, and scrubs PII/keys from serialized stdout summary.
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);

    let pii_dir = std::env::temp_dir().join(format!(
        "gw_cli_eval_scrub_{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let nested_dir = pii_dir.join("gw_live_secret_leak_987654");
    std::fs::create_dir_all(&nested_dir).unwrap();
    let ds_transport = nested_dir.join("ds.jsonl");
    std::fs::write(&ds_transport, format!("{ok_row}\n")).unwrap();

    let out_transport = run_eval(&EvalConfig {
        dataset: ds_transport,
        limit: None,
        route: "auto:distilled".to_string(),
        url: format!("http://{closed_addr}"),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some("modal-vllm".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!out_transport.success);
    assert!(!out_transport.stdout.contains("gw_live_secret_leak_987654"));
    assert!(out_transport.stdout.contains("[REDACTED_API_KEY]"));
    let json_transport: Value = serde_json::from_str(&out_transport.stdout).unwrap();
    assert_eq!(json_transport["errors"], 1);
    assert_eq!(json_transport["provider_counts"], json!({ "unknown": 1 }));
    assert_eq!(json_transport["provider_mismatches"], 1);
    assert!(out_transport.stderr.contains("provider"));
    let _ = std::fs::remove_dir_all(&pii_dir);
}

#[tokio::test]
async fn eval_sends_cache_bypass_and_no_store_headers() {
    let captured_headers = Arc::new(Mutex::new(None::<HeaderMap>));
    let captured_clone = Arc::clone(&captured_headers);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(
            move |headers: HeaderMap, axum::Json(_body): axum::Json<Value>| {
                let hdr_store = Arc::clone(&captured_clone);
                async move {
                    *hdr_store.lock().unwrap() = Some(headers);
                    (
                        StatusCode::OK,
                        [("x-gw-provider", "modal-vllm")],
                        axum::Json(json!({
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": "{\"ok\":true}"
                                }
                            }]
                        })),
                    )
                }
            },
        ),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let ds_path = temp_path("eval_cache_headers", "jsonl");
    let row = json!({
        "id": "hdr_row_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true },
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();

    let out = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: None,
        route: "modal-vllm".to_string(),
        url: format!("http://{addr}"),
        api_key: "gw_live_test_12345".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: Some("modal-vllm".to_string()),
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(out.success, "eval failed: {}", out.stderr);

    let captured = captured_headers
        .lock()
        .unwrap()
        .clone()
        .expect("mock server received request");
    assert_eq!(
        captured.get("x-gw-cache").and_then(|v| v.to_str().ok()),
        Some("bypass")
    );
    assert_eq!(
        captured.get("cache-control").and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_max_p95_ms_flag_and_env_allow_2339ms_with_and_without_baseline() {
    let root = repo_root();
    let ds_path = temp_path("max_p95_2339", "jsonl");
    let row = json!({
        "id": "p95_2339_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "Extract ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" }, "abstain": { "type": "boolean" } },
            "required": ["ok", "abstain"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true, "abstain": false },
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::OK,
                [("x-gw-provider", "modal-vllm"), ("x-gw-ttft-ms", "2339")],
                axum::Json(json!({
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{\"ok\":true,\"abstain\":false}"
                        }
                    }]
                })),
            )
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    // 1. Without --max-p95-ms, baseline (1200 ms) rejects 2339 ms.
    let default_fail = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: None,
        route: "auto:quota".to_string(),
        url: base_url.clone(),
        api_key: "gw_live_test_12345".to_string(),
        baseline: Some(root.join("eval/baseline.json")),
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!default_fail.success);
    assert!(
        default_fail
            .stderr
            .contains("p95_ttft_ms (2339.00) > max (1200.00)")
    );

    // 2. With max_p95_ms: Some(2500.0), 2339 ms passes without baseline and with baseline.
    for baseline in [None, Some(root.join("eval/baseline.json"))] {
        let pass_out = run_eval(&EvalConfig {
            dataset: ds_path.clone(),
            limit: None,
            route: "auto:quota".to_string(),
            url: base_url.clone(),
            api_key: "gw_live_test_12345".to_string(),
            baseline,
            min_schema_pass: 0.95,
            max_p95_multiplier: 1.0,
            max_p95_ms: Some(2500.0),
            min_f1_ratio: 0.90,
            stream: false,
            require_provider: None,
            out_metrics: None,
            delay_ms: 0,
            max_retries: 0,
            concurrency: 1,
        })
        .await
        .unwrap();
        assert!(
            pass_out.success,
            "expected pass with 2500 ms cap: {}",
            pass_out.stderr
        );
        let summary: Value = serde_json::from_str(&pass_out.stdout).unwrap();
        assert_eq!(summary["passed"], true);
        assert_eq!(summary["p95_ttft_ms"], 2339.0);
    }

    // 3. max_p95_multiplier still scales max_p95_ms (2500 * 0.5 = 1250 < 2339).
    let scaled_fail = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: None,
        route: "auto:quota".to_string(),
        url: base_url.clone(),
        api_key: "gw_live_test_12345".to_string(),
        baseline: Some(root.join("eval/baseline.json")),
        min_schema_pass: 0.95,
        max_p95_multiplier: 0.5,
        max_p95_ms: Some(2500.0),
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .unwrap();
    assert!(!scaled_fail.success);
    assert!(
        scaled_fail
            .stderr
            .contains("p95_ttft_ms (2339.00) > max (1250.00)")
    );

    // 4. Binary CLI subprocess checks (--max-p95-ms 2500 and PROMOTION_MAX_P95_TTFT_MS=2500).
    let bin = env!("CARGO_BIN_EXE_gw-cli");
    let baseline_path = root.join("eval/baseline.json");

    let default_bin = Command::new(bin)
        .env_remove("PROMOTION_MAX_P95_TTFT_MS")
        .args([
            "eval",
            "--dataset",
            ds_path.to_str().unwrap(),
            "--url",
            &base_url,
            "--api-key",
            "gw_live_test_12345",
            "--baseline",
            baseline_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn gw-cli default");
    assert!(!default_bin.status.success());
    assert!(String::from_utf8_lossy(&default_bin.stderr).contains("1200.00"));

    for with_baseline in [false, true] {
        let mut flag_cmd = Command::new(bin);
        flag_cmd.env_remove("PROMOTION_MAX_P95_TTFT_MS").args([
            "eval",
            "--dataset",
            ds_path.to_str().unwrap(),
            "--url",
            &base_url,
            "--api-key",
            "gw_live_test_12345",
            "--max-p95-ms",
            "2500",
        ]);
        if with_baseline {
            flag_cmd.args(["--baseline", baseline_path.to_str().unwrap()]);
        }
        let flag_out = flag_cmd.output().expect("spawn gw-cli --max-p95-ms 2500");
        assert!(
            flag_out.status.success(),
            "--max-p95-ms 2500 (baseline={with_baseline}) failed: {}",
            String::from_utf8_lossy(&flag_out.stderr)
        );

        let mut env_cmd = Command::new(bin);
        env_cmd.env("PROMOTION_MAX_P95_TTFT_MS", "2500").args([
            "eval",
            "--dataset",
            ds_path.to_str().unwrap(),
            "--url",
            &base_url,
            "--api-key",
            "gw_live_test_12345",
        ]);
        if with_baseline {
            env_cmd.args(["--baseline", baseline_path.to_str().unwrap()]);
        }
        let env_out = env_cmd
            .output()
            .expect("spawn gw-cli PROMOTION_MAX_P95_TTFT_MS=2500");
        assert!(
            env_out.status.success(),
            "PROMOTION_MAX_P95_TTFT_MS=2500 (baseline={with_baseline}) failed: {}",
            String::from_utf8_lossy(&env_out.stderr)
        );
    }

    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_rejects_invalid_max_p95_ms_before_sending_http_requests() {
    let ds_path = temp_path("invalid_max_p95", "jsonl");
    let row = json!({
        "id": "inv_p95_1",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "ok"}],
        "json_schema": {
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        },
        "expected_json": { "ok": true },
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                StatusCode::OK
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    for invalid in [0.0, -1.0, 60_001.0, f64::NAN, f64::INFINITY] {
        let err = run_eval(&EvalConfig {
            dataset: ds_path.clone(),
            limit: None,
            route: "auto:quota".to_string(),
            url: base_url.clone(),
            api_key: "gw_live_test_12345".to_string(),
            baseline: None,
            min_schema_pass: 0.95,
            max_p95_multiplier: 1.0,
            max_p95_ms: Some(invalid),
            min_f1_ratio: 0.90,
            stream: false,
            require_provider: None,
            out_metrics: None,
            delay_ms: 0,
            max_retries: 0,
            concurrency: 1,
        })
        .await
        .expect_err("invalid max_p95_ms must fail");
        assert!(
            err.to_string().contains("--max-p95-ms"),
            "unexpected error for {invalid}: {err}"
        );
    }

    let bin = env!("CARGO_BIN_EXE_gw-cli");
    for raw in ["0", "-1", "60001", "NaN"] {
        let flag_out = Command::new(bin)
            .env_remove("PROMOTION_MAX_P95_TTFT_MS")
            .args([
                "eval",
                "--dataset",
                ds_path.to_str().unwrap(),
                "--url",
                &base_url,
                "--api-key",
                "gw_live_test_12345",
                "--max-p95-ms",
                raw,
            ])
            .output()
            .expect("spawn gw-cli invalid --max-p95-ms");
        assert!(!flag_out.status.success(), "--max-p95-ms {raw} must fail");
        assert!(
            String::from_utf8_lossy(&flag_out.stderr).contains("--max-p95-ms"),
            "stderr for --max-p95-ms {raw}: {}",
            String::from_utf8_lossy(&flag_out.stderr)
        );

        let env_out = Command::new(bin)
            .env("PROMOTION_MAX_P95_TTFT_MS", raw)
            .args([
                "eval",
                "--dataset",
                ds_path.to_str().unwrap(),
                "--url",
                &base_url,
                "--api-key",
                "gw_live_test_12345",
            ])
            .output()
            .expect("spawn gw-cli invalid PROMOTION_MAX_P95_TTFT_MS");
        assert!(
            !env_out.status.success(),
            "PROMOTION_MAX_P95_TTFT_MS={raw} must fail"
        );
        assert!(
            String::from_utf8_lossy(&env_out.stderr).contains("--max-p95-ms"),
            "stderr for PROMOTION_MAX_P95_TTFT_MS={raw}: {}",
            String::from_utf8_lossy(&env_out.stderr)
        );
    }

    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "invalid --max-p95-ms must fail before sending HTTP requests"
    );
    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_delay_ms_parses_default_zero_and_paces_rows() {
    let cli_default = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--url",
        "http://127.0.0.1:8787",
        "--api-key",
        "gw_live_test",
    ])
    .expect("parse eval default delay_ms");
    match cli_default.command {
        Commands::Eval { delay_ms, .. } => assert_eq!(delay_ms, 0),
        _ => panic!("expected Eval command"),
    }

    let cli_custom = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--url",
        "http://127.0.0.1:8787",
        "--api-key",
        "gw_live_test",
        "--delay-ms",
        "1200",
    ])
    .expect("parse eval custom delay_ms");
    match cli_custom.command {
        Commands::Eval { delay_ms, .. } => assert_eq!(delay_ms, 1200),
        _ => panic!("expected Eval command"),
    }

    let ds_path = temp_path("eval-delay-ms", "jsonl");
    let row = serde_json::json!({
        "id": "delay-test-row",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "hi"}],
        "json_schema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        },
        "expected_json": {"ok": true},
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n{row}\n")).unwrap();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::OK,
                [(
                    axum::http::header::HeaderName::from_static("x-gw-provider"),
                    "groq",
                )],
                axum::Json(json!({
                    "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}]
                })),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let started = std::time::Instant::now();
    let outcome = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: Some(2),
        route: "auto:fastest".to_string(),
        url: format!("http://{addr}"),
        api_key: "gw_live_test".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 25,
        max_retries: 0,
        concurrency: 1,
    })
    .await
    .expect("run_eval with delay_ms");
    let elapsed = started.elapsed();
    let _ = std::fs::remove_file(&ds_path);

    assert!(outcome.success, "eval failed: {}", outcome.stderr);
    assert!(
        elapsed >= std::time::Duration::from_millis(20),
        "expected >= 20ms sleep between 2 rows, got {elapsed:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_max_retries_retries_transient_502_but_never_400_and_validates_bounds() {
    let ds_path = temp_path("eval-max-retries", "jsonl");
    let row = serde_json::json!({
        "id": "retry-test-row",
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "hi"}],
        "json_schema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        },
        "expected_json": {"ok": true},
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();

    // Rejects > 5 before sending HTTP requests
    let bad_err = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: Some(1),
        route: "auto:fastest".to_string(),
        url: "http://127.0.0.1:9".to_string(),
        api_key: "gw_live_test".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 6,
        concurrency: 1,
    })
    .await
    .expect_err("max_retries > 5 must fail");
    assert!(bad_err.to_string().contains("--max-retries"));

    // Retries transient 502 once and succeeds on attempt 2
    let hits_502 = Arc::new(AtomicUsize::new(0));
    let hits_502_srv = Arc::clone(&hits_502);
    let app_502 = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_502_srv);
            async move {
                let n = cnt.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    (StatusCode::BAD_GATEWAY, axum::Json(json!({"error": "transient"})))
                } else {
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}]
                        })),
                    )
                }
            }
        }),
    );
    let listener_502 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_502 = listener_502.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener_502, app_502).await.unwrap() });

    let ok_outcome = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: Some(1),
        route: "auto:fastest".to_string(),
        url: format!("http://{addr_502}"),
        api_key: "gw_live_test".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 1,
        concurrency: 1,
    })
    .await
    .expect("run_eval 502 retry");
    assert!(
        ok_outcome.success,
        "expected retry recovery, got: {}",
        ok_outcome.stderr
    );
    assert_eq!(hits_502.load(Ordering::SeqCst), 2);

    // Never retries HTTP 400
    let hits_400 = Arc::new(AtomicUsize::new(0));
    let hits_400_srv = Arc::clone(&hits_400);
    let app_400 = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_400_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({"error": "invalid_request"})),
                )
            }
        }),
    );
    let listener_400 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_400 = listener_400.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener_400, app_400).await.unwrap() });

    let fail_outcome = run_eval(&EvalConfig {
        dataset: ds_path.clone(),
        limit: Some(1),
        route: "auto:fastest".to_string(),
        url: format!("http://{addr_400}"),
        api_key: "gw_live_test".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream: false,
        require_provider: None,
        out_metrics: None,
        delay_ms: 0,
        max_retries: 2,
        concurrency: 1,
    })
    .await
    .expect("run_eval 400 fail-fast");
    let _ = std::fs::remove_file(&ds_path);

    assert!(!fail_outcome.success);
    assert_eq!(
        hits_400.load(Ordering::SeqCst),
        1,
        "400 must not be retried"
    );
}

fn write_single_ok_eval_dataset(label: &str) -> std::path::PathBuf {
    let ds_path = temp_path(label, "jsonl");
    let row = json!({
        "id": format!("{label}-row-1"),
        "task_type": "json_extract",
        "messages": [{"role": "user", "content": "hi"}],
        "json_schema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        },
        "expected_json": {"ok": true},
        "should_abstain": false
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();
    ds_path
}

fn make_eval_cfg(
    dataset: std::path::PathBuf,
    url: String,
    stream: bool,
    require_provider: Option<String>,
    delay_ms: u64,
    max_retries: u32,
) -> EvalConfig {
    EvalConfig {
        dataset,
        limit: Some(1),
        route: "auto:fastest".to_string(),
        url,
        api_key: "gw_live_test_secret_1234567890".to_string(),
        baseline: None,
        min_schema_pass: 0.95,
        max_p95_multiplier: 1.0,
        max_p95_ms: None,
        min_f1_ratio: 0.90,
        stream,
        require_provider,
        out_metrics: None,
        delay_ms,
        max_retries,
        concurrency: 1,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_rejects_delay_ms_over_60000_and_max_retries_over_5_with_zero_http_hits() {
    let ds_path = write_single_ok_eval_dataset("bounds_zero_hits");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                StatusCode::OK
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    let delay_err = run_eval(&make_eval_cfg(
        ds_path.clone(),
        base_url.clone(),
        false,
        None,
        60_001,
        0,
    ))
    .await
    .expect_err("delay_ms > 60000 must fail");
    assert!(delay_err.to_string().contains("--delay-ms"));

    let retries_err = run_eval(&make_eval_cfg(
        ds_path.clone(),
        base_url.clone(),
        false,
        None,
        0,
        6,
    ))
    .await
    .expect_err("max_retries > 5 must fail");
    assert!(retries_err.to_string().contains("--max-retries"));

    let bin = env!("CARGO_BIN_EXE_gw-cli");
    for args in [
        vec!["--delay-ms", "60001"],
        vec!["--max-retries", "6"],
        vec!["--delay-ms", "-1"],
        vec!["--max-retries", "-1"],
    ] {
        let out = Command::new(bin)
            .env_remove("PROMOTION_MAX_P95_TTFT_MS")
            .args([
                "eval",
                "--dataset",
                ds_path.to_str().unwrap(),
                "--url",
                &base_url,
                "--api-key",
                "gw_live_test_secret_1234567890",
            ])
            .args(&args)
            .output()
            .expect("spawn gw-cli bounds check");
        assert!(!out.status.success(), "expected failure for {args:?}");
    }

    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "invalid bounds must hit mock server 0 times"
    );
    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_retries_429_retry_after_503_504_and_transport_disconnects() {
    use tokio::io::AsyncWriteExt;

    let ds_path = write_single_ok_eval_dataset("transient_retry_matrix");

    // 1. 429 with numeric Retry-After: 1, 503, 504 all retry and pass
    for (status, retry_after) in [
        (StatusCode::TOO_MANY_REQUESTS, Some("1")),
        (StatusCode::TOO_MANY_REQUESTS, Some("0")),
        (StatusCode::SERVICE_UNAVAILABLE, None),
        (StatusCode::GATEWAY_TIMEOUT, None),
    ] {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let cnt = Arc::clone(&hits_srv);
                async move {
                    let n = cnt.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        if let Some(ra) = retry_after {
                            (
                                status,
                                [("retry-after", ra)],
                                axum::Json(json!({"error": "rate_limited"})),
                            )
                                .into_response()
                        } else {
                            (status, axum::Json(json!({"error": "transient"}))).into_response()
                        }
                    } else {
                        (
                            StatusCode::OK,
                            [("x-gw-provider", "groq")],
                            axum::Json(json!({
                                "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}]
                            })),
                        )
                            .into_response()
                    }
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let out = run_eval(&make_eval_cfg(
            ds_path.clone(),
            format!("http://{addr}"),
            false,
            None,
            0,
            1,
        ))
        .await
        .expect("transient status retry");
        assert!(
            out.success,
            "status {status} should recover: {}",
            out.stderr
        );
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        let summary: Value = serde_json::from_str(&out.stdout).unwrap();
        assert_eq!(summary["retries"], 1);
        assert_eq!(summary["errors"], 0);
    }

    // 2. Non-streaming transport body read disconnect (Content-Length mismatch -> resp.text() Err) retries
    let body_disc_hits = Arc::new(AtomicUsize::new(0));
    let body_disc_hits_srv = Arc::clone(&body_disc_hits);
    let body_disc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let body_disc_addr = body_disc_listener.local_addr().unwrap();
    tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut socket, _) = body_disc_listener.accept().await.unwrap();
            body_disc_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request_body(&mut socket).await;
            if attempt == 0 {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 120\r\nConnection: close\r\n\r\n{\"choices\":[",
                    )
                    .await;
                let _ = socket.shutdown().await;
            } else {
                let body =
                    r#"{"choices":[{"message":{"role":"assistant","content":"{\"ok\":true}"}}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-GW-Provider: modal-vllm\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            }
        }
    });

    let body_disc_out = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{body_disc_addr}"),
        false,
        Some("modal-vllm".to_string()),
        0,
        1,
    ))
    .await
    .expect("body disconnect retry");
    assert!(
        body_disc_out.success,
        "body disconnect should retry and pass: {}",
        body_disc_out.stderr
    );
    assert_eq!(body_disc_hits.load(Ordering::SeqCst), 2);
    let body_disc_summary: Value = serde_json::from_str(&body_disc_out.stdout).unwrap();
    assert_eq!(body_disc_summary["retries"], 1);

    // 3. Streaming SSE transport read disconnect (chunked encoding truncated mid-chunk -> resp.chunk() Err) retries
    let sse_disc_hits = Arc::new(AtomicUsize::new(0));
    let sse_disc_hits_srv = Arc::clone(&sse_disc_hits);
    let sse_disc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let sse_disc_addr = sse_disc_listener.local_addr().unwrap();
    tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut socket, _) = sse_disc_listener.accept().await.unwrap();
            sse_disc_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request_body(&mut socket).await;
            if attempt == 0 {
                // Chunk declares 0x80 bytes but drops after a few bytes -> hyper returns chunk transport error
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n80\r\ndata: {\"choices\":",
                    )
                    .await;
                let _ = socket.shutdown().await;
            } else {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-GW-Provider: modal-vllm\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true}\"}}]}\n\ndata: [DONE]\n\n",
                    )
                    .await;
            }
        }
    });

    let sse_disc_out = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{sse_disc_addr}"),
        true,
        Some("modal-vllm".to_string()),
        0,
        1,
    ))
    .await
    .expect("SSE chunk disconnect retry");
    assert!(
        sse_disc_out.success,
        "SSE chunk disconnect should retry and pass: {}",
        sse_disc_out.stderr
    );
    assert_eq!(sse_disc_hits.load(Ordering::SeqCst), 2);
    let sse_disc_summary: Value = serde_json::from_str(&sse_disc_out.stdout).unwrap();
    assert_eq!(sse_disc_summary["retries"], 1);

    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_never_retries_401_403_404_422_500_or_302_redirect_and_drains_bounded() {
    let ds_path = write_single_ok_eval_dataset("non_retryable_statuses");

    for status in [
        StatusCode::UNAUTHORIZED,
        StatusCode::FORBIDDEN,
        StatusCode::NOT_FOUND,
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::INTERNAL_SERVER_ERROR,
    ] {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let cnt = Arc::clone(&hits_srv);
                async move {
                    cnt.fetch_add(1, Ordering::SeqCst);
                    // > 1 KiB body with secret to exercise bounded drain + scrubbing
                    let big_padding = "x".repeat(4096);
                    (
                        status,
                        format!("error gw_live_test_secret_1234567890 {big_padding}"),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let out = run_eval(&make_eval_cfg(
            ds_path.clone(),
            format!("http://{addr}"),
            false,
            None,
            0,
            2,
        ))
        .await
        .expect("non-retryable status outcome");
        assert!(!out.success);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "status {status} must never retry"
        );
        let summary: Value = serde_json::from_str(&out.stdout).unwrap();
        assert_eq!(summary["retries"], 0);
        assert_eq!(summary["errors"], 1);
    }

    // 302 redirect must not be followed and must never retry
    let redir_hits = Arc::new(AtomicUsize::new(0));
    let target_hits = Arc::new(AtomicUsize::new(0));
    let redir_hits_srv = Arc::clone(&redir_hits);
    let target_hits_srv = Arc::clone(&target_hits);
    let redir_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move || {
                let cnt = Arc::clone(&redir_hits_srv);
                async move {
                    cnt.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::FOUND,
                        [(axum::http::header::LOCATION, "/redirect-target")],
                    )
                }
            }),
        )
        .route(
            "/redirect-target",
            post(move || {
                let cnt = Arc::clone(&target_hits_srv);
                async move {
                    cnt.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );
    let redir_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redir_addr = redir_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(redir_listener, redir_app).await.unwrap() });

    let redir_out = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{redir_addr}"),
        false,
        None,
        0,
        2,
    ))
    .await
    .expect("302 outcome");
    assert!(!redir_out.success);
    assert_eq!(redir_hits.load(Ordering::SeqCst), 1, "302 must not retry");
    assert_eq!(
        target_hits.load(Ordering::SeqCst),
        0,
        "302 redirect target must not be followed"
    );

    // Subprocess check: warning emitted on stderr never leaks raw API key
    let leak_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::UNAUTHORIZED,
                "rejected key gw_live_test_secret_1234567890 for alice@example.com",
            )
        }),
    );
    let leak_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let leak_addr = leak_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(leak_listener, leak_app).await.unwrap() });

    let bin = env!("CARGO_BIN_EXE_gw-cli");
    let sub_out = Command::new(bin)
        .env_remove("PROMOTION_MAX_P95_TTFT_MS")
        .args([
            "eval",
            "--dataset",
            ds_path.to_str().unwrap(),
            "--url",
            &format!("http://{leak_addr}"),
            "--api-key",
            "gw_live_test_secret_1234567890",
            "--max-retries",
            "2",
        ])
        .output()
        .expect("spawn gw-cli 401 scrub check");
    assert!(!sub_out.status.success());
    let stderr_str = String::from_utf8_lossy(&sub_out.stderr);
    assert!(!stderr_str.contains("gw_live_test_secret_1234567890"));
    assert!(!stderr_str.contains("alice@example.com"));
    assert!(stderr_str.contains("[REDACTED]"));

    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_never_retries_post_200_protocol_json_schema_or_sse_content_errors() {
    use tokio::io::AsyncWriteExt;

    let ds_path = write_single_ok_eval_dataset("post_200_no_retry");

    // 1. Non-streaming invalid JSON body
    let hits_bad_json = Arc::new(AtomicUsize::new(0));
    let hits_bad_json_srv = Arc::clone(&hits_bad_json);
    let app_bad_json = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_bad_json_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "not-valid-json-at-all")
            }
        }),
    );
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l1, app_bad_json).await.unwrap() });

    let o1 = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{a1}"),
        false,
        None,
        0,
        2,
    ))
    .await
    .unwrap();
    assert!(!o1.success);
    assert_eq!(hits_bad_json.load(Ordering::SeqCst), 1);
    let s1: Value = serde_json::from_str(&o1.stdout).unwrap();
    assert_eq!(s1["retries"], 0);
    assert_eq!(s1["errors"], 1);

    // 2. Non-streaming 200 valid JSON envelope with schema mismatch
    let hits_bad_schema = Arc::new(AtomicUsize::new(0));
    let hits_bad_schema_srv = Arc::clone(&hits_bad_schema);
    let app_bad_schema = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_bad_schema_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "choices": [{"message": {"role": "assistant", "content": "{\"wrong\":123}"}}]
                    })),
                )
            }
        }),
    );
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a2 = l2.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l2, app_bad_schema).await.unwrap() });

    let o2 = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{a2}"),
        false,
        None,
        0,
        2,
    ))
    .await
    .unwrap();
    assert!(!o2.success);
    assert_eq!(hits_bad_schema.load(Ordering::SeqCst), 1);
    let s2: Value = serde_json::from_str(&o2.stdout).unwrap();
    assert_eq!(s2["retries"], 0);
    assert_eq!(s2["schema_pass_rate"], 0.0);

    // 3. Streaming 200 SSE `event: error` and truncated missing `[DONE]`
    for raw_sse_body in [
        b"event: error\ndata: {\"message\":\"upstream failed\"}\n\n".as_slice(),
        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true}\"}}]}\n\n".as_slice(),
        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\xff\xfe\"}}]}\n\ndata: [DONE]\n\n".as_slice(),
    ] {
        let hits_sse = Arc::new(AtomicUsize::new(0));
        let hits_sse_srv = Arc::clone(&hits_sse);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let payload = raw_sse_body.to_vec();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                hits_sse_srv.fetch_add(1, Ordering::SeqCst);
                let _ = read_http_request_body(&mut socket).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = socket.write_all(&payload).await;
                let _ = socket.shutdown().await;
            }
        });

        let out = run_eval(&make_eval_cfg(
            ds_path.clone(),
            format!("http://{addr}"),
            true,
            None,
            0,
            2,
        ))
        .await
        .unwrap();
        assert!(!out.success);
        assert_eq!(
            hits_sse.load(Ordering::SeqCst),
            1,
            "post-200 SSE protocol error must never retry"
        );
        let summary: Value = serde_json::from_str(&out.stdout).unwrap();
        assert_eq!(summary["retries"], 0);
        assert_eq!(summary["errors"], 1);
    }

    let _ = std::fs::remove_file(&ds_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_502_then_200_sse_recovery_tracks_retries_cumulative_wall_ms_and_terminal_provider() {
    use tokio::io::AsyncWriteExt;

    let ds_path = write_single_ok_eval_dataset("sse_recovery_502");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request_body(&mut socket).await;
            if attempt == 0 {
                let body = r#"{"error":"bad gateway"}"#;
                let resp = format!(
                    "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-GW-Provider: groq\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            } else {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-GW-Provider: modal-vllm\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                tokio::time::sleep(Duration::from_millis(15)).await;
                let _ = socket
                    .write_all(
                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"ok\\\":true}\"}}]}\n\ndata: [DONE]\n\n",
                    )
                    .await;
            }
        }
    });

    let out = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{addr}"),
        true,
        Some("modal-vllm".to_string()),
        0,
        1,
    ))
    .await
    .expect("502 -> 200 SSE recovery");

    let _ = std::fs::remove_file(&ds_path);

    assert!(out.success, "expected recovery to pass: {}", out.stderr);
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    let summary: Value = serde_json::from_str(&out.stdout).unwrap();
    assert_eq!(summary["retries"], 1);
    assert_eq!(summary["errors"], 0);
    assert_eq!(summary["provider_counts"], json!({ "modal-vllm": 1 }));
    assert_eq!(summary["provider_mismatches"], 0);
    let p95_wall = summary["p95_wall_ms"].as_f64().unwrap();
    let p95_ttft = summary["p95_ttft_ms"].as_f64().unwrap();
    assert!(
        p95_wall >= 1950.0,
        "expected cumulative p95_wall_ms >= 1950.0 (including 2s backoff), got {p95_wall}"
    );
    assert!(
        p95_ttft < 1200.0,
        "expected terminal attempt p95_ttft_ms < 1200.0, got {p95_ttft}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_max_retries_5_succeeds_and_exhaustion_runs_max_retries_plus_one_attempts() {
    let ds_path = write_single_ok_eval_dataset("retry_5_and_exhaustion");

    // 1. max_retries: 5 is accepted and succeeds after transient 503
    let hits_5 = Arc::new(AtomicUsize::new(0));
    let hits_5_srv = Arc::clone(&hits_5);
    let app_5 = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_5_srv);
            async move {
                if cnt.fetch_add(1, Ordering::SeqCst) == 0 {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        axum::Json(json!({"error": "warm-up"})),
                    )
                        .into_response()
                } else {
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}]
                        })),
                    )
                        .into_response()
                }
            }
        }),
    );
    let l_5 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a_5 = l_5.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l_5, app_5).await.unwrap() });

    let ok_5 = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{a_5}"),
        false,
        None,
        0,
        5,
    ))
    .await
    .expect("max_retries: 5 succeeds");
    assert!(ok_5.success, "max_retries: 5 failed: {}", ok_5.stderr);
    assert_eq!(hits_5.load(Ordering::SeqCst), 2);
    let summary_5: Value = serde_json::from_str(&ok_5.stdout).unwrap();
    assert_eq!(summary_5["retries"], 1);
    assert_eq!(summary_5["errors"], 0);

    // 2. Retry exhaustion with max_retries: 2 executes max_retries + 1 (3) requests and fails cleanly
    let hits_ex = Arc::new(AtomicUsize::new(0));
    let hits_ex_srv = Arc::clone(&hits_ex);
    let app_ex = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cnt = Arc::clone(&hits_ex_srv);
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    axum::Json(json!({"error": "still down"})),
                )
            }
        }),
    );
    let l_ex = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a_ex = l_ex.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l_ex, app_ex).await.unwrap() });

    let exhaust_out = run_eval(&make_eval_cfg(
        ds_path.clone(),
        format!("http://{a_ex}"),
        false,
        None,
        0,
        2,
    ))
    .await
    .expect("retry exhaustion returns CommandOutcome");
    let _ = std::fs::remove_file(&ds_path);

    assert!(!exhaust_out.success);
    assert_eq!(hits_ex.load(Ordering::SeqCst), 3);
    let summary_ex: Value = serde_json::from_str(&exhaust_out.stdout).unwrap();
    assert_eq!(summary_ex["retries"], 2);
    assert_eq!(summary_ex["errors"], 1);
    assert_eq!(summary_ex["passed"], false);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_concurrency_runs_in_parallel_and_validates_bounds_and_delay_conflict() {
    let ds_path = temp_path("eval_concurrency", "jsonl");
    let mut lines = Vec::new();
    for idx in 0..8 {
        lines.push(
            json!({
                "id": format!("conc-{idx}"),
                "task_type": "json_extract",
                "messages": [{"role": "user", "content": format!("item {idx}")}],
                "json_schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                },
                "expected_json": {"ok": true},
                "should_abstain": false
            })
            .to_string(),
        );
    }
    std::fs::write(&ds_path, format!("{}\n", lines.join("\n"))).unwrap();

    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let hits = Arc::new(AtomicUsize::new(0));
    let in_flight_srv = Arc::clone(&in_flight);
    let max_srv = Arc::clone(&max_in_flight);
    let hits_srv = Arc::clone(&hits);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let cur = Arc::clone(&in_flight_srv);
            let max_seen = Arc::clone(&max_srv);
            let cnt = Arc::clone(&hits_srv);
            async move {
                let active = cur.fetch_add(1, Ordering::SeqCst) + 1;
                max_seen.fetch_max(active, Ordering::SeqCst);
                cnt.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(35)).await;
                cur.fetch_sub(1, Ordering::SeqCst);
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}]
                    })),
                )
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    // 1. Validation rejects concurrency 0, 33, and concurrency > 1 with delay_ms > 0 with zero HTTP hits
    for bad_cfg in [
        EvalConfig {
            concurrency: 0,
            ..make_eval_cfg(ds_path.clone(), base_url.clone(), false, None, 0, 0)
        },
        EvalConfig {
            concurrency: 33,
            ..make_eval_cfg(ds_path.clone(), base_url.clone(), false, None, 0, 0)
        },
        EvalConfig {
            concurrency: 2,
            ..make_eval_cfg(ds_path.clone(), base_url.clone(), false, None, 10, 0)
        },
    ] {
        assert!(run_eval(&bad_cfg).await.is_err());
    }
    assert_eq!(hits.load(Ordering::SeqCst), 0);

    // 2. concurrency = 4 runs all 8 rows in parallel (max_in_flight > 1) and passes
    let mut conc_cfg = make_eval_cfg(ds_path.clone(), base_url, false, None, 0, 0);
    conc_cfg.limit = None;
    conc_cfg.concurrency = 4;
    let outcome = run_eval(&conc_cfg).await.expect("concurrent eval succeeds");
    let _ = std::fs::remove_file(&ds_path);

    assert!(
        outcome.success,
        "concurrent eval failed: {}",
        outcome.stderr
    );
    assert_eq!(hits.load(Ordering::SeqCst), 8);
    assert!(
        max_in_flight.load(Ordering::SeqCst) >= 2,
        "expected parallel in-flight requests >= 2, got {}",
        max_in_flight.load(Ordering::SeqCst)
    );
    let summary: Value = serde_json::from_str(&outcome.stdout).unwrap();
    assert_eq!(summary["sample_count"], 8);
    assert_eq!(summary["schema_pass_rate"], 1.0);
    assert_eq!(summary["field_f1"], 1.0);
    assert_eq!(summary["errors"], 0);
}
