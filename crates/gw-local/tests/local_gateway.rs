use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use gw_core::{CanonicalCacheInput, canonical_cache_key};
use gw_local::{LocalConfig, build_app};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::task::JoinSet;

const ADMIN_TOKEN: &str = "test-admin-token-0123456789";
const KEY_PEPPER: &str = "test-key-pepper-0123456789";

async fn spawn_gateway(config: LocalConfig) -> (String, Arc<gw_local::AppState>) {
    let (router, state) = build_app(config).expect("build_app succeeds");
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve");
    });
    (format!("http://{addr}"), state)
}

async fn spawn_mock_openai_upstream() -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let shared_hits = Arc::clone(&hits);

    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                |State(counter): State<Arc<AtomicUsize>>, body: Bytes| async move {
                    let count = counter.fetch_add(1, Ordering::SeqCst) + 1;
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                    let stream = parsed
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let model = parsed
                        .get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Qwen/Qwen3.5-9B");

                    if stream {
                        let chunk1 = json!({
                            "id": format!("chatcmpl-mock-{count}"),
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "role": "assistant", "content": format!("stream-reply-{count}") },
                                "finish_reason": null
                            }]
                        });
                        let chunk2 = json!({
                            "id": format!("chatcmpl-mock-{count}"),
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop"
                            }]
                        });
                        let chunk3 = json!({
                            "id": format!("chatcmpl-mock-{count}"),
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 11,
                                "completion_tokens": 5,
                                "total_tokens": 16
                            }
                        });
                        let sse = format!(
                            "data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: [DONE]\n\n"
                        );
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream; charset=utf-8")
                            .body(axum::body::Body::from(sse))
                            .unwrap()
                    } else {
                        let payload = json!({
                            "id": format!("chatcmpl-mock-{count}"),
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": format!("json-reply-{count}")
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 4,
                                "total_tokens": 14
                            }
                        });
                        (StatusCode::OK, axum::Json(payload)).into_response()
                    }
                },
            ),
        )
        .with_state(shared_hits);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock upstream addr");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("serve mock upstream");
    });

    (format!("http://{addr}/v1"), hits)
}

fn temp_db_path(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "gw_local_test_{label}_{}_{nanos}.db",
        std::process::id()
    ))
}

async fn create_virtual_key(
    client: &Client,
    base_url: &str,
    name: &str,
    rpm_limit: u64,
    scopes: Option<Vec<&str>>,
) -> Value {
    let mut body = json!({
        "name": name,
        "rpm_limit": rpm_limit,
        "rpd_limit": 500,
        "tpm_limit": 40000
    });
    if let Some(s) = scopes {
        body["scopes"] = json!(s);
    }

    let resp = client
        .post(format!("{base_url}/admin/keys"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&body)
        .send()
        .await
        .expect("POST /admin/keys");
    assert_eq!(resp.status(), StatusCode::CREATED);
    resp.json::<Value>().await.expect("parse key json")
}

#[tokio::test]
async fn scenario_1_migrations_idempotent_11_tables_and_ten_default() {
    let db_path = temp_db_path("migrations");
    let db_str = db_path.to_string_lossy().to_string();

    let cfg = LocalConfig {
        sqlite_path: db_str.clone(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    };

    // First boot creates tables and ten_default
    let (_router1, state1) = build_app(cfg.clone()).expect("first build_app");
    drop(_router1);
    drop(state1);

    // Second boot on the exact same SQLite file must succeed idempotently
    let (_router2, state2) = build_app(cfg).expect("second build_app");

    let (tables, tenant_exists, model_version_cols): (BTreeSet<String>, bool, BTreeSet<String>) =
        state2
            .with_db(|conn| {
                let mut stmt = conn.prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
            )?;
                let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
                let mut set = BTreeSet::new();
                for r in rows {
                    set.insert(r?);
                }
                let has_default: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM tenants WHERE id = 'ten_default' AND is_active = 1",
                    [],
                    |row| row.get(0),
                )?;
                let mut col_stmt = conn.prepare("PRAGMA table_info(model_versions)")?;
                let col_rows = col_stmt.query_map([], |row| row.get::<_, String>(1))?;
                let mut cols = BTreeSet::new();
                for c in col_rows {
                    cols.insert(c?);
                }
                Ok((set, has_default == 1, cols))
            })
            .expect("inspect sqlite schema");

    let expected: BTreeSet<String> = [
        "tenants",
        "api_keys",
        "rate_limit_windows",
        "exact_cache",
        "provider_health",
        "prompts",
        "experiments",
        "request_logs",
        "hourly_rollups",
        "flywheel_samples",
        "model_versions",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    assert_eq!(tables, expected);
    assert!(tenant_exists);
    assert!(
        model_version_cols.contains("abstention_accuracy"),
        "migration 0005 must add abstention_accuracy"
    );
    assert!(
        model_version_cols.contains("teacher_field_f1"),
        "migration 0005 must add teacher_field_f1"
    );

    // Partial migration 0005 recovery: simulate DB having abstention_accuracy but missing teacher_field_f1
    let partial_db_path = temp_db_path("partial_0005");
    {
        let conn = rusqlite::Connection::open(&partial_db_path).expect("open partial sqlite");
        for sql in [
            include_str!("../../../worker/migrations/0001_core_auth_and_limits.sql"),
            include_str!("../../../worker/migrations/0002_cache_and_provider_health.sql"),
            include_str!("../../../worker/migrations/0003_prompts_experiments_and_telemetry.sql"),
            include_str!("../../../worker/migrations/0004_flywheel_and_model_registry.sql"),
        ] {
            conn.execute_batch(sql).expect("apply 0001..0004");
        }
        conn.execute_batch(
            "ALTER TABLE model_versions ADD COLUMN abstention_accuracy REAL NOT NULL DEFAULT 0.0;",
        )
        .expect("add only abstention_accuracy");
    }
    let (_partial_router, partial_state) = build_app(LocalConfig {
        sqlite_path: partial_db_path.to_string_lossy().to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .expect("LocalDb::open must recover partial 0005 migration");
    let has_teacher_f1: bool = partial_state
        .with_db(|conn| {
            let mut stmt = conn.prepare("PRAGMA table_info(model_versions)")?;
            let cols = stmt.query_map([], |row| row.get::<_, String>(1))?;
            for c in cols {
                if c? == "teacher_field_f1" {
                    return Ok(true);
                }
            }
            Ok(false)
        })
        .expect("check teacher_field_f1");
    assert!(has_teacher_f1);
    let _ = std::fs::remove_file(&partial_db_path);

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(format!("{db_str}-wal"));
    let _ = std::fs::remove_file(format!("{db_str}-shm"));
}

#[tokio::test]
async fn scenario_2_fail_closed_503_401_before_404_keys_and_atomic_rpm_burst() {
    let client = Client::new();

    // Missing/blank ADMIN_TOKEN & KEY_PEPPER -> /health still 200, protected routes -> 503
    let (misconfigured_url, _) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some("   ".to_string()),
        key_pepper: None,
        ..LocalConfig::default()
    })
    .await;

    let health = client
        .get(format!("{misconfigured_url}/health"))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(health.status(), StatusCode::OK);
    let health_json: Value = health.json().await.unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["region"], "local");

    for path in ["/admin/keys", "/v1/models", "/mcp", "/sse"] {
        let resp = client
            .get(format!("{misconfigured_url}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "path {path}"
        );
        assert!(resp.headers().contains_key("x-gw-request-id"));
        let err: Value = resp.json().await.unwrap();
        assert_eq!(err["error"]["code"], "service_misconfigured");
        assert_eq!(err["error"]["type"], "gateway_error");
    }

    // Properly configured gateway
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    // 401 before 404 / 405 / 410
    for (method, path) in [
        ("GET", "/admin/does-not-exist"),
        ("GET", "/v1/does-not-exist"),
        ("GET", "/mcp"),
        ("GET", "/sse"),
    ] {
        let req = match method {
            "GET" => client.get(format!("{base_url}{path}")),
            _ => unreachable!(),
        };
        let resp = req.send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{method} {path}");
        let err: Value = resp.json().await.unwrap();
        assert_eq!(err["error"]["code"], "unauthorized");
    }

    // Create virtual key with rpm_limit = 5
    let created = create_virtual_key(&client, &base_url, "burst-key", 5, None).await;
    let raw_key = created["raw_key"].as_str().expect("raw_key").to_string();
    let key_id = created["id"].as_str().expect("id").to_string();
    assert!(raw_key.starts_with("gw_live_"));
    assert_eq!(raw_key.len(), 40);

    // List keys never exposes raw_key
    let list_resp = client
        .get(format!("{base_url}/admin/keys"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_text = list_resp.text().await.unwrap();
    assert!(!list_text.contains(&raw_key));

    // Concurrent 15-request burst against GET /v1/models with rpm_limit = 5
    let mut set = JoinSet::new();
    for _ in 0..15 {
        let c = client.clone();
        let u = format!("{base_url}/v1/models");
        let k = raw_key.clone();
        set.spawn(async move { c.get(u).bearer_auth(k).send().await.unwrap().status() });
    }

    let mut ok_count = 0usize;
    let mut rate_limited_count = 0usize;
    while let Some(res) = set.join_next().await {
        match res.unwrap() {
            StatusCode::OK => ok_count += 1,
            StatusCode::TOO_MANY_REQUESTS => rate_limited_count += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    assert_eq!(ok_count, 5, "exact atomic RPM limit should allow 5");
    assert_eq!(rate_limited_count, 10, "remaining 10 should be 429");

    // Verify 429 bursts did not burn RPD beyond 5
    let rpd_count: i64 = state
        .with_db(|conn| {
            conn.query_row(
                "SELECT COALESCE(SUM(count), 0) FROM rate_limit_windows WHERE window_type = 'rpd' AND scope_key LIKE ?1",
                [format!("rpd:{key_id}:%")],
                |row| row.get(0),
            )
        })
        .unwrap();
    assert_eq!(rpd_count, 5);

    // Revoke key -> 200, subsequent call -> 401
    let del_resp = client
        .delete(format!("{base_url}/admin/keys/{key_id}"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(del_resp.status(), StatusCode::OK);

    let after_revoke = client
        .get(format!("{base_url}/v1/models"))
        .bearer_auth(&raw_key)
        .send()
        .await
        .unwrap();
    assert_eq!(after_revoke.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn scenario_3_chat_completions_json_and_sse_l1_cache_via_canonical_key() {
    let (upstream_url, upstream_hits) = spawn_mock_openai_upstream().await;
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: upstream_url,
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "cache-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let messages = vec![json!({
        "role": "user",
        "content": "Xin chào, trả lời ngắn gọn"
    })];
    let payload_json = json!({
        "model": "auto:smart",
        "messages": messages,
        "temperature": 0,
        "stream": false
    });

    // 1. JSON MISS -> hits upstream once
    let miss_res = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&payload_json)
        .send()
        .await
        .unwrap();
    assert_eq!(miss_res.status(), StatusCode::OK);
    assert_eq!(
        miss_res
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let miss_body: Value = miss_res.json().await.unwrap();
    assert_eq!(
        miss_body["choices"][0]["message"]["content"],
        "json-reply-1"
    );
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // Verify canonical cache key stored in SQLite matches gw_core::canonical_cache_key
    let expected_key = canonical_cache_key(&CanonicalCacheInput {
        tenant_scope: Some("ten_default".to_string()),
        route_mode: Some("auto:smart".to_string()),
        model_group: Some("auto:smart".to_string()),
        prompt_ref: None,
        experiment_variant: Some("none".to_string()),
        temperature: Some(0.0),
        max_tokens: None,
        response_format: None,
        tools: None,
        tool_choice: None,
        messages: Some(messages.clone()),
    })
    .expect("canonical key");

    let stored_count: i64 = state
        .with_db(|conn| {
            conn.query_row(
                "SELECT COUNT(*) FROM exact_cache WHERE cache_key = ?1",
                [&expected_key],
                |row| row.get(0),
            )
        })
        .unwrap();
    assert_eq!(stored_count, 1);

    // 2. Identical JSON request -> HIT-L1, upstream hits stay 1
    let hit_res = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&payload_json)
        .send()
        .await
        .unwrap();
    assert_eq!(hit_res.status(), StatusCode::OK);
    assert_eq!(
        hit_res
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );
    assert_eq!(
        hit_res
            .headers()
            .get("x-gw-provider")
            .and_then(|v| v.to_str().ok()),
        Some("cache")
    );
    let hit_body: Value = hit_res.json().await.unwrap();
    assert_eq!(hit_body["choices"][0]["message"]["content"], "json-reply-1");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 3. Identical canonical input with stream: true -> HIT-L1 synthesized SSE, upstream hits stay 1
    let sse_hit_payload = json!({
        "model": "auto:smart",
        "messages": messages,
        "temperature": 0,
        "stream": true
    });
    let sse_hit_res = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&sse_hit_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(sse_hit_res.status(), StatusCode::OK);
    assert_eq!(
        sse_hit_res
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );
    assert!(
        sse_hit_res
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("text/event-stream")
    );
    let sse_text = sse_hit_res.text().await.unwrap();
    assert!(sse_text.contains("json-reply-1"));
    assert!(sse_text.contains("data: [DONE]"));
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 4. Purge cache, then test stream: true MISS -> HIT-L1 stream capture
    let purge_res = client
        .post(format!("{base_url}/admin/cache/purge"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(purge_res.status(), StatusCode::OK);

    let sse_miss = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&sse_hit_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(sse_miss.status(), StatusCode::OK);
    assert_eq!(
        sse_miss
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let sse_miss_text = sse_miss.text().await.unwrap();
    assert!(sse_miss_text.contains("stream-reply-2"));
    assert!(sse_miss_text.contains("data: [DONE]"));
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

    let sse_second = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&sse_hit_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(sse_second.status(), StatusCode::OK);
    assert_eq!(
        sse_second
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );
    let sse_second_text = sse_second.text().await.unwrap();
    assert!(sse_second_text.contains("stream-reply-2"));
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn scenario_4_mcp_stateless_http_and_legacy_405_410_gates() {
    let (base_url, _) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "mcp-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // Legacy GET /mcp -> 405, GET /sse -> 410 (with valid auth)
    let get_mcp = client
        .get(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .send()
        .await
        .unwrap();
    assert_eq!(get_mcp.status(), StatusCode::METHOD_NOT_ALLOWED);

    let get_sse = client
        .get(format!("{base_url}/sse"))
        .bearer_auth(&raw_key)
        .send()
        .await
        .unwrap();
    assert_eq!(get_sse.status(), StatusCode::GONE);

    // notifications/initialized -> 202 empty body
    let notif_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(notif_res.status(), StatusCode::ACCEPTED);

    // initialize
    let init_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(init_res.status(), StatusCode::OK);
    let init_json: Value = init_res.json().await.unwrap();
    assert_eq!(
        init_json["result"]["serverInfo"]["name"],
        "edge-llm-gateway"
    );

    // tools/list
    let list_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(list_res.status(), StatusCode::OK);
    let list_json: Value = list_res.json().await.unwrap();
    let tools = list_json["result"]["tools"].as_array().unwrap();
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
        .collect();
    assert!(tool_names.contains(&"gateway_complete"));
    assert!(tool_names.contains(&"gateway_extract_json"));
    assert!(tool_names.contains(&"gateway_provider_status"));
    assert!(tool_names.contains(&"gateway_eval_prompt"));

    // tools/call -> gateway_complete
    let complete_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "gateway_complete",
                "arguments": {
                    "prompt": "Hello offline MCP"
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(complete_res.status(), StatusCode::OK);
    let complete_json: Value = complete_res.json().await.unwrap();
    assert_eq!(complete_json["result"]["isError"], Value::Null);
    assert!(
        !complete_json["result"]["structuredContent"]["text"]
            .as_str()
            .unwrap_or("")
            .is_empty()
    );

    // tools/call -> gateway_provider_status
    let status_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "gateway_provider_status",
                "arguments": {}
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(status_res.status(), StatusCode::OK);
    let status_json: Value = status_res.json().await.unwrap();
    assert!(status_json["result"]["structuredContent"]["providers"].is_array());

    // tools/call -> gateway_extract_json
    let extract_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "gateway_extract_json",
                "arguments": {
                    "text": "Order from Nguyen Van A, qty 2",
                    "json_schema": {
                        "type": "object",
                        "required": ["customer_name", "quantity"],
                        "properties": {
                            "customer_name": { "type": "string" },
                            "quantity": { "type": "integer" }
                        },
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(extract_res.status(), StatusCode::OK);
    let extract_json: Value = extract_res.json().await.unwrap();
    assert_eq!(extract_json["result"]["isError"], false);
    assert_eq!(extract_json["result"]["structuredContent"]["valid"], true);

    // Malformed JSON -> -32700, unknown method -> -32601
    let bad_json_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .header("content-type", "application/json")
        .body("{not-json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_json_res.status(), StatusCode::OK);
    let bad_json: Value = bad_json_res.json().await.unwrap();
    assert_eq!(bad_json["error"]["code"], -32700);

    let unknown_method_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/unknown"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unknown_method_res.status(), StatusCode::OK);
    let unknown_method_json: Value = unknown_method_res.json().await.unwrap();
    assert_eq!(unknown_method_json["error"]["code"], -32601);
}

#[tokio::test]
async fn scenario_5_prompts_overview_logs_limits_scopes_and_ssrf() {
    let internal_token = "internal-secret-token-xyz";
    let (base_url, _) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        internal_token: Some(internal_token.to_string()),
        max_request_bytes: 1024,
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();

    // Create a chat-only key (lacks mcp scope)
    let chat_only =
        create_virtual_key(&client, &base_url, "chat-only", 50, Some(vec!["chat"])).await;
    let chat_only_key = chat_only["raw_key"].as_str().unwrap().to_string();

    let mcp_forbidden = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(&chat_only_key)
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_forbidden.status(), StatusCode::FORBIDDEN);
    let err_json: Value = mcp_forbidden.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "route_forbidden");

    // Payload size limit -> 413 payload_too_large
    let oversized_msg = "a".repeat(2048);
    let too_large = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&chat_only_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": oversized_msg }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let large_err: Value = too_large.json().await.unwrap();
    assert_eq!(large_err["error"]["code"], "payload_too_large");

    // Admin prompt creation + listing
    let prompt_res = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "json-extract",
            "system_template": "Return JSON matching schema.",
            "default_route": "auto:smart",
            "json_schema": {
                "type": "object",
                "required": ["ok"],
                "properties": { "ok": { "type": "boolean" } },
                "additionalProperties": false
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prompt_res.status(), StatusCode::CREATED);

    let prompts_list = client
        .get(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(prompts_list.status(), StatusCode::OK);
    let prompts_json: Value = prompts_list.json().await.unwrap();
    assert_eq!(prompts_json["prompts"][0]["prompt_ref"], "json-extract@v1");

    // Unknown prompt -> 404
    let missing_prompt = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&chat_only_key)
        .header("x-gw-prompt", "does-not-exist@v1")
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_prompt.status(), StatusCode::NOT_FOUND);

    // Known prompt + X-Internal-Token -> 200 with X-GW-Prompt-Version, then HIT-L1
    let first_chat = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-internal-token", internal_token)
        .header("x-gw-prompt", "json-extract")
        .json(&json!({ "messages": [{ "role": "user", "content": "check" }], "temperature": 0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(first_chat.status(), StatusCode::OK);
    assert_eq!(
        first_chat
            .headers()
            .get("x-gw-prompt-version")
            .and_then(|v| v.to_str().ok()),
        Some("json-extract@v1")
    );
    assert_eq!(
        first_chat
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );

    let second_chat = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-internal-token", internal_token)
        .header("x-gw-prompt", "json-extract")
        .json(&json!({ "messages": [{ "role": "user", "content": "check" }], "temperature": 0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(second_chat.status(), StatusCode::OK);
    assert_eq!(
        second_chat
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );

    // Strict privacy bypasses cache
    let strict_chat = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-internal-token", internal_token)
        .header("x-gw-prompt", "json-extract")
        .header("x-data-privacy", "strict")
        .json(&json!({ "messages": [{ "role": "user", "content": "check" }], "temperature": 0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(strict_chat.status(), StatusCode::OK);
    assert_eq!(
        strict_chat
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("BYPASS")
    );

    // MCP prompts/list & gateway_eval_prompt
    let mcp_eval = client
        .post(format!("{base_url}/mcp"))
        .header("x-internal-token", internal_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "gateway_eval_prompt",
                "arguments": {
                    "prompt_slug": "json-extract@v1",
                    "sample_input": "hello"
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_eval.status(), StatusCode::OK);
    let eval_json: Value = mcp_eval.json().await.unwrap();
    assert_eq!(
        eval_json["result"]["structuredContent"]["schema_valid"],
        true
    );

    // Overview & logs reflect traffic
    let overview_res = client
        .get(format!("{base_url}/admin/overview"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(overview_res.status(), StatusCode::OK);
    let overview: Value = overview_res.json().await.unwrap();
    assert_eq!(overview["cache"]["hit_l1"], 1);
    assert_eq!(overview["cache"]["miss"], 2);
    assert_eq!(overview["cache"]["bypass"], 1);

    let logs_res = client
        .get(format!("{base_url}/admin/logs?limit=10"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(logs_res.status(), StatusCode::OK);
    let logs_json: Value = logs_res.json().await.unwrap();
    assert_eq!(logs_json["logs"].as_array().unwrap().len(), 4);

    // SSRF checks on validate_local_upstream_url
    assert!(gw_local::upstream::validate_local_upstream_url("http://127.0.0.1:8080/v1").is_ok());
    assert!(gw_local::upstream::validate_local_upstream_url("http://localhost:11434/v1").is_ok());
    assert!(gw_local::upstream::validate_local_upstream_url("https://api.example.com/v1").is_ok());
    assert!(gw_local::upstream::validate_local_upstream_url("http://api.example.com/v1").is_err());
    assert!(
        gw_local::upstream::validate_local_upstream_url("https://169.254.169.254/latest").is_err()
    );
    assert!(gw_local::upstream::validate_local_upstream_url("https://10.0.0.5/v1").is_err());
    assert!(
        gw_local::upstream::validate_local_upstream_url("https://user:pass@api.example.com/v1")
            .is_err()
    );
}

#[tokio::test]
async fn scenario_6_sse_edge_cases_tool_calls_errors_and_explicit_route_validation() {
    let hits = Arc::new(AtomicUsize::new(0));
    let shared_hits = Arc::clone(&hits);

    let upstream_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                |State(counter): State<Arc<AtomicUsize>>, body: Bytes| async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                    let user_msg = parsed["messages"][0]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();

                    let chunks: Vec<Bytes> = if user_msg == "utf8-crlf" {
                        let frame1 = format!(
                            "data: {}\r\n\r\n",
                            json!({
                                "id": "chatcmpl-vn-1",
                                "created": 1700001000,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "role": "assistant", "content": "Tiếng Việt: ệ" },
                                    "finish_reason": null
                                }]
                            })
                        );
                        let e_idx = frame1.find('ệ').unwrap();
                        let raw = frame1.as_bytes();
                        let split_utf8 = e_idx + 2; // split inside 3-byte 'ệ'
                        let split_crlf = raw.len() - 1; // split inside '\r\n\r\n'
                        let tail = format!(
                            "data: {}\r\n\r\ndata: [DONE]\r\n\r\n",
                            json!({
                                "id": "chatcmpl-vn-1",
                                "created": 1700001000,
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                                "usage": { "prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11 }
                            })
                        );
                        vec![
                            Bytes::copy_from_slice(&raw[..split_utf8]),
                            Bytes::copy_from_slice(&raw[split_utf8..split_crlf]),
                            Bytes::copy_from_slice(&raw[split_crlf..]),
                            Bytes::from(tail),
                        ]
                    } else if user_msg == "tool-call" {
                        let c1 = format!(
                            "data: {}\n\n",
                            json!({
                                "id": "chatcmpl-tc-1",
                                "created": 1700002000,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "content": null,
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "call_weather_1",
                                            "type": "function",
                                            "function": { "name": "get_weather", "arguments": "{\"city\":" }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            })
                        );
                        let c2 = format!(
                            "data: {}\n\n",
                            json!({
                                "id": "chatcmpl-tc-1",
                                "created": 1700002000,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "function": { "arguments": "\"Hanoi\"}" }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            })
                        );
                        let c3 = format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            json!({
                                "id": "chatcmpl-tc-1",
                                "created": 1700002000,
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
                                "usage": { "prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16 }
                            })
                        );
                        vec![Bytes::from(c1), Bytes::from(c2), Bytes::from(c3)]
                    } else {
                        // Mid-stream error payload
                        vec![
                            Bytes::from_static(
                                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
                            ),
                            Bytes::from_static(
                                b"data: {\"error\":{\"message\":\"upstream failed mid-stream\"}}\n\n",
                            ),
                            Bytes::from_static(b"data: [DONE]\n\n"),
                        ]
                    };

                    let stream = futures_util::stream::iter(
                        chunks
                            .into_iter()
                            .map(Ok::<Bytes, std::convert::Infallible>),
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream; charset=utf-8")
                        .body(axum::body::Body::from_stream(stream))
                        .unwrap()
                },
            ),
        )
        .with_state(shared_hits);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind custom upstream");
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "edge-case-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // Also allow explicit route on this key for the X-GW-Route: explicit check
    let key_id = created["id"].as_str().unwrap().to_string();
    state
        .with_db(|conn| {
            conn.execute(
                "UPDATE api_keys SET allowed_routes = 'auto:fastest,auto:smart,explicit' WHERE id = ?1",
                [&key_id],
            )
        })
        .unwrap();

    // (a) Split 3-byte UTF-8 'ệ' + split \r\n\r\n caches cleanly into L1
    let utf8_req = json!({
        "model": "auto:smart",
        "messages": [{ "role": "user", "content": "utf8-crlf" }],
        "temperature": 0,
        "stream": true
    });
    let r1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&utf8_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r1.headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = r1.text().await.unwrap();
    wait_for_exact_cache_count(&state, 1).await;

    // Query with stream: false to inspect exact L1 cached JSON payload
    let r1_hit = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:smart",
            "messages": [{ "role": "user", "content": "utf8-crlf" }],
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1_hit.status(), StatusCode::OK);
    assert_eq!(
        r1_hit
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );
    let r1_json: Value = r1_hit.json().await.unwrap();
    assert_eq!(r1_json["choices"][0]["message"]["content"], "Tiếng Việt: ệ");
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // (b) tool_calls SSE stream caches cleanly into L1, and mid-stream error does NOT cache
    let tc_req = json!({
        "model": "auto:smart",
        "messages": [{ "role": "user", "content": "tool-call" }],
        "temperature": 0,
        "stream": true
    });
    let tc1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&tc_req)
        .send()
        .await
        .unwrap();
    assert_eq!(tc1.status(), StatusCode::OK);
    let _ = tc1.text().await.unwrap();
    wait_for_exact_cache_count(&state, 2).await;

    let tc_hit = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:smart",
            "messages": [{ "role": "user", "content": "tool-call" }],
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(tc_hit.status(), StatusCode::OK);
    assert_eq!(
        tc_hit
            .headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT-L1")
    );
    let tc_json: Value = tc_hit.json().await.unwrap();
    assert_eq!(tc_json["choices"][0]["message"]["content"], Value::Null);
    assert_eq!(
        tc_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        tc_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Hanoi\"}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    // Mid-stream error stream must NOT write to exact_cache
    let cache_count_before_err: i64 = state
        .with_db(|conn| conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0)))
        .unwrap();
    let err_req = json!({
        "model": "auto:smart",
        "messages": [{ "role": "user", "content": "mid-stream-error" }],
        "temperature": 0,
        "stream": true
    });
    let err1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&err_req)
        .send()
        .await
        .unwrap();
    assert_eq!(err1.status(), StatusCode::OK);
    let _ = err1.text().await.unwrap();
    wait_for_request_logs_count(&state, 5).await;

    let cache_count_after_err: i64 = state
        .with_db(|conn| conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0)))
        .unwrap();
    assert_eq!(cache_count_after_err, cache_count_before_err);

    // (c) X-GW-Route: explicit with ":local-model" returns 400 invalid_request
    let bad_explicit = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .header("x-gw-route", "explicit")
        .json(&json!({
            "model": ":local-model",
            "messages": [{ "role": "user", "content": "hello" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_explicit.status(), StatusCode::BAD_REQUEST);
    let bad_explicit_json: Value = bad_explicit.json().await.unwrap();
    assert_eq!(bad_explicit_json["error"]["code"], "invalid_request");
}

async fn wait_for_exact_cache_count(state: &gw_local::AppState, min_count: i64) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(500);
    loop {
        let count: i64 = state
            .with_db(|conn| conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0)))
            .unwrap_or(0);
        if count >= min_count || tokio::time::Instant::now() >= deadline {
            assert!(
                count >= min_count,
                "timed out waiting for exact_cache count >= {min_count} (got {count})"
            );
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

async fn wait_for_request_logs_count(state: &gw_local::AppState, min_count: i64) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(500);
    loop {
        let count: i64 = state
            .with_db(|conn| conn.query_row("SELECT COUNT(*) FROM request_logs", [], |r| r.get(0)))
            .unwrap_or(0);
        if count >= min_count || tokio::time::Instant::now() >= deadline {
            assert!(
                count >= min_count,
                "timed out waiting for request_logs count >= {min_count} (got {count})"
            );
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn scenario_7_bare_model_cache_isolation_and_explicit_whitespace() {
    let (upstream_url, upstream_hits) = spawn_mock_openai_upstream().await;
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: upstream_url,
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "bare-model-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();
    let key_id = created["id"].as_str().unwrap().to_string();

    // Key only allowed auto:fastest initially — bare body.model still uses auto:fastest for auth
    state
        .with_db(|conn| {
            conn.execute(
                "UPDATE api_keys SET allowed_routes = 'auto:fastest' WHERE id = ?1",
                [&key_id],
            )
        })
        .unwrap();

    let messages = vec![json!({ "role": "user", "content": "same prompt" })];

    let res_a1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "model-A",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res_a1.status(), StatusCode::OK);
    assert_eq!(res_a1.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(res_a1.headers().get("x-gw-model-used").unwrap(), "model-A");
    let body_a1: Value = res_a1.json().await.unwrap();
    assert_eq!(body_a1["choices"][0]["message"]["content"], "json-reply-1");

    // Different bare model with identical messages must NOT collide in L1 cache
    let res_b1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "model-B",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res_b1.status(), StatusCode::OK);
    assert_eq!(res_b1.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(res_b1.headers().get("x-gw-model-used").unwrap(), "model-B");
    let body_b1: Value = res_b1.json().await.unwrap();
    assert_eq!(body_b1["choices"][0]["message"]["content"], "json-reply-2");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

    // Repeat model-A & model-B -> both HIT-L1 with their own cached replies
    let res_a2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "  model-A  ",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res_a2.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    let body_a2: Value = res_a2.json().await.unwrap();
    assert_eq!(body_a2["choices"][0]["message"]["content"], "json-reply-1");

    let res_b2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "model-B",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res_b2.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    let body_b2: Value = res_b2.json().await.unwrap();
    assert_eq!(body_b2["choices"][0]["message"]["content"], "json-reply-2");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

    // Explicit whitespace variants canonicalize to the same L1 cache key
    state
        .with_db(|conn| {
            conn.execute(
                "UPDATE api_keys SET allowed_routes = 'auto:fastest,explicit' WHERE id = ?1",
                [&key_id],
            )
        })
        .unwrap();

    let exp1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .header("x-gw-route", "explicit")
        .json(&json!({
            "model": "local : custom-m",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(exp1.status(), StatusCode::OK);
    assert_eq!(exp1.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 3);

    let exp2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "local:custom-m",
            "messages": messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(exp2.status(), StatusCode::OK);
    assert_eq!(exp2.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn scenario_8_cached_sse_tool_calls_index_and_finish_reason() {
    let tool_cached = gw_local::db::CachedCompletion {
        cache_key: "ck-tool".to_string(),
        tenant_id: "ten_default".to_string(),
        vector_id: None,
        model_used: "Qwen/Qwen3.5-9B".to_string(),
        provider: "local-llm".to_string(),
        response_json: json!({
            "id": "chatcmpl-tc-cached",
            "object": "chat.completion",
            "created": 1700000500,
            "model": "Qwen/Qwen3.5-9B",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "lookup", "arguments": "{}" }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12 }
        })
        .to_string(),
        prompt_tokens: 8,
        completion_tokens: 4,
        expires_at: 9_999_999_999,
    };

    let res =
        gw_local::upstream::build_cache_hit_response(&tool_cached, true, "req-tc-hit", 2, None);
    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = axum::body::to_bytes(res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let sse_text = String::from_utf8(body_bytes.to_vec()).unwrap();
    let frames: Vec<Value> = sse_text
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|p| *p != "[DONE]")
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();

    assert_eq!(
        frames[0]["choices"][0]["delta"]["tool_calls"][0]["index"],
        0
    );
    assert_eq!(
        frames[0]["choices"][0]["delta"]["tool_calls"][0]["id"],
        "call_1"
    );
    assert_eq!(frames[1]["choices"][0]["finish_reason"], "tool_calls");

    // Empty tool_calls array must NOT be emitted in delta, and finish_reason defaults to "stop"
    let empty_tools_cached = gw_local::db::CachedCompletion {
        response_json: json!({
            "id": "chatcmpl-empty-tc",
            "created": 1700000501,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "tool_calls": []
                }
            }]
        })
        .to_string(),
        ..tool_cached
    };
    let empty_res = gw_local::upstream::build_cache_hit_response(
        &empty_tools_cached,
        true,
        "req-empty-tc",
        1,
        None,
    );
    let empty_bytes = axum::body::to_bytes(empty_res.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let empty_sse = String::from_utf8(empty_bytes.to_vec()).unwrap();
    let empty_frames: Vec<Value> = empty_sse
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|p| *p != "[DONE]")
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert!(
        empty_frames[0]["choices"][0]["delta"]
            .get("tool_calls")
            .is_none()
    );
    assert_eq!(empty_frames[1]["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn scenario_9_upstream_5xx_large_error_truncation_and_schema_invalid_skip() {
    let hits = Arc::new(AtomicUsize::new(0));
    let shared_hits = Arc::clone(&hits);

    let upstream_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                |State(counter): State<Arc<AtomicUsize>>, body: Bytes| async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                    let user_msg = parsed["messages"][0]["content"]
                        .as_str()
                        .unwrap_or("");
                    if user_msg == "big-500" {
                        let body_500 = format!(
                            "err gw_live_secret_key_12345 {} TAIL_MARKER_SHOULD_TRUNCATE",
                            "Z".repeat(16 * 1024)
                        );
                        (StatusCode::INTERNAL_SERVER_ERROR, body_500).into_response()
                    } else {
                        // Valid JSON completion whose content violates response_format schema
                        let payload = json!({
                            "id": "chatcmpl-bad-schema",
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": "Qwen/Qwen3.5-9B",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "{\"wrong_field\": 123}"
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }
                        });
                        (StatusCode::OK, axum::Json(payload)).into_response()
                    }
                },
            ),
        )
        .with_state(shared_hits);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "err-trunc-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let err_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "big-500" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(err_resp.status(), StatusCode::BAD_GATEWAY);
    let err_json: Value = err_resp.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "upstream_error");
    let msg = err_json["error"]["message"].as_str().unwrap();
    assert!(!msg.contains("gw_live_secret_key_12345"));
    assert!(!msg.contains("TAIL_MARKER_SHOULD_TRUNCATE"));
    assert!(msg.len() <= 350);

    // Schema-invalid completion must skip exact_cache
    let schema_req = json!({
        "model": "auto:smart",
        "messages": [{ "role": "user", "content": "extract" }],
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "strict_obj",
                "strict": true,
                "schema": {
                    "type": "object",
                    "required": ["ok"],
                    "properties": { "ok": { "type": "boolean" } },
                    "additionalProperties": false
                }
            }
        }
    });
    let s1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&schema_req)
        .send()
        .await
        .unwrap();
    assert_eq!(s1.status(), StatusCode::OK);
    assert_eq!(s1.headers().get("x-gw-cache-status").unwrap(), "MISS");

    let cached_rows: i64 = state
        .with_db(|conn| conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0)))
        .unwrap();
    assert_eq!(cached_rows, 0);

    let s2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&schema_req)
        .send()
        .await
        .unwrap();
    assert_eq!(s2.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn scenario_10_sse_usage_tpm_oversized_uncacheable_and_fallback_tokens() {
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(|body: Bytes| async move {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
            let mode = parsed["messages"][0]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();

            let mut frames = Vec::new();
            if mode == "large-sse" {
                let big = "a".repeat(4096);
                for _ in 0..10 {
                    frames.push(format!(
                        "data: {}\n\n",
                        json!({ "choices": [{ "index": 0, "delta": { "content": big } }] })
                    ));
                }
                frames.push(format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({
                        "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 15, "completion_tokens": 500 }
                    })
                ));
            } else if mode == "temp-07" {
                frames.push(format!(
                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                    json!({ "choices": [{ "index": 0, "delta": { "content": "hi" } }] }),
                    json!({
                        "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 12, "completion_tokens": 8 }
                    })
                ));
            } else {
                // No usage frame -> fallback estimated tokens (16 chars / 4 = 4 completion tokens)
                frames.push(format!(
                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                    json!({ "choices": [{ "index": 0, "delta": { "content": "0123456789abcdef" } }] }),
                    json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] })
                ));
            }

            let sse = frames.join("");
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream; charset=utf-8")
                .body(axum::body::Body::from(sse))
                .unwrap()
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    // Create key with tpm_limit = 600
    let key_resp = client
        .post(format!("{base_url}/admin/keys"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "name": "tpm-stream-key",
            "rpm_limit": 100,
            "rpd_limit": 100,
            "tpm_limit": 600
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(key_resp.status(), StatusCode::CREATED);
    let key_json: Value = key_resp.json().await.unwrap();
    let raw_key = key_json["raw_key"].as_str().unwrap().to_string();

    // 1. >32KB SSE stream records 515 tokens in request_logs & TPM, skips exact_cache
    let r1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "large-sse" }],
            "temperature": 0,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let _ = r1.text().await.unwrap();
    wait_for_request_logs_count(&state, 1).await;

    // 2. temperature: 0.7 (uncacheable) SSE stream records 20 tokens
    let r2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "temp-07" }],
            "temperature": 0.7,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.headers().get("x-gw-cache-status").unwrap(), "BYPASS");
    let _ = r2.text().await.unwrap();
    wait_for_request_logs_count(&state, 2).await;

    // 3. No-usage SSE stream records fallback tokens (est_prompt_tokens + 4)
    let r3 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "no-usage" }],
            "temperature": 0.7,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let _ = r3.text().await.unwrap();
    wait_for_request_logs_count(&state, 3).await;

    let (cache_count, tokens_list): (i64, Vec<(i64, i64)>) = state
        .with_db(|conn| {
            let c: i64 = conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0))?;
            let mut stmt = conn.prepare(
                "SELECT prompt_tokens, completion_tokens FROM request_logs ORDER BY rowid ASC",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let mut list = Vec::new();
            for row in rows {
                list.push(row?);
            }
            Ok((c, list))
        })
        .unwrap();
    assert_eq!(cache_count, 0);
    assert_eq!(tokens_list[0], (15, 500));
    assert_eq!(tokens_list[1], (12, 8));
    assert!(tokens_list[2].0 > 0);
    assert_eq!(tokens_list[2].1, 4);

    // 4. Total TPM now > 550; next request with large input exceeds tpm_limit = 600 -> 429
    let r4 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "b".repeat(400) }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn scenario_11_provider_health_circuit_breaker_and_midstream_error_telemetry() {
    let step = Arc::new(AtomicUsize::new(0));
    let shared_step = Arc::clone(&step);

    let upstream_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|State(counter): State<Arc<AtomicUsize>>| async move {
                let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
                match n {
                    // Fail 1 & 2: HTTP 500
                    1 | 2 => (StatusCode::INTERNAL_SERVER_ERROR, "upstream down").into_response(),
                    // Fail 3: SSE stream with mid-stream JSON {"error": ...}
                    3 => Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream; charset=utf-8")
                        .body(axum::body::Body::from(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n\ndata: {\"error\":{\"message\":\"died\"}}\n\ndata: [DONE]\n\n",
                        ))
                        .unwrap(),
                    // Fail 4: HTTP 503
                    4 => (StatusCode::SERVICE_UNAVAILABLE, "overloaded").into_response(),
                    // Call 5: Success
                    _ => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "id": "chatcmpl-recover",
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": "Qwen/Qwen3.5-9B",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "recovered" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9 }
                        })),
                    )
                        .into_response(),
                }
            }),
        )
        .with_state(shared_step);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "cb-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let read_health = || {
        state
            .with_db(|conn| {
                conn.query_row(
                    "SELECT circuit_state, consecutive_failures, cooldown_until, daily_requests, last_error_code
                     FROM provider_health WHERE provider = 'local-llm'",
                    [],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, i64>(2)?,
                            r.get::<_, i64>(3)?,
                            r.get::<_, Option<String>>(4)?,
                        ))
                    },
                )
            })
            .unwrap()
    };

    // Failure 1 & 2 -> CLOSED with consecutive_failures = 2, daily_requests = 0
    for _ in 0..2 {
        let r = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth(&raw_key)
            .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_GATEWAY);
    }
    let (st2, fail2, cd2, req2, _) = read_health();
    assert_eq!(st2, "CLOSED");
    assert_eq!(fail2, 2);
    assert_eq!(cd2, 0);
    assert_eq!(req2, 0);

    // Failure 3 (mid-stream SSE error) -> OPEN with consecutive_failures = 3
    let r3 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let _ = r3.text().await.unwrap();
    wait_for_request_logs_count(&state, 3).await;

    let (st3, fail3, cd3, req3, err3) = read_health();
    assert_eq!(st3, "OPEN");
    assert_eq!(fail3, 3);
    assert!(cd3 > 0);
    assert_eq!(req3, 0);
    assert_eq!(err3.as_deref(), Some("upstream_stream_error"));

    let (log3_status, log3_err): (i64, Option<String>) = state
        .with_db(|conn| {
            conn.query_row(
                "SELECT status_code, error_code FROM request_logs ORDER BY rowid DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
        })
        .unwrap();
    assert_eq!(log3_status, 502);
    assert_eq!(log3_err.as_deref(), Some("upstream_stream_error"));

    // Failure 4 -> OPEN, consecutive_failures = 4, cooldown increases (120s vs 60s)
    let r4 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::BAD_GATEWAY);
    let (st4, fail4, cd4, req4, _) = read_health();
    assert_eq!(st4, "OPEN");
    assert_eq!(fail4, 4);
    assert!(cd4 >= cd3 + 50);
    assert_eq!(req4, 0);

    // Success 5 -> resets to CLOSED, consecutive_failures = 0, cooldown_until = 0, daily_requests = 1
    let r5 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r5.status(), StatusCode::OK);
    let (st5, fail5, cd5, req5, err5) = read_health();
    assert_eq!(st5, "CLOSED");
    assert_eq!(fail5, 0);
    assert_eq!(cd5, 0);
    assert_eq!(req5, 1);
    assert!(err5.is_none());
}

#[tokio::test]
async fn scenario_12_ttft_and_idle_chunk_timeouts_return_504() {
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(|body: Bytes| async move {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
            let mode = parsed["messages"][0]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();

            if mode == "slow-json" || mode == "slow-ttft-sse" {
                tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                return (
                    StatusCode::OK,
                    axum::Json(json!({
                        "id": "late",
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": "late" } }]
                    })),
                )
                    .into_response();
            }

            // slow-idle-sse: first chunk immediately, second chunk stalls beyond idle_chunk_timeout
            let stream = async_stream_chunks();
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream; charset=utf-8")
                .body(axum::body::Body::from_stream(stream))
                .unwrap()
        }),
    );

    fn async_stream_chunks()
    -> impl futures_util::Stream<Item = Result<Bytes, std::convert::Infallible>> + Send + 'static
    {
        futures_util::stream::unfold(0u8, |step| async move {
            match step {
                0 => Some((
                    Ok(Bytes::from_static(
                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"}}]}\n\n",
                    )),
                    1,
                )),
                1 => {
                    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                    Some((Ok(Bytes::from_static(b"data: [DONE]\n\n")), 2))
                }
                _ => None,
            }
        })
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ttft_timeout_ms: 120,
        idle_chunk_timeout_ms: 120,
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "timeout-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // 1. Non-streaming TTFT timeout -> HTTP 504
    let r_json = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "slow-json" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_json.status(), StatusCode::GATEWAY_TIMEOUT);
    let err_json: Value = r_json.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "upstream_timeout");

    // 2. Streaming TTFT timeout -> HTTP 504
    let r_sse_ttft = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "slow-ttft-sse" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sse_ttft.status(), StatusCode::GATEWAY_TIMEOUT);
    let err_ttft: Value = r_sse_ttft.json().await.unwrap();
    assert_eq!(err_ttft["error"]["code"], "upstream_timeout");

    // 3. Streaming idle-chunk timeout -> SSE upstream_timeout frame + 504 telemetry
    let r_idle = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "slow-idle-sse" }],
            "temperature": 0,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_idle.status(), StatusCode::OK);
    let idle_text = r_idle.text().await.unwrap();
    assert!(idle_text.contains("first"));
    assert!(idle_text.contains("upstream_timeout"));
    assert!(idle_text.contains("data: [DONE]"));

    wait_for_request_logs_count(&state, 3).await;
    let (statuses, cache_count): (Vec<(i64, Option<String>)>, i64) = state
        .with_db(|conn| {
            let mut stmt = conn
                .prepare("SELECT status_code, error_code FROM request_logs ORDER BY rowid ASC")?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            let c: i64 = conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0))?;
            Ok((out, c))
        })
        .unwrap();
    assert_eq!(cache_count, 0);
    for (st, code) in statuses {
        assert_eq!(st, 504);
        assert_eq!(code.as_deref(), Some("upstream_timeout"));
    }
}

#[tokio::test]
async fn scenario_13_prompts_mode_override_conflict_409_and_eval_prompt_invalid() {
    let (base_url, _) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "prompt-hardening", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // 1. POST /admin/prompts duplicate version -> 409 Conflict
    let p1 = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "strict-eval",
            "version": 1,
            "system_template": "PROMPT_TEMPLATE_SYS"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(p1.status(), StatusCode::CREATED);

    let p_dup = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "strict-eval",
            "version": 1,
            "system_template": "DUP"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(p_dup.status(), StatusCode::CONFLICT);
    let dup_json: Value = p_dup.json().await.unwrap();
    assert_eq!(dup_json["error"]["code"], "conflict");

    // 2. Invalid X-GW-Prompt-Mode -> 400 invalid_request
    let bad_mode = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .header("x-gw-prompt", "strict-eval")
        .header("x-gw-prompt-mode", "bogus")
        .json(&json!({
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_mode.status(), StatusCode::BAD_REQUEST);
    let bad_mode_json: Value = bad_mode.json().await.unwrap();
    assert_eq!(bad_mode_json["error"]["code"], "invalid_request");

    // 3. X-GW-Prompt-Mode: override strips caller system messages (verified via inspectable live upstream)
    let captured_msgs: Arc<std::sync::Mutex<Vec<Value>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured_msgs);
    let inspect_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |body: Bytes| {
            let cap = Arc::clone(&cap_clone);
            async move {
                let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                *cap.lock().unwrap() = parsed["messages"].as_array().cloned().unwrap_or_default();
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "id": "chatcmpl-ovr",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "Qwen/Qwen3.5-9B",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "not-json-at-all" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
                    })),
                )
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, inspect_upstream).await.unwrap();
    });

    let (live_url, _) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;
    let live_key_val = create_virtual_key(&client, &live_url, "live-prompt-key", 100, None).await;
    let live_key = live_key_val["raw_key"].as_str().unwrap().to_string();
    client
        .post(format!("{live_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "strict-eval",
            "version": 1,
            "system_template": "PROMPT_TEMPLATE_SYS"
        }))
        .send()
        .await
        .unwrap();

    let ovr_resp = client
        .post(format!("{live_url}/v1/chat/completions"))
        .bearer_auth(&live_key)
        .header("x-gw-prompt", "strict-eval")
        .header("x-gw-prompt-mode", "override")
        .json(&json!({
            "messages": [
                { "role": "system", "content": "CALLER_SYS_SHOULD_BE_REMOVED" },
                { "role": "user", "content": "hello" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ovr_resp.status(), StatusCode::OK);
    let sent_msgs = captured_msgs.lock().unwrap().clone();
    assert_eq!(sent_msgs.len(), 2);
    assert_eq!(sent_msgs[0]["role"], "system");
    assert_eq!(sent_msgs[0]["content"], "PROMPT_TEMPLATE_SYS");
    assert_eq!(sent_msgs[1]["role"], "user");
    assert_eq!(sent_msgs[1]["content"], "hello");

    // 4. gateway_eval_prompt returns schema_valid: false when response fails expected_schema
    let eval_bad = client
        .post(format!("{live_url}/mcp"))
        .bearer_auth(&live_key)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "gateway_eval_prompt",
                "arguments": {
                    "prompt_slug": "strict-eval@v1",
                    "sample_input": "hello",
                    "expected_schema": {
                        "type": "object",
                        "required": ["answer"],
                        "properties": { "answer": { "type": "string" } }
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(eval_bad.status(), StatusCode::OK);
    let eval_json: Value = eval_bad.json().await.unwrap();
    assert_eq!(eval_json["result"]["isError"], true);
    assert_eq!(
        eval_json["result"]["structuredContent"]["schema_valid"],
        false
    );
}

#[tokio::test]
async fn scenario_14_non_canonical_modifiers_and_max_completion_tokens_cache_parity() {
    let (upstream_url, upstream_hits) = spawn_mock_openai_upstream().await;
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: upstream_url,
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "cache-parity-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let messages = vec![json!({ "role": "user", "content": "cache parity check" })];

    // 1. Seed L1 with temperature: 0, max_tokens: 128 -> MISS -> writes L1
    let r_seed = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_seed.status(), StatusCode::OK);
    assert_eq!(r_seed.headers().get("x-gw-cache-status").unwrap(), "MISS");
    wait_for_exact_cache_count(&state, 1).await;
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 2. max_completion_tokens: 128 alone maps to CanonicalCacheInput.max_tokens -> HIT-L1
    let r_mct_only = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": 128,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_mct_only.status(), StatusCode::OK);
    assert_eq!(
        r_mct_only.headers().get("x-gw-cache-status").unwrap(),
        "HIT-L1"
    );
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 3. Matching max_tokens + max_completion_tokens + null modifiers -> HIT-L1
    let r_mct_match = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
            "max_completion_tokens": 128,
            "top_p": null,
            "seed": null,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_mct_match.status(), StatusCode::OK);
    assert_eq!(
        r_mct_match.headers().get("x-gw-cache-status").unwrap(),
        "HIT-L1"
    );
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 4. Conflicting max_completion_tokens != max_tokens -> BYPASS
    let r_mct_conflict = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
            "max_completion_tokens": 256,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_mct_conflict.status(), StatusCode::OK);
    assert_eq!(
        r_mct_conflict.headers().get("x-gw-cache-status").unwrap(),
        "BYPASS"
    );
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

    // 5. Every NON_CANONICAL_MODIFIER bypasses L1 read
    let modifiers: Vec<(&str, Value)> = vec![
        ("top_p", json!(0.9)),
        ("stop", json!(["\n"])),
        ("presence_penalty", json!(0.2)),
        ("frequency_penalty", json!(0.1)),
        ("logit_bias", json!({ "100": -1 })),
        ("logprobs", json!(true)),
        ("top_logprobs", json!(3)),
        ("seed", json!(42)),
        ("parallel_tool_calls", json!(false)),
        ("reasoning_effort", json!("low")),
    ];
    for (idx, (field, val)) in modifiers.iter().enumerate() {
        let mut req_body = json!({
            "model": "auto:fastest",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
            "stream": false
        });
        req_body
            .as_object_mut()
            .unwrap()
            .insert((*field).to_string(), val.clone());
        let resp = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth(&raw_key)
            .json(&req_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "modifier {field} failed");
        assert_eq!(
            resp.headers().get("x-gw-cache-status").unwrap(),
            "BYPASS",
            "modifier {field} should bypass L1"
        );
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 3 + idx);
    }

    // 6. Fresh prompt with seed: 42 bypasses L1 write as well
    let fresh_messages = vec![json!({ "role": "user", "content": "fresh uncached prompt" })];
    let r_write_bypass = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": fresh_messages,
            "temperature": 0,
            "seed": 7,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_write_bypass.status(), StatusCode::OK);
    assert_eq!(
        r_write_bypass.headers().get("x-gw-cache-status").unwrap(),
        "BYPASS"
    );

    // Repeating without seed must be a MISS (never written by previous BYPASS)
    let r_after_bypass = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": fresh_messages,
            "temperature": 0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_after_bypass.status(), StatusCode::OK);
    assert_eq!(
        r_after_bypass.headers().get("x-gw-cache-status").unwrap(),
        "MISS"
    );
}

#[tokio::test]
async fn scenario_15_schema_enum_numeric_equivalence_and_nfc_unicode() {
    let nfd_label = "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t";
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            let content = json!({
                "score": 1.0,
                "label": nfd_label
            })
            .to_string();
            (
                StatusCode::OK,
                axum::Json(json!({
                    "id": "chatcmpl-enum",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "Qwen/Qwen3.5-9B",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }
                })),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "enum-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": [{ "role": "user", "content": "enum parity check" }],
            "temperature": 0,
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "enum_parity",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "required": ["score", "label"],
                        "properties": {
                            "score": { "enum": [1, 2] },
                            "label": { "enum": ["Tiếng Việt"] }
                        },
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Schema validation passed (1 == 1.0 and NFD == NFC), so completion is cached in L1
    wait_for_exact_cache_count(&state, 1).await;
}

#[tokio::test]
async fn scenario_16_mid_stream_upstream_error_logs_status_502() {
    let err_upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async move {
            let s = futures_util::stream::unfold(0u8, |step| async move {
                match step {
                    0 => Some((
                        Ok::<Bytes, std::io::Error>(Bytes::from_static(
                            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk1\"}}]}\n\n",
                        )),
                        1,
                    )),
                    1 => {
                        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                        Some((
                            Err(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "simulated mid-stream disconnect",
                            )),
                            2,
                        ))
                    }
                    _ => None,
                }
            });
            axum::response::Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(s))
                .unwrap()
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, err_upstream).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ttft_timeout_ms: 2_000,
        idle_chunk_timeout_ms: 2_000,
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "stream-502-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let res = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "model": "auto:fastest",
            "messages": [{ "role": "user", "content": "mid stream disconnect" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.text().await.unwrap();
    assert!(body.contains("upstream_stream_error"));

    wait_for_request_logs_count(&state, 1).await;
    let (status_code, error_code): (i64, Option<String>) = state
        .with_db(|conn| {
            conn.query_row(
                "SELECT status_code, error_code FROM request_logs LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
        })
        .unwrap();
    assert_eq!(status_code, 502);
    assert_eq!(error_code.as_deref(), Some("upstream_stream_error"));
}

#[tokio::test]
async fn admin_prompt_patch_validates_body_returns_404_405_and_updates_active_state() {
    let (base_url, _state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let p1_res = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "patch-test",
            "version": 1,
            "system_template": "system v1",
            "default_route": "auto:smart"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(p1_res.status(), StatusCode::CREATED);
    let p1: Value = p1_res.json().await.unwrap();
    let p1_id = p1["id"].as_str().unwrap().to_string();

    let p2_res = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "patch-test",
            "version": 2,
            "system_template": "system v2",
            "default_route": "auto:smart"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(p2_res.status(), StatusCode::CREATED);
    let p2: Value = p2_res.json().await.unwrap();
    let p2_id = p2["id"].as_str().unwrap().to_string();

    // Unsupported method -> 405
    let method_err = client
        .get(format!("{base_url}/admin/prompts/{p2_id}"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(method_err.status(), StatusCode::METHOD_NOT_ALLOWED);

    // Invalid payloads -> 400
    for bad_body in [
        json!({}),
        json!({ "is_active": "false" }),
        json!({ "is_active": false, "system_template": "mutated" }),
    ] {
        let bad = client
            .patch(format!("{base_url}/admin/prompts/{p2_id}"))
            .bearer_auth(ADMIN_TOKEN)
            .json(&bad_body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            bad.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for body {bad_body}"
        );
    }

    // Missing ID -> 404
    let missing = client
        .patch(format!("{base_url}/admin/prompts/prm_nonexistent"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({ "is_active": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);

    // Valid PATCH -> 200 and updated record
    let patched = client
        .patch(format!("{base_url}/admin/prompts/{p2_id}"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({ "is_active": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(patched.status(), StatusCode::OK);
    let patched_json: Value = patched.json().await.unwrap();
    assert_eq!(patched_json["id"], p2_id);
    assert_eq!(patched_json["prompt_ref"], "patch-test@v2");
    assert_eq!(patched_json["is_active"], false);

    // Active listing now returns only v1
    let active_list: Value = client
        .get(format!("{base_url}/admin/prompts?slug=patch-test"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let active_prompts = active_list["prompts"].as_array().unwrap();
    assert_eq!(active_prompts.len(), 1);
    assert_eq!(active_prompts[0]["id"], p1_id);
    assert_eq!(active_prompts[0]["is_active"], true);
}

#[tokio::test]
async fn migration_0006_adds_warm_until_idempotently_and_upgrades_0005_db() {
    let db_path = temp_db_path("mig0006");
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open pre-0006 sqlite");
        for sql in [
            include_str!("../../../worker/migrations/0001_core_auth_and_limits.sql"),
            include_str!("../../../worker/migrations/0002_cache_and_provider_health.sql"),
            include_str!("../../../worker/migrations/0003_prompts_experiments_and_telemetry.sql"),
            include_str!("../../../worker/migrations/0004_flywheel_and_model_registry.sql"),
            include_str!("../../../worker/migrations/0005_m3_flywheel_registry.sql"),
        ] {
            conn.execute_batch(sql).expect("apply 0001..0005");
        }
    }

    let (_router, state) = build_app(LocalConfig {
        sqlite_path: db_path.to_string_lossy().to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .expect("LocalDb::open upgrades 0005 -> 0006");

    let has_warm_until: bool = state
        .with_db(|conn| {
            let mut stmt = conn.prepare("PRAGMA table_info(provider_health)")?;
            let cols = stmt.query_map([], |row| row.get::<_, String>(1))?;
            for c in cols {
                if c? == "warm_until" {
                    return Ok(true);
                }
            }
            Ok(false)
        })
        .expect("inspect provider_health");
    assert!(has_warm_until, "migration 0006 must add warm_until");
    drop(state);

    // Re-opening must be idempotent
    let (_router2, _state2) = build_app(LocalConfig {
        sqlite_path: db_path.to_string_lossy().to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .expect("second open with 0006 is idempotent");

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
    let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));
}

#[tokio::test]
async fn memory_l1_bytes_cache_hit_sse_reuse_purge_and_sync_revoke_invalidation() {
    let (upstream_url, upstream_hits) = spawn_mock_openai_upstream().await;
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: upstream_url,
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "mem-l1-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();
    let key_id = created["id"].as_str().unwrap().to_string();

    let messages = vec![json!({ "role": "user", "content": "memory l1 test" })];
    let json_req = json!({
        "model": "auto:fastest",
        "messages": messages,
        "temperature": 0,
        "stream": false
    });

    // 1. MISS populates both SQLite exact_cache and in-memory ResponseCache
    let r1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(state.response_cache.stats().0, 1);
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 2. JSON HIT-L1 served from memory ResponseCache; stream HIT-L1 initializes & reuses sse_bytes
    let r2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    let sse_req = json!({
        "model": "auto:fastest",
        "messages": messages,
        "temperature": 0,
        "stream": true
    });
    let r3 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&sse_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r3.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    let sse_body_1 = r3.text().await.unwrap();
    assert!(sse_body_1.contains("json-reply-1"));

    let r4 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&sse_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r4.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    let sse_body_2 = r4.text().await.unwrap();
    assert_eq!(sse_body_1, sse_body_2);
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 3. Purge clears BOTH SQLite exact_cache and in-memory ResponseCache
    let purge = client
        .post(format!("{base_url}/admin/cache/purge"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(purge.status(), StatusCode::OK);
    assert_eq!(state.response_cache.stats(), (0, 0));

    let r5 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r5.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 2);

    // 4. Key revocation synchronously invalidates AuthCache -> immediate 401 within TTL
    let revoke = client
        .delete(format!("{base_url}/admin/keys/{key_id}"))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(revoke.status(), StatusCode::OK);

    let after_revoke = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json_req)
        .send()
        .await
        .unwrap();
    assert_eq!(after_revoke.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn cache_control_no_store_bypasses_body_memo_read_and_write() {
    let (upstream_url, upstream_hits) = spawn_mock_openai_upstream().await;
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: upstream_url,
        llm_model: "Qwen/Qwen3.5-9B".to_string(),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "no-store-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // 1. Seed cache and BodyMemoCache with a normal cacheable request
    let cached_body = json!({
        "model": "auto:fastest",
        "messages": [{ "role": "user", "content": "cache-control test" }],
        "temperature": 0,
        "stream": false
    });
    let r1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&cached_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    // 2. Identical body + Cache-Control: private, NO-STORE must bypass BodyMemoCache & L1 read
    for hdr_val in ["no-store", "private, NO-STORE"] {
        let r_bypass = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth(&raw_key)
            .header("cache-control", hdr_val)
            .json(&cached_body)
            .send()
            .await
            .unwrap();
        assert_eq!(r_bypass.status(), StatusCode::OK);
        assert_eq!(
            r_bypass.headers().get("x-gw-cache-status").unwrap(),
            "BYPASS"
        );
    }
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 3);

    // 3. Lookalike directives must NOT bypass
    for lookalike in ["x-no-store", "no-store-extra"] {
        let r_hit = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth(&raw_key)
            .header("cache-control", lookalike)
            .json(&cached_body)
            .send()
            .await
            .unwrap();
        assert_eq!(r_hit.status(), StatusCode::OK);
        assert_eq!(r_hit.headers().get("x-gw-cache-status").unwrap(), "HIT-L1");
    }
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 3);

    // 4. Fresh prompt with Cache-Control: no-store must NOT write to exact_cache
    let fresh_body = json!({
        "model": "auto:fastest",
        "messages": [{ "role": "user", "content": "fresh no-store write check" }],
        "temperature": 0,
        "stream": false
    });
    let r_no_write = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .header("cache-control", "no-store")
        .json(&fresh_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r_no_write.status(), StatusCode::OK);
    assert_eq!(
        r_no_write.headers().get("x-gw-cache-status").unwrap(),
        "BYPASS"
    );

    let r_after = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&fresh_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r_after.status(), StatusCode::OK);
    assert_eq!(r_after.headers().get("x-gw-cache-status").unwrap(), "MISS");
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 5);
    wait_for_exact_cache_count(&state, 2).await;
}

#[tokio::test]
async fn non_streaming_body_uses_idle_chunk_timeout_and_sse_event_error_aborts_cache() {
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(|body: Bytes| async move {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
            let mode = parsed["messages"][0]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();

            if mode == "slow-body-ok" {
                let payload = json!({
                    "id": "chatcmpl-chunked-ok",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "Qwen/Qwen3.5-9B",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "chunked-body-ok" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8 }
                })
                .to_string();
                let bytes = payload.into_bytes();
                let third = bytes.len() / 3;
                let p1 = Bytes::copy_from_slice(&bytes[..third]);
                let p2 = Bytes::copy_from_slice(&bytes[third..third * 2]);
                let p3 = Bytes::copy_from_slice(&bytes[third * 2..]);
                let stream = futures_util::stream::unfold(0u8, move |step| {
                    let c1 = p1.clone();
                    let c2 = p2.clone();
                    let c3 = p3.clone();
                    async move {
                        match step {
                            0 => Some((Ok::<Bytes, std::convert::Infallible>(c1), 1)),
                            1 => {
                                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                                Some((Ok(c2), 2))
                            }
                            2 => {
                                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                                Some((Ok(c3), 3))
                            }
                            _ => None,
                        }
                    }
                });
                return Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from_stream(stream))
                    .unwrap();
            }

            if mode == "slow-body-stall" {
                let stream = futures_util::stream::unfold(0u8, |step| async move {
                    match step {
                        0 => Some((
                            Ok::<Bytes, std::convert::Infallible>(Bytes::from_static(b"{\"id\":")),
                            1,
                        )),
                        1 => {
                            tokio::time::sleep(std::time::Duration::from_millis(320)).await;
                            Some((Ok(Bytes::from_static(b"\"late\"}")), 2))
                        }
                        _ => None,
                    }
                });
                return Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from_stream(stream))
                    .unwrap();
            }

            // mode == "sse-event-error"
            let sse_stream = futures_util::stream::iter([
                Ok::<Bytes, std::convert::Infallible>(Bytes::from_static(
                    b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: error\ndata: {\"message\":\"downstream boom\"}\n\ndata: [DONE]\n\n",
                )),
            ]);
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(sse_stream))
                .unwrap()
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, upstream_app).await.unwrap();
    });

    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        llm_base_url: format!("http://{upstream_addr}/v1"),
        mock_upstream: false,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ttft_timeout_ms: 110,
        idle_chunk_timeout_ms: 200,
        ..LocalConfig::default()
    })
    .await;

    let client = Client::new();
    let created = create_virtual_key(&client, &base_url, "chunk-timeout-key", 100, None).await;
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    // 1. Total transfer ~160ms > ttft_timeout_ms (110ms), but each gap ~80ms < idle_chunk_timeout_ms (200ms) -> 200 OK
    let r_ok = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "slow-body-ok" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let ok_json: Value = r_ok.json().await.unwrap();
    assert_eq!(
        ok_json["choices"][0]["message"]["content"],
        "chunked-body-ok"
    );

    // 2. Body chunk stalls 320ms > idle_chunk_timeout_ms (200ms) -> 504 upstream_timeout
    let r_stall = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "slow-body-stall" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_stall.status(), StatusCode::GATEWAY_TIMEOUT);
    let stall_err: Value = r_stall.json().await.unwrap();
    assert_eq!(stall_err["error"]["code"], "upstream_timeout");

    // 3. SSE event: error aborts cache capture and logs status 502 upstream_stream_error
    let r_sse = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&raw_key)
        .json(&json!({
            "messages": [{ "role": "user", "content": "sse-event-error" }],
            "temperature": 0,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sse.status(), StatusCode::OK);
    let _ = r_sse.text().await.unwrap();

    wait_for_request_logs_count(&state, 3).await;
    let (cache_count, logs): (i64, Vec<(i64, Option<String>)>) = state
        .with_db(|conn| {
            let c: i64 = conn.query_row("SELECT COUNT(*) FROM exact_cache", [], |r| r.get(0))?;
            let mut stmt = conn
                .prepare("SELECT status_code, error_code FROM request_logs ORDER BY rowid ASC")?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok((c, out))
        })
        .unwrap();
    assert_eq!(
        cache_count, 1,
        "only slow-body-ok caches; event: error stream must not cache"
    );
    assert_eq!(logs[0], (200, None));
    assert_eq!(logs[1], (504, Some("upstream_timeout".to_string())));
    assert_eq!(logs[2], (502, Some("upstream_stream_error".to_string())));
}

#[tokio::test]
async fn live_cost_accounting_persists_request_logs_and_enforces_402_budget_exceeded() {
    let (base_url, state) = spawn_gateway(LocalConfig {
        sqlite_path: ":memory:".to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    })
    .await;

    // Give ten_default a tiny daily budget that a single mock completion exceeds (~$0.0000045)
    let now_sec = gw_local::db::unix_now_sec();
    state
        .with_db(|conn| {
            conn.execute(
                "INSERT INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
                 VALUES ('ten_budget', 'Budget Tenant', 'free', 'standard', 0.000003, 1, ?1)",
                [now_sec],
            )
        })
        .unwrap();

    let client = Client::new();
    let mut keys = Vec::new();
    for name in ["budget-k1", "budget-k2"] {
        let resp = client
            .post(format!("{base_url}/admin/keys"))
            .bearer_auth(ADMIN_TOKEN)
            .json(&json!({
                "name": name,
                "tenant_id": "ten_budget",
                "rpm_limit": 100,
                "rpd_limit": 500,
                "tpm_limit": 40000
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let val: Value = resp.json().await.unwrap();
        keys.push(val["raw_key"].as_str().unwrap().to_string());
    }

    // First request succeeds and records real non-zero estimated_cost_usd
    let r1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&keys[0])
        .json(&json!({
            "messages": [{ "role": "user", "content": "hello budget" }],
            "temperature": 0.7,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);

    wait_for_request_logs_count(&state, 1).await;
    let logged_cost: f64 = state
        .with_db(|conn| {
            conn.query_row(
                "SELECT estimated_cost_usd FROM request_logs WHERE tenant_id = 'ten_budget' LIMIT 1",
                [],
                |r| r.get(0),
            )
        })
        .unwrap();
    assert!(
        logged_cost > 0.000003,
        "expected persisted estimated_cost_usd > 0.000003, got {logged_cost}"
    );

    // Second request using a DIFFERENT key of the same tenant immediately gets 402 budget_exceeded
    let r2 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&keys[1])
        .json(&json!({
            "messages": [{ "role": "user", "content": "over budget" }],
            "temperature": 0.7,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::PAYMENT_REQUIRED);
    let err_json: Value = r2.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "budget_exceeded");
}
