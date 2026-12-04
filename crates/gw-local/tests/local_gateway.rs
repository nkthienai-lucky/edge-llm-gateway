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

    let (tables, tenant_exists): (BTreeSet<String>, bool) = state2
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
            Ok((set, has_default == 1))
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
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;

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
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;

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
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;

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
