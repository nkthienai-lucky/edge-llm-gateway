use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Redirect};
use axum::routing::{get, post};
use clap::Parser;
use gw_cli::control::{Cli, KeyCommands, execute_command, run_key_create};
use gw_cli::load_test::{LoadTestConfig, LoadTestMode, execute_load_test, run_load_test};
use gw_local::{LocalConfig, build_app};
use serde_json::{Value, json};
use tokio::net::TcpListener;

const ADMIN_TOKEN: &str = "loadtest-admin-token-0123456789";
const KEY_PEPPER: &str = "loadtest-key-pepper-0123456789";

fn temp_db_path(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "gw_cli_load_{label}_{}_{nanos}.db",
        std::process::id()
    ))
}

async fn spawn_local_gateway(label: &str) -> (String, String, std::path::PathBuf) {
    let db_path = temp_db_path(label);
    let cfg = LocalConfig {
        sqlite_path: db_path.to_string_lossy().to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    };
    let (router, _state) = build_app(cfg).expect("build_app succeeds");
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let base_url = format!("http://{addr}");

    // Create a high-quota virtual key for load testing against gw-local.
    let key_cmd = Cli::try_parse_from([
        "gw-cli",
        "key",
        "create",
        "--url",
        &base_url,
        "--admin-token",
        ADMIN_TOKEN,
        "--name",
        "load-test-key",
        "--rpm",
        "1000",
        "--rpd",
        "10000",
        "--tpm",
        "1000000",
    ])
    .unwrap();
    let out = match key_cmd.command {
        gw_cli::control::Commands::Key {
            command:
                KeyCommands::Create {
                    url,
                    admin_token,
                    name,
                    rpm,
                    rpd,
                    tpm,
                    allowed_routes,
                },
        } => run_key_create(
            &url,
            &admin_token,
            &name,
            rpm,
            rpd,
            tpm,
            allowed_routes.as_deref(),
        )
        .await
        .unwrap(),
        _ => unreachable!(),
    };
    assert!(out.success, "key create failed: {}", out.stderr);
    let key_json: Value = serde_json::from_str(&out.stdout).unwrap();
    let api_key = key_json["raw_key"].as_str().unwrap().to_string();

    (base_url, api_key, db_path)
}

#[tokio::test]
async fn load_test_health_models_and_cache_only_against_gw_local() {
    let (base_url, api_key, db_path) = spawn_local_gateway("hm_cache").await;

    let hm_cli = Cli::try_parse_from([
        "gw-cli",
        "load-test",
        "--url",
        &base_url,
        "--api-key",
        &api_key,
        "--mode",
        "health-models",
        "--vus",
        "4",
        "--requests",
        "20",
    ])
    .unwrap();
    let hm_out = execute_command(hm_cli.command).await.unwrap();
    assert!(hm_out.success, "health-models failed: {}", hm_out.stderr);
    let hm_summary: Value = serde_json::from_str(&hm_out.stdout).unwrap();
    assert_eq!(hm_summary["mode"], "health-models");
    assert_eq!(hm_summary["total_requests"], 20);
    assert_eq!(hm_summary["ok_2xx"], 20);
    assert_eq!(hm_summary["errors_5xx"], 0);
    assert_eq!(hm_summary["error_1102"], 0);
    assert_eq!(hm_summary["passed"], true);
    assert!(!hm_out.stdout.contains(&api_key));

    // Cache-only mode should produce L1 hits after the warmup cache fill.
    let cache_summary = execute_load_test(&LoadTestConfig {
        url: base_url.clone(),
        api_key: api_key.clone(),
        vus: 3,
        requests: 15,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 15.0,
        max_error_rate: 0.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(
        cache_summary.passed,
        "cache-only failed: {:?}",
        cache_summary.failures
    );
    assert_eq!(cache_summary.ok_2xx, 15);
    assert_eq!(
        cache_summary.cache_hits_l1, 15,
        "expected warmup to prime L1 so all 15 counted requests hit L1"
    );

    let _ = std::fs::remove_file(&db_path);
}

#[tokio::test]
async fn load_test_mixed_distribution_tracks_cache_headers_and_latencies() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_bodies);

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |axum::Json(body): axum::Json<Value>| {
            let seen = Arc::clone(&seen_clone);
            async move {
                let idx = {
                    let mut guard = seen.lock().unwrap();
                    let i = guard.len();
                    guard.push(body.clone());
                    i
                };
                let cache_status = if body.get("response_format").is_some() {
                    "BYPASS"
                } else if body.get("temperature").and_then(Value::as_f64) == Some(0.0) {
                    if idx.is_multiple_of(2) { "HIT-L1" } else { "HIT-L2" }
                } else {
                    "MISS"
                };
                let mut headers = HeaderMap::new();
                headers.insert("x-gw-cache-status", cache_status.parse().unwrap());
                (
                    StatusCode::OK,
                    headers,
                    axum::Json(json!({
                        "id": "chatcmpl-mock",
                        "choices": [{ "message": { "role": "assistant", "content": "{\"ok\":true,\"item_id\":1}" } }]
                    })),
                )
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let summary = execute_load_test(&LoadTestConfig {
        url: format!("http://{addr}"),
        api_key: "gw_live_mixed_secret_1234567890".to_string(),
        vus: 5,
        requests: 40,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 15.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: Some(5000.0),
        fail_on_1102: true,
    })
    .await
    .unwrap();

    assert!(summary.passed, "expected mixed test to pass: {summary:?}");
    assert_eq!(summary.total_requests, 40);
    assert_eq!(summary.ok_2xx, 40);
    assert_eq!(summary.cache_hits_l1 + summary.cache_hits_l2, 16);
    assert_eq!(summary.cache_misses, 20);
    assert_eq!(summary.cache_bypasses, 4);
    assert!(summary.p50_ms >= 0.0);
    assert!(summary.p95_ms >= summary.p50_ms);
    assert!(summary.p99_ms >= summary.p95_ms);
    assert!(summary.rps > 0.0);

    let bodies = seen_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 40);
    let schema_count = bodies
        .iter()
        .filter(|b| b.get("response_format").is_some())
        .count();
    let cacheable_count = bodies
        .iter()
        .filter(|b| {
            b.get("response_format").is_none()
                && b.get("temperature").and_then(Value::as_f64) == Some(0.0)
        })
        .count();
    let varied_count = bodies.len() - schema_count - cacheable_count;
    assert_eq!(cacheable_count, 16);
    assert_eq!(varied_count, 20);
    assert_eq!(schema_count, 4);

    for b in bodies.iter() {
        if b.get("response_format").is_some() {
            assert_eq!(b["max_tokens"], 256, "structured_json max_tokens");
        } else if b.get("temperature").and_then(Value::as_f64) == Some(0.0) {
            assert_eq!(b["max_tokens"], 64, "cacheable max_tokens");
        } else {
            assert_eq!(b["max_tokens"], 128, "varied max_tokens");
        }
    }
}

#[tokio::test]
async fn load_test_detects_error_1102_and_high_error_rate_and_p95_and_auth_failures() {
    let counter_1102 = Arc::new(AtomicUsize::new(0));
    let c1102 = Arc::clone(&counter_1102);

    let app = Router::new()
        .route(
            "/err1102/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&c1102);
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        (StatusCode::SERVICE_UNAVAILABLE, "error code: 1102").into_response()
                    } else if n == 1 {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            r#"{"outcome":"exceededCpu"}"#,
                        )
                            .into_response()
                    } else {
                        (StatusCode::OK, axum::Json(json!({ "ok": true }))).into_response()
                    }
                }
            }),
        )
        .route(
            "/err500/v1/chat/completions",
            post(|| async { (StatusCode::BAD_GATEWAY, "upstream 502 error").into_response() }),
        )
        .route(
            "/slow/v1/chat/completions",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(35)).await;
                (StatusCode::OK, axum::Json(json!({ "ok": true }))).into_response()
            }),
        )
        .route(
            "/unauth/health",
            get(|| async { (StatusCode::UNAUTHORIZED, "bad key").into_response() }),
        )
        .route(
            "/unauth/v1/models",
            get(|| async { (StatusCode::FORBIDDEN, "forbidden").into_response() }),
        )
        .route(
            "/partial_unauth/health",
            get(|| async {
                (StatusCode::OK, axum::Json(json!({ "status": "ok" }))).into_response()
            }),
        )
        .route(
            "/partial_unauth/v1/models",
            get(|| async { (StatusCode::UNAUTHORIZED, "bad key").into_response() }),
        )
        .route(
            "/all429/v1/chat/completions",
            post(|| async { (StatusCode::TOO_MANY_REQUESTS, "rate limited").into_response() }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base = format!("http://{addr}");

    // 1. Error 1102 fails when fail_on_1102 = true even with permissive max_error_rate
    let out_1102 = run_load_test(&LoadTestConfig {
        url: format!("{base}/err1102"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 20,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.50,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!out_1102.success);
    assert!(out_1102.stderr.contains("error_1102"));
    let parsed_1102: Value = serde_json::from_str(&out_1102.stdout).unwrap();
    assert_eq!(parsed_1102["error_1102"], 2);
    assert_eq!(parsed_1102["passed"], false);

    // 2. High error rate gate fails on 5xx > max_error_rate
    let err_rate_summary = execute_load_test(&LoadTestConfig {
        url: format!("{base}/err500"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 10,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!err_rate_summary.passed);
    assert_eq!(err_rate_summary.error_1102, 0);
    assert_eq!(err_rate_summary.errors_5xx, 10);
    assert!(
        err_rate_summary
            .failures
            .iter()
            .any(|f| f.contains("error_rate"))
    );

    // 3. p95 gate fails when latency exceeds max_p95_ms
    let p95_fail = execute_load_test(&LoadTestConfig {
        url: format!("{base}/slow"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 4,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: Some(5.0),
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!p95_fail.passed);
    assert!(p95_fail.failures.iter().any(|f| f.contains("p95_ms")));

    // 4. All 401/403 auth failures cause clean non-zero exit
    let unauth_out = run_load_test(&LoadTestConfig {
        url: format!("{base}/unauth"),
        api_key: "gw_live_bad_key_abcdef123456".to_string(),
        vus: 2,
        requests: 4,
        mode: LoadTestMode::HealthModels,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!unauth_out.success);
    assert!(unauth_out.stderr.contains("401/403"));

    // 5. Partial 401/403 (e.g., health-models where /health=200 and /v1/models=401) must ALSO fail
    let partial_unauth = execute_load_test(&LoadTestConfig {
        url: format!("{base}/partial_unauth"),
        api_key: "gw_live_bad_key_abcdef123456".to_string(),
        vus: 2,
        requests: 6,
        mode: LoadTestMode::HealthModels,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!partial_unauth.passed);
    assert_eq!(partial_unauth.ok_2xx, 3);
    assert_eq!(partial_unauth.auth_failures_401_403, 3);
    assert!(
        partial_unauth
            .failures
            .iter()
            .any(|f| f.contains("401/403"))
    );

    // 6. 100% 429 rate-limited (zero 2xx) must fail
    let all_429 = execute_load_test(&LoadTestConfig {
        url: format!("{base}/all429"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 4,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 1.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!all_429.passed);
    assert_eq!(all_429.ok_2xx, 0);
    assert_eq!(all_429.rate_limited_429, 4);
    assert!(all_429.failures.iter().any(|f| f.contains("zero 2xx")));
}

#[tokio::test]
async fn load_test_redacts_url_userinfo_query_secrets_and_api_key() {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::OK, axum::Json(json!({ "ok": true }))) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let secret_key = "gw_live_super_secret_value_9876543210";
    let out = run_load_test(&LoadTestConfig {
        url: format!("http://alice:hunter2@{addr}"),
        api_key: secret_key.to_string(),
        vus: 1,
        requests: 2,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();

    assert!(out.success, "unexpected stderr: {}", out.stderr);
    assert!(!out.stdout.contains("hunter2"));
    assert!(!out.stdout.contains("alice:"));
    assert!(!out.stdout.contains(secret_key));
    assert!(out.stdout.contains("gw_l...3210"));

    // Also verify query strings and userinfo are stripped on failing requests.
    let err_out = run_load_test(&LoadTestConfig {
        url: format!("http://alice:hunter2@{addr}/missing?token=secret_query_val"),
        api_key: secret_key.to_string(),
        vus: 1,
        requests: 1,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.02,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!err_out.success);
    assert!(!err_out.stdout.contains("hunter2"));
    assert!(!err_out.stdout.contains("alice:"));
    assert!(!err_out.stdout.contains("secret_query_val"));
    assert!(!err_out.stdout.contains(secret_key));
    assert!(!err_out.stderr.contains("hunter2"));
    assert!(!err_out.stderr.contains("secret_query_val"));
    assert!(!err_out.stderr.contains(secret_key));
}

#[tokio::test]
async fn load_test_hardening_gates_3xx_402_404_429_timeout_1102_and_warmup() {
    let redirect_target_hits = Arc::new(AtomicUsize::new(0));
    let r_hits = Arc::clone(&redirect_target_hits);

    let partial_429_counter = Arc::new(AtomicUsize::new(0));
    let p429 = Arc::clone(&partial_429_counter);

    let warmup_counter = Arc::new(AtomicUsize::new(0));
    let w_cnt = Arc::clone(&warmup_counter);

    let app = Router::new()
        .route(
            "/redir/v1/chat/completions",
            post(|| async { Redirect::temporary("/redir-target") }),
        )
        .route(
            "/redir-target",
            post(move || {
                let hits = Arc::clone(&r_hits);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        )
        .route(
            "/models_402/health",
            get(|| async { (StatusCode::OK, axum::Json(json!({ "status": "ok" }))) }),
        )
        .route(
            "/models_402/v1/models",
            get(|| async { (StatusCode::PAYMENT_REQUIRED, "payment required") }),
        )
        .route(
            "/models_404/health",
            get(|| async { (StatusCode::OK, axum::Json(json!({ "status": "ok" }))) }),
        )
        .route(
            "/models_404/v1/models",
            get(|| async { (StatusCode::NOT_FOUND, "not found") }),
        )
        .route(
            "/partial_429/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&p429);
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n.is_multiple_of(2) {
                        (StatusCode::TOO_MANY_REQUESTS, "rate limited").into_response()
                    } else {
                        (StatusCode::OK, axum::Json(json!({ "ok": true }))).into_response()
                    }
                }
            }),
        )
        .route(
            "/reqid_1102/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::BAD_GATEWAY,
                    axum::Json(json!({
                        "error": {
                            "code": "upstream_error",
                            "message": "upstream reset",
                            "request_id": "req-1102-abc"
                        }
                    })),
                )
            }),
        )
        .route(
            "/real_1102/v1/chat/completions",
            post(|| async { (StatusCode::SERVICE_UNAVAILABLE, "error code: 1102") }),
        )
        .route(
            "/warmup_cache/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&w_cnt);
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    let mut headers = HeaderMap::new();
                    let cache_val = if n == 0 { "MISS" } else { "HIT-L1" };
                    headers.insert("x-gw-cache-status", cache_val.parse().unwrap());
                    (StatusCode::OK, headers, axum::Json(json!({ "ok": true })))
                }
            }),
        )
        .route(
            "/warmup_unauth/v1/chat/completions",
            post(|| async { (StatusCode::UNAUTHORIZED, "bad key") }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base = format!("http://{addr}");

    // 1. 3xx redirect is blocked (Policy::none) and fails gate as OtherStatus
    let redir_summary = execute_load_test(&LoadTestConfig {
        url: format!("{base}/redir"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 4,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 1.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!redir_summary.passed);
    assert_eq!(redir_summary.errors_other_status, 4);
    assert_eq!(redirect_target_hits.load(Ordering::SeqCst), 0);
    assert!(
        redir_summary
            .failures
            .iter()
            .any(|f| f.contains("unexpected 3xx/4xx"))
    );

    // 2. 402 and 404 on /v1/models fail gate even when /health succeeds (ok_2xx > 0)
    for path in ["models_402", "models_404"] {
        let s = execute_load_test(&LoadTestConfig {
            url: format!("{base}/{path}"),
            api_key: "gw_live_secret_key_abcdef123456".to_string(),
            vus: 2,
            requests: 4,
            mode: LoadTestMode::HealthModels,
            route: "auto:fastest".to_string(),
            timeout_secs: 10.0,
            max_error_rate: 1.0,
            max_429_rate: 0.0,
            max_p95_ms: None,
            fail_on_1102: true,
        })
        .await
        .unwrap();
        assert!(!s.passed, "expected {path} to fail");
        assert_eq!(s.ok_2xx, 2);
        assert_eq!(s.errors_other_status, 2);
        assert!(s.failures.iter().any(|f| f.contains("unexpected 3xx/4xx")));
    }

    // 3. Partial 429 fails at default max_429_rate=0.0 and passes at max_429_rate=0.5
    let fail_429 = execute_load_test(&LoadTestConfig {
        url: format!("{base}/partial_429"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 1,
        requests: 4,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!fail_429.passed);
    assert_eq!(fail_429.ok_2xx, 2);
    assert_eq!(fail_429.rate_limited_429, 2);
    assert!(fail_429.failures.iter().any(|f| f.contains("rate_429")));

    partial_429_counter.store(0, Ordering::SeqCst);
    let pass_429 = execute_load_test(&LoadTestConfig {
        url: format!("{base}/partial_429"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 1,
        requests: 4,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.0,
        max_429_rate: 0.5,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(
        pass_429.passed,
        "expected 50% 429 to pass with max_429_rate=0.5: {:?}",
        pass_429.failures
    );

    // 4. --timeout-secs 1e20 rejected cleanly without panic
    let cli_huge_timeout = Cli::try_parse_from([
        "gw-cli",
        "load-test",
        "--url",
        &base,
        "--api-key",
        "gw_live_secret_key_abcdef123456",
        "--timeout-secs",
        "1e20",
    ])
    .unwrap();
    let timeout_err = execute_command(cli_huge_timeout.command).await.unwrap_err();
    assert!(format!("{timeout_err:#}").contains("timeout-secs"));

    // 5. JSON body with "request_id":"req-1102-abc" does NOT trigger error_1102
    let reqid_summary = execute_load_test(&LoadTestConfig {
        url: format!("{base}/reqid_1102"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 2,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert_eq!(reqid_summary.errors_5xx, 2);
    assert_eq!(reqid_summary.error_1102, 0);

    // 6. --fail-on-1102 false does not fail on error_1102 when max_error_rate permits it
    let allow_1102 = execute_load_test(&LoadTestConfig {
        url: format!("{base}/real_1102"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 2,
        requests: 2,
        mode: LoadTestMode::Mixed,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 1.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: false,
    })
    .await
    .unwrap();
    assert_eq!(allow_1102.error_1102, 2);
    assert!(!allow_1102.failures.iter().any(|f| f.contains("error_1102")));

    // 7. CacheOnly warmup primes L1 for concurrent workers (0 misses in counted requests)
    let warmup_summary = execute_load_test(&LoadTestConfig {
        url: format!("{base}/warmup_cache"),
        api_key: "gw_live_secret_key_abcdef123456".to_string(),
        vus: 4,
        requests: 8,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(warmup_summary.passed);
    assert_eq!(warmup_summary.ok_2xx, 8);
    assert_eq!(warmup_summary.cache_hits_l1, 8);
    assert_eq!(warmup_summary.cache_misses, 0);
    assert_eq!(warmup_counter.load(Ordering::SeqCst), 9);

    // 8. CacheOnly warmup fails fast on 401/403
    let warmup_unauth = run_load_test(&LoadTestConfig {
        url: format!("{base}/warmup_unauth"),
        api_key: "gw_live_bad_key_abcdef123456".to_string(),
        vus: 4,
        requests: 8,
        mode: LoadTestMode::CacheOnly,
        route: "auto:fastest".to_string(),
        timeout_secs: 10.0,
        max_error_rate: 0.0,
        max_429_rate: 0.0,
        max_p95_ms: None,
        fail_on_1102: true,
    })
    .await
    .unwrap();
    assert!(!warmup_unauth.success);
    assert!(warmup_unauth.stderr.contains("401/403"));
}
