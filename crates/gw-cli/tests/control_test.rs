use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::extract::{Path, Query};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Redirect};
use axum::routing::{delete, get, patch, post};
use clap::Parser;
use gw_cli::control::{
    CacheCommands, CachePurgeConfig, Cli, Commands, DecideConfig, ExperimentAction,
    ExperimentRollbackConfig, FlywheelAutoJudgeConfig, FlywheelCommands, KeyCommands,
    LiveTokenConfig, ModelCommands, PromptCommands, PromptListConfig, PromptPushConfig,
    PromptRollbackConfig, execute_command, parse_prompt_version, run_cache_purge, run_decide,
    run_experiment_rollback, run_flywheel_auto_judge, run_key_create, run_key_revoke,
    run_live_token, run_mcp_smoke, run_mcp_smoke_with_options, run_prompt_list, run_prompt_push,
    run_prompt_rollback,
};
use gw_cli::eval::ModelTargetStatus;
use gw_cli::load_test::LoadTestMode;
use gw_local::{LocalConfig, build_app};
use serde_json::{Value, json};
use tokio::net::TcpListener;

const ADMIN_TOKEN: &str = "test-admin-token-0123456789";
const KEY_PEPPER: &str = "test-key-pepper-0123456789";

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(key, val) in vars {
            saved.push((key, std::env::var(key).ok()));
            // SAFETY: serialized across tests via `ENV_LOCK`.
            unsafe {
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.saved.drain(..) {
            // SAFETY: serialized across tests via `ENV_LOCK`.
            unsafe {
                match prev {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn temp_path(label: &str, ext: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "gw_cli_ctrl_{label}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

async fn spawn_local_gateway(label: &str) -> (String, std::path::PathBuf) {
    let db_path = temp_path(label, "db");
    let cfg = LocalConfig {
        sqlite_path: db_path.to_string_lossy().to_string(),
        mock_upstream: true,
        admin_token: Some(ADMIN_TOKEN.to_string()),
        key_pepper: Some(KEY_PEPPER.to_string()),
        ..LocalConfig::default()
    };
    let (router, _state) = build_app(cfg).expect("build_app succeeds");
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve gw-local");
    });
    (format!("http://{addr}"), db_path)
}

#[test]
fn parses_m2_subcommands_and_allowed_routes() {
    let cli = Cli::try_parse_from([
        "gw-cli",
        "prompt",
        "push",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--slug",
        "json-extract",
        "--file",
        "/tmp/prompt.json",
        "--default-route",
        "auto:distilled",
        "--schema-file",
        "/tmp/schema.json",
        "--version",
        "3",
    ])
    .expect("parse prompt push");
    match cli.command {
        Commands::Prompt {
            command:
                PromptCommands::Push {
                    url,
                    admin_token,
                    slug,
                    file,
                    default_route,
                    schema_file,
                    version,
                },
        } => {
            assert_eq!(url, "http://127.0.0.1:8787");
            assert_eq!(admin_token, "adm_tok");
            assert_eq!(slug, "json-extract");
            assert_eq!(file.to_string_lossy(), "/tmp/prompt.json");
            assert_eq!(default_route.as_deref(), Some("auto:distilled"));
            assert_eq!(
                schema_file
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                Some("/tmp/schema.json".to_string())
            );
            assert_eq!(version, Some(3));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_list = Cli::try_parse_from([
        "gw-cli",
        "prompt",
        "list",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--slug",
        "json-extract",
        "--active-only",
    ])
    .expect("parse prompt list");
    match cli_list.command {
        Commands::Prompt {
            command: PromptCommands::List {
                slug, active_only, ..
            },
        } => {
            assert_eq!(slug.as_deref(), Some("json-extract"));
            assert!(active_only);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_purge = Cli::try_parse_from([
        "gw-cli",
        "cache",
        "purge",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--tenant-id",
        "ten_default",
        "--cache-key",
        "ck_123",
        "--vectorize",
        "--reset-breakers",
    ])
    .expect("parse cache purge");
    match cli_purge.command {
        Commands::Cache {
            command:
                CacheCommands::Purge {
                    tenant_id,
                    cache_key,
                    vectorize,
                    reset_breakers,
                    ..
                },
        } => {
            assert_eq!(tenant_id.as_deref(), Some("ten_default"));
            assert_eq!(cache_key.as_deref(), Some("ck_123"));
            assert!(vectorize);
            assert!(reset_breakers);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_mcp = Cli::try_parse_from([
        "gw-cli",
        "mcp-smoke",
        "--url",
        "http://127.0.0.1:8787",
        "--api-key",
        "gw_live_test123",
    ])
    .expect("parse mcp-smoke");
    match cli_mcp.command {
        Commands::McpSmoke { url, api_key, .. } => {
            assert_eq!(url, "http://127.0.0.1:8787");
            assert_eq!(api_key, "gw_live_test123");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_key = Cli::try_parse_from([
        "gw-cli",
        "key",
        "create",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--name",
        "scoped-key",
        "--allowed-routes",
        "auto:fastest,auto:smart",
    ])
    .expect("parse key create with allowed-routes");
    match cli_key.command {
        Commands::Key {
            command: KeyCommands::Create { allowed_routes, .. },
        } => {
            assert_eq!(
                allowed_routes,
                Some(vec!["auto:fastest".to_string(), "auto:smart".to_string()])
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn env_var_fallbacks_work_across_existing_and_m2_subcommands() {
    let _lock = ENV_LOCK.lock().expect("lock env");
    let _guard = EnvGuard::set(&[
        ("GATEWAY_URL", Some("http://127.0.0.1:18787")),
        ("GATEWAY_ADMIN_TOKEN", Some("env_admin_token_abc")),
        ("GATEWAY_API_KEY", Some("gw_live_env_api_key_xyz")),
    ]);

    let health = Cli::try_parse_from(["gw-cli", "health"]).expect("health from env");
    assert!(matches!(health.command, Commands::Health { url } if url == "http://127.0.0.1:18787"));

    let key_create = Cli::try_parse_from(["gw-cli", "key", "create", "--name", "env-key"])
        .expect("key create from env");
    match key_create.command {
        Commands::Key {
            command:
                KeyCommands::Create {
                    url,
                    admin_token,
                    name,
                    ..
                },
        } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(admin_token, "env_admin_token_abc");
            assert_eq!(name, "env-key");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let burst = Cli::try_parse_from(["gw-cli", "burst-test"]).expect("burst-test from env");
    match burst.command {
        Commands::BurstTest { url, api_key, .. } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(api_key, "gw_live_env_api_key_xyz");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let prompt_push = Cli::try_parse_from([
        "gw-cli",
        "prompt",
        "push",
        "--slug",
        "my-prompt",
        "--file",
        "/tmp/p.txt",
    ])
    .expect("prompt push from env");
    match prompt_push.command {
        Commands::Prompt {
            command: PromptCommands::Push {
                url, admin_token, ..
            },
        } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(admin_token, "env_admin_token_abc");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let prompt_list = Cli::try_parse_from(["gw-cli", "prompt", "list"]).expect("prompt list env");
    match prompt_list.command {
        Commands::Prompt {
            command: PromptCommands::List {
                url, admin_token, ..
            },
        } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(admin_token, "env_admin_token_abc");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cache_purge = Cli::try_parse_from(["gw-cli", "cache", "purge", "--vectorize"])
        .expect("cache purge from env");
    match cache_purge.command {
        Commands::Cache {
            command:
                CacheCommands::Purge {
                    url,
                    admin_token,
                    vectorize,
                    ..
                },
        } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(admin_token, "env_admin_token_abc");
            assert!(vectorize);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let mcp_smoke = Cli::try_parse_from(["gw-cli", "mcp-smoke"]).expect("mcp-smoke from env");
    match mcp_smoke.command {
        Commands::McpSmoke { url, api_key, .. } => {
            assert_eq!(url, "http://127.0.0.1:18787");
            assert_eq!(api_key, "gw_live_env_api_key_xyz");
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[tokio::test]
async fn integration_prompt_push_list_cache_purge_key_create_and_mcp_smoke_against_gw_local() {
    let (base_url, db_path) = spawn_local_gateway("e2e").await;

    // 1. Key create with --allowed-routes
    let key_cli = Cli::try_parse_from([
        "gw-cli",
        "key",
        "create",
        "--url",
        &base_url,
        "--admin-token",
        ADMIN_TOKEN,
        "--name",
        "cli-smoke-key",
        "--allowed-routes",
        "auto:fastest,auto:smart",
    ])
    .expect("parse key create");
    let key_out = execute_command(key_cli.command)
        .await
        .expect("execute key create");
    assert!(key_out.success, "key create failed: {}", key_out.stderr);
    let key_json: Value = serde_json::from_str(&key_out.stdout).expect("parse key create stdout");
    let api_key = key_json["raw_key"]
        .as_str()
        .expect("raw_key present")
        .to_string();
    assert_eq!(
        key_json["allowed_routes"],
        json!(["auto:fastest", "auto:smart"])
    );

    // 2. Prompt push from .json file
    let json_prompt_path = temp_path("prompt_v1", "json");
    std::fs::write(
        &json_prompt_path,
        serde_json::to_string_pretty(&json!({
            "system_template": "Extract JSON order fields.",
            "json_schema": {
                "type": "object",
                "properties": { "item": { "type": "string" } },
                "required": ["item"]
            },
            "default_route": "auto:smart",
            "version": 1
        }))
        .unwrap(),
    )
    .unwrap();

    let push_json_out = run_prompt_push(&PromptPushConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "json-extract".to_string(),
        file: json_prompt_path.clone(),
        default_route: None,
        schema_file: None,
        version: None,
    })
    .await
    .expect("prompt push json");
    assert!(
        push_json_out.success,
        "prompt push json failed: {}",
        push_json_out.stderr
    );
    let pushed_v1: Value = serde_json::from_str(&push_json_out.stdout).expect("parse v1 json");
    assert_eq!(pushed_v1["slug"], "json-extract");
    assert_eq!(pushed_v1["version"], 1);
    assert_eq!(pushed_v1["prompt_ref"], "json-extract@v1");
    assert_eq!(pushed_v1["default_route"], "auto:smart");

    // 3. Prompt push from plain text file + --schema-file + --default-route + --version
    let txt_prompt_path = temp_path("prompt_v2", "txt");
    let schema_path = temp_path("schema_v2", "json");
    std::fs::write(&txt_prompt_path, "Plain text system prompt v2.").unwrap();
    std::fs::write(
        &schema_path,
        r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
    )
    .unwrap();

    let push_txt_out = run_prompt_push(&PromptPushConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "json-extract".to_string(),
        file: txt_prompt_path.clone(),
        default_route: Some("auto:fastest".to_string()),
        schema_file: Some(schema_path.clone()),
        version: Some(2),
    })
    .await
    .expect("prompt push txt");
    assert!(
        push_txt_out.success,
        "prompt push txt failed: {}",
        push_txt_out.stderr
    );
    let pushed_v2: Value = serde_json::from_str(&push_txt_out.stdout).expect("parse v2 json");
    assert_eq!(pushed_v2["version"], 2);
    assert_eq!(pushed_v2["default_route"], "auto:fastest");

    // 4. Prompt list
    let list_out = run_prompt_list(&PromptListConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: Some("json-extract".to_string()),
        active_only: true,
        include_inactive: false,
    })
    .await
    .expect("prompt list");
    assert!(list_out.success, "prompt list failed: {}", list_out.stderr);
    let listed: Value = serde_json::from_str(&list_out.stdout).expect("parse list json");
    let prompts = listed["prompts"].as_array().expect("prompts array");
    assert_eq!(prompts.len(), 2);

    // 5. Cache purge --vectorize --reset-breakers
    let purge_out = run_cache_purge(&CachePurgeConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        tenant_id: Some("ten_default".to_string()),
        cache_key: None,
        vectorize: true,
        reset_breakers: true,
    })
    .await
    .expect("cache purge");
    assert!(
        purge_out.success,
        "cache purge failed: {}",
        purge_out.stderr
    );
    let purged: Value = serde_json::from_str(&purge_out.stdout).expect("parse purge json");
    assert_eq!(purged["circuit_breakers_reset"], true);

    // 6. mcp-smoke
    let smoke_out = run_mcp_smoke(&base_url, &api_key).await.expect("mcp-smoke");
    assert!(smoke_out.success, "mcp-smoke failed: {}", smoke_out.stderr);
    assert!(smoke_out.stdout.contains("[PASS]"));
    assert!(!smoke_out.stdout.contains(&api_key));

    let _ = std::fs::remove_file(&json_prompt_path);
    let _ = std::fs::remove_file(&txt_prompt_path);
    let _ = std::fs::remove_file(&schema_path);
    let _ = std::fs::remove_file(&db_path);
}

#[tokio::test]
async fn non_2xx_errors_are_scrubbed_with_scrub_pii_and_redirects_are_not_followed() {
    let redirect_target_hits = Arc::new(AtomicUsize::new(0));
    let target_hits_post = Arc::clone(&redirect_target_hits);
    let target_hits_get = Arc::clone(&redirect_target_hits);

    let leaky_error = json!({
        "error": {
            "code": "upstream_error",
            "message": "Failed auth Bearer super_secret_token_999 for gw_live_secretkey1234567890abcdef and alice@example.com"
        }
    })
    .to_string();
    let err_a = leaky_error.clone();
    let err_b = leaky_error.clone();
    let err_c = leaky_error.clone();
    let err_d = leaky_error;

    let app = Router::new()
        .route(
            "/admin/prompts",
            post(move || {
                let body = err_a.clone();
                async move { (StatusCode::BAD_GATEWAY, body) }
            })
            .get(move || {
                let body = err_b.clone();
                async move { (StatusCode::UNAUTHORIZED, body) }
            }),
        )
        .route(
            "/admin/cache/purge",
            post(move || {
                let body = err_c.clone();
                async move { (StatusCode::INTERNAL_SERVER_ERROR, body) }
            }),
        )
        .route(
            "/mcp",
            post(move || {
                let body = err_d.clone();
                async move { (StatusCode::UNAUTHORIZED, body) }
            }),
        )
        .route(
            "/redirect-source/admin/cache/purge",
            post(|| async { Redirect::temporary("/redirect-target") }),
        )
        .route(
            "/redirect-target",
            post(move || {
                let hits = Arc::clone(&target_hits_post);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            })
            .get(move || {
                let hits = Arc::clone(&target_hits_get);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base_url = format!("http://{addr}");

    let prompt_file = temp_path("scrub_prompt", "txt");
    std::fs::write(&prompt_file, "Hello prompt").unwrap();

    let push_err = run_prompt_push(&PromptPushConfig {
        url: base_url.clone(),
        admin_token: "adm".to_string(),
        slug: "test".to_string(),
        file: prompt_file.clone(),
        default_route: None,
        schema_file: None,
        version: None,
    })
    .await
    .unwrap();
    assert!(!push_err.success);
    assert!(!push_err.stderr.contains("super_secret_token_999"));
    assert!(
        !push_err
            .stderr
            .contains("gw_live_secretkey1234567890abcdef")
    );
    assert!(!push_err.stderr.contains("alice@example.com"));
    assert!(push_err.stderr.contains("[REDACTED_TOKEN]"));
    assert!(push_err.stderr.contains("[REDACTED_API_KEY]"));
    assert!(push_err.stderr.contains("[REDACTED_EMAIL]"));

    let list_err = run_prompt_list(&PromptListConfig {
        url: base_url.clone(),
        admin_token: "adm".to_string(),
        slug: None,
        active_only: false,
        include_inactive: false,
    })
    .await
    .unwrap();
    assert!(!list_err.success);
    assert!(!list_err.stderr.contains("super_secret_token_999"));
    assert!(list_err.stderr.contains("[REDACTED_TOKEN]"));

    let purge_err = run_cache_purge(&CachePurgeConfig {
        url: base_url.clone(),
        admin_token: "adm".to_string(),
        tenant_id: None,
        cache_key: None,
        vectorize: false,
        reset_breakers: false,
    })
    .await
    .unwrap();
    assert!(!purge_err.success);
    assert!(!purge_err.stderr.contains("alice@example.com"));
    assert!(purge_err.stderr.contains("[REDACTED_EMAIL]"));

    let mcp_err = run_mcp_smoke(&base_url, "gw_live_smoke_key_1234567890")
        .await
        .unwrap();
    assert!(!mcp_err.success);
    assert!(!mcp_err.stderr.contains("super_secret_token_999"));
    assert!(!mcp_err.stderr.contains("gw_live_smoke_key_1234567890"));
    assert!(mcp_err.stderr.contains("[REDACTED_TOKEN]"));

    // Verify Policy::none() blocks redirect following (no secret leak over redirects)
    let redir_res = run_cache_purge(&CachePurgeConfig {
        url: format!("{base_url}/redirect-source"),
        admin_token: "adm_secret".to_string(),
        tenant_id: None,
        cache_key: None,
        vectorize: false,
        reset_breakers: false,
    })
    .await
    .unwrap();
    assert!(!redir_res.success);
    assert_eq!(redirect_target_hits.load(Ordering::SeqCst), 0);

    let _ = std::fs::remove_file(&prompt_file);
}

#[tokio::test]
async fn mcp_smoke_fails_cleanly_when_tools_missing_or_is_error_true() {
    let app = Router::new()
        .route(
            "/missing/mcp",
            post(|body: axum::body::Bytes| async move {
                let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let method = v.get("method").and_then(Value::as_str).unwrap_or("");
                let id = v.get("id").cloned().unwrap_or(Value::Null);
                match method {
                    "initialize" => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mock", "version": "0.1.0" }
                            }
                        })),
                    )
                        .into_response(),
                    "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
                    "tools/list" => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{ "name": "gateway_complete" }]
                            }
                        })),
                    )
                        .into_response(),
                    _ => (StatusCode::BAD_REQUEST, "unexpected method").into_response(),
                }
            }),
        )
        .route(
            "/is-error/mcp",
            post(|body: axum::body::Bytes| async move {
                let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let method = v.get("method").and_then(Value::as_str).unwrap_or("");
                let id = v.get("id").cloned().unwrap_or(Value::Null);
                match method {
                    "initialize" => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mock", "version": "0.1.0" }
                            }
                        })),
                    )
                        .into_response(),
                    "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
                    "tools/list" => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [
                                    { "name": "gateway_complete" },
                                    { "name": "gateway_extract_json" },
                                    { "name": "gateway_provider_status" },
                                    { "name": "gateway_eval_prompt" },
                                    { "name": "gateway_decide" }
                                ]
                            }
                        })),
                    )
                        .into_response(),
                    "tools/call" => (
                        StatusCode::OK,
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "isError": true,
                                "content": [{ "type": "text", "text": "provider status check failed" }]
                            }
                        })),
                    )
                        .into_response(),
                    _ => (StatusCode::BAD_REQUEST, "unexpected method").into_response(),
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let missing_outcome = run_mcp_smoke(
        &format!("http://{addr}/missing"),
        "gw_live_test_secret_1234567890",
    )
    .await
    .unwrap();
    assert!(!missing_outcome.success);
    assert!(missing_outcome.stderr.contains("missing required tool"));
    assert!(
        !missing_outcome
            .stderr
            .contains("gw_live_test_secret_1234567890")
    );

    let is_error_outcome = run_mcp_smoke(
        &format!("http://{addr}/is-error"),
        "gw_live_test_secret_1234567890",
    )
    .await
    .unwrap();
    assert!(!is_error_outcome.success);
    assert!(is_error_outcome.stderr.contains("isError=true"));
    assert!(
        !is_error_outcome
            .stderr
            .contains("gw_live_test_secret_1234567890")
    );
}

#[tokio::test]
async fn prompt_list_include_inactive_flag_and_conflict() {
    let cli_inc = Cli::try_parse_from([
        "gw-cli",
        "prompt",
        "list",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--include-inactive",
    ])
    .expect("parse prompt list --include-inactive");
    match cli_inc.command {
        Commands::Prompt {
            command:
                PromptCommands::List {
                    active_only,
                    include_inactive,
                    ..
                },
        } => {
            assert!(!active_only);
            assert!(include_inactive);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let conflict = Cli::try_parse_from([
        "gw-cli",
        "prompt",
        "list",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
        "--active-only",
        "--include-inactive",
    ]);
    assert!(
        conflict.is_err(),
        "--active-only and --include-inactive must conflict"
    );

    let (base_url, db_path) = spawn_local_gateway("include_inactive").await;
    let client = reqwest::Client::new();
    let create_active = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "inc-test",
            "system_template": "active v1",
            "is_active": true,
            "version": 1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_active.status(), StatusCode::CREATED);

    let create_inactive = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "inc-test",
            "system_template": "inactive v2",
            "is_active": false,
            "version": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_inactive.status(), StatusCode::CREATED);

    let active_only_out = run_prompt_list(&PromptListConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: Some("inc-test".to_string()),
        active_only: false,
        include_inactive: false,
    })
    .await
    .unwrap();
    assert!(active_only_out.success);
    let active_json: Value = serde_json::from_str(&active_only_out.stdout).unwrap();
    assert_eq!(active_json["prompts"].as_array().unwrap().len(), 1);

    let include_inactive_out = run_prompt_list(&PromptListConfig {
        url: base_url,
        admin_token: ADMIN_TOKEN.to_string(),
        slug: Some("inc-test".to_string()),
        active_only: false,
        include_inactive: true,
    })
    .await
    .unwrap();
    assert!(include_inactive_out.success);
    let all_json: Value = serde_json::from_str(&include_inactive_out.stdout).unwrap();
    assert_eq!(all_json["prompts"].as_array().unwrap().len(), 2);

    let _ = std::fs::remove_file(&db_path);
}

#[test]
fn parses_m3_subcommands_and_env_fallbacks() {
    let _lock = ENV_LOCK.lock().expect("lock env");
    let _guard = EnvGuard::set(&[
        ("GATEWAY_URL", Some("http://127.0.0.1:28787")),
        ("GATEWAY_ADMIN_TOKEN", Some("env_adm_m3_token")),
        ("GATEWAY_API_KEY", Some("gw_live_env_m3_key")),
        ("PROMOTION_MAX_P95_TTFT_MS", None),
    ]);

    let fw_export = Cli::try_parse_from([
        "gw-cli",
        "flywheel",
        "export",
        "--out",
        "/tmp/export.jsonl",
        "--min-score",
        "0.9",
        "--allow-unscored",
        "--task-type",
        "json_extract",
        "--split",
        "train",
        "--limit",
        "250",
    ])
    .expect("parse flywheel export");
    match fw_export.command {
        Commands::Flywheel {
            command:
                FlywheelCommands::Export {
                    out,
                    url,
                    admin_token,
                    min_score,
                    allow_unscored,
                    task_type,
                    split,
                    limit,
                },
        } => {
            assert_eq!(out.to_string_lossy(), "/tmp/export.jsonl");
            assert_eq!(url, "http://127.0.0.1:28787");
            assert_eq!(admin_token, "env_adm_m3_token");
            assert!((min_score - 0.9).abs() < 1e-9);
            assert!(allow_unscored);
            assert_eq!(task_type.as_deref(), Some("json_extract"));
            assert_eq!(split.as_deref(), Some("train"));
            assert_eq!(limit, 250);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let fw_score = Cli::try_parse_from([
        "gw-cli",
        "flywheel",
        "score",
        "--input",
        "/tmp/in.ndjson",
        "--out",
        "/tmp/scored.jsonl",
        "--teacher-url",
        "https://api.example.com/v1",
        "--teacher-api-key",
        "sk-teacher-1234",
        "--teacher-model",
        "gemini-3.5-flash-lite",
        "--push-to-gateway",
    ])
    .expect("parse flywheel score");
    match fw_score.command {
        Commands::Flywheel {
            command:
                FlywheelCommands::Score {
                    input,
                    out,
                    teacher_url,
                    teacher_api_key,
                    teacher_model,
                    push_to_gateway,
                    url,
                    admin_token,
                },
        } => {
            assert_eq!(input.to_string_lossy(), "/tmp/in.ndjson");
            assert_eq!(out.to_string_lossy(), "/tmp/scored.jsonl");
            assert_eq!(teacher_url.as_deref(), Some("https://api.example.com/v1"));
            assert_eq!(teacher_api_key.as_deref(), Some("sk-teacher-1234"));
            assert_eq!(teacher_model.as_deref(), Some("gemini-3.5-flash-lite"));
            assert!(push_to_gateway);
            assert_eq!(url.as_deref(), Some("http://127.0.0.1:28787"));
            assert_eq!(admin_token.as_deref(), Some("env_adm_m3_token"));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let eval_cmd = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--limit",
        "10",
        "--baseline",
        "eval/baseline.json",
        "--out-metrics",
        "/tmp/metrics.json",
    ])
    .expect("parse eval");
    match eval_cmd.command {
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
            assert_eq!(dataset.to_string_lossy(), "eval/dev.jsonl");
            assert_eq!(limit, Some(10));
            assert_eq!(route, "auto:quota");
            assert_eq!(url, "http://127.0.0.1:28787");
            assert_eq!(api_key, "gw_live_env_m3_key");
            assert_eq!(
                baseline.as_ref().map(|p| p.to_string_lossy().to_string()),
                Some("eval/baseline.json".to_string())
            );
            assert!((min_schema_pass - 0.95).abs() < 1e-9);
            assert!((max_p95_multiplier - 1.0).abs() < 1e-9);
            assert_eq!(max_p95_ms, None);
            assert!((min_f1_ratio - 0.90).abs() < 1e-9);
            assert!(!stream);
            assert_eq!(require_provider, None);
            assert_eq!(
                out_metrics
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                Some("/tmp/metrics.json".to_string())
            );
            assert_eq!(delay_ms, 0);
            assert_eq!(max_retries, 0);
            assert_eq!(concurrency, 1);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let eval_stream_cmd = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/held_out.jsonl",
        "--route",
        "auto:distilled",
        "--stream",
        "--require-provider",
        "modal-vllm",
    ])
    .expect("parse eval --stream --require-provider");
    match eval_stream_cmd.command {
        Commands::Eval {
            dataset,
            route,
            stream,
            require_provider,
            max_p95_ms,
            ..
        } => {
            assert_eq!(dataset.to_string_lossy(), "eval/held_out.jsonl");
            assert_eq!(route, "auto:distilled");
            assert!(stream);
            assert_eq!(require_provider.as_deref(), Some("modal-vllm"));
            assert_eq!(max_p95_ms, None);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    {
        let _p95_guard = EnvGuard::set(&[("PROMOTION_MAX_P95_TTFT_MS", Some("2500"))]);
        let eval_env_p95 = Cli::try_parse_from(["gw-cli", "eval", "--dataset", "eval/dev.jsonl"])
            .expect("parse eval with PROMOTION_MAX_P95_TTFT_MS env");
        match eval_env_p95.command {
            Commands::Eval { max_p95_ms, .. } => {
                assert_eq!(max_p95_ms, Some(2500.0));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let eval_flag_override = Cli::try_parse_from([
            "gw-cli",
            "eval",
            "--dataset",
            "eval/dev.jsonl",
            "--max-p95-ms",
            "1800",
        ])
        .expect("parse eval with --max-p95-ms override");
        match eval_flag_override.command {
            Commands::Eval { max_p95_ms, .. } => {
                assert_eq!(max_p95_ms, Some(1800.0));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    let reg_cmd = Cli::try_parse_from([
        "gw-cli",
        "model",
        "register",
        "--id",
        "mv_1",
        "--base-model",
        "Qwen/Qwen3.5-4B",
        "--method",
        "bf16_lora_sft",
        "--quantization",
        "fp8",
        "--serving-target",
        "modal-vllm",
        "--artifact-uri",
        "hf://org/repo",
        "--artifact-sha256",
        "sha_art",
        "--eval-dataset-sha256",
        "sha_eval",
        "--schema-pass-rate",
        "0.97",
        "--field-f1",
        "0.88",
        "--abstention-accuracy",
        "0.95",
        "--p95-ttft-ms",
        "450",
        "--teacher-field-f1",
        "0.90",
    ])
    .expect("parse model register");
    match reg_cmd.command {
        Commands::Model {
            command:
                ModelCommands::Register {
                    id,
                    p95_ttft_ms,
                    teacher_field_f1,
                    url,
                    admin_token,
                    ..
                },
        } => {
            assert_eq!(id, "mv_1");
            assert_eq!(p95_ttft_ms, 450);
            assert_eq!(teacher_field_f1, Some(0.90));
            assert_eq!(url, "http://127.0.0.1:28787");
            assert_eq!(admin_token, "env_adm_m3_token");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let prom_cmd = Cli::try_parse_from([
        "gw-cli",
        "model",
        "promote",
        "--id",
        "mv_1",
        "--target",
        "canary",
        "--baseline",
        "eval/baseline.json",
    ])
    .expect("parse model promote");
    match prom_cmd.command {
        Commands::Model {
            command:
                ModelCommands::Promote {
                    id,
                    target,
                    baseline,
                    teacher_field_f1,
                    url,
                    admin_token,
                },
        } => {
            assert_eq!(id, "mv_1");
            assert_eq!(target, ModelTargetStatus::Canary);
            assert_eq!(
                baseline.as_ref().map(|p| p.to_string_lossy().to_string()),
                Some("eval/baseline.json".to_string())
            );
            assert_eq!(teacher_field_f1, None);
            assert_eq!(url, "http://127.0.0.1:28787");
            assert_eq!(admin_token, "env_adm_m3_token");
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parses_m4_subcommands_and_version_parser() {
    let _lock = ENV_LOCK.lock().expect("lock env");
    let _guard = EnvGuard::set(&[
        ("GATEWAY_URL", Some("http://127.0.0.1:38787")),
        ("GATEWAY_ADMIN_TOKEN", Some("env_adm_m4_token")),
        ("GATEWAY_API_KEY", Some("gw_live_env_m4_key")),
    ]);

    let prompt_rb =
        Cli::try_parse_from(["gw-cli", "prompt", "rollback", "json-extract", "--to", "v2"])
            .expect("parse prompt rollback");
    match prompt_rb.command {
        Commands::Prompt {
            command:
                PromptCommands::Rollback {
                    slug,
                    to,
                    url,
                    admin_token,
                },
        } => {
            assert_eq!(slug, "json-extract");
            assert_eq!(to, "v2");
            assert_eq!(url, "http://127.0.0.1:38787");
            assert_eq!(admin_token, "env_adm_m4_token");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let exp_rb = Cli::try_parse_from(["gw-cli", "experiment", "rollback", "exp_123456"])
        .expect("parse experiment rollback");
    match exp_rb.command {
        Commands::Experiment {
            action:
                ExperimentAction::Rollback {
                    id,
                    url,
                    admin_token,
                },
        } => {
            assert_eq!(id, "exp_123456");
            assert_eq!(url, "http://127.0.0.1:38787");
            assert_eq!(admin_token, "env_adm_m4_token");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let load_default = Cli::try_parse_from(["gw-cli", "load-test"]).expect("parse load-test");
    match load_default.command {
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
            assert_eq!(url, "http://127.0.0.1:38787");
            assert_eq!(api_key, "gw_live_env_m4_key");
            assert_eq!(vus, 10);
            assert_eq!(requests, 40);
            assert_eq!(mode, LoadTestMode::Mixed);
            assert_eq!(route, "auto:fastest");
            assert!((timeout_secs - 30.0).abs() < 1e-9);
            assert!((max_error_rate - 0.02).abs() < 1e-9);
            assert!((max_429_rate - 0.0).abs() < 1e-9);
            assert_eq!(max_p95_ms, None);
            assert!(fail_on_1102);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let load_override = Cli::try_parse_from([
        "gw-cli",
        "load-test",
        "--mode",
        "health-models",
        "--vus",
        "4",
        "--requests",
        "20",
        "--max-429-rate",
        "0.25",
        "--max-p95-ms",
        "250.5",
        "--fail-on-1102",
        "false",
    ])
    .expect("parse load-test overrides");
    match load_override.command {
        Commands::LoadTest {
            mode,
            vus,
            requests,
            max_429_rate,
            max_p95_ms,
            fail_on_1102,
            ..
        } => {
            assert_eq!(mode, LoadTestMode::HealthModels);
            assert_eq!(vus, 4);
            assert_eq!(requests, 20);
            assert!((max_429_rate - 0.25).abs() < 1e-9);
            assert_eq!(max_p95_ms, Some(250.5));
            assert!(!fail_on_1102);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    assert_eq!(parse_prompt_version("v1").unwrap(), 1);
    assert_eq!(parse_prompt_version("1").unwrap(), 1);
    assert_eq!(parse_prompt_version(" V12 ").unwrap(), 12);
    for bad in ["", "v0", "0", "-1", "v-2", "+1", "abc", "v1.5"] {
        assert!(
            parse_prompt_version(bad).is_err(),
            "expected '{bad}' to be rejected"
        );
    }
}

#[tokio::test]
async fn prompt_rollback_activates_target_before_deactivating_others_and_is_idempotent() {
    let calls: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let calls_patch = Arc::clone(&calls);

    let prompts_payload = Arc::new(Mutex::new(json!({
        "prompts": [
            { "id": "prm_v1", "slug": "json-extract", "version": 1, "is_active": false },
            { "id": "prm_v2", "slug": "json-extract", "version": 2, "is_active": true },
            { "id": "prm_v3", "slug": "json-extract", "version": 3, "is_active": 1 },
            { "id": "prm_other", "slug": "other-slug", "version": 1, "is_active": true }
        ]
    })));
    let prompts_get = Arc::clone(&prompts_payload);

    let app = Router::new()
        .route(
            "/admin/prompts",
            get(
                move |Query(q): Query<std::collections::HashMap<String, String>>| {
                    let data = Arc::clone(&prompts_get);
                    async move {
                        assert_eq!(q.get("active_only").map(String::as_str), Some("false"));
                        let snapshot = data.lock().unwrap().clone();
                        (StatusCode::OK, axum::Json(snapshot))
                    }
                },
            ),
        )
        .route(
            "/admin/prompts/{id}",
            patch(
                move |Path(id): Path<String>, axum::Json(body): axum::Json<Value>| {
                    let calls = Arc::clone(&calls_patch);
                    async move {
                        calls.lock().unwrap().push((id.clone(), body.clone()));
                        (
                            StatusCode::OK,
                            axum::Json(json!({
                                "id": id,
                                "is_active": body["is_active"],
                            })),
                        )
                    }
                },
            ),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base_url = format!("http://{addr}");

    let out = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "json-extract".to_string(),
        to: "v1".to_string(),
    })
    .await
    .expect("prompt rollback succeeds");

    assert!(out.success, "rollback failed: {}", out.stderr);
    let summary: Value = serde_json::from_str(&out.stdout).expect("json summary");
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["slug"], "json-extract");
    assert_eq!(summary["target_version"], 1);
    assert_eq!(summary["activated_id"], "prm_v1");
    assert_eq!(summary["deactivated_ids"], json!(["prm_v2", "prm_v3"]));
    assert!(summary["elapsed_ms"].as_f64().is_some());

    {
        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert_eq!(
            recorded[0],
            ("prm_v1".to_string(), json!({ "is_active": true }))
        );
        assert_eq!(
            recorded[1],
            ("prm_v2".to_string(), json!({ "is_active": false }))
        );
        assert_eq!(
            recorded[2],
            ("prm_v3".to_string(), json!({ "is_active": false }))
        );
    }

    // Now simulate idempotency when v1 is already the sole active version.
    *prompts_payload.lock().unwrap() = json!({
        "prompts": [
            { "id": "prm_v1", "slug": "json-extract", "version": 1, "is_active": true },
            { "id": "prm_v2", "slug": "json-extract", "version": 2, "is_active": false }
        ]
    });
    calls.lock().unwrap().clear();

    let idem_out = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "json-extract".to_string(),
        to: "1".to_string(),
    })
    .await
    .expect("idempotent rollback succeeds");
    assert!(idem_out.success);
    let idem_summary: Value = serde_json::from_str(&idem_out.stdout).unwrap();
    assert_eq!(idem_summary["activated_id"], "prm_v1");
    assert_eq!(idem_summary["deactivated_ids"], json!([]));
    assert_eq!(calls.lock().unwrap().len(), 1);

    // Unknown version rejected cleanly
    let unknown_ver = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "json-extract".to_string(),
        to: "v99".to_string(),
    })
    .await;
    assert!(unknown_ver.is_err());
    assert!(format!("{:#}", unknown_ver.unwrap_err()).contains("json-extract@v99"));

    // Unknown slug rejected cleanly
    let unknown_slug = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "missing-slug".to_string(),
        to: "v1".to_string(),
    })
    .await;
    assert!(unknown_slug.is_err());

    // Invalid slug traversal rejected before HTTP
    for bad_slug in ["../etc", "a/b", "json-extract@v1", ""] {
        let bad = run_prompt_rollback(&PromptRollbackConfig {
            url: base_url.clone(),
            admin_token: ADMIN_TOKEN.to_string(),
            slug: bad_slug.to_string(),
            to: "v1".to_string(),
        })
        .await;
        assert!(bad.is_err(), "expected slug '{bad_slug}' to fail");
    }
}

#[tokio::test]
async fn prompt_rollback_works_listing_against_gw_local_and_rejects_unknown_version() {
    let (base_url, db_path) = spawn_local_gateway("prompt_rb_gw_local").await;
    let client = reqwest::Client::new();
    let v1_res = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "rb-local",
            "system_template": "hello v1",
            "version": 1,
            "is_active": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(v1_res.status(), StatusCode::CREATED);
    let v1_json: Value = v1_res.json().await.unwrap();
    let v1_id = v1_json["id"].as_str().unwrap().to_string();

    let v2_res = client
        .post(format!("{base_url}/admin/prompts"))
        .bearer_auth(ADMIN_TOKEN)
        .json(&json!({
            "slug": "rb-local",
            "system_template": "hello v2",
            "version": 2,
            "is_active": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(v2_res.status(), StatusCode::CREATED);
    let v2_json: Value = v2_res.json().await.unwrap();
    let v2_id = v2_json["id"].as_str().unwrap().to_string();

    let rb_out = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "rb-local".to_string(),
        to: "v1".to_string(),
    })
    .await
    .expect("real rollback against gw-local succeeds");
    assert!(rb_out.success, "rollback failed: {}", rb_out.stderr);
    let rb_summary: Value = serde_json::from_str(&rb_out.stdout).unwrap();
    assert_eq!(rb_summary["ok"], true);
    assert_eq!(rb_summary["activated_id"], v1_id);
    assert_eq!(rb_summary["deactivated_ids"], json!([v2_id]));

    let list_json: Value = client
        .get(format!(
            "{base_url}/admin/prompts?slug=rb-local&active_only=false"
        ))
        .bearer_auth(ADMIN_TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let prompts = list_json["prompts"].as_array().unwrap();
    assert_eq!(prompts.len(), 2);
    let v1_entry = prompts.iter().find(|p| p["version"] == 1).unwrap();
    let v2_entry = prompts.iter().find(|p| p["version"] == 2).unwrap();
    assert_eq!(v1_entry["is_active"], true);
    assert_eq!(v2_entry["is_active"], false);

    let err = run_prompt_rollback(&PromptRollbackConfig {
        url: base_url,
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "rb-local".to_string(),
        to: "v42".to_string(),
    })
    .await
    .unwrap_err();
    assert!(format!("{err:#}").contains("rb-local@v42"));
    let _ = std::fs::remove_file(&db_path);
}

#[tokio::test]
async fn prompt_rollback_retries_deactivation_and_reports_partial_failure() {
    let calls: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let calls_patch = Arc::clone(&calls);
    let v3_attempts = Arc::new(AtomicUsize::new(0));
    let v3_attempts_clone = Arc::clone(&v3_attempts);
    let v4_attempts = Arc::new(AtomicUsize::new(0));
    let v4_attempts_clone = Arc::clone(&v4_attempts);

    let app = Router::new()
        .route(
            "/admin/prompts",
            get(|| async {
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "prompts": [
                            { "id": "prm_v1", "slug": "partial-rb", "version": 1, "is_active": false },
                            { "id": "prm_v2", "slug": "partial-rb", "version": 2, "is_active": true },
                            { "id": "prm_v3", "slug": "partial-rb", "version": 3, "is_active": true },
                            { "id": "prm_v4", "slug": "partial-rb", "version": 4, "is_active": true }
                        ]
                    })),
                )
            }),
        )
        .route(
            "/admin/prompts/{id}",
            patch(
                move |Path(id): Path<String>, axum::Json(body): axum::Json<Value>| {
                    let calls = Arc::clone(&calls_patch);
                    let v3_att = Arc::clone(&v3_attempts_clone);
                    let v4_att = Arc::clone(&v4_attempts_clone);
                    async move {
                        calls.lock().unwrap().push((id.clone(), body.clone()));
                        if id == "prm_v3" {
                            let n = v3_att.fetch_add(1, Ordering::SeqCst);
                            if n == 0 {
                                return (
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    "transient 503 during v3 deactivation",
                                )
                                    .into_response();
                            }
                        }
                        if id == "prm_v4" {
                            v4_att.fetch_add(1, Ordering::SeqCst);
                            return (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("db failure with secret {ADMIN_TOKEN}"),
                            )
                                .into_response();
                        }
                        (
                            StatusCode::OK,
                            axum::Json(json!({ "id": id, "is_active": body["is_active"] })),
                        )
                            .into_response()
                    }
                },
            ),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let out = run_prompt_rollback(&PromptRollbackConfig {
        url: format!("http://{addr}"),
        admin_token: ADMIN_TOKEN.to_string(),
        slug: "partial-rb".to_string(),
        to: "v1".to_string(),
    })
    .await
    .expect("partial failure returns CommandOutcome");

    assert!(!out.success, "expected exit code 1 (success=false)");
    assert!(!out.stdout.contains(ADMIN_TOKEN));
    assert!(!out.stderr.contains(ADMIN_TOKEN));
    assert_eq!(v3_attempts.load(Ordering::SeqCst), 2);
    assert_eq!(v4_attempts.load(Ordering::SeqCst), 2);

    let summary: Value = serde_json::from_str(&out.stdout).expect("structured JSON stdout");
    assert_eq!(summary["ok"], false);
    assert_eq!(summary["slug"], "partial-rb");
    assert_eq!(summary["target_version"], 1);
    assert_eq!(summary["activated_id"], "prm_v1");
    assert_eq!(summary["deactivated_ids"], json!(["prm_v2", "prm_v3"]));
    assert_eq!(
        summary["warning"],
        "higher prompt versions remain active and take precedence via ORDER BY version DESC"
    );
    let failed = summary["failed_deactivations"].as_array().unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["id"], "prm_v4");
    assert!(failed[0]["error"].as_str().unwrap().contains("[REDACTED]"));
}

#[tokio::test]
async fn key_revoke_succeeds_validates_id_and_scrubs_errors() {
    let cli = Cli::try_parse_from([
        "gw-cli",
        "key",
        "revoke",
        "key_abc123",
        "--url",
        "http://127.0.0.1:8787",
        "--admin-token",
        "adm_tok",
    ])
    .expect("parse key revoke");
    match cli.command {
        Commands::Key {
            command:
                KeyCommands::Revoke {
                    id,
                    url,
                    admin_token,
                },
        } => {
            assert_eq!(id, "key_abc123");
            assert_eq!(url, "http://127.0.0.1:8787");
            assert_eq!(admin_token, "adm_tok");
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // 1. End-to-end against gw-local
    let (base_url, db_path) = spawn_local_gateway("key_revoke_local").await;
    let create_out = run_key_create(&base_url, ADMIN_TOKEN, "temp-key", 10, 100, 1000, None)
        .await
        .unwrap();
    assert!(create_out.success);
    let created: Value = serde_json::from_str(&create_out.stdout).unwrap();
    let key_id = created["id"].as_str().unwrap().to_string();
    let raw_key = created["raw_key"].as_str().unwrap().to_string();

    let revoke_out = execute_command(Commands::Key {
        command: KeyCommands::Revoke {
            id: key_id.clone(),
            url: base_url.clone(),
            admin_token: ADMIN_TOKEN.to_string(),
        },
    })
    .await
    .unwrap();
    assert!(revoke_out.success, "revoke failed: {}", revoke_out.stderr);
    let revoke_json: Value = serde_json::from_str(&revoke_out.stdout).unwrap();
    assert_eq!(revoke_json["ok"], true);
    assert_eq!(revoke_json["id"], key_id);
    assert_eq!(revoke_json["status"], 200);
    assert_eq!(revoke_json["response"]["revoked"], true);
    assert_eq!(revoke_json["response"]["is_active"], false);

    // Revoked key is rejected on /v1/models
    let client = reqwest::Client::new();
    let models_res = client
        .get(format!("{base_url}/v1/models"))
        .bearer_auth(&raw_key)
        .send()
        .await
        .unwrap();
    assert_eq!(models_res.status(), StatusCode::UNAUTHORIZED);

    // 2. Invalid path segments rejected before HTTP
    for bad_id in ["", " ", "..", "a/b", "key%2f1", "key?x=1"] {
        let res = run_key_revoke(&base_url, ADMIN_TOKEN, bad_id).await;
        assert!(res.is_err(), "expected key id '{bad_id}' to fail");
    }

    // 3. 401 error body scrubs admin_token and PII, and redirects are blocked
    let redirect_hits = Arc::new(AtomicUsize::new(0));
    let redirect_hits_clone = Arc::clone(&redirect_hits);
    let mock = Router::new()
        .route(
            "/admin/keys/{id}",
            delete(|Path(_id): Path<String>| async {
                (
                    StatusCode::UNAUTHORIZED,
                    format!("unauthorized token {ADMIN_TOKEN} for ops@example.com"),
                )
            }),
        )
        .route(
            "/redir/admin/keys/{id}",
            delete(|| async { Redirect::temporary("/redir-target") }),
        )
        .route(
            "/redir-target",
            delete(move || {
                let hits = Arc::clone(&redirect_hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock).await.unwrap();
    });
    let mock_url = format!("http://{mock_addr}");

    let unauth_out = run_key_revoke(&mock_url, ADMIN_TOKEN, "key_123")
        .await
        .unwrap();
    assert!(!unauth_out.success);
    assert!(!unauth_out.stderr.contains(ADMIN_TOKEN));
    assert!(!unauth_out.stderr.contains("ops@example.com"));
    assert!(unauth_out.stderr.contains("[REDACTED]"));
    assert!(unauth_out.stderr.contains("[REDACTED_EMAIL]"));

    let redir_out = run_key_revoke(&format!("{mock_url}/redir"), ADMIN_TOKEN, "key_123")
        .await
        .unwrap();
    assert!(!redir_out.success);
    assert_eq!(redirect_hits.load(Ordering::SeqCst), 0);

    let _ = std::fs::remove_file(&db_path);
}

#[tokio::test]
async fn experiment_rollback_sends_rolled_back_payload_validates_id_and_scrubs_errors() {
    let seen_payloads: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_payloads);
    let redirect_hits = Arc::new(AtomicUsize::new(0));
    let redirect_hits_clone = Arc::clone(&redirect_hits);

    let app = Router::new()
        .route(
            "/admin/experiments/{id}",
            patch(
                move |Path(id): Path<String>, axum::Json(body): axum::Json<Value>| {
                    let seen = Arc::clone(&seen_clone);
                    async move {
                        if id == "exp_err" {
                            return (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                axum::Json(json!({
                                    "error": "Bearer super_secret_tok_999 failed for alice@example.com"
                                })),
                            );
                        }
                        seen.lock().unwrap().push((id.clone(), body.clone()));
                        (
                            StatusCode::OK,
                            axum::Json(json!({
                                "id": id,
                                "status": body["status"],
                                "traffic_pct": body["traffic_pct"],
                            })),
                        )
                    }
                },
            ),
        )
        .route(
            "/redir/admin/experiments/{id}",
            patch(|| async { Redirect::temporary("/redir-target") }),
        )
        .route(
            "/redir-target",
            patch(move || {
                let hits = Arc::clone(&redirect_hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base_url = format!("http://{addr}");

    let ok_out = run_experiment_rollback(&ExperimentRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        id: "exp_abc123".to_string(),
    })
    .await
    .expect("experiment rollback succeeds");
    assert!(ok_out.success, "unexpected stderr: {}", ok_out.stderr);
    let parsed: Value = serde_json::from_str(&ok_out.stdout).unwrap();
    assert_eq!(parsed["id"], "exp_abc123");
    assert_eq!(parsed["status"], "rolled_back");
    assert_eq!(parsed["traffic_pct"], 0);

    {
        let recorded = seen_payloads.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(
            recorded[0],
            (
                "exp_abc123".to_string(),
                json!({ "status": "rolled_back", "traffic_pct": 0 })
            )
        );
    }

    // Invalid ID rejection
    for bad_id in ["", " ", "..", "a/b", "exp%2f1", "exp?x=1"] {
        let res = run_experiment_rollback(&ExperimentRollbackConfig {
            url: base_url.clone(),
            admin_token: ADMIN_TOKEN.to_string(),
            id: bad_id.to_string(),
        })
        .await;
        assert!(
            res.is_err(),
            "expected bad experiment id '{bad_id}' to fail"
        );
    }

    // Non-2xx scrubbed
    let err_out = run_experiment_rollback(&ExperimentRollbackConfig {
        url: base_url.clone(),
        admin_token: ADMIN_TOKEN.to_string(),
        id: "exp_err".to_string(),
    })
    .await
    .unwrap();
    assert!(!err_out.success);
    assert!(!err_out.stderr.contains("super_secret_tok_999"));
    assert!(!err_out.stderr.contains("alice@example.com"));
    assert!(err_out.stderr.contains("[REDACTED_TOKEN]"));
    assert!(err_out.stderr.contains("[REDACTED_EMAIL]"));

    // Redirect blocked by Policy::none()
    let redir_out = run_experiment_rollback(&ExperimentRollbackConfig {
        url: format!("{base_url}/redir"),
        admin_token: ADMIN_TOKEN.to_string(),
        id: "exp_abc123".to_string(),
    })
    .await
    .unwrap();
    assert!(!redir_out.success);
    assert_eq!(redirect_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn eval_parses_max_retries_and_rejects_negative_and_out_of_range_bounds() {
    let parsed = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--url",
        "http://127.0.0.1:8787",
        "--api-key",
        "gw_live_test_12345",
        "--delay-ms",
        "2500",
        "--max-retries",
        "2",
    ])
    .expect("parse eval --delay-ms 2500 --max-retries 2");
    match parsed.command {
        Commands::Eval {
            delay_ms,
            max_retries,
            ..
        } => {
            assert_eq!(delay_ms, 2500);
            assert_eq!(max_retries, 2);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    assert!(
        Cli::try_parse_from([
            "gw-cli",
            "eval",
            "--dataset",
            "eval/dev.jsonl",
            "--url",
            "http://127.0.0.1:8787",
            "--api-key",
            "gw_live_test_12345",
            "--max-retries",
            "-1",
        ])
        .is_err(),
        "--max-retries -1 must be rejected"
    );

    assert!(
        Cli::try_parse_from([
            "gw-cli",
            "eval",
            "--dataset",
            "eval/dev.jsonl",
            "--url",
            "http://127.0.0.1:8787",
            "--api-key",
            "gw_live_test_12345",
            "--delay-ms",
            "-1",
        ])
        .is_err(),
        "--delay-ms -1 must be rejected"
    );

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

    let bad_delay = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--url",
        &base_url,
        "--api-key",
        "gw_live_test_12345",
        "--delay-ms",
        "60001",
    ])
    .expect("parses u64 before run_eval bounds check");
    let delay_err = execute_command(bad_delay.command)
        .await
        .expect_err("--delay-ms 60001 must fail");
    assert!(delay_err.to_string().contains("--delay-ms"));

    let bad_retries = Cli::try_parse_from([
        "gw-cli",
        "eval",
        "--dataset",
        "eval/dev.jsonl",
        "--url",
        &base_url,
        "--api-key",
        "gw_live_test_12345",
        "--max-retries",
        "6",
    ])
    .expect("parses u32 before run_eval bounds check");
    let retries_err = execute_command(bad_retries.command)
        .await
        .expect_err("--max-retries 6 must fail");
    assert!(retries_err.to_string().contains("--max-retries"));

    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "bounds validation must fail before sending HTTP requests"
    );
}

#[tokio::test]
async fn decide_live_token_and_auto_judge_commands_work_and_redact_ephemeral_token() {
    let app = Router::new()
        .route(
            "/v1/decisions",
            post(
                |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| async move {
                    assert_eq!(
                        headers.get("authorization").and_then(|v| v.to_str().ok()),
                        Some("Bearer gw_live_test_key")
                    );
                    assert_eq!(body["input"], "Is 2+2=4?");
                    (
                        StatusCode::OK,
                        [("X-GW-Cache-Status", "MISS")],
                        axum::Json(json!({
                            "answers": {
                                "correct": { "type": "noul", "noul": 0.99 }
                            }
                        })),
                    )
                },
            ),
        )
        .route(
            "/v1/live/token",
            post(
                |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| async move {
                    assert_eq!(
                        headers.get("authorization").and_then(|v| v.to_str().ok()),
                        Some("Bearer gw_live_test_key")
                    );
                    assert_eq!(body["mode"], "live_translate");
                    assert_eq!(body["target_language_code"], "vi");
                    axum::Json(json!({
                        "token": "auth_tokens/ephemeral_secret_token_987654321",
                        "ws_url": "wss://generativelanguage.googleapis.com/ws/...",
                        "model": "gemini-3.5-live-translate-preview",
                        "mode": "live_translate",
                        "uses": 1
                    }))
                },
            ),
        )
        .route(
            "/admin/flywheel/auto-judge",
            post(
                |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| async move {
                    assert_eq!(
                        headers.get("authorization").and_then(|v| v.to_str().ok()),
                        Some("Bearer adm_test_secret")
                    );
                    assert_eq!(body["limit"], 10);
                    assert_eq!(body["dry_run"], true);
                    axum::Json(json!({
                        "ok": true,
                        "dry_run": true,
                        "judged_count": 2,
                        "failed_count": 0,
                        "split_counts": { "train": 1, "dpo_pref": 1, "excluded": 0 },
                        "results": []
                    }))
                },
            ),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    let decide_cli = Cli::try_parse_from([
        "gw-cli",
        "decide",
        "--url",
        &base_url,
        "--api-key",
        "gw_live_test_key",
        "--input",
        "Is 2+2=4?",
        "--questions-json",
        r#"{"correct":{"type":"noul","instructions":"Is the statement true?"}}"#,
    ])
    .expect("parse decide");
    let decide_out = execute_command(decide_cli.command)
        .await
        .expect("run decide");
    assert!(decide_out.success, "{}", decide_out.stderr);
    assert!(decide_out.stderr.contains("cache_status=MISS"));
    let decide_json: Value =
        serde_json::from_str(&decide_out.stdout).expect("decide stdout must be valid JSON");
    assert_eq!(decide_json["answers"]["correct"]["noul"], 0.99);

    let live_hidden_cli = Cli::try_parse_from([
        "gw-cli",
        "live-token",
        "--url",
        &base_url,
        "--api-key",
        "gw_live_test_key",
        "--mode",
        "live_translate",
        "--target-lang",
        "vi",
    ])
    .expect("parse live-token");
    let live_hidden = execute_command(live_hidden_cli.command)
        .await
        .expect("run live-token");
    assert!(live_hidden.success, "{}", live_hidden.stderr);
    assert!(
        !live_hidden
            .stdout
            .contains("ephemeral_secret_token_987654321")
    );
    assert!(live_hidden.stdout.contains("[REDACTED len="));

    let live_shown_cli = Cli::try_parse_from([
        "gw-cli",
        "live-token",
        "--url",
        &base_url,
        "--api-key",
        "gw_live_test_key",
        "--mode",
        "live_translate",
        "--target-lang",
        "vi",
        "--show-token",
    ])
    .expect("parse live-token --show-token");
    let live_shown = execute_command(live_shown_cli.command)
        .await
        .expect("run live-token --show-token");
    assert!(live_shown.success, "{}", live_shown.stderr);
    assert!(
        live_shown
            .stdout
            .contains("ephemeral_secret_token_987654321")
    );

    let aj_cli = Cli::try_parse_from([
        "gw-cli",
        "flywheel",
        "auto-judge",
        "--url",
        &base_url,
        "--admin-token",
        "adm_test_secret",
        "--limit",
        "10",
        "--dry-run",
    ])
    .expect("parse flywheel auto-judge");
    let aj_out = execute_command(aj_cli.command)
        .await
        .expect("run flywheel auto-judge");
    assert!(aj_out.success, "{}", aj_out.stderr);
    assert!(aj_out.stdout.contains("\"judged_count\": 2"));
}

#[tokio::test]
async fn m10_commands_enforce_validation_redirect_none_non_json_and_secret_scrubbing() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = hits.clone();
    let app = Router::new()
        .route(
            "/redirect-decisions",
            post({
                let hits = hits_clone.clone();
                move || {
                    let hits = hits.clone();
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        (
                            StatusCode::FOUND,
                            [(axum::http::header::LOCATION, "http://127.0.0.1:9/evil")],
                        )
                            .into_response()
                    }
                }
            }),
        )
        .route(
            "/v1/decisions",
            post(|| async {
                (
                    StatusCode::BAD_GATEWAY,
                    "upstream failed for gw_live_decide_secret and user@example.com auth_tokens/leak_tok_12345",
                )
            }),
        )
        .route(
            "/v1/live/token",
            post(|axum::Json(body): axum::Json<Value>| async move {
                if body["model"] == "trigger-short" {
                    return (
                        StatusCode::OK,
                        axum::Json(json!({
                            "token": "short_tok_12",
                            "debug_echo": "short_tok_12",
                            "ws_url": "wss://example.com"
                        })),
                    )
                        .into_response();
                }
                if body["model"] == "trigger-num-show" {
                    return (
                        StatusCode::OK,
                        axum::Json(json!({
                            "token": "auth_tokens/tok_1234567890_ok",
                            "note": "user@example.com"
                        })),
                    )
                        .into_response();
                }
                (
                    StatusCode::UNAUTHORIZED,
                    "bad token auth_tokens/tok_err_leak pxy_leak_12345 gw_live_live_secret",
                )
                    .into_response()
            }),
        )
        .route(
            "/admin/flywheel/auto-judge",
            post(|axum::Json(body): axum::Json<Value>| async move {
                if body["task_type"] == "non-json-200" {
                    return (StatusCode::OK, "<html>captive portal</html>").into_response();
                }
                assert_eq!(body["task_type"], "invoice_extract");
                assert_eq!(body["only_unscored"], false);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "admin_secret_m10_xyz leaked with pxy_abc123456",
                )
                    .into_response()
            }),
        )
        .route(
            "/mcp",
            post(|axum::Json(req): axum::Json<Value>| async move {
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                match req.get("method").and_then(Value::as_str).unwrap_or("") {
                    "initialize" => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "mock" }
                        }
                    }))
                    .into_response(),
                    "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
                    "tools/list" => axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [
                                { "name": "gateway_complete" },
                                { "name": "gateway_extract_json" },
                                { "name": "gateway_provider_status" },
                                { "name": "gateway_eval_prompt" }
                            ]
                        }
                    }))
                    .into_response(),
                    _ => StatusCode::BAD_REQUEST.into_response(),
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let base_url = format!("http://{addr}");

    // 1. Pre-flight client validation rejects bad inputs without network calls
    let err_empty_input = run_decide(&DecideConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        input: "   ".to_string(),
        questions_json: r#"{"q":{"type":"noul","instructions":"ok?"}}"#.to_string(),
        model: None,
    })
    .await;
    assert!(err_empty_input.is_err());

    let err_bad_model = run_decide(&DecideConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        input: "hi".to_string(),
        questions_json: r#"{"q":{"type":"noul","instructions":"ok?"}}"#.to_string(),
        model: Some("gpt-5".to_string()),
    })
    .await;
    assert!(err_bad_model.is_err());

    let err_live_missing_lang = run_live_token(&LiveTokenConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        mode: "live_translate".to_string(),
        model: None,
        target_lang: None,
        ttl_sec: None,
        show_token: false,
    })
    .await;
    assert!(err_live_missing_lang.is_err());

    let err_live_zero_ttl = run_live_token(&LiveTokenConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        mode: "live".to_string(),
        model: None,
        target_lang: None,
        ttl_sec: Some(0),
        show_token: false,
    })
    .await;
    assert!(err_live_zero_ttl.is_err());

    let err_aj_bounds = run_flywheel_auto_judge(&FlywheelAutoJudgeConfig {
        url: base_url.clone(),
        admin_token: "adm_1".to_string(),
        limit: 51,
        task_type: None,
        dry_run: true,
        only_unscored: true,
    })
    .await;
    assert!(err_aj_bounds.is_err());
    assert_eq!(hits.load(Ordering::SeqCst), 0);

    // 2. Non-2xx error scrubbing across decide, live-token, auto-judge
    let dec_err = run_decide(&DecideConfig {
        url: base_url.clone(),
        api_key: "gw_live_decide_secret".to_string(),
        input: "test".to_string(),
        questions_json: r#"{"q":{"type":"noul","instructions":"ok?"}}"#.to_string(),
        model: None,
    })
    .await
    .unwrap();
    assert!(!dec_err.success);
    assert!(!dec_err.stderr.contains("gw_live_decide_secret"));
    assert!(!dec_err.stderr.contains("user@example.com"));
    assert!(!dec_err.stderr.contains("leak_tok_12345"));

    let live_err = run_live_token(&LiveTokenConfig {
        url: base_url.clone(),
        api_key: "gw_live_live_secret".to_string(),
        mode: "live".to_string(),
        model: Some("gemini-3.8-live".to_string()),
        target_lang: None,
        ttl_sec: Some(60),
        show_token: false,
    })
    .await
    .unwrap();
    assert!(!live_err.success);
    assert!(!live_err.stderr.contains("tok_err_leak"));
    assert!(!live_err.stderr.contains("pxy_leak_12345"));
    assert!(!live_err.stderr.contains("gw_live_live_secret"));

    // 3. Short token full redaction + secondary echo scrubbing
    let live_short = run_live_token(&LiveTokenConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        mode: "live".to_string(),
        model: Some("trigger-short".to_string()),
        target_lang: None,
        ttl_sec: None,
        show_token: false,
    })
    .await
    .unwrap();
    assert!(live_short.success);
    assert!(!live_short.stdout.contains("short_tok_12"));

    // 4. --show-token preserves numeric segments inside token while scrubbing other fields
    let live_num = run_live_token(&LiveTokenConfig {
        url: base_url.clone(),
        api_key: "gw_live_k".to_string(),
        mode: "live".to_string(),
        model: Some("trigger-num-show".to_string()),
        target_lang: None,
        ttl_sec: None,
        show_token: true,
    })
    .await
    .unwrap();
    assert!(live_num.success);
    assert!(live_num.stdout.contains("auth_tokens/tok_1234567890_ok"));
    assert!(!live_num.stdout.contains("user@example.com"));

    // 5. Auto-judge forwards task_type & include_scored, scrubs 500, rejects non-JSON 200
    let aj_500 = run_flywheel_auto_judge(&FlywheelAutoJudgeConfig {
        url: base_url.clone(),
        admin_token: "admin_secret_m10_xyz".to_string(),
        limit: 5,
        task_type: Some("invoice_extract".to_string()),
        dry_run: false,
        only_unscored: false,
    })
    .await
    .unwrap();
    assert!(!aj_500.success);
    assert!(!aj_500.stderr.contains("admin_secret_m10_xyz"));
    assert!(!aj_500.stderr.contains("pxy_abc123456"));

    let aj_non_json = run_flywheel_auto_judge(&FlywheelAutoJudgeConfig {
        url: base_url.clone(),
        admin_token: "adm_tok".to_string(),
        limit: 5,
        task_type: Some("non-json-200".to_string()),
        dry_run: true,
        only_unscored: true,
    })
    .await;
    assert!(aj_non_json.is_err());

    // 6. mcp-smoke --require-decide fails when gateway_decide is absent from tools/list
    let mcp_missing_decide = run_mcp_smoke_with_options(&base_url, "gw_live_k", true)
        .await
        .unwrap();
    assert!(!mcp_missing_decide.success);
    assert!(
        mcp_missing_decide.stderr.contains("gateway_decide"),
        "{}",
        mcp_missing_decide.stderr
    );

    // 7. ValueEnum rejects invalid --mode on CLI
    assert!(
        Cli::try_parse_from([
            "gw-cli",
            "live-token",
            "--url",
            &base_url,
            "--api-key",
            "gw_live_k",
            "--mode",
            "invalid_mode",
        ])
        .is_err()
    );

    // 8. Policy::none() blocks 302 redirects on M10 endpoints without leaking secrets
    let redir_app = Router::new()
        .route(
            "/v1/decisions",
            post(|| async { Redirect::temporary("http://127.0.0.1:9/evil") }),
        )
        .route(
            "/v1/live/token",
            post(|| async { Redirect::temporary("http://127.0.0.1:9/evil") }),
        )
        .route(
            "/admin/flywheel/auto-judge",
            post(|| async { Redirect::temporary("http://127.0.0.1:9/evil") }),
        );
    let r_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let r_addr = r_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(r_listener, redir_app).await.unwrap() });
    let redir_base = format!("http://{r_addr}");

    for res in [
        run_decide(&DecideConfig {
            url: redir_base.clone(),
            api_key: "gw_live_redir_secret".to_string(),
            input: "hi".to_string(),
            questions_json: r#"{"q":{"type":"noul","instructions":"ok?"}}"#.to_string(),
            model: None,
        })
        .await
        .expect("decide 302 outcome"),
        run_live_token(&LiveTokenConfig {
            url: redir_base.clone(),
            api_key: "gw_live_redir_secret".to_string(),
            mode: "live".to_string(),
            model: None,
            target_lang: None,
            ttl_sec: None,
            show_token: false,
        })
        .await
        .expect("live-token 302 outcome"),
        run_flywheel_auto_judge(&FlywheelAutoJudgeConfig {
            url: redir_base.clone(),
            admin_token: "adm_redir_secret".to_string(),
            limit: 5,
            task_type: None,
            dry_run: true,
            only_unscored: true,
        })
        .await
        .expect("auto-judge 302 outcome"),
    ] {
        assert!(!res.success, "302 redirect must be treated as non-success");
        assert!(!res.stderr.contains("gw_live_redir_secret"));
        assert!(!res.stderr.contains("adm_redir_secret"));
    }
}
