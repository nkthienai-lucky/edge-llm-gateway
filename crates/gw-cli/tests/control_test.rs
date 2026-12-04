use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Redirect};
use axum::routing::post;
use clap::Parser;
use gw_cli::control::{
    CacheCommands, CachePurgeConfig, Cli, Commands, FlywheelCommands, KeyCommands, ModelCommands,
    PromptCommands, PromptListConfig, PromptPushConfig, execute_command, run_cache_purge,
    run_mcp_smoke, run_prompt_list, run_prompt_push,
};
use gw_cli::eval::ModelTargetStatus;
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
        Commands::McpSmoke { url, api_key } => {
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
        Commands::McpSmoke { url, api_key } => {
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
                                    { "name": "gateway_eval_prompt" }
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
            min_f1_ratio,
            out_metrics,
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
            assert!((min_f1_ratio - 0.90).abs() < 1e-9);
            assert_eq!(
                out_metrics
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                Some("/tmp/metrics.json".to_string())
            );
        }
        other => panic!("unexpected command: {other:?}"),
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
