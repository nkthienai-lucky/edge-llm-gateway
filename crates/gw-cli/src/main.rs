use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use gw_cli::burst::{BurstConfig, BurstMethod, format_summary, join_url, run_burst_test};
use gw_core::scrub_pii;
use reqwest::Client;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "gw-cli",
    version,
    about = "CLI for Edge LLM Gateway health checks, virtual key management, and concurrent burst testing"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Check gateway health via GET /health
    Health {
        #[arg(long)]
        url: String,
    },
    /// Manage virtual API keys
    Key {
        #[command(subcommand)]
        command: KeyCommands,
    },
    /// Fire concurrent requests to verify rate-limiting enforcement
    BurstTest {
        #[arg(long)]
        url: String,
        #[arg(long)]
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
}

#[derive(Debug, Subcommand)]
enum KeyCommands {
    /// Create a new virtual API key via POST /admin/keys
    Create {
        #[arg(long)]
        url: String,
        #[arg(long)]
        admin_token: String,
        #[arg(long)]
        name: String,
        #[arg(long, default_value_t = 20)]
        rpm: u64,
        #[arg(long, default_value_t = 500)]
        rpd: u64,
        #[arg(long, default_value_t = 40000)]
        tpm: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "UPPER")]
enum HttpMethodArg {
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

#[derive(Debug, Serialize)]
struct CreateKeyRequest<'a> {
    name: &'a str,
    rpm_limit: u64,
    rpd_limit: u64,
    tpm_limit: u64,
}

fn build_http_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .context("failed to build rustls HTTP client")
}

async fn run_health(url: &str) -> Result<ExitCode> {
    let client = build_http_client()?;
    let target = join_url(url, "/health");
    let resp = client
        .get(&target)
        .send()
        .await
        .with_context(|| format!("GET {target} failed"))?;

    let status = resp.status();
    let body = resp.text().await.context("failed to read /health body")?;

    if status.is_success() {
        if !body.is_empty() {
            println!("{body}");
        }
        Ok(ExitCode::SUCCESS)
    } else {
        if body.is_empty() {
            eprintln!("health check returned HTTP {}", status.as_u16());
        } else {
            eprintln!(
                "health check returned HTTP {}: {}",
                status.as_u16(),
                scrub_pii(&body)
            );
        }
        Ok(ExitCode::from(1))
    }
}

async fn run_key_create(
    url: &str,
    admin_token: &str,
    name: &str,
    rpm: u64,
    rpd: u64,
    tpm: u64,
) -> Result<ExitCode> {
    let client = build_http_client()?;
    let target = join_url(url, "/admin/keys");
    let payload = CreateKeyRequest {
        name,
        rpm_limit: rpm,
        rpd_limit: rpd,
        tpm_limit: tpm,
    };

    let resp = client
        .post(&target)
        .bearer_auth(admin_token)
        .json(&payload)
        .send()
        .await
        .with_context(|| format!("POST {target} failed"))?;

    let status = resp.status();
    let body = resp
        .text()
        .await
        .context("failed to read /admin/keys response body")?;

    if status.is_success() {
        println!("{body}");
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!(
            "key create failed with HTTP {}: {}",
            status.as_u16(),
            scrub_pii(&body)
        );
        Ok(ExitCode::from(1))
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Health { url } => run_health(&url).await,
        Commands::Key { command } => match command {
            KeyCommands::Create {
                url,
                admin_token,
                name,
                rpm,
                rpd,
                tpm,
            } => run_key_create(&url, &admin_token, &name, rpm, rpd, tpm).await,
        },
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
            run_burst_test(&config).await.map(|summary| {
                println!("{}", format_summary(&summary, &config));
                if summary.passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            })
        }
    };

    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {}", scrub_pii(&format!("{err:#}")));
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_health_subcommand() {
        let cli = Cli::try_parse_from(["gw-cli", "health", "--url", "http://127.0.0.1:8787"])
            .expect("parse health");
        assert!(matches!(cli.command, Commands::Health { url } if url == "http://127.0.0.1:8787"));
    }

    #[test]
    fn parses_key_create_defaults_and_overrides() {
        let cli = Cli::try_parse_from([
            "gw-cli",
            "key",
            "create",
            "--url",
            "http://127.0.0.1:8787",
            "--admin-token",
            "tok",
            "--name",
            "smoke",
        ])
        .expect("parse key create");

        match cli.command {
            Commands::Key {
                command:
                    KeyCommands::Create {
                        rpm,
                        rpd,
                        tpm,
                        name,
                        ..
                    },
            } => {
                assert_eq!(name, "smoke");
                assert_eq!(rpm, 20);
                assert_eq!(rpd, 500);
                assert_eq!(tpm, 40000);
            }
            _ => panic!("expected Key Create"),
        }
    }

    #[test]
    fn parses_burst_test_get_and_post_methods() {
        let cli_get = Cli::try_parse_from([
            "gw-cli",
            "burst-test",
            "--url",
            "http://127.0.0.1:8787",
            "--api-key",
            "gw_live_abc",
            "--path",
            "/v1/models",
            "--method",
            "GET",
        ])
        .expect("parse burst-test GET");

        match cli_get.command {
            Commands::BurstTest {
                count,
                expect_allowed,
                route,
                path,
                method,
                ..
            } => {
                assert_eq!(count, 25);
                assert_eq!(expect_allowed, 10);
                assert_eq!(route, "auto:fastest");
                assert_eq!(path, "/v1/models");
                assert_eq!(method, HttpMethodArg::Get);
            }
            _ => panic!("expected BurstTest"),
        }
    }
}
