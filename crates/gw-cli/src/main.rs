use std::process::ExitCode;

use clap::Parser;
use gw_cli::control::{Cli, execute_command};
use gw_core::scrub_pii;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    match execute_command(cli.command).await {
        Ok(outcome) => {
            if !outcome.stdout.is_empty() {
                println!("{}", outcome.stdout);
            }
            if !outcome.stderr.is_empty() {
                eprintln!("{}", outcome.stderr);
            }
            if outcome.success {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("error: {}", scrub_pii(&format!("{err:#}")));
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use gw_cli::control::{Cli, Commands, HttpMethodArg, KeyCommands};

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
