use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gw_cli::burst::{BurstConfig, BurstMethod, run_burst_test};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
struct RecordedRequest {
    request_line: String,
    headers: String,
    body: String,
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> RecordedRequest {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 1024];

    let header_end = loop {
        let n = socket.read(&mut tmp).await.expect("read request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let content_length = header_str
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                val.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    while buf.len() < header_end + content_length {
        let n = socket.read(&mut tmp).await.expect("read body");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let body_end = (header_end + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();
    let request_line = header_str.lines().next().unwrap_or_default().to_string();

    RecordedRequest {
        request_line,
        headers: header_str,
        body,
    }
}

async fn spawn_mock_server(
    allowed_limit: usize,
) -> (
    String,
    Arc<Mutex<Vec<RecordedRequest>>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback TcpListener");
    let addr = listener.local_addr().expect("local_addr");
    let counter = Arc::new(AtomicUsize::new(0));
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded);

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let counter = Arc::clone(&counter);
            let recorded = Arc::clone(&recorded_clone);
            tokio::spawn(async move {
                let req = read_http_request(&mut socket).await;
                recorded.lock().await.push(req);

                let idx = counter.fetch_add(1, Ordering::SeqCst);
                let response = if idx < allowed_limit {
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                } else {
                    "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                };

                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    (format!("http://{addr}"), recorded, handle)
}

#[tokio::test]
async fn burst_test_passes_when_server_rate_limits_after_expected_allowed() {
    let (url, recorded, server_handle) = spawn_mock_server(5).await;

    let summary = run_burst_test(&BurstConfig {
        url,
        api_key: "gw_live_test_secret_key_1234567890".to_string(),
        count: 15,
        expect_allowed: 5,
        route: "auto:fastest".to_string(),
        path: "/v1/chat/completions".to_string(),
        method: BurstMethod::Post,
    })
    .await
    .expect("run_burst_test should return summary");

    assert!(summary.passed, "expected burst test to pass: {summary:?}");
    assert_eq!(summary.total, 15);
    assert_eq!(summary.ok, 5);
    assert_eq!(summary.rate_limited, 10);
    assert_eq!(summary.other_errors, 0);
    assert!(summary.p50_ms >= 0.0);
    assert!(summary.p95_ms >= summary.p50_ms);

    let reqs = recorded.lock().await;
    assert_eq!(reqs.len(), 15);
    assert!(
        reqs[0]
            .request_line
            .starts_with("POST /v1/chat/completions "),
        "unexpected request line: {}",
        reqs[0].request_line
    );
    assert!(
        reqs[0]
            .headers
            .to_ascii_lowercase()
            .contains("authorization: bearer gw_live_test_secret_key_1234567890"),
        "missing bearer auth header: {}",
        reqs[0].headers
    );
    let body_json: serde_json::Value =
        serde_json::from_str(&reqs[0].body).expect("POST body should be valid JSON");
    assert_eq!(body_json["model"], "auto:fastest");
    assert_eq!(body_json["max_tokens"], 1);
    assert_eq!(body_json["stream"], false);

    server_handle.abort();
}

#[tokio::test]
async fn burst_test_fails_when_server_fails_open() {
    let (url, _recorded, server_handle) = spawn_mock_server(15).await;

    let summary = run_burst_test(&BurstConfig {
        url,
        api_key: "gw_live_test_secret_key_1234567890".to_string(),
        count: 15,
        expect_allowed: 5,
        route: "auto:fastest".to_string(),
        path: "/v1/chat/completions".to_string(),
        method: BurstMethod::Post,
    })
    .await
    .expect("run_burst_test should return summary");

    assert!(
        !summary.passed,
        "expected fail-open server to fail assertion: {summary:?}"
    );
    assert_eq!(summary.total, 15);
    assert_eq!(summary.ok, 15);
    assert_eq!(summary.rate_limited, 0);
    assert_eq!(summary.other_errors, 0);

    server_handle.abort();
}

#[tokio::test]
async fn burst_test_supports_get_method_for_models_endpoint() {
    let (url, recorded, server_handle) = spawn_mock_server(3).await;

    let summary = run_burst_test(&BurstConfig {
        url,
        api_key: "gw_live_test_secret_key_1234567890".to_string(),
        count: 8,
        expect_allowed: 3,
        route: "auto:fastest".to_string(),
        path: "/v1/models".to_string(),
        method: BurstMethod::Get,
    })
    .await
    .expect("run_burst_test GET should succeed");

    assert!(
        summary.passed,
        "expected GET burst test to pass: {summary:?}"
    );
    assert_eq!(summary.total, 8);
    assert_eq!(summary.ok, 3);
    assert_eq!(summary.rate_limited, 5);
    assert_eq!(summary.other_errors, 0);

    let reqs = recorded.lock().await;
    assert_eq!(reqs.len(), 8);
    assert!(
        reqs[0].request_line.starts_with("GET /v1/models "),
        "unexpected request line: {}",
        reqs[0].request_line
    );
    assert!(reqs[0].body.is_empty(), "GET should not send a body");

    server_handle.abort();
}

#[tokio::test]
async fn burst_test_fails_when_other_errors_occur_even_if_ok_matches_expected() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback TcpListener");
    let addr = listener.local_addr().expect("local_addr");
    let counter = Arc::new(AtomicUsize::new(0));

    let server_handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let counter = Arc::clone(&counter);
            tokio::spawn(async move {
                let _ = read_http_request(&mut socket).await;
                let idx = counter.fetch_add(1, Ordering::SeqCst);
                let response = if idx < 5 {
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                } else {
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                };
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    let summary = run_burst_test(&BurstConfig {
        url: format!("http://{addr}"),
        api_key: "gw_live_test_secret_key_1234567890".to_string(),
        count: 10,
        expect_allowed: 5,
        route: "auto:fastest".to_string(),
        path: "/v1/chat/completions".to_string(),
        method: BurstMethod::Post,
    })
    .await
    .expect("run_burst_test should return summary");

    assert!(!summary.passed);
    assert_eq!(summary.ok, 5);
    assert_eq!(summary.rate_limited, 0);
    assert_eq!(summary.other_errors, 5);

    server_handle.abort();
}
