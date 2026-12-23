//! URL rules, observed through fetch_webpage.
//!
//! A URL passes the rules when its request reaches a local server. Names under
//! `.localhost` stand in for distinct hosts, so nothing leaves the machine.
//! Every refused URL is first shown to be reachable without rules.
#![cfg(feature = "web-tools")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use kova_sdk::tool::Tool;
use kova_sdk::tools::{FetchWebpageTool, ToolPolicy, WebPolicy, WebRule};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct Server {
    port: u16,
    hits: Arc<AtomicUsize>,
}

/// Listens on both loopback addresses, whichever a name resolves to first.
async fn server() -> Server {
    let (v4, v6) = loop {
        let v4 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = v4.local_addr().unwrap().port();
        if let Ok(v6) = TcpListener::bind(("::1", port)).await {
            break (v4, v6);
        }
    };
    let port = v4.local_addr().unwrap().port();
    let hits = Arc::new(AtomicUsize::new(0));
    for listener in [v4, v6] {
        let hits = Arc::clone(&hits);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                hits.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\n\
                          content-length: 2\r\nconnection: close\r\n\r\nok",
                    )
                    .await;
            }
        });
    }
    Server { port, hits }
}

fn rules(texts: &[&str], port: u16) -> Vec<WebRule> {
    texts
        .iter()
        .map(|t| t.replace("PORT", &port.to_string()))
        .map(|t| t.parse().unwrap_or_else(|e| panic!("rule {t}: {e}")))
        .collect()
}

async fn reaches(server: &Server, url: &str, allow: &[&str], deny: &[&str]) -> bool {
    let web = WebPolicy {
        allow_private_hosts: true,
        https_only: false,
        allowed_urls: rules(allow, server.port),
        denied_urls: rules(deny, server.port),
        ..WebPolicy::default()
    };
    let tool = FetchWebpageTool::new(Arc::new(ToolPolicy {
        web,
        ..ToolPolicy::default()
    }));
    let url = url.replace("PORT", &server.port.to_string());
    let before = server.hits.load(Ordering::SeqCst);
    let result = tokio::time::timeout(Duration::from_secs(5), tool.execute(json!({ "url": url })))
        .await
        .expect("fetch did not finish")
        .unwrap();
    let reached = server.hits.load(Ordering::SeqCst) > before;
    assert_eq!(reached, !result.is_error, "{url}: {}", result.content);
    reached
}

async fn check(allow: &[&str], deny: &[&str], passes: &[&str], refused: &[&str]) {
    let server = server().await;
    let mut wrong = Vec::new();
    for url in passes {
        if !reaches(&server, url, allow, deny).await {
            wrong.push(format!("refused {url}"));
        }
    }
    for url in refused {
        assert!(
            reaches(&server, url, &[], &[]).await,
            "{url} is unreachable even without rules"
        );
        if reaches(&server, url, allow, deny).await {
            wrong.push(format!("passed {url}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "allow {allow:?} deny {deny:?}: {wrong:#?}"
    );
}

#[tokio::test]
async fn host_wildcard_never_matches_past_the_host() {
    check(
        &["*.app.localhost:PORT"],
        &[],
        &[
            "http://a.app.localhost:PORT/",
            "http://b.a.app.localhost:PORT/x",
        ],
        &[
            "http://app.localhost:PORT/",
            "http://evilapp.localhost:PORT/",
            "http://localhost:PORT/.app.localhost",
            "http://localhost:PORT/?h=.app.localhost",
        ],
    )
    .await;
}

#[tokio::test]
async fn rules_match_scheme_host_and_port() {
    check(
        &["http://localhost:PORT"],
        &[],
        &["http://localhost:PORT/any?q=1"],
        &["http://127.0.0.1:PORT/", "http://a.localhost:PORT/"],
    )
    .await;
    check(
        &["https://localhost:*"],
        &[],
        &[],
        &["http://localhost:PORT/"],
    )
    .await;
}

#[tokio::test]
async fn deny_covers_spellings_of_the_host() {
    check(
        &[],
        &["app.localhost"],
        &["http://other.localhost:PORT/"],
        &[
            "http://app.localhost:PORT/",
            "http://APP.LocalHost:PORT/",
            "http://app.localhost.:PORT/",
            "http://user:pw@app.localhost:PORT/",
        ],
    )
    .await;
    for rule in ["b\u{FC}cher.localhost", "xn--bcher-kva.localhost"] {
        check(
            &[],
            &[rule],
            &[],
            &[
                "http://b\u{FC}cher.localhost:PORT/",
                "http://xn--bcher-kva.localhost:PORT/",
            ],
        )
        .await;
    }
    check(
        &[],
        &["127.0.0.1"],
        &[],
        &["http://2130706433:PORT/", "http://127.1:PORT/"],
    )
    .await;
}

#[tokio::test]
async fn invalid_rules_are_errors() {
    for text in [
        "",
        "http://",
        "ftp://example.com",
        "http://user@example.com",
        "example.com?q=1",
        "example.com:99999",
        "example.com:port",
        "*example.com",
        "a.*.example.com",
    ] {
        assert!(text.parse::<WebRule>().is_err(), "accepted {text:?}");
    }
}

#[tokio::test]
async fn deny_path_covers_percent_encoding() {
    check(
        &[],
        &["localhost/secret"],
        &["http://localhost:PORT/secretx", "http://localhost:PORT/ok"],
        &[
            "http://localhost:PORT/secret",
            "http://localhost:PORT/secret/x",
            "http://localhost:PORT/%73ecret",
            "http://localhost:PORT//secret",
        ],
    )
    .await;
}

#[tokio::test]
async fn allow_path_rejects_encoded_separators() {
    check(
        &["localhost:PORT/docs/*"],
        &[],
        &["http://localhost:PORT/docs/a"],
        &[
            "http://localhost:PORT/docsx",
            "http://localhost:PORT/other",
            "http://localhost:PORT/docs/..%2fadmin",
            "http://localhost:PORT/docs/a%2fb",
            "http://localhost:PORT/docs/a%5cb",
        ],
    )
    .await;
}

#[tokio::test]
async fn host_only_deny_refuses_everything_on_the_host_and_wins() {
    check(
        &["localhost:PORT", "a.localhost:PORT"],
        &["localhost"],
        &["http://a.localhost:PORT/"],
        &[
            "http://localhost:PORT/",
            "http://localhost:PORT/deep/path?q=1",
        ],
    )
    .await;
}

#[tokio::test]
async fn allow_without_a_port_allows_only_the_default_port() {
    check(&["localhost"], &[], &[], &["http://localhost:PORT/"]).await;
    check(&["localhost:*"], &[], &["http://localhost:PORT/"], &[]).await;
}
