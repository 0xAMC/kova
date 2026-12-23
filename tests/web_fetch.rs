//! Guardrails of the web tools that are observable
//! through the current API.
#![cfg(feature = "web-tools")]

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kova_sdk::tool::Tool;
use kova_sdk::tools::{
    FetchWebpageTool, ToolPolicy, WebPolicy, fetch_text, fetch_text_with_headers,
};
use serde_json::json;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn local_web() -> WebPolicy {
    WebPolicy {
        allow_private_hosts: true,
        https_only: false,
        ..WebPolicy::default()
    }
}

async fn serving(body: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_string(body))
        .mount(&server)
        .await;
    server
}

fn url(s: &str) -> reqwest::Url {
    reqwest::Url::parse(s).unwrap()
}

async fn fetch(target: &reqwest::Url, web: &WebPolicy) -> Result<String, String> {
    tokio::time::timeout(Duration::from_secs(5), fetch_text(target, web))
        .await
        .expect("fetch_text did not finish")
}

async fn requests(server: &MockServer) -> usize {
    server.received_requests().await.unwrap().len()
}

#[tokio::test]
async fn fetch_text_enforces_https_only() {
    let server = serving("body").await;
    let web = WebPolicy {
        https_only: true,
        ..local_web()
    };
    let target = url(&server.uri());
    let plain = fetch(&target, &web).await;
    let with_headers = fetch_text_with_headers(&target, &web, &[("x-token", "t")]).await;
    assert_eq!(requests(&server).await, 0, "a plain http request was sent");
    assert!(plain.is_err(), "{plain:?}");
    assert!(with_headers.is_err(), "{with_headers:?}");
}

#[tokio::test]
async fn fetch_text_enforces_max_response_bytes() {
    let server = serving(&"a".repeat(100_000)).await;
    let web = WebPolicy {
        max_response_bytes: 1000,
        ..local_web()
    };
    let target = url(&server.uri());
    let body = fetch(&target, &web).await.unwrap();
    assert_eq!(body.len(), 1000, "body not cut at the limit");
    let body = fetch_text_with_headers(&target, &web, &[]).await.unwrap();
    assert_eq!(body.len(), 1000, "body not cut at the limit");
}

#[tokio::test]
async fn control_body_at_the_limit_is_whole() {
    let server = serving(&"a".repeat(1000)).await;
    let web = WebPolicy {
        max_response_bytes: 1000,
        ..local_web()
    };
    assert_eq!(fetch(&url(&server.uri()), &web).await.unwrap().len(), 1000);
}

#[tokio::test]
async fn fetch_errors_hide_query_userinfo_and_headers() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let target = url(&format!(
        "http://MARKUSER:MARKPASS@127.0.0.1:{port}/s?api_key=MARKQUERY"
    ));
    let headers = [("x-token", "MARKHEADER")];
    let strict = WebPolicy {
        allow_private_hosts: false,
        ..local_web()
    };
    // A refused connection and a refused address.
    for web in [local_web(), strict] {
        let errors = [
            fetch(&target, &web).await.unwrap_err(),
            fetch_text_with_headers(&target, &web, &headers)
                .await
                .unwrap_err(),
        ];
        for err in errors {
            for marker in ["MARKUSER", "MARKPASS", "MARKQUERY", "MARKHEADER"] {
                assert!(!err.contains(marker), "error shows {marker}: {err}");
            }
        }
    }
}

async fn fetch_page(page: String) -> String {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_raw(page, "text/html"))
        .mount(&server)
        .await;
    let policy = ToolPolicy {
        web: local_web(),
        ..ToolPolicy::default()
    };
    let result = FetchWebpageTool::new(Arc::new(policy))
        .execute(json!({ "url": server.uri() }))
        .await
        .unwrap();
    assert!(!result.is_error, "{}", result.content);
    result.content
}

#[tokio::test]
async fn only_a_meta_tag_gives_the_author() {
    let prose = "Readable prose, with commas, to satisfy extraction. ".repeat(8);
    let visible = r#"<p class="byline">Visible Name</p>"#;
    for (meta, start) in [
        ("", "# Title of the page\n\nSource:"),
        (
            "<meta name=author content='Meta &amp;amp; Name'>",
            "# Title of the page\n\nBy Meta & Name\n\nSource:",
        ),
        (
            "<meta property=article:author content='Meta Name'>",
            "# Title of the page\n\nBy Meta Name\n\nSource:",
        ),
    ] {
        let head = format!("<head><title>Title of the page</title>{meta}</head>");
        let page = format!("<html>{head}<body>{visible}<p>{prose}</p>");
        let text = fetch_page(page).await;
        assert!(text.starts_with(start), "{meta}: {text}");
        assert!(!text.contains("By Visible"), "{meta}: {text}");
    }
}

#[tokio::test]
async fn an_author_named_only_in_the_text_stays_in_the_body() {
    let prose = "Readable prose, with commas, to satisfy extraction. ".repeat(8);
    for (visible, expected) in [
        (r#"<p class="byline">Visible Name</p>"#, "Visible Name"),
        (
            r#"<p>by <a rel="author" href="/v">Visible Name</a></p>"#,
            "by [Visible Name](",
        ),
        (
            r#"<h2 id="_mapping_authors">MAPPING AUTHORS</h2>"#,
            "## MAPPING AUTHORS",
        ),
    ] {
        let page = format!(
            "<html><head><title>Title of the page</title></head>\
             <body><div><p>First. {prose}</p>{visible}<p>Second. {prose}</p></div>"
        );
        let text = fetch_page(page).await;
        assert!(text.starts_with("# Title of the page\n\nSource:"), "{text}");
        let place = text.find(expected).unwrap_or_else(|| panic!("{text}"));
        let before = text.find("First. ").unwrap();
        let after = text.find("Second. ").unwrap();
        assert!(before < place && place < after, "{text}");
    }
}

#[tokio::test]
async fn json_ld_gives_neither_title_nor_author() {
    let prose = "Readable prose, with commas, to satisfy extraction. ".repeat(8);
    let page = format!(
        r#"<html><head><title>Title of the page</title><script type="application/ld+json">
        {{"@context":"http://schema.org","@type":"Article","headline":"Hidden headline",
        "author":{{"name":"Hidden Author"}}}}</script></head><body><p>{prose}</p>"#
    );
    let text = fetch_page(page).await;
    assert!(text.starts_with("# Title of the page\n\nSource:"), "{text}");
    assert!(!text.contains("Hidden"), "{text}");
}

/// On this runtime everything shares one thread.
#[tokio::test(flavor = "current_thread")]
async fn other_tasks_run_while_a_page_is_converted() {
    let server = MockServer::start().await;
    let page = "<p>Some text, with commas, in a paragraph.</p>".repeat(10_000);
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_raw(page, "text/html"))
        .mount(&server)
        .await;
    let web = local_web();
    let tool = FetchWebpageTool::new(Arc::new(ToolPolicy {
        web,
        ..ToolPolicy::default()
    }));
    let started = Instant::now();
    let fetch = tool.execute(json!({ "url": server.uri() }));
    tokio::pin!(fetch);
    let mut longest_pause = Duration::ZERO;
    let mut last = started;
    let result = loop {
        tokio::select! {
            result = &mut fetch => break result.unwrap(),
            _ = tokio::time::sleep(Duration::from_millis(1)) => {}
        }
        longest_pause = longest_pause.max(last.elapsed());
        last = Instant::now();
    };
    longest_pause = longest_pause.max(last.elapsed());
    assert!(!result.is_error, "{}", result.content);
    let total = started.elapsed();
    assert!(longest_pause < total / 2, "{longest_pause:?} of {total:?}");
}

#[tokio::test]
async fn control_allowlist_only_without_rules_denies_all() {
    let server = serving("body").await;
    let policy = ToolPolicy {
        web: WebPolicy {
            allowlist_only: true,
            ..local_web()
        },
        ..ToolPolicy::default()
    };
    let result = FetchWebpageTool::new(Arc::new(policy))
        .execute(json!({ "url": server.uri() }))
        .await
        .unwrap();
    assert!(result.is_error, "{}", result.content);
    assert_eq!(requests(&server).await, 0);
}

// ── proxy variables are ignored ──────────────────────────────────────

const CHILD_TARGET: &str = "KOVA_TEST_PROXY_TARGET";

/// Does nothing unless started by the test below, which sets the proxy
/// variables on this process only.
#[tokio::test]
async fn proxy_child_process() {
    let Ok(target) = std::env::var(CHILD_TARGET) else {
        return;
    };
    let web = local_web();
    let direct = fetch(&url(&target), &web).await;
    let policy = ToolPolicy {
        web,
        ..ToolPolicy::default()
    };
    let page = FetchWebpageTool::new(Arc::new(policy))
        .execute(json!({ "url": target }))
        .await
        .unwrap();
    println!("direct={direct:?} page={}", page.content);
}

#[tokio::test(flavor = "multi_thread")]
async fn web_requests_ignore_proxy_variables() {
    let origin = serving("from the origin").await;
    let proxy = serving("from the proxy").await;
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "proxy_child_process", "--nocapture"])
        .env(CHILD_TARGET, origin.uri())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for name in ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "ALL_PROXY"] {
        command.env(name, proxy.uri());
    }
    command.env_remove("NO_PROXY").env_remove("no_proxy");

    let mut child = command.spawn().unwrap();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(20) {
            child.kill().ok();
            panic!("child process did not finish");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(status.success(), "child process failed");
    assert_eq!(requests(&proxy).await, 0, "the proxy received requests");
    assert_eq!(requests(&origin).await, 2);
}
