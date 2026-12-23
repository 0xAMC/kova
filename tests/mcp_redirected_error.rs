//! MCP reports a redirect with the same non-retryable error.

use std::collections::HashMap;
use std::time::Duration;

use kova_sdk::error::KovaError;
use kova_sdk::mcp::{McpClient, McpTransport};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn redirecting() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(
            ResponseTemplate::new(307).insert_header("location", "http://localhost:9/elsewhere"),
        )
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn streamable_connect_returns_redirected_once() {
    let server = redirecting().await;
    let transport = McpTransport::StreamableHttp {
        url: server.uri(),
        headers: HashMap::new(),
        auth: None,
    };
    let result = McpClient::connect_with_timeout(transport, Duration::from_secs(3)).await;
    let err = result.err().expect("connect succeeded");
    assert!(
        matches!(err, KovaError::Redirected { status: 307 }),
        "{err:?}"
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn http_sse_list_returns_redirected_once() {
    let server = redirecting().await;
    let transport = McpTransport::HttpSse {
        url: server.uri(),
        headers: HashMap::new(),
    };
    let client = McpClient::connect_with_timeout(transport, Duration::from_secs(3))
        .await
        .unwrap();
    let err = client.tools_list().await.unwrap_err();
    assert!(
        matches!(err, KovaError::Redirected { status: 307 }),
        "{err:?}"
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}
