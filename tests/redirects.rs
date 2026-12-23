//! Provider, embedding and MCP clients never follow a
//! redirect, and MCP URLs are sent as configured.
// Provider helpers are unused when provider features are off.
#![cfg_attr(not(feature = "openai"), allow(dead_code, unused_imports))]

#[path = "support/clients.rs"]
mod clients;
#[path = "support/mcp_stub.rs"]
mod mcp_stub;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use clients::{Method, drive};
use kova_sdk::error::KovaError;
use kova_sdk::mcp::{McpClient, McpTransport, TokenProvider};
use mcp_stub::{rpc_method, rpc_reply};
use serde_json::json;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const LOCATION_SECRET: &str = "LOCATIONSECRET";
const BODY_SECRET: &str = "BODYSECRET";

/// The other host: a success answer, so that following a redirect to it works.
async fn other_host() -> (MockServer, String) {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(|req: &Request| rpc_reply(req, &["t"]))
        .mount(&server)
        .await;
    let url = format!("http://localhost:{}", server.address().port());
    (server, url)
}

fn redirect(status: u16, to: &str) -> ResponseTemplate {
    ResponseTemplate::new(status)
        .insert_header(
            "location",
            format!("{to}/moved?token={LOCATION_SECRET}").as_str(),
        )
        .set_body_string(format!("moved: {BODY_SECRET}"))
}

async fn redirecting(status: u16, to: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(redirect(status, to))
        .mount(&server)
        .await;
    server
}

async fn count(server: &MockServer) -> usize {
    server.received_requests().await.unwrap().len()
}

async fn assert_refused(
    label: &str,
    result: Result<(), KovaError>,
    first: &MockServer,
    other: &MockServer,
) {
    assert_eq!(
        count(other).await,
        0,
        "{label}: a request reached the redirect target"
    );
    let err = result.expect_err(label);
    let text = format!("{err} {err:?}");
    assert!(
        text.to_lowercase().contains("redirect"),
        "{label}: error does not say the endpoint redirected: {err}"
    );
    assert!(
        !text.contains(LOCATION_SECRET) && !text.contains(BODY_SECRET),
        "{label}: error repeats redirect content: {err}"
    );
    assert!(
        !err.is_retryable(),
        "{label}: redirect must not be retryable"
    );
    assert_eq!(count(first).await, 1, "{label}: request was repeated");
}

macro_rules! provider_redirect_test {
    ($name:ident, $feature:literal, $make:expr, [$($method:ident),+]) => {
        #[cfg(feature = $feature)]
        #[tokio::test]
        async fn $name() {
            for method in [$(Method::$method),+] {
                let (other, target) = other_host().await;
                let first = redirecting(307, &target).await;
                let provider = $make(first.uri()).await;
                let result = drive(&provider, method, "hello").await;
                assert_refused(&format!("{method:?}"), result, &first, &other).await;
            }
        }
    };
}

provider_redirect_test!(
    openai_does_not_follow_redirects,
    "openai",
    |u: String| async move { clients::openai(&u) },
    [Chat, Stream, ListModels]
);
provider_redirect_test!(
    anthropic_does_not_follow_redirects,
    "anthropic",
    |u: String| async move { clients::anthropic(&u) },
    [Chat, Stream, ListModels, CountTokens]
);
provider_redirect_test!(
    gemini_does_not_follow_redirects,
    "gemini",
    |u: String| async move { clients::gemini(&u) },
    [Chat, Stream, ListModels]
);
provider_redirect_test!(
    ollama_does_not_follow_redirects,
    "ollama",
    |u: String| async move { clients::ollama(&u) },
    [Chat, Stream, ListModels]
);
provider_redirect_test!(
    bedrock_does_not_follow_redirects,
    "bedrock",
    |u: String| async move { clients::bedrock(&u).await },
    [Chat, Stream, ListModels]
);

#[cfg(feature = "openai")]
#[tokio::test]
async fn every_redirect_status_is_refused() {
    for status in [301, 302, 303, 308] {
        let (other, target) = other_host().await;
        let first = redirecting(status, &target).await;
        let result = drive(&clients::openai(&first.uri()), Method::ListModels, "x").await;
        assert_refused(&format!("status {status}"), result, &first, &other).await;
    }
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn openai_embeddings_do_not_follow_redirects() {
    use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;
    let (other, target) = other_host().await;
    let first = redirecting(307, &target).await;
    let provider = OpenAiEmbeddingProvider::new(first.uri(), "m")
        .unwrap()
        .with_api_key("test-key");
    let result = clients::embed(&provider).await;
    assert_refused("openai embed", result, &first, &other).await;
}

#[cfg(feature = "ollama")]
#[tokio::test]
async fn ollama_embeddings_do_not_follow_redirects() {
    use kova_sdk::embedding::ollama::OllamaEmbeddingProvider;
    let (other, target) = other_host().await;
    let first = redirecting(307, &target).await;
    let provider = OllamaEmbeddingProvider::new(first.uri(), "m").unwrap();
    let result = clients::embed(&provider).await;
    assert_refused("ollama embed", result, &first, &other).await;
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn agent_does_not_retry_a_redirect() {
    use kova_sdk::agent::AgentBuilder;
    let (other, target) = other_host().await;
    let first = redirecting(307, &target).await;
    let agent = AgentBuilder::new()
        .provider(Arc::new(clients::openai(&first.uri())))
        .build()
        .unwrap();
    let messages = clients::messages("hello");
    let result = tokio::time::timeout(Duration::from_secs(10), agent.run(&messages))
        .await
        .expect("run did not finish")
        .map(drop);
    assert_refused("agent run", result, &first, &other).await;
}

// ── MCP ─────────────────────────────────────────────────────────────────────

/// Behaves as an MCP server except that `on` is answered with a 307.
struct RedirectOn {
    on: &'static str,
    target: String,
    /// Answer the first matching request with 401, the retry with the redirect.
    after_401: bool,
    rejected: AtomicBool,
}

impl Respond for RedirectOn {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        if rpc_method(req) != self.on {
            return rpc_reply(req, &["t"]);
        }
        if self.after_401 && !self.rejected.swap(true, Ordering::SeqCst) {
            return ResponseTemplate::new(401);
        }
        redirect(307, &self.target)
    }
}

#[derive(Debug)]
struct StaticToken;

#[async_trait]
impl TokenProvider for StaticToken {
    async fn token(&self) -> Result<String, KovaError> {
        Ok("token".into())
    }
    async fn refresh(&self) -> Result<String, KovaError> {
        Ok("fresh".into())
    }
}

async fn mcp_server(on: &'static str, target: &str, after_401: bool) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(RedirectOn {
            on,
            target: target.to_string(),
            after_401,
            rejected: AtomicBool::new(false),
        })
        .mount(&server)
        .await;
    server
}

async fn methods(server: &MockServer) -> Vec<String> {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(rpc_method)
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Transport {
    Sse,
    Streamable,
}

fn transport(kind: Transport, url: String, auth: Option<Arc<dyn TokenProvider>>) -> McpTransport {
    let headers = HashMap::from([("x-api-key".to_string(), "test-key".to_string())]);
    match kind {
        Transport::Sse => McpTransport::HttpSse { url, headers },
        Transport::Streamable => McpTransport::StreamableHttp { url, headers, auth },
    }
}

/// Connect, list and call, stopping at the first error.
async fn mcp_session(transport: McpTransport) -> Result<(), KovaError> {
    let session = async {
        let client = McpClient::connect_with_timeout(transport, Duration::from_secs(3)).await?;
        client.tools_list().await?;
        client.tools_call("t", json!({ "q": "prompt" })).await?;
        Ok(())
    };
    tokio::time::timeout(Duration::from_secs(10), session)
        .await
        .expect("MCP session did not finish")
}

/// The redirected method is sent exactly `times`, nothing is sent after it, and
/// the other host sees nothing.
async fn check_mcp(kind: Transport, on: &'static str, after_401: bool) {
    let label = format!("{kind:?} redirect on {on}");
    let (other, target) = other_host().await;
    let first = mcp_server(on, &target, after_401).await;
    let auth = after_401.then(|| Arc::new(StaticToken) as Arc<dyn TokenProvider>);
    let result = mcp_session(transport(kind, first.uri(), auth)).await;

    assert_eq!(
        count(&other).await,
        0,
        "{label}: request reached the target"
    );
    let err = result.expect_err(&label);
    let text = format!("{err} {err:?}");
    assert!(
        text.to_lowercase().contains("redirect"),
        "{label}: error does not say the endpoint redirected: {err}"
    );
    assert!(
        !text.contains(LOCATION_SECRET) && !text.contains(BODY_SECRET),
        "{label}: error repeats redirect content: {err}"
    );
    let sent = methods(&first).await;
    let times = if after_401 { 2 } else { 1 };
    assert_eq!(
        sent.iter().filter(|m| *m == on).count(),
        times,
        "{label}: repeated or missing: {sent:?}"
    );
    assert_eq!(
        sent.iter().filter(|m| *m == "initialize").count(),
        if on == "initialize" { times } else { 1 },
        "{label}: reconnected: {sent:?}"
    );
    assert_eq!(
        sent.last().map(String::as_str),
        Some(on),
        "{label}: {sent:?}"
    );
}

#[tokio::test]
async fn streamable_initialize_redirect() {
    check_mcp(Transport::Streamable, "initialize", false).await;
}

#[tokio::test]
async fn streamable_initialized_notification_redirect() {
    check_mcp(Transport::Streamable, "notifications/initialized", false).await;
}

#[tokio::test]
async fn streamable_tools_list_redirect() {
    check_mcp(Transport::Streamable, "tools/list", false).await;
}

#[tokio::test]
async fn streamable_tools_call_redirect() {
    check_mcp(Transport::Streamable, "tools/call", false).await;
}

#[tokio::test]
async fn streamable_redirect_on_the_retry_after_401() {
    check_mcp(Transport::Streamable, "tools/call", true).await;
}

#[tokio::test]
async fn streamable_initialize_redirect_on_the_retry_after_401() {
    check_mcp(Transport::Streamable, "initialize", true).await;
}

#[tokio::test]
async fn http_sse_tools_list_redirect() {
    check_mcp_sse("tools/list").await;
}

#[tokio::test]
async fn http_sse_tools_call_redirect() {
    check_mcp_sse("tools/call").await;
}

/// The legacy transport has no `initialize` handshake.
async fn check_mcp_sse(on: &'static str) {
    let (other, target) = other_host().await;
    let first = mcp_server(on, &target, false).await;
    let result = mcp_session(transport(Transport::Sse, first.uri(), None)).await;
    assert_eq!(
        count(&other).await,
        0,
        "request reached the redirect target"
    );
    let err = result.expect_err(on);
    let text = format!("{err} {err:?}");
    assert!(text.to_lowercase().contains("redirect"), "{err}");
    assert!(
        !text.contains(LOCATION_SECRET) && !text.contains(BODY_SECRET),
        "{err}"
    );
    let sent = methods(&first).await;
    assert_eq!(sent.iter().filter(|m| *m == on).count(), 1, "{sent:?}");
}

#[tokio::test]
async fn mcp_trailing_slash_is_sent_as_configured() {
    for kind in [Transport::Sse, Transport::Streamable] {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(|req: &Request| {
                if req.url.path() == "/mcp/" {
                    rpc_reply(req, &["t"])
                } else {
                    ResponseTemplate::new(404)
                }
            })
            .mount(&server)
            .await;
        let url = format!("{}/mcp/", server.uri());
        mcp_session(transport(kind, url, None))
            .await
            .unwrap_or_else(|e| panic!("{kind:?}: {e}"));
    }
}
