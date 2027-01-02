//! Secrets and content stay out of Debug
//! output, errors and logs. Each secret-capable field carries its own marker.

#[path = "support/clients.rs"]
mod clients;

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use kova_sdk::error::KovaError;
use kova_sdk::mcp::{McpClient, McpTransport, TokenProvider};
use tracing_subscriber::layer::SubscriberExt;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn assert_hidden(label: &str, output: &str, markers: &[&str]) {
    let leaked: Vec<_> = markers.iter().filter(|m| output.contains(**m)).collect();
    assert!(leaked.is_empty(), "{label} shows {leaked:?} in:\n{output}");
}

const URL: &str = "https://MARKUSER:MARKPASS@host.example/base?sig=MARKQUERY";
const URL_MARKERS: [&str; 3] = ["MARKUSER", "MARKPASS", "MARKQUERY"];

fn with_url<'a>(extra: &[&'a str]) -> Vec<&'a str> {
    URL_MARKERS
        .iter()
        .copied()
        .chain(extra.iter().copied())
        .collect()
}

// ── Debug ───────────────────────────────────────────────────────────────────

#[cfg(feature = "openai")]
#[test]
fn openai_config_debug() {
    use kova_sdk::provider::openai::OpenAiProviderConfig;
    let mut config = OpenAiProviderConfig::new(URL, "visible-model")
        .with_api_key("MARKKEY")
        .with_chat_completions_path("/chat?code=MARKCHATPATH")
        .with_models_path("/models?code=MARKMODELSPATH");
    config.extra.insert("x".into(), "MARKEXTRA".into());
    let out = format!("{config:?} {config:#?}");
    assert!(out.contains("visible-model"), "{out}");
    let markers = with_url(&["MARKKEY", "MARKCHATPATH", "MARKMODELSPATH", "MARKEXTRA"]);
    assert_hidden("OpenAiProviderConfig", &out, &markers);
}

#[cfg(feature = "anthropic")]
#[test]
fn anthropic_config_debug() {
    use kova_sdk::provider::anthropic::AnthropicProviderConfig;
    let config = AnthropicProviderConfig::new("visible-model")
        .with_base_url(URL)
        .with_api_key("MARKKEY");
    let out = format!("{config:?} {config:#?}");
    assert!(out.contains("visible-model"), "{out}");
    assert_hidden("AnthropicProviderConfig", &out, &with_url(&["MARKKEY"]));
}

#[cfg(feature = "gemini")]
#[test]
fn gemini_config_debug() {
    use kova_sdk::provider::gemini::GeminiProviderConfig;
    let config = GeminiProviderConfig::new("visible-model")
        .with_base_url(URL)
        .with_api_key("MARKKEY");
    let out = format!("{config:?} {config:#?}");
    assert!(out.contains("visible-model"), "{out}");
    assert_hidden("GeminiProviderConfig", &out, &with_url(&["MARKKEY"]));
}

#[cfg(feature = "ollama")]
#[test]
fn ollama_config_debug() {
    use kova_sdk::provider::ollama::OllamaProviderConfig;
    let mut options = serde_json::Map::new();
    options.insert("x".into(), "MARKOPTION".into());
    let config = OllamaProviderConfig::new("visible-model")
        .with_base_url(URL)
        .with_extra_options(options);
    let out = format!("{config:?} {config:#?}");
    assert!(out.contains("visible-model"), "{out}");
    assert_hidden("OllamaProviderConfig", &out, &with_url(&["MARKOPTION"]));
}

#[derive(Debug)]
struct Tokens {
    #[allow(dead_code)]
    cached: &'static str,
}

#[async_trait]
impl TokenProvider for Tokens {
    async fn token(&self) -> Result<String, KovaError> {
        Ok(String::new())
    }
    async fn refresh(&self) -> Result<String, KovaError> {
        Ok(String::new())
    }
}

#[test]
fn stdio_transport_debug() {
    let transport = McpTransport::Stdio {
        command: "server".into(),
        args: vec!["--api-key=MARKARG".into(), "MARKPOSITIONAL".into()],
        env: HashMap::from([("TOKEN".into(), "MARKENV".into())]),
    };
    let out = format!("{transport:?} {transport:#?}");
    assert_hidden("Stdio", &out, &["MARKARG", "MARKPOSITIONAL", "MARKENV"]);
}

#[test]
fn http_transports_debug() {
    let headers = HashMap::from([("Authorization".to_string(), "MARKHEADER".to_string())]);
    let sse = McpTransport::HttpSse {
        url: URL.into(),
        headers: headers.clone(),
    };
    let streamable = McpTransport::StreamableHttp {
        url: URL.into(),
        headers,
        auth: Some(Arc::new(Tokens {
            cached: "MARKTOKEN",
        })),
    };
    let markers = with_url(&["MARKHEADER", "MARKTOKEN"]);
    for transport in [sse, streamable] {
        let out = format!("{transport:?} {transport:#?}");
        assert_hidden("McpTransport", &out, &markers);
    }
}

// ── Log capture ─────────────────────────────────────────────────────────────

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Every event and span emitted by kova itself, at every level. Tests share the
/// buffer, so each one uses markers of its own.
fn logs() -> &'static Captured {
    static LOGS: OnceLock<Captured> = OnceLock::new();
    LOGS.get_or_init(|| {
        let captured = Captured::default();
        let writer = captured.clone();
        let subscriber = tracing_subscriber::registry()
            .with(
                tracing_subscriber::filter::Targets::new()
                    .with_target("kova_sdk", tracing::Level::TRACE),
            )
            .with(
                tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .with_writer(move || writer.clone()),
            );
        tracing::subscriber::set_global_default(subscriber).unwrap();
        captured
    })
}

// ── Errors and logs ─────────────────────────────────────────────────────────

/// A base URL on which nothing listens, with userinfo and a query.
fn dead_url(tag: &str) -> String {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    format!("http://{tag}USER:{tag}PASS@127.0.0.1:{port}/b?sig={tag}QUERY")
}

/// A server that answers every request with a 200 that cannot be decoded.
async fn garbled() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
        .mount(&server)
        .await;
    server
}

fn garbled_url(server: &MockServer, tag: &str) -> String {
    format!(
        "http://{tag}USER:{tag}PASS@{}/b?sig={tag}QUERY",
        server.address()
    )
}

fn check_error(label: &str, tag: &str, result: Result<(), KovaError>) {
    let err = result.expect_err(label);
    let markers = [
        format!("{tag}USER"),
        format!("{tag}PASS"),
        format!("{tag}QUERY"),
    ];
    let markers: Vec<&str> = markers.iter().map(String::as_str).collect();
    assert_hidden(label, &format!("{err} {err:?}"), &markers);
    assert_hidden(&format!("{label} logs"), &logs().text(), &markers);
}

macro_rules! provider_url_test {
    ($name:ident, $feature:literal, $tag:literal, $make:expr, [$($method:ident),+]) => {
        #[cfg(feature = $feature)]
        #[tokio::test]
        async fn $name() {
            use clients::Method;
            logs();
            let server = garbled().await;
            for method in [$(Method::$method),+] {
                for (kind, url) in [
                    ("connect", dead_url($tag)),
                    ("decode", garbled_url(&server, $tag)),
                ] {
                    // A stream over an undecodable 200 may simply end.
                    if kind == "decode" && matches!(method, Method::Stream) {
                        continue;
                    }
                    let provider = $make(url).await;
                    let result = clients::drive(&provider, method, "hello").await;
                    check_error(&format!("{method:?} {kind}"), $tag, result);
                }
            }
        }
    };
}

provider_url_test!(
    openai_errors_and_logs_hide_url_secrets,
    "openai",
    "OAI",
    |u: String| async move { clients::openai(&u) },
    [Chat, Stream, ListModels]
);
provider_url_test!(
    anthropic_errors_and_logs_hide_url_secrets,
    "anthropic",
    "ANT",
    |u: String| async move { clients::anthropic(&u) },
    [Chat, Stream, ListModels, CountTokens]
);
provider_url_test!(
    gemini_errors_and_logs_hide_url_secrets,
    "gemini",
    "GEM",
    |u: String| async move { clients::gemini(&u) },
    [Chat, Stream, ListModels]
);
provider_url_test!(
    ollama_errors_and_logs_hide_url_secrets,
    "ollama",
    "OLL",
    |u: String| async move { clients::ollama(&u) },
    [Chat, Stream, ListModels]
);
provider_url_test!(
    bedrock_errors_and_logs_hide_url_secrets,
    "bedrock",
    "BED",
    |u: String| async move { clients::bedrock(&u).await },
    [Chat, Stream, ListModels]
);

#[cfg(all(feature = "openai", feature = "ollama"))]
#[tokio::test]
async fn embedding_errors_hide_url_secrets() {
    use kova_sdk::embedding::ollama::OllamaEmbeddingProvider;
    use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;
    logs();
    let server = garbled().await;
    for url in [dead_url("EMB"), garbled_url(&server, "EMB")] {
        let openai = OpenAiEmbeddingProvider::new(url.clone(), "m").unwrap();
        check_error("openai embed", "EMB", clients::embed(&openai).await);
        let ollama = OllamaEmbeddingProvider::new(url, "m").unwrap();
        check_error("ollama embed", "EMB", clients::embed(&ollama).await);
    }
}

async fn mcp_list(transport: McpTransport) -> Result<(), KovaError> {
    let session = async {
        let client = McpClient::connect_with_timeout(transport, Duration::from_secs(3)).await?;
        client.tools_list().await.map(drop)
    };
    tokio::time::timeout(Duration::from_secs(12), session)
        .await
        .expect("MCP session did not finish")
}

#[tokio::test]
async fn http_sse_errors_and_logs_hide_url_secrets() {
    logs();
    let server = garbled().await;
    for url in [dead_url("SSE"), garbled_url(&server, "SSE")] {
        let transport = McpTransport::HttpSse {
            url,
            headers: HashMap::new(),
        };
        check_error("HttpSse", "SSE", mcp_list(transport).await);
    }
}

#[tokio::test]
async fn streamable_errors_and_logs_hide_url_secrets() {
    logs();
    let server = garbled().await;
    for url in [dead_url("STR"), garbled_url(&server, "STR")] {
        let transport = McpTransport::StreamableHttp {
            url,
            headers: HashMap::new(),
            auth: None,
        };
        check_error("StreamableHttp", "STR", mcp_list(transport).await);
    }
}

// ── Bedrock content ─────────────────────────────────────────────────────────

#[cfg(feature = "bedrock")]
mod bedrock_logs {
    use super::*;
    use aws_smithy_eventstream::frame::write_message_to;
    use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
    use clients::{Method, drive};
    use serde_json::{Value, json};

    #[tokio::test]
    async fn bedrock_logs_no_request_or_response_body() {
        let logs = logs();
        let server = MockServer::start().await;
        let body = json!({
            "output": { "message": { "role": "assistant", "content": [
                { "text": "CHATANSWER" },
                { "reasoningContent": { "reasoningText": { "text": "CHATREASONING" } } }
            ]}},
            "stopReason": "end_turn",
            "usage": { "inputTokens": 1, "outputTokens": 1, "totalTokens": 2 }
        });
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        let provider = clients::bedrock(&server.uri()).await;
        drive(&provider, Method::Chat, "CHATPROMPT").await.unwrap();

        let out = logs.text();
        assert!(out.contains("Bedrock"), "log capture is not working");
        assert_hidden(
            "Bedrock chat logs",
            &out,
            &["CHATPROMPT", "CHATANSWER", "CHATREASONING"],
        );
    }

    fn frame(event_type: &str, payload: Value) -> Vec<u8> {
        let message = Message::new_from_parts(
            vec![Header::new(
                ":event-type",
                HeaderValue::String(event_type.to_string().into()),
            )],
            bytes::Bytes::from(payload.to_string()),
        );
        let mut out = Vec::new();
        write_message_to(&message, &mut out).unwrap();
        out
    }

    #[tokio::test]
    async fn bedrock_logs_no_stream_payload_reasoning_or_signature() {
        let logs = logs();
        let delta = |d: Value| {
            frame(
                "contentBlockDelta",
                json!({"contentBlockIndex": 0, "delta": d}),
            )
        };
        let body = [
            delta(json!({ "text": "STREAMANSWER" })),
            delta(json!({ "reasoningContent": { "text": "STREAMREASONING" } })),
            delta(json!({ "reasoningContent": { "signature": "STREAMSIGNATURE" } })),
            delta(json!({ "toolUse": { "input": "STREAMTOOLINPUT" } })),
            frame("messageStop", json!({ "stopReason": "end_turn" })),
        ]
        .concat();
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body))
            .mount(&server)
            .await;
        let provider = clients::bedrock(&server.uri()).await;
        drive(&provider, Method::Stream, "STREAMPROMPT")
            .await
            .unwrap();

        assert_hidden(
            "Bedrock stream logs",
            &logs.text(),
            &[
                "STREAMPROMPT",
                "STREAMANSWER",
                "STREAMREASONING",
                "STREAMSIGNATURE",
                "STREAMTOOLINPUT",
            ],
        );
    }
}

// ── Media ───────────────────────────────────────────────────────────────────

#[cfg(all(feature = "openai", feature = "ollama"))]
#[tokio::test]
async fn media_is_hidden_in_debug_errors_and_logs() {
    use kova_sdk::media::Media;
    use kova_sdk::models::*;
    use kova_sdk::provider::LlmProvider;

    // Base64 keeps this prefix because it is aligned to three bytes.
    let image = Media::from_bytes(b"\x89PNG\r\n\x1a\n\0MARKPIXELS".as_slice()).unwrap();
    let url = Media::image_url(format!("{URL}/MARKPATH")).unwrap();
    let markers = with_url(&["MARKPIXELS", "TUFSS1BJWEVMU", "MARKPATH"]);
    assert!(
        serde_json::to_string(&image)
            .unwrap()
            .contains("TUFSS1BJWEVMU")
    );

    let logs = logs();
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(400))
        .mount(&server)
        .await;
    let openai = clients::openai(&server.uri());
    let ollama = clients::ollama(&server.uri());
    let providers: [&dyn LlmProvider; 2] = [&openai, &ollama];
    for media in [image, url] {
        let messages = [ConversationMessage {
            role: Role::User,
            content: vec![ContentBlock::Media(media)],
        }];
        assert_hidden("messages", &format!("{messages:?} {messages:#?}"), &markers);
        for provider in providers {
            let config = InferenceConfig::default();
            let err = provider
                .chat_completion(&messages, &[], &config)
                .await
                .unwrap_err();
            assert_hidden("error", &format!("{err} {err:?}"), &markers);
        }
    }
    let out = logs.text();
    assert!(out.contains("Media cannot be sent"), "{out}");
    assert_hidden("logs", &out, &["MARKPIXELS", "TUFSS1BJWEVMU", "MARKPATH"]);
}
