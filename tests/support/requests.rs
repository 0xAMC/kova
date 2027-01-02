//! What each provider puts on the wire for a given conversation.
#![allow(dead_code)]

use kova_sdk::error::KovaError;
use kova_sdk::media::{Media, MediaPolicy};
use kova_sdk::models::*;
use kova_sdk::provider::LlmProvider;
use kova_sdk::provider::anthropic::{AnthropicProvider, AnthropicProviderConfig};
use kova_sdk::provider::bedrock::{BedrockProvider, BedrockProviderConfig};
use kova_sdk::provider::gemini::{GeminiProvider, GeminiProviderConfig};
use kova_sdk::provider::ollama::{OllamaProvider, OllamaProviderConfig};
use kova_sdk::provider::openai::{OpenAiCompatibleProvider, OpenAiProviderConfig};
use serde_json::{Value, json};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

pub const ALL: [&str; 5] = ["anthropic", "openai", "gemini", "bedrock", "ollama"];

pub async fn provider(name: &str, base: &str) -> Box<dyn LlmProvider> {
    provider_with(name, base, MediaPolicy::default()).await
}

pub async fn provider_with(name: &str, base: &str, media: MediaPolicy) -> Box<dyn LlmProvider> {
    match name {
        "anthropic" => {
            let config = AnthropicProviderConfig::new("m")
                .with_base_url(base)
                .with_media(media);
            Box::new(AnthropicProvider::new(config).unwrap())
        }
        "openai" => {
            let config = OpenAiProviderConfig::new(base, "m").with_media(media);
            Box::new(OpenAiCompatibleProvider::new(config).unwrap())
        }
        "gemini" => {
            let config = GeminiProviderConfig::new("m")
                .with_base_url(base)
                .with_media(media);
            Box::new(GeminiProvider::new(config).unwrap())
        }
        "ollama" => {
            let config = OllamaProviderConfig::new("m")
                .with_base_url(base)
                .with_media(media);
            Box::new(OllamaProvider::new(config).unwrap())
        }
        "bedrock" | "bedrock-cached" => {
            let config = BedrockProviderConfig::new("us-east-1", "m")
                .with_credentials("AKIDEXAMPLE", "test-secret", None)
                .with_endpoint_url(base)
                .with_cache(name == "bedrock-cached")
                .with_media(media);
            Box::new(BedrockProvider::new(config).await.unwrap())
        }
        other => panic!("no provider {other}"),
    }
}

/// A server that records requests and refuses them all.
pub async fn recorder() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(400).set_body_string("recorded"))
        .mount(&server)
        .await;
    server
}

pub async fn bodies(server: &MockServer) -> Vec<String> {
    let requests = server.received_requests().await.unwrap();
    let bodies = requests.into_iter().map(|r| r.body);
    bodies.map(|b| String::from_utf8(b).unwrap()).collect()
}

pub fn tools() -> Vec<ToolDefinition> {
    vec![ToolDefinition {
        name: "look".into(),
        description: "Look at something".into(),
        parameters: json!({ "type": "object", "properties": { "at": { "type": "string" } } }),
    }]
}

pub fn text(text: &str) -> ContentBlock {
    ContentBlock::Text { text: text.into() }
}

pub fn message(role: Role, content: Vec<ContentBlock>) -> ConversationMessage {
    ConversationMessage { role, content }
}

pub fn call(id: &str) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: "look".into(),
        input: json!({ "at": id }),
        provider_metadata: None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Call {
    Chat,
    Stream,
    Count,
}

pub async fn make(
    provider: &dyn LlmProvider,
    kind: Call,
    messages: &[ConversationMessage],
) -> Result<(), KovaError> {
    let (tools, config) = (tools(), InferenceConfig::default());
    match kind {
        Call::Chat => provider
            .chat_completion(messages, &tools, &config)
            .await
            .map(drop),
        Call::Stream => provider
            .chat_completion_stream(messages, &tools, &config)
            .await
            .map(drop),
        Call::Count => provider.count_tokens(messages, &tools).await.map(drop),
    }
}

pub const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
pub const PNG_64: &str = "iVBORw0KGgo=";
pub const PDF: &[u8] = b"%PDF-1.7";
pub const PDF_64: &str = "JVBERi0xLjc=";

pub fn image() -> Media {
    Media::from_bytes(PNG).unwrap()
}

pub fn gif() -> Media {
    Media::from_bytes(b"GIF89a".as_slice()).unwrap()
}

pub fn pdf() -> Media {
    Media::from_bytes(PDF).unwrap()
}

pub fn user(content: Vec<ContentBlock>) -> ConversationMessage {
    message(Role::User, content)
}

pub fn result(id: &str, content: &str, is_error: bool, media: Vec<Media>) -> ConversationMessage {
    message(
        Role::Tool,
        vec![ContentBlock::ToolResult {
            tool_use_id: id.into(),
            content: content.into(),
            is_error,
            media,
        }],
    )
}

/// The messages that both call types put in the request.
pub async fn sent(
    name: &str,
    policy: MediaPolicy,
    messages: &[ConversationMessage],
) -> Result<Value, KovaError> {
    let server = recorder().await;
    let provider = provider_with(name, &server.uri(), policy).await;
    let mut sent = Vec::new();
    for kind in [Call::Chat, Call::Stream] {
        match make(&*provider, kind, messages).await {
            Err(KovaError::Provider { .. }) => {}
            Err(other) => {
                assert_eq!(bodies(&server).await, Vec::<String>::new());
                return Err(other);
            }
            Ok(()) => panic!("the recorder accepts nothing"),
        }
        let body: Value = serde_json::from_str(bodies(&server).await.last().unwrap()).unwrap();
        let key = if name == "gemini" {
            "contents"
        } else {
            "messages"
        };
        sent.push(body[key].clone());
    }
    assert_eq!(sent[0], sent[1], "{name}: streaming differs");
    Ok(sent.remove(0))
}
