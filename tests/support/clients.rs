//! One entry point per provider and embedding client method, so that a rule can
//! be asserted across all of them.
#![allow(dead_code)]

use std::time::Duration;

use futures::StreamExt;
use kova_sdk::error::KovaError;
use kova_sdk::models::*;
use kova_sdk::provider::LlmProvider;

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy)]
pub enum Method {
    Chat,
    Stream,
    ListModels,
    CountTokens,
}

pub fn messages(text: &str) -> Vec<ConversationMessage> {
    vec![ConversationMessage {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: text.to_string(),
        }],
    }]
}

pub async fn drive(
    provider: &dyn LlmProvider,
    method: Method,
    text: &str,
) -> Result<(), KovaError> {
    let msgs = messages(text);
    let cfg = InferenceConfig {
        max_tokens: Some(16),
        ..Default::default()
    };
    let call = async {
        match method {
            Method::Chat => provider.chat_completion(&msgs, &[], &cfg).await.map(drop),
            Method::Stream => {
                let mut stream = provider.chat_completion_stream(&msgs, &[], &cfg).await?;
                while let Some(event) = stream.next().await {
                    event?;
                }
                Ok(())
            }
            Method::ListModels => provider.list_models().await.map(drop),
            Method::CountTokens => provider.count_tokens(&msgs, &[]).await.map(drop),
        }
    };
    tokio::time::timeout(TIMEOUT, call)
        .await
        .expect("client call did not finish in time")
}

#[cfg(feature = "openai")]
pub fn openai(base: &str) -> kova_sdk::provider::openai::OpenAiCompatibleProvider {
    use kova_sdk::provider::openai::{OpenAiCompatibleProvider, OpenAiProviderConfig};
    OpenAiCompatibleProvider::new(
        OpenAiProviderConfig::new(base, "m")
            .with_api_key("test-key")
            .with_timeout(TIMEOUT),
    )
    .unwrap()
}

#[cfg(feature = "anthropic")]
pub fn anthropic(base: &str) -> kova_sdk::provider::anthropic::AnthropicProvider {
    use kova_sdk::provider::anthropic::{AnthropicProvider, AnthropicProviderConfig};
    AnthropicProvider::new(
        AnthropicProviderConfig::new("m")
            .with_base_url(base)
            .with_api_key("test-key")
            .with_timeout(TIMEOUT),
    )
    .unwrap()
}

#[cfg(feature = "gemini")]
pub fn gemini(base: &str) -> kova_sdk::provider::gemini::GeminiProvider {
    use kova_sdk::provider::gemini::{GeminiProvider, GeminiProviderConfig};
    GeminiProvider::new(
        GeminiProviderConfig::new("m")
            .with_base_url(base)
            .with_api_key("test-key")
            .with_timeout(TIMEOUT),
    )
    .unwrap()
}

#[cfg(feature = "ollama")]
pub fn ollama(base: &str) -> kova_sdk::provider::ollama::OllamaProvider {
    use kova_sdk::provider::ollama::{OllamaProvider, OllamaProviderConfig};
    OllamaProvider::new(
        OllamaProviderConfig::new("m")
            .with_base_url(base)
            .with_timeout(TIMEOUT),
    )
    .unwrap()
}

#[cfg(feature = "bedrock")]
pub async fn bedrock(base: &str) -> kova_sdk::provider::bedrock::BedrockProvider {
    use kova_sdk::provider::bedrock::{BedrockProvider, BedrockProviderConfig};
    BedrockProvider::new(
        BedrockProviderConfig::new("us-east-1", "m")
            .with_credentials("AKIDEXAMPLE", "test-secret", None)
            .with_endpoint_url(base)
            .with_timeout(TIMEOUT),
    )
    .await
    .unwrap()
}

#[cfg(any(feature = "openai", feature = "ollama"))]
pub async fn embed(provider: &dyn kova_sdk::embedding::EmbeddingProvider) -> Result<(), KovaError> {
    let input = ["hello".to_string()];
    tokio::time::timeout(TIMEOUT, provider.embed(&input))
        .await
        .expect("embed did not finish in time")
        .map(drop)
}
