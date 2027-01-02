#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "bedrock")]
pub mod bedrock;
pub mod config;
#[cfg(feature = "gemini")]
pub mod gemini;
#[cfg(any(
    feature = "openai",
    feature = "gemini",
    feature = "ollama",
    feature = "bedrock",
    feature = "anthropic"
))]
pub(crate) mod http;
#[cfg(any(
    feature = "openai",
    feature = "gemini",
    feature = "ollama",
    feature = "bedrock",
    feature = "anthropic"
))]
pub(crate) mod media;
#[cfg(feature = "ollama")]
pub mod ollama;
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(any(feature = "gemini", feature = "ollama"))]
mod tool_id;

use std::borrow::Cow;
use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures::Stream;

use crate::error::KovaError;
use crate::models::{
    ConversationMessage, InferenceConfig, ModelInfo, ModelResponse, StreamEvent, ToolDefinition,
};

/// Retry policy for provider calls made by the agent.
///
/// Applied to every `chat_completion` call and to *establishing* a
/// streaming response; failures mid-stream are never retried. Only errors
/// where [`KovaError::is_retryable`](crate::error::KovaError::is_retryable)
/// returns true (connection failures, timeouts, 408/429/5xx) trigger a
/// retry. Backoff doubles per attempt, capped at `max_backoff`.
#[derive(Debug, Clone, PartialEq)]
pub struct RetryConfig {
    /// Maximum retries after the initial attempt (default: 2).
    pub max_retries: u32,
    /// Backoff before the first retry; doubles each retry (default: 500ms).
    pub initial_backoff: Duration,
    /// Upper bound on a single backoff sleep (default: 10s).
    pub max_backoff: Duration,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 2,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(10),
        }
    }
}

impl RetryConfig {
    /// A policy that never retries.
    pub fn disabled() -> Self {
        Self {
            max_retries: 0,
            ..Self::default()
        }
    }

    /// Backoff duration before retry number `attempt` (0-based).
    pub(crate) fn backoff(&self, attempt: u32) -> Duration {
        self.initial_backoff
            .saturating_mul(2u32.saturating_pow(attempt))
            .min(self.max_backoff)
    }
}

/// LLM provider abstraction.
///
/// Implementations must be `Send + Sync` to allow safe concurrent usage
/// across async tasks and threads. The trait is object-safe, supporting
/// dynamic dispatch via `dyn LlmProvider`.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// The conversation as this provider sends it: media it cannot take replaced
    /// by notes, or refused with an error. It makes no request.
    ///
    /// The context budget and the default `count_tokens` measure the result. A
    /// provider that wraps another should forward this call.
    fn prepare_messages<'a>(
        &self,
        messages: &'a [ConversationMessage],
    ) -> Result<Cow<'a, [ConversationMessage]>, KovaError> {
        Ok(Cow::Borrowed(messages))
    }

    /// Approximate the prompt size of `messages` + `tools` in tokens.
    ///
    /// The default is a cheap offline heuristic (~4 chars/token plus per-item
    /// overhead) — good enough for budget guards and compaction triggers.
    /// Providers with a native counting endpoint (Anthropic) override this
    /// with an exact, network-backed count.
    async fn count_tokens(
        &self,
        messages: &[ConversationMessage],
        tools: &[ToolDefinition],
    ) -> Result<u32, KovaError> {
        let messages = self.prepare_messages(messages)?;
        Ok(heuristic_count_tokens(&messages, tools))
    }

    /// Send a chat completion request and receive a full response.
    async fn chat_completion(
        &self,
        messages: &[ConversationMessage],
        tools: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<ModelResponse, KovaError>;

    /// Send a chat completion request and receive a stream of response chunks.
    async fn chat_completion_stream(
        &self,
        messages: &[ConversationMessage],
        tools: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent, KovaError>> + Send>>, KovaError>;

    /// List available models from the provider.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, KovaError>;
}

/// Cheap offline token estimate: ~4 characters per token over all message
/// text/tool payloads and tool schemas, plus a small per-message overhead.
///
/// An image counts as 2,000 tokens and a PDF as 3,000 per started 100 KB, or
/// 3,000 if only its URL is known.
///
/// Deliberately provider-agnostic and slightly conservative — callers use it
/// for guardrails (context budgets, compaction triggers), not billing.
pub fn heuristic_count_tokens(
    messages: &[crate::models::ConversationMessage],
    tools: &[crate::models::ToolDefinition],
) -> u32 {
    use crate::models::ContentBlock;

    let media_chars = |media: &crate::media::Media| media.estimated_tokens() * 4;
    let mut chars: usize = 0;
    for msg in messages {
        chars += 8; // per-message formatting overhead (~2 tokens)
        for block in &msg.content {
            chars += match block {
                ContentBlock::Text { text } => text.len(),
                ContentBlock::ToolUse { name, input, .. } => {
                    name.len() + serde_json::to_string(input).map(|s| s.len()).unwrap_or(0) + 16
                }
                ContentBlock::ToolResult { content, media, .. } => {
                    content.len() + 16 + media.iter().map(media_chars).sum::<usize>()
                }
                ContentBlock::Media(media) => media_chars(media),
                ContentBlock::Thinking { thinking, .. } => thinking.len(),
            };
        }
    }
    for tool in tools {
        chars += tool.name.len()
            + tool.description.len()
            + serde_json::to_string(&tool.parameters)
                .map(|s| s.len())
                .unwrap_or(0)
            + 16;
    }
    (chars / 4) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::Media;
    use crate::models::{ContentBlock, Role};

    fn estimate(media: Media, in_tool_result: bool) -> u32 {
        let block = if in_tool_result {
            ContentBlock::ToolResult {
                tool_use_id: String::new(),
                content: String::new(),
                is_error: false,
                media: vec![media],
            }
        } else {
            ContentBlock::Media(media)
        };
        let message = ConversationMessage {
            role: Role::User,
            content: vec![block],
        };
        heuristic_count_tokens(&[message], &[])
    }

    #[test]
    fn image_estimate_ignores_size() {
        let image = |size: usize| {
            let mut data = b"GIF89a".to_vec();
            data.resize(size, 0);
            Media::from_bytes(data).unwrap()
        };
        assert_eq!(estimate(image(6), false), 2_002);
        assert_eq!(estimate(image(5_000_000), false), 2_002);
        assert_eq!(estimate(image(5_000_000), true), 2_006);
        let url = Media::image_url("https://host.example/a").unwrap();
        assert_eq!(estimate(url, false), 2_002);
    }

    #[test]
    fn pdf_estimate_grows_with_size() {
        let pdf = |size: usize| {
            let mut data = b"%PDF-".to_vec();
            data.resize(size, 0);
            Media::from_bytes(data).unwrap()
        };
        assert_eq!(estimate(pdf(100_000), false), 3_002);
        assert_eq!(estimate(pdf(100_001), false), 6_002);
        let url = Media::pdf_url("https://host.example/a").unwrap();
        assert_eq!(estimate(url, false), 3_002);
    }
}
