use std::time::Duration;

use crate::http_client::endpoint_of;
use crate::media::MediaPolicy;
use crate::provider::config::DEFAULT_TIMEOUT;

/// Configuration for the native Anthropic (Messages API) provider.
#[derive(Clone)]
pub struct AnthropicProviderConfig {
    /// Base URL of the API (default `https://api.anthropic.com`).
    pub base_url: String,
    /// Default model identifier (e.g. `claude-opus-4-8`).
    pub model: String,
    /// API key sent as `x-api-key`. `None` only makes sense against proxies
    /// that inject their own auth.
    pub api_key: Option<String>,
    /// Longest silence to accept from the provider (default 300 s). An answer
    /// that keeps arriving may take longer.
    pub timeout: Duration,
    /// `max_tokens` used when the request's `InferenceConfig` doesn't set one.
    /// The Messages API requires it on every request (default 32_000).
    pub default_max_tokens: u32,
    /// Send `thinking: {"type": "adaptive"}` (recommended on Claude 4.6+;
    /// default true). Off = the model runs without extended thinking.
    pub adaptive_thinking: bool,
    /// `output_config.effort`: `low` | `medium` | `high` | `xhigh` | `max`.
    /// `None` uses the API default.
    pub effort: Option<String>,
    /// Automatic prompt caching (default true): a top-level
    /// `cache_control: {"type": "ephemeral"}` marks the last cacheable block,
    /// so repeated prefixes (system prompt, tools, conversation history) are
    /// served from cache. Cache reads/writes surface in `UsageStats`.
    pub cache: bool,
    /// `anthropic-version` header (default `2023-06-01`).
    pub api_version: String,
    /// Which images and PDFs to send; see [`MediaPolicy`].
    pub media: MediaPolicy,
}

// The pattern names every field, so that adding one forces a decision here.
impl std::fmt::Debug for AnthropicProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            base_url,
            model,
            api_key,
            timeout,
            default_max_tokens,
            adaptive_thinking,
            effort,
            cache,
            api_version,
            media,
        } = self;
        f.debug_struct("AnthropicProviderConfig")
            .field("base_url", &endpoint_of(base_url))
            .field("model", model)
            .field("api_key", &api_key.is_some())
            .field("timeout", timeout)
            .field("default_max_tokens", default_max_tokens)
            .field("adaptive_thinking", adaptive_thinking)
            .field("effort", effort)
            .field("cache", cache)
            .field("api_version", api_version)
            .field("media", media)
            .finish()
    }
}

impl AnthropicProviderConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://api.anthropic.com".to_string(),
            model: model.into(),
            api_key: None,
            timeout: DEFAULT_TIMEOUT,
            default_max_tokens: 32_000,
            adaptive_thinking: true,
            effort: None,
            cache: true,
            api_version: "2023-06-01".to_string(),
            media: MediaPolicy::default(),
        }
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_default_max_tokens(mut self, max_tokens: u32) -> Self {
        self.default_max_tokens = max_tokens;
        self
    }

    pub fn with_adaptive_thinking(mut self, enabled: bool) -> Self {
        self.adaptive_thinking = enabled;
        self
    }

    pub fn with_effort(mut self, effort: impl Into<String>) -> Self {
        self.effort = Some(effort.into());
        self
    }

    pub fn with_cache(mut self, enabled: bool) -> Self {
        self.cache = enabled;
        self
    }

    /// Set which images and PDFs to send.
    pub fn with_media(mut self, media: MediaPolicy) -> Self {
        self.media = media;
        self
    }

    /// URL of the Messages endpoint.
    pub(crate) fn messages_url(&self) -> String {
        format!("{}/v1/messages", self.base_url.trim_end_matches('/'))
    }

    /// URL of the token-counting endpoint.
    pub(crate) fn count_tokens_url(&self) -> String {
        format!(
            "{}/v1/messages/count_tokens",
            self.base_url.trim_end_matches('/')
        )
    }

    /// URL of the model-listing endpoint.
    pub(crate) fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url.trim_end_matches('/'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_shows_no_secrets() {
        let config = AnthropicProviderConfig::new("m")
            .with_base_url("http://MARK:MARK@host.example:8080/MARK?sig=MARK")
            .with_api_key("MARK");
        assert_eq!(
            format!("{config:?}"),
            r#"AnthropicProviderConfig { base_url: "http://host.example:8080", model: "m", api_key: true, timeout: 300s, default_max_tokens: 32000, adaptive_thinking: true, effort: None, cache: true, api_version: "2023-06-01", media: MediaPolicy { images: true, pdfs: true, omit_unsupported: false } }"#
        );
    }
}
