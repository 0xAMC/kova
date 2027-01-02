use std::time::Duration;

use crate::http_client::endpoint_of;
use crate::media::MediaPolicy;
use crate::provider::config::{DEFAULT_TIMEOUT, ProviderConfig};

use super::types::OllamaThink;

const DEFAULT_BASE_URL: &str = "http://localhost:11434";

/// Configuration for the Ollama provider.
///
/// Connects to a locally-running (or remote) Ollama instance via its REST API.
/// Use [`new`](OllamaProviderConfig::new) for required fields and `with_*`
/// builders for optional settings.
///
/// # Example
/// ```rust,no_run
/// use kova_sdk::provider::ollama::{OllamaProvider, OllamaProviderConfig, OllamaThink};
///
/// let config = OllamaProviderConfig::new("qwen3")
///     .with_think(OllamaThink::High)
///     .with_keep_alive("10m");
///
/// let provider = OllamaProvider::new(config).unwrap();
/// ```
#[derive(Clone)]
pub struct OllamaProviderConfig {
    /// Base URL of the Ollama server. Defaults to `http://localhost:11434`.
    pub base_url: String,
    /// Ollama model identifier, e.g. `"llama3.2"`, `"qwen3"`, `"deepseek-r1"`.
    pub model: String,
    /// Longest silence to accept from the provider (default 300 s). An answer
    /// that keeps arriving may take longer.
    pub timeout: Duration,
    /// How long to keep the model loaded after inference, e.g. `"5m"` or `"0"`.
    pub keep_alive: Option<String>,
    /// Reasoning mode. Requires a model that supports thinking (e.g. `qwen3`, `deepseek-r1`).
    pub think: Option<OllamaThink>,
    /// Extra generation options merged into the Ollama `options` object.
    /// Common keys: `"top_k"`, `"seed"`, `"stop"`, `"repeat_penalty"`, `"num_ctx"`.
    pub extra_options: Option<serde_json::Map<String, serde_json::Value>>,
    /// Which images and PDFs to send; see [`MediaPolicy`].
    pub media: MediaPolicy,
}

// The pattern names every field, so that adding one forces a decision here.
impl std::fmt::Debug for OllamaProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            base_url,
            model,
            timeout,
            keep_alive,
            think,
            extra_options,
            media,
        } = self;
        // The `Debug` of the map's own key iterator prints the values too.
        let option_names = extra_options
            .as_ref()
            .map(|options| options.keys().collect::<Vec<_>>());
        f.debug_struct("OllamaProviderConfig")
            .field("base_url", &endpoint_of(base_url))
            .field("model", model)
            .field("timeout", timeout)
            .field("keep_alive", keep_alive)
            .field("think", think)
            .field("extra_options", &option_names)
            .field("media", media)
            .finish()
    }
}

impl OllamaProviderConfig {
    /// Create a config with the given model and sensible defaults.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            model: model.into(),
            timeout: DEFAULT_TIMEOUT,
            keep_alive: None,
            think: None,
            extra_options: None,
            media: MediaPolicy::default(),
        }
    }

    /// Override the Ollama server URL (useful for remote instances or testing).
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set model keep-alive duration. `"0"` unloads immediately after inference.
    pub fn with_keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }

    /// Enable thinking/reasoning mode.
    pub fn with_think(mut self, think: OllamaThink) -> Self {
        self.think = Some(think);
        self
    }

    /// Merge additional generation options into every request's `options` object.
    pub fn with_extra_options(
        mut self,
        options: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        self.extra_options = Some(options);
        self
    }

    /// Set which images and PDFs to send.
    pub fn with_media(mut self, media: MediaPolicy) -> Self {
        self.media = media;
        self
    }

    pub(super) fn chat_url(&self) -> String {
        format!("{}/api/chat", self.base_url.trim_end_matches('/'))
    }

    pub(super) fn tags_url(&self) -> String {
        format!("{}/api/tags", self.base_url.trim_end_matches('/'))
    }
}

impl ProviderConfig for OllamaProviderConfig {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn api_key(&self) -> Option<&str> {
        None
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_shows_no_secrets() {
        let options = serde_json::Map::from_iter([("top_k".to_string(), "MARK".into())]);
        let config = OllamaProviderConfig::new("m")
            .with_base_url("http://MARK:MARK@host.example:8080/MARK?sig=MARK")
            .with_extra_options(options);
        assert_eq!(
            format!("{config:?}"),
            r#"OllamaProviderConfig { base_url: "http://host.example:8080", model: "m", timeout: 300s, keep_alive: None, think: None, extra_options: Some(["top_k"]), media: MediaPolicy { images: true, pdfs: true, omit_unsupported: false } }"#
        );
    }
}
