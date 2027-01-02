use std::time::Duration;

use crate::http_client::endpoint_of;
use crate::media::MediaPolicy;
use crate::provider::config::{DEFAULT_TIMEOUT, ProviderConfig};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_API_VERSION: &str = "v1beta";

/// Configuration for the Google Gemini provider.
///
/// Authenticates via `x-goog-api-key` header. Use `new()` for required
/// fields and `with_*` methods for optional settings.
#[derive(Clone)]
pub struct GeminiProviderConfig {
    /// Base URL of the Gemini API. Defaults to `https://generativelanguage.googleapis.com`.
    pub base_url: String,
    /// Gemini model identifier, e.g. `"gemini-2.5-flash"`.
    pub model: String,
    /// API key for `x-goog-api-key` authentication.
    pub api_key: Option<String>,
    /// Longest silence to accept from the provider (default 300 s). An answer
    /// that keeps arriving may take longer.
    pub timeout: Duration,
    /// API version path segment. Defaults to `"v1beta"`.
    pub api_version: String,
    /// Token budget for extended thinking. -1 = dynamic (unlimited), 0 = disabled (default),
    /// positive value = cap. Only has effect on thinking-capable models (e.g. gemini-2.5-flash).
    pub thinking_budget: Option<i32>,
    /// Which images and PDFs to send; see [`MediaPolicy`].
    pub media: MediaPolicy,
}

// The pattern names every field, so that adding one forces a decision here.
impl std::fmt::Debug for GeminiProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            base_url,
            model,
            api_key,
            timeout,
            api_version,
            thinking_budget,
            media,
        } = self;
        f.debug_struct("GeminiProviderConfig")
            .field("base_url", &endpoint_of(base_url))
            .field("model", model)
            .field("api_key", &api_key.is_some())
            .field("timeout", timeout)
            .field("api_version", api_version)
            .field("thinking_budget", thinking_budget)
            .field("media", media)
            .finish()
    }
}

impl GeminiProviderConfig {
    /// Create a config with the given model and sensible defaults.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            model: model.into(),
            api_key: None,
            timeout: DEFAULT_TIMEOUT,
            api_version: DEFAULT_API_VERSION.to_string(),
            thinking_budget: None,
            media: MediaPolicy::default(),
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Override the base URL (useful for testing with a mock server).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    pub fn with_api_version(mut self, version: impl Into<String>) -> Self {
        self.api_version = version.into();
        self
    }

    pub fn with_thinking_budget(mut self, budget: i32) -> Self {
        self.thinking_budget = Some(budget);
        self
    }

    /// Set which images and PDFs to send.
    pub fn with_media(mut self, media: MediaPolicy) -> Self {
        self.media = media;
        self
    }

    pub(super) fn generate_content_url(&self, model: &str) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!(
            "{}/{}/models/{}:generateContent",
            base, self.api_version, model
        )
    }

    pub(super) fn stream_generate_content_url(&self, model: &str) -> String {
        let base = self.base_url.trim_end_matches('/');
        // alt=sse requests SSE format so we can reuse the shared SSE parser.
        format!(
            "{}/{}/models/{}:streamGenerateContent?alt=sse",
            base, self.api_version, model
        )
    }

    pub(super) fn models_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        format!("{}/{}/models", base, self.api_version)
    }
}

impl ProviderConfig for GeminiProviderConfig {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn model(&self) -> &str {
        &self.model
    }
    fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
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
        let config = GeminiProviderConfig::new("m")
            .with_base_url("http://MARK:MARK@host.example:8080/MARK?sig=MARK")
            .with_api_key("MARK");
        assert_eq!(
            format!("{config:?}"),
            r#"GeminiProviderConfig { base_url: "http://host.example:8080", model: "m", api_key: true, timeout: 300s, api_version: "v1beta", thinking_budget: None, media: MediaPolicy { images: true, pdfs: true, omit_unsupported: false } }"#
        );
    }
}
