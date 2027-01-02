use std::time::Duration;

use crate::http_client::endpoint_of;
use crate::media::MediaPolicy;
use crate::provider::config::{DEFAULT_TIMEOUT, ProviderConfig};

/// Percent-encode a string for use in a URL path segment.
///
/// Bedrock inference profile IDs (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`)
/// and ARNs contain characters like `:` and `/` that must be encoded in the URL path.
pub(super) fn encode_path_segment(s: &str) -> String {
    let mut encoded = String::with_capacity(s.len() * 2);
    for byte in s.bytes() {
        match byte {
            // Unreserved characters (RFC 3986 §2.3) — safe in path segments
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            // Everything else gets percent-encoded
            _ => {
                encoded.push('%');
                encoded.push_str(&format!("{:02X}", byte));
            }
        }
    }
    encoded
}

pub struct BedrockProviderConfig {
    pub region: String,
    pub model_id: String,
    pub profile: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub session_token: Option<String>,
    /// Longest silence to accept from the provider (default 300 s). An answer
    /// that keeps arriving may take longer.
    pub timeout: Duration,
    pub endpoint_url: Option<String>,
    /// Passed verbatim as `additionalModelRequestFields` in the Converse API request.
    /// Use this for any model-specific parameters beyond the standard `inferenceConfig` fields.
    /// The key/value structure is model-defined — consult the model's AWS documentation.
    pub additional_model_request_fields: Option<serde_json::Value>,
    /// Bedrock prompt caching (cachePoint placement). Opt-in; see [`Self::with_cache`].
    pub cache: bool,
    /// Which images and PDFs to send; see [`MediaPolicy`].
    pub media: MediaPolicy,
    base_url: String,
}

// The pattern names every field, so that adding one forces a decision here.
impl std::fmt::Debug for BedrockProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            region,
            model_id,
            profile,
            access_key_id,
            secret_access_key,
            session_token,
            timeout,
            endpoint_url,
            additional_model_request_fields,
            cache,
            media,
            base_url,
        } = self;
        // The `Debug` of the map's own key iterator prints the values too.
        let field_names = additional_model_request_fields.as_ref().map(|fields| {
            let map = fields.as_object().into_iter();
            map.flat_map(|map| map.keys()).collect::<Vec<_>>()
        });
        f.debug_struct("BedrockProviderConfig")
            .field("region", region)
            .field("model_id", model_id)
            .field("profile", profile)
            .field("access_key_id", &access_key_id.is_some())
            .field("secret_access_key", &secret_access_key.is_some())
            .field("session_token", &session_token.is_some())
            .field("timeout", timeout)
            .field("endpoint_url", &endpoint_url.as_deref().map(endpoint_of))
            .field("additional_model_request_fields", &field_names)
            .field("cache", cache)
            .field("media", media)
            .field("base_url", &endpoint_of(base_url))
            .finish()
    }
}

impl BedrockProviderConfig {
    pub fn new(region: impl Into<String>, model_id: impl Into<String>) -> Self {
        let region = region.into();
        let model_id = model_id.into();
        let base_url = format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse",
            region,
            encode_path_segment(&model_id)
        );
        Self {
            region,
            model_id,
            profile: None,
            access_key_id: None,
            secret_access_key: None,
            session_token: None,
            timeout: DEFAULT_TIMEOUT,
            endpoint_url: None,
            additional_model_request_fields: None,
            cache: false,
            media: MediaPolicy::default(),
            base_url,
        }
    }

    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    pub fn with_credentials(
        mut self,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        session_token: Option<String>,
    ) -> Self {
        self.access_key_id = Some(access_key_id.into());
        self.secret_access_key = Some(secret_access_key.into());
        self.session_token = session_token;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_endpoint_url(mut self, url: impl Into<String>) -> Self {
        self.endpoint_url = Some(url.into());
        self
    }

    /// Enable Bedrock prompt caching: a `cachePoint` is placed after the
    /// system prompt and after the last message, so the stable prefix is
    /// served from cache on repeat turns. **Opt-in** because only some
    /// Bedrock models support cachePoint (Anthropic Claude, Amazon Nova);
    /// enabling it on an unsupported model fails the request with a
    /// ValidationException.
    pub fn with_cache(mut self, enabled: bool) -> Self {
        self.cache = enabled;
        self
    }

    pub fn with_additional_model_request_fields(mut self, fields: serde_json::Value) -> Self {
        self.additional_model_request_fields = Some(fields);
        self
    }

    /// Set which images and PDFs to send.
    pub fn with_media(mut self, media: MediaPolicy) -> Self {
        self.media = media;
        self
    }
}

impl ProviderConfig for BedrockProviderConfig {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn model(&self) -> &str {
        &self.model_id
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
        let config = BedrockProviderConfig::new("us-east-1", "m")
            .with_profile("dev")
            .with_credentials("MARK", "MARK", Some("MARK".into()))
            .with_endpoint_url("http://MARK:MARK@host.example:8080/MARK?sig=MARK")
            .with_additional_model_request_fields(serde_json::json!({ "x": { "y": "MARK" } }));
        assert_eq!(
            format!("{config:?}"),
            r#"BedrockProviderConfig { region: "us-east-1", model_id: "m", profile: Some("dev"), access_key_id: true, secret_access_key: true, session_token: true, timeout: 300s, endpoint_url: Some("http://host.example:8080"), additional_model_request_fields: Some(["x"]), cache: false, media: MediaPolicy { images: true, pdfs: true, omit_unsupported: false }, base_url: "https://bedrock-runtime.us-east-1.amazonaws.com:443" }"#
        );
        let config = config.with_additional_model_request_fields("MARK".into());
        assert!(!format!("{config:?}").contains("MARK"), "{config:?}");
    }
}
