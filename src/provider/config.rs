use std::time::Duration;

/// How long a provider may stay silent unless configured otherwise. Generous,
/// because a model that thinks, or an answer that isn't streamed, sends nothing
/// until it is done.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);

/// Common interface that all provider configs must implement.
///
/// This lets generic code introspect
/// provider configuration without knowing the concrete type.
pub trait ProviderConfig {
    /// Base URL of the provider API.
    fn base_url(&self) -> &str;
    /// Model identifier to use for requests.
    fn model(&self) -> &str;
    /// Optional API key for authentication.
    fn api_key(&self) -> Option<&str>;
    /// Longest silence to accept from the provider.
    fn timeout(&self) -> Duration;
}
