//! A redirect is reported with its own, non-retryable error.

#[path = "support/clients.rs"]
mod clients;

use clients::{Method, drive};
use kova_sdk::error::KovaError;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn redirecting() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(
            ResponseTemplate::new(307).insert_header("location", "http://localhost:9/elsewhere"),
        )
        .mount(&server)
        .await;
    server
}

fn check(result: Result<(), KovaError>) {
    let err = result.unwrap_err();
    assert!(
        matches!(err, KovaError::Redirected { status: 307 }),
        "{err:?}"
    );
    assert_eq!(err.status_code(), Some(307));
    assert!(!err.is_retryable());
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn provider_redirect_is_the_redirected_variant() {
    let server = redirecting().await;
    let provider = clients::openai(&server.uri());
    for method in [Method::Chat, Method::Stream, Method::ListModels] {
        check(drive(&provider, method, "x").await);
    }
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn embedding_redirect_is_the_redirected_variant() {
    use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;
    let server = redirecting().await;
    let provider = OpenAiEmbeddingProvider::new(server.uri(), "m").unwrap();
    check(clients::embed(&provider).await);
}
