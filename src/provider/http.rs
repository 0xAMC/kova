use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};

use crate::error::KovaError;
use crate::http_client::{builder, describe, reject_redirect};

/// The HTTP client of a provider. `silence` limits the wait for the next bytes,
/// never the whole answer: a long one is as long as the model has something to say.
pub(crate) fn client(silence: Duration) -> Result<reqwest::Client, KovaError> {
    builder().read_timeout(silence).build().map_err(|e| {
        KovaError::provider_invalid(format!("Failed to build HTTP client: {}", describe(e)))
    })
}

/// The body of a streamed answer. Running into the `silence` limit is told
/// apart from a broken connection.
pub(crate) fn body_stream(
    response: reqwest::Response,
    silence: Duration,
) -> impl Stream<Item = Result<Bytes, KovaError>> + Send + 'static {
    response.bytes_stream().map(move |chunk| {
        chunk.map_err(|e| match e.is_timeout() {
            true => KovaError::Timeout(silence),
            false => KovaError::Stream(format!("Connection error: {}", describe(e))),
        })
    })
}

/// Send a request and return the answer, unless it is a redirect.
///
/// Timeout errors map to `KovaError::Timeout`, redirects to
/// `KovaError::Redirected`; everything else (including connection refused)
/// maps to `KovaError::Connection`.
pub(crate) async fn send(
    request: reqwest::RequestBuilder,
    timeout: Duration,
) -> Result<reqwest::Response, KovaError> {
    let response = request.send().await.map_err(|e| match e.is_timeout() {
        true => KovaError::Timeout(timeout),
        false => KovaError::Connection(describe(e)),
    })?;
    reject_redirect(response)
}

/// Turn a non-success provider HTTP response into a classified
/// [`KovaError::Provider`], consuming the response.
///
/// Reads the `Retry-After` header (seconds form) before draining the body so
/// rate-limit errors carry the provider's requested backoff.
pub(crate) async fn error_from_response(response: reqwest::Response) -> KovaError {
    let status = response.status().as_u16();
    let retry_after = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs);
    let body = response.text().await.unwrap_or_default();
    let message = parse_error_body(&body).map_or(body, |(message, _)| message);
    KovaError::provider_http(status, retry_after, message)
}

/// Message and HTTP-equivalent status from a provider error body.
///
/// Covers the shapes providers actually send: `{"error": {"message", "code"?}}`
/// (OpenAI, LM Studio, llama.cpp, Gemini — Gemini/llama.cpp put the status in a
/// numeric `code`; OpenAI's `code` is a string), `{"type": "error", "error":
/// {..}}` (Anthropic), and `{"error": "<text>", "status"?: <int>}` (Ollama).
pub(crate) fn parse_error_body(body: &str) -> Option<(String, Option<u16>)> {
    use serde_json::Value;
    let value: Value = serde_json::from_str(body).ok()?;
    let (message, code) = match value.get("error")? {
        Value::String(message) => (message.clone(), value.get("status")),
        Value::Object(obj) => (obj.get("message")?.as_str()?.to_string(), obj.get("code")),
        _ => return None,
    };
    let status = code
        .and_then(Value::as_u64)
        .and_then(|c| u16::try_from(c).ok())
        .filter(|c| (400..600).contains(c));
    Some((message, status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn broken_body_error_hides_the_url() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = socket.read(&mut [0; 1024]).await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\npart")
                .await
                .unwrap();
        });

        let silence = Duration::from_secs(5);
        let url = format!("http://MARK:MARK@{address}/MARK?key=MARK");
        let request = client(silence).unwrap().get(url);
        let response = send(request, silence).await.unwrap();
        let chunks: Vec<_> = body_stream(response, silence).collect().await;

        let error = chunks.into_iter().find_map(Result::err).unwrap();
        assert!(matches!(error, KovaError::Stream(_)), "{error:?}");
        assert!(!error.to_string().contains("MARK"), "{error}");
    }
}
