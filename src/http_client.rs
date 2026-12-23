//! Rules shared by every outgoing HTTP client: no redirects, and no URLs in
//! error text.

use reqwest::redirect::Policy;
use reqwest::{ClientBuilder, Response, Url};

use crate::error::KovaError;

/// A client that never follows a redirect: following one would resend the
/// credentials and the prompt to a host the user did not configure.
pub(crate) fn builder() -> ClientBuilder {
    reqwest::Client::builder().redirect(Policy::none())
}

/// Fail on any 3xx answer. The error leaves out the body and the `Location`,
/// which can both repeat secrets of the URL.
pub(crate) fn reject_redirect(response: Response) -> Result<Response, KovaError> {
    let status = response.status();
    if status.is_redirection() {
        return Err(KovaError::Redirected {
            status: status.as_u16(),
        });
    }
    Ok(response)
}

/// The text of a `reqwest` error with its URL reduced to [`endpoint`].
pub(crate) fn describe(error: reqwest::Error) -> String {
    match error.url().map(endpoint) {
        Some(endpoint) => format!("{} ({endpoint})", error.without_url()),
        None => error.to_string(),
    }
}

/// Scheme, host and port of a URL. The other parts can carry secrets.
pub(crate) fn endpoint(url: &Url) -> String {
    let scheme = url.scheme();
    match (url.host_str(), url.port_or_known_default()) {
        (Some(host), Some(port)) => format!("{scheme}://{host}:{port}"),
        (Some(host), None) => format!("{scheme}://{host}"),
        // "user:pass@host" parses with the user name as the scheme.
        (None, _) => "URL without a host".to_string(),
    }
}

/// [`endpoint`] of a configured URL, which may not be a valid one.
pub(crate) fn endpoint_of(url: &str) -> String {
    Url::parse(url).map_or_else(|_| "invalid URL".to_string(), |url| endpoint(&url))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn answering(response: ResponseTemplate) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(response)
            .mount(&server)
            .await;
        server
    }

    #[test]
    fn endpoint_keeps_only_scheme_host_and_port() {
        for (url, expected) in [
            (
                "https://user:pass@example.com/path?key=1#frag",
                "https://example.com:443",
            ),
            ("http://example.com:8080/", "http://example.com:8080"),
            ("http://[::1]:9/x", "http://[::1]:9"),
            ("custom://user@host/x", "custom://host"),
            ("data:text/plain,secret", "URL without a host"),
            ("user:pass@example.com", "URL without a host"),
        ] {
            assert_eq!(endpoint(&Url::parse(url).unwrap()), expected);
        }
    }

    #[tokio::test]
    async fn connect_error_names_only_the_endpoint() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let url = format!("http://MARK:MARK@127.0.0.1:{port}/MARK?key=MARK");
        let error = builder().build().unwrap().get(url).send().await;
        let text = describe(error.unwrap_err());
        assert!(!text.contains("MARK"), "{text}");
        assert!(text.contains(&format!("http://127.0.0.1:{port}")), "{text}");
    }

    #[tokio::test]
    async fn decode_error_names_only_the_endpoint() {
        let server = answering(ResponseTemplate::new(200).set_body_string("not json")).await;
        let url = format!("http://MARK:MARK@{}/MARK?key=MARK", server.address());
        let response = builder().build().unwrap().get(url).send().await.unwrap();
        let error = response.json::<serde_json::Value>().await.unwrap_err();
        let text = describe(error);
        assert!(!text.contains("MARK"), "{text}");
        assert!(text.contains(&server.uri()), "{text}");
    }

    #[tokio::test]
    async fn only_3xx_is_rejected() {
        for status in [200, 299, 300, 304, 307, 399, 400, 500] {
            let server = answering(ResponseTemplate::new(status)).await;
            let request = builder().build().unwrap().get(server.uri());
            let result = reject_redirect(request.send().await.unwrap());
            if (300..400).contains(&status) {
                assert!(
                    matches!(result, Err(KovaError::Redirected { status: s }) if s == status),
                    "{status}"
                );
            } else {
                assert_eq!(result.unwrap().status(), status);
            }
        }
    }
}
