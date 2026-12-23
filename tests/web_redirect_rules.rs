//! A redirect to a denied host sends no request there. Plain http and
//! private-address hops need the per-hop guard seam and are unit tests in src/tools/web.rs.
#![cfg(feature = "web-tools")]

use std::sync::Arc;
use std::time::Duration;

use kova_sdk::tool::Tool;
use kova_sdk::tools::{FetchWebpageTool, ToolPolicy, WebPolicy};
use serde_json::json;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn redirect_to_a_denied_host_is_not_followed() {
    let denied = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200))
        .mount(&denied)
        .await;
    let location = format!("http://localhost:{}/", denied.address().port());
    let first = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(302).insert_header("location", location.as_str()))
        .mount(&first)
        .await;

    let web = WebPolicy {
        allow_private_hosts: true,
        https_only: false,
        denied_urls: vec!["localhost".parse().unwrap()],
        ..WebPolicy::default()
    };
    let tool = FetchWebpageTool::new(Arc::new(ToolPolicy {
        web,
        ..ToolPolicy::default()
    }));
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        tool.execute(json!({ "url": first.uri() })),
    )
    .await
    .expect("fetch did not finish")
    .unwrap();

    assert!(result.is_error, "{}", result.content);
    assert_eq!(first.received_requests().await.unwrap().len(), 1);
    assert_eq!(denied.received_requests().await.unwrap().len(), 0);
}
