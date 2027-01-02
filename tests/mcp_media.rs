//! What the model gets from the content items of an MCP tool result.

use std::collections::HashMap;
use std::time::Duration;

use kova_sdk::mcp::{McpClient, McpTransport};
use kova_sdk::media::{Media, MediaKind};
use kova_sdk::models::ToolResult;
use serde_json::{Value, json};
use wiremock::matchers::{any, body_partial_json};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PNG_64: &str = "iVBORw0KGgo=";
const PDF_64: &str = "JVBERi0xLjc=";

/// The result of a tool that returns these content items.
async fn call(content: Value) -> ToolResult {
    let server = MockServer::start().await;
    let reply = |result: Value| {
        ResponseTemplate::new(200)
            .set_body_json(json!({ "jsonrpc": "2.0", "id": 1, "result": result }))
    };
    Mock::given(body_partial_json(json!({ "method": "tools/call" })))
        .respond_with(reply(json!({ "content": content, "isError": false })))
        .mount(&server)
        .await;
    Mock::given(any())
        .respond_with(reply(json!({ "capabilities": {} })))
        .mount(&server)
        .await;
    let transport = McpTransport::StreamableHttp {
        url: server.uri(),
        headers: HashMap::new(),
        auth: None,
    };
    let client = McpClient::connect_with_timeout(transport, Duration::from_secs(3))
        .await
        .unwrap();
    client.tools_call("t", json!({})).await.unwrap()
}

#[tokio::test]
async fn mcp_items_become_media_text_or_notes() {
    let result = call(json!([
        { "type": "text", "text": "first" },
        { "type": "image", "data": PNG_64, "mimeType": "image/png" },
        { "type": "resource", "resource":
            { "uri": "file:///a.pdf", "mimeType": "application/pdf", "blob": PDF_64 } },
        { "type": "resource", "resource": { "uri": "file:///a.txt", "text": "second" } },
        { "type": "resource", "resource": { "uri": "file:///a.zip", "blob": "UEsDBA==" } },
        { "type": "audio", "data": "UklGRg==", "mimeType": "audio/wav" },
        { "type": "resource_link", "uri": "https://host.example/a.png", "name": "a" },
        { "type": "hologram" },
        { "type": "text", "text": "last" }
    ]))
    .await;
    assert_eq!(
        result.content.lines().collect::<Vec<_>>(),
        [
            "first",
            "second",
            "[resource \"file:///a.zip\" omitted: Invalid media: not a JPEG, PNG, GIF, WebP or PDF]",
            "[\"audio\" content omitted: not supported]",
            "[link to resource \"https://host.example/a.png\", not read]",
            "[\"hologram\" content omitted: not supported]",
            "last",
        ]
    );
    let kinds: Vec<_> = result.media.iter().map(Media::kind).collect();
    assert_eq!(kinds, [MediaKind::Image, MediaKind::Pdf]);
    assert!(!result.is_error);
}

#[tokio::test]
async fn a_wrong_media_type_is_corrected() {
    let item = json!({ "type": "image", "data": PNG_64, "mimeType": "image/jpeg" });
    let result = call(json!([item])).await;
    assert_eq!(result.media[0].media_type(), Some("image/png"));
}

#[tokio::test]
async fn undecodable_mcp_image_becomes_a_note() {
    for data in ["%%%", "aGVsbG8=", ""] {
        let item = json!({ "type": "image", "data": data, "mimeType": "image/png" });
        let result = call(json!([item])).await;
        assert!(
            result.content.starts_with("[image omitted: "),
            "{data:?}: {}",
            result.content
        );
        assert!(result.media.is_empty());
    }
    let result = call(json!([{ "type": "image", "mimeType": "image/png" }])).await;
    assert_eq!(result.content, "[\"image\" content omitted: not supported]");
}

#[tokio::test]
async fn an_item_of_unexpected_shape_leaves_the_others_intact() {
    let result = call(json!([
        { "type": "text", "text": "kept" },
        { "type": "json", "data": { "a": 1 } },
        { "type": "image", "data": [1, 2] },
        { "type": "resource", "resource": "file:///a" },
        { "type": "resource", "resource": { "uri": 1, "blob": PDF_64 } },
        { "type": "resource_link", "uri": { "a": 1 } },
        { "type": "text", "text": "also kept", "data": 1, "resource": 2, "uri": 3 }
    ]))
    .await;
    assert_eq!(
        result.content.lines().collect::<Vec<_>>(),
        [
            "kept",
            "[\"json\" content omitted: not supported]",
            "[\"image\" content omitted: not supported]",
            "[\"resource\" content omitted: not supported]",
            "[link to resource \"\", not read]",
            "also kept",
        ]
    );
    assert_eq!(result.media.len(), 1);
}
