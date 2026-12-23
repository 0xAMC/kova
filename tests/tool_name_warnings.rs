//! Replacing a tool, or skipping a repeated MCP listing entry, is logged.

mod mock;

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kova_sdk::agent::AgentBuilder;
use kova_sdk::mcp::tool::McpTool;
use kova_sdk::mcp::{McpClient, McpToolDefinition, McpTransport};
use kova_sdk::tool::Tool;
use kova_sdk::tool::registry::ToolRegistry;
use mock::provider::{MockLlmProvider, make_text_response};
use serde_json::{Value, json};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn start() -> (Self, tracing::subscriber::DefaultGuard) {
        let captured = Self::default();
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        (captured, tracing::subscriber::set_default(subscriber))
    }

    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

fn tool(client: &Arc<McpClient>, name: &str) -> Arc<dyn Tool> {
    let definition = McpToolDefinition {
        name: name.into(),
        description: None,
        input_schema: None,
    };
    Arc::new(McpTool::new(definition, Arc::clone(client), "srv"))
}

#[test]
fn replacing_a_tool_warns_and_registering_it_again_does_not() {
    let (log, _guard) = Captured::start();
    let client = Arc::new(McpClient::new_for_test());
    let first = tool(&client, "run");
    let registry = ToolRegistry::from_tools(vec![Arc::clone(&first)]);
    registry.register(first);
    assert_eq!(log.text(), "");

    registry.register(tool(&client, "run"));
    assert!(log.text().contains("srv__run"), "{}", log.text());
}

#[test]
fn a_duplicate_in_from_tools_warns() {
    let (log, _guard) = Captured::start();
    let client = Arc::new(McpClient::new_for_test());
    ToolRegistry::from_tools(vec![tool(&client, "run"), tool(&client, "run")]);
    assert!(log.text().contains("srv__run"), "{}", log.text());
}

#[tokio::test]
async fn a_tool_listed_twice_keeps_the_first_entry_and_warns() {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(|req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let result = match body["method"].as_str().unwrap() {
                "initialize" => json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
                "tools/list" => json!({ "tools": [
                    { "name": "run", "description": "first" },
                    { "name": "run", "description": "second" },
                ]}),
                _ => return ResponseTemplate::new(202),
            };
            ResponseTemplate::new(200)
                .set_body_json(json!({ "jsonrpc": "2.0", "id": body["id"], "result": result }))
        })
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
    let registry = ToolRegistry::new();

    let (log, _guard) = Captured::start();
    AgentBuilder::new()
        .provider(Arc::new(MockLlmProvider::with_response(
            make_text_response("ok"),
        )))
        .tool_registry(registry.clone())
        .mcp_client(Arc::new(client), "srv")
        .await
        .unwrap()
        .build()
        .unwrap();

    assert_eq!(registry.get("srv__run").unwrap().description(), "first");
    assert!(log.text().contains("more than once"), "{}", log.text());
}
