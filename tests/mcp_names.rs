//! An MCP tool never silently replaces another registered tool.

#[path = "support/mcp_stub.rs"]
mod mcp_stub;
mod mock;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use kova_sdk::agent::AgentBuilder;
use kova_sdk::error::KovaError;
use kova_sdk::mcp::{McpClient, McpTransport};
use kova_sdk::models::ToolResult;
use kova_sdk::tool::Tool;
use kova_sdk::tool::registry::ToolRegistry;
use mcp_stub::McpStub;
use mock::provider::{MockLlmProvider, make_text_response};
use serde_json::{Value, json};
use wiremock::matchers::any;
use wiremock::{Mock, MockServer};

struct Native(&'static str);

#[async_trait]
impl Tool for Native {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "native"
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object" })
    }
    async fn execute(&self, _args: Value) -> Result<ToolResult, KovaError> {
        Ok(ToolResult {
            content: "native".into(),
            is_error: false,
            media: vec![],
        })
    }
}

async fn client(tools: &[&'static str]) -> (MockServer, Arc<McpClient>) {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(McpStub(tools.to_vec()))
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
    (server, Arc::new(client))
}

fn builder() -> AgentBuilder {
    AgentBuilder::new().provider(Arc::new(MockLlmProvider::with_response(
        make_text_response("ok"),
    )))
}

fn assert_conflict(result: Result<(), KovaError>, server: &str, tool: &str) {
    match result {
        Err(KovaError::Build(message)) => assert!(
            message.contains(server) && message.contains(tool),
            "conflict must name server and tool: {message}"
        ),
        Err(other) => panic!("expected KovaError::Build, got {other}"),
        Ok(()) => panic!("build succeeded although two tools share one name"),
    }
}

#[tokio::test]
async fn two_servers_mapping_to_one_name_conflict_in_either_order() {
    // Both pairs register as `a__b__c`.
    let (_s1, first) = client(&["b__c"]).await;
    let (_s2, second) = client(&["c"]).await;
    for reversed in [false, true] {
        let mut pairs = [(&first, "a"), (&second, "a__b")];
        if reversed {
            pairs.reverse();
        }
        let mut b = builder();
        for (c, name) in pairs {
            b = b.mcp_client(Arc::clone(c), name).await.unwrap();
        }
        assert_conflict(b.build().map(drop), "a", "c");
    }
}

#[tokio::test]
async fn two_clients_under_one_server_name_conflict() {
    let (_s1, first) = client(&["run"]).await;
    let (_s2, second) = client(&["run"]).await;
    let b = builder()
        .mcp_client(first, "srv")
        .await
        .unwrap()
        .mcp_client(second, "srv")
        .await
        .unwrap();
    assert_conflict(b.build().map(drop), "srv", "run");
}

#[tokio::test]
async fn mcp_against_a_native_tool_conflicts_in_either_order() {
    let (_s, mcp) = client(&["run"]).await;

    let before = builder()
        .tool(Arc::new(Native("srv__run")))
        .mcp_client(Arc::clone(&mcp), "srv")
        .await
        .unwrap();
    assert_conflict(before.build().map(drop), "srv", "run");

    let after = builder()
        .mcp_client(mcp, "srv")
        .await
        .unwrap()
        .tool(Arc::new(Native("srv__run")));
    assert_conflict(after.build().map(drop), "srv", "run");
}

#[tokio::test]
async fn mcp_against_a_prefilled_registry_conflicts_and_changes_nothing() {
    let (_s, mcp) = client(&["aaa", "run", "zzz"]).await;
    let native: Arc<dyn Tool> = Arc::new(Native("srv__run"));
    let registry = ToolRegistry::from_tools(vec![Arc::clone(&native)]);

    let b = builder()
        .tool_registry(registry.clone())
        .mcp_client(mcp, "srv")
        .await
        .unwrap();
    assert_conflict(b.build().map(drop), "srv", "run");

    assert_eq!(registry.list(), vec!["srv__run".to_string()]);
    assert!(
        Arc::ptr_eq(&registry.get("srv__run").unwrap(), &native),
        "the registered tool was replaced"
    );
}

#[tokio::test]
async fn control_same_client_can_rebuild_on_a_shared_registry() {
    let (_s, mcp) = client(&["run"]).await;
    let registry = ToolRegistry::new();
    for round in 0..2 {
        builder()
            .tool_registry(registry.clone())
            .mcp_client(Arc::clone(&mcp), "srv")
            .await
            .unwrap()
            .build()
            .unwrap_or_else(|e| panic!("round {round}: {e}"));
    }
    assert_eq!(registry.list(), vec!["srv__run".to_string()]);
}

#[tokio::test]
async fn control_distinct_names_build() {
    let (_s1, first) = client(&["run"]).await;
    let (_s2, second) = client(&["run"]).await;
    builder()
        .tool(Arc::new(Native("run")))
        .mcp_client(first, "one")
        .await
        .unwrap()
        .mcp_client(second, "two")
        .await
        .unwrap()
        .build()
        .unwrap();
}
