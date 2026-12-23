//! A minimal local MCP server for the HTTP transports.
#![allow(dead_code)]

use serde_json::{Value, json};
use wiremock::{Request, Respond, ResponseTemplate};

/// The JSON-RPC method of a recorded request.
pub fn rpc_method(req: &Request) -> String {
    serde_json::from_slice::<Value>(&req.body)
        .ok()
        .and_then(|v| v["method"].as_str().map(str::to_string))
        .unwrap_or_default()
}

/// A well-formed success response to any of the MCP methods kova sends.
pub fn rpc_reply(req: &Request, tools: &[&str]) -> ResponseTemplate {
    let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
    let result = match body["method"].as_str().unwrap_or_default() {
        "initialize" => json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
        "tools/list" => json!({
            "tools": tools.iter().map(|t| json!({ "name": t })).collect::<Vec<_>>()
        }),
        "tools/call" => json!({ "content": [{ "type": "text", "text": "ok" }] }),
        _ => return ResponseTemplate::new(202),
    };
    ResponseTemplate::new(200).set_body_json(json!({
        "jsonrpc": "2.0", "id": body["id"], "result": result
    }))
}

pub struct McpStub(pub Vec<&'static str>);

impl Respond for McpStub {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        rpc_reply(req, &self.0)
    }
}
