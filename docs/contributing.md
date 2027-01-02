# Contributing

## Conventions

- **No comments by default.** Add one only when the *why* is non-obvious: a hidden constraint, a subtle invariant, a workaround for a specific bug.
- **No panics in library code.** All fallible operations must return `Result<_, KovaError>`.
- **All async spans** must be wrapped in `tracing::info_span!` with an `otel.status_code` field.
- **Error types**: use `thiserror 2` derives. Add new variants to `KovaError` rather than inventing a new error type.
- **`Send + Sync`**: every new public type must be `Send + Sync`. Add a compile-time assertion to `tests/send_sync_assertions.rs`.

## Adding a Provider

1. Create `src/provider/<name>/` with `mod.rs`, `config.rs`, `provider.rs`, `convert.rs`, `types.rs`.
2. Implement `LlmProvider` for both `chat_completion` (blocking) and `chat_completion_stream` (streaming).
3. Implement `list_models`.
4. Gate the module behind a new Cargo feature (empty `[]` unless it pulls its own dependencies, like `bedrock` does) and re-export it from `src/provider/mod.rs` behind `#[cfg(feature = "<name>")]`.
5. Build the HTTP client with `provider::http::client` and send every request through `provider::http::send`, so redirects are refused and errors carry no URL (`describe` for body errors).
6. Write `Debug` for the config by hand, destructuring `Self` without `..`, and show no secret.
7. Declare the media the API takes as `Rules` in `convert.rs`, and call `Rules::apply` on the messages at the top of every method that sends them, so nothing is dropped silently. Add the provider to `tests/media_requests.rs` and `tests/media_tools.rs`.
8. Add tests: wire-format conversion (request/response shapes) as `#[cfg(test)]` unit tests in `convert.rs` is usually enough (see `anthropic`); reach for a `tests/<name>_integration.rs` only when the provider needs real credentials or infra to exercise end-to-end (see `bedrock_integration.rs`).

## Adding a Tool

Implement the `Tool` trait:

```rust
use kova_sdk::tool::Tool;
use kova_sdk::models::ToolResult;
use kova_sdk::error::KovaError;
use async_trait::async_trait;
use serde_json::Value;

struct MyTool;

#[async_trait]
impl Tool for MyTool {
    fn name(&self) -> &str { "my_tool" }
    fn description(&self) -> &str { "Does something useful" }
    fn parameters_schema(&self) -> Value { serde_json::json!({ "type": "object", "properties": {} }) }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        Ok(ToolResult { content: "done".into(), ..Default::default() })
    }
}
```

Then register it:

```rust
AgentBuilder::new().provider(p).tool(Arc::new(MyTool)).build()?;
// or
registry.register(Arc::new(MyTool)).await;
```

### Built-in tools (`src/tools/`)

The crate ships ready-made filesystem, shell, and web tools behind the `tools`
and `web-tools` features (off by default). When adding or changing one:

- **Keep tools config-agnostic.** Every runtime constraint is injected through
  `ToolPolicy` — tools must not read host configuration or environment-specific
  state directly. A host maps its own config onto `ToolPolicy`/`WebPolicy`, never
  the reverse. This is what lets the SDK ship the tools without depending on any
  downstream crate's config types.
- **Place new tools by weight.** Light deps go in `tools` (`fs.rs`/`shell.rs`);
  anything pulling a heavy dependency tree (HTML parsing, etc.) goes behind
  `web-tools` and is `push`ed conditionally in `register_all_tools_with_policy`.
- **Report tool failures in-band** as `tool_error(...)` results (so the model can
  recover), reserving `Err(KovaError)` for genuine transport faults.
- **Respect the security boundary.** File tools take a `ResolvedPath` from
  `ToolPolicy::resolve_read` / `resolve_write` and open that, never the argument.
  Web tools go through the address check and pinned client in `web.rs` (never
  build an unpinned one). Add tests alongside the tool.

### Updating the HTML libraries

`src/tools/html_guard.rs` estimates what the HTML libraries will do with a page. Its
constants were measured with `dom_smoothie` 0.20.0, `htmd` 0.5.6, `scraper` 0.29.0
and `html5ever` 0.40.1 (0.38.0 inside `htmd`). A new version can need more stack,
time or memory without failing a test. `scraper` is used without its default
features, because `errors` keeps every parse error in memory. When one of these
changes, also in `Cargo.lock` only:

1. Run `cargo tree -i html5ever@<version>` for each version in `Cargo.lock`. The
   guard, `scraper` and `dom_smoothie` must share one. If the one in `htmd` changed,
   compare where it reopens formatting elements with `reopening_work`.
2. Run `cargo test --all-features --lib tools::` in a debug build, which needs the
   most stack.
3. Fetch hostile pages just below the limits, each in a process of its own with a
   time and memory cap, in debug and release: the shapes in the tests of
   `html_guard.rs` and `deep_pages.rs`, at several sizes. The slowest accepted page
   took 4 s in release and 6 s in debug. The largest peak was 112 MB of heap, with
   many small elements that have several attributes. Include pages with many parse
   errors, such as one of NUL characters.
4. Compare the results for a set of real pages before and after. None should newly
   be returned as plain text.

## Running Tests

```bash
# All tests
cargo test --workspace

# Library only
cargo test -p kova-sdk

# Everything, including the built-in tools (skipped by default)
cargo test --all-features

# With OTEL telemetry feature
cargo test -p kova-sdk --features telemetry

# Property-based tests (proptest)
cargo test -p kova-sdk property
```

### Live tests

`tests/live.rs` calls real providers, which costs money. `cargo test` only compiles
these tests. Ask for them explicitly, for all providers or for one:

```bash
cargo test --test live -- --ignored
cargo test --test live openai -- --ignored --nocapture
```

A provider is used only if its model is set. Otherwise its tests say `SKIPPED`
(shown with `--nocapture`) and pass. With a model but without the credentials below,
they fail. Use models that accept images and, except on Ollama, PDFs.

| Variable | For |
|----------|-----|
| `KOVA_LIVE_<PROVIDER>_MODEL` | `ANTHROPIC`, `OPENAI`, `GEMINI`, `BEDROCK`, `OLLAMA` |
| `KOVA_LIVE_<PROVIDER>_API_KEY` | `ANTHROPIC`, `OPENAI`, `GEMINI` |
| `KOVA_LIVE_BEDROCK_REGION` | Bedrock, which takes its credentials from the usual AWS chain |
| `KOVA_LIVE_<PROVIDER>_BASE_URL` | Optional: `OPENAI` (compatible servers), `OLLAMA` |

## Test Structure

| Location | Purpose |
|----------|---------|
| `tests/agent_integration.rs` | Agent + tool-call loop |
| `tests/tool_calling.rs` | Tool invocation and parsing |
| `tests/streaming.rs` | Streaming and SSE parsing |
| `tests/concurrent_registry_tests.rs` | ToolRegistry thread safety |
| `tests/error_propagation.rs` | Error surface |
| `tests/parallel_tool_calling.rs` | Concurrent tool execution |
| `tests/models_property_tests.rs` | Model type serde roundtrips |
| `tests/tool_registry_property_tests.rs` | ToolRegistry lookup invariants |
| `tests/tool_calling_property_tests.rs` | Tool-call loop properties |
| `tests/mcp_property_tests.rs` | MCP tool conversion |
| `tests/provider_property_tests.rs` | Provider behaviour properties |
| `tests/telemetry_property_tests.rs` | Telemetry properties |
| `tests/send_sync_assertions.rs` | Compile-time Send+Sync guards |
| `tests/file_tools.rs`, `tests/resolve_for_containment.rs` | File tool containment and limits |
| `tests/web_fetch.rs`, `tests/web_rules.rs`, `tests/web_redirect_rules.rs` | Web tool guardrails and URL rules |
| `src/tools/web/deep_pages.rs` | Deeply nested and costly pages, fetched in a child process |
| `tests/web_memory.rs` | Memory that `fetch_webpage` needs for pages made to fill it |
| `tests/redirects.rs`, `tests/redirected_error.rs`, `tests/mcp_redirected_error.rs` | Redirects are refused |
| `tests/secrets.rs`, `tests/debug_redaction.rs` | No secrets in `Debug`, errors or logs |
| `tests/mcp_names.rs`, `tests/tool_name_warnings.rs` | Tool name conflicts |
| `tests/media_requests.rs`, `tests/media_tools.rs`, `tests/mcp_media.rs` | Images and PDFs: requests per provider, tools, MCP |
| `tests/live.rs` | Calls to real providers, on request only |
| `tests/support/` | Shared clients and MCP stub |
| `tests/bedrock_integration.rs` | Bedrock provider (requires AWS) |
| `tests/mock/` | `MockLlmProvider`, mock tools |

## Feature Flags

| Flag | Default | Effect |
|------|---------|--------|
| `telemetry` | off | Enables OTEL crates; `TelemetryConfig` uses a full pipeline |
| `bedrock` | on | Pulls in the AWS SDK crates (`aws-sigv4`, `aws-config`, …) for `BedrockProvider` |
| `tools` | off | Built-in filesystem + shell tools (`glob`, `regex`, `diffy`) |
| `web-tools` | off | Adds `fetch_webpage` + the `fetch_text` SSRF-guarded HTTP helper (`scraper`, `dom_smoothie`, `htmd`, `tokio/net`); implies `tools` |

`openai`, `anthropic`, `gemini`, and `ollama` are also feature flags (all on by
default) but add no dependencies of their own, so they're omitted above.

Keep the feature flags in mind when adding new dependencies — OTEL crates, the AWS
SDK stack, and the web-tool HTML stack are heavy and should not be compiled for
users who don't need them. Run `cargo test --features web-tools` to exercise the
tool suite.

## Branching & Releases

`main` is the only long-lived branch. Open PRs against `main`; keep it releasable.

To release: bump `version` in `Cargo.toml` and add a `docs/changelog.md` entry in a
PR, merge it, then push a tag from `main` — `git tag vX.Y.Z && git push origin vX.Y.Z`.
The tag triggers `.github/workflows/release.yml`, which publishes to crates.io.

To patch an older line (e.g. a 0.9 fix after 0.10 ships), branch `release/0.9` from
the latest `v0.9.x` tag, cherry-pick the fix, and tag `v0.9.N` from that branch.
