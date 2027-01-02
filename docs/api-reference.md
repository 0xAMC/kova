# API Reference

## AgentBuilder

```rust
AgentBuilder::new()
    .provider(Arc<dyn LlmProvider>)               // required
    .system_prompt(impl Into<String>)             // optional
    .inference_config(InferenceConfig)            // optional (model, max_tokens, temperature, top_p, stop_sequences)
    .tool(Arc<dyn Tool>)                          // optional, repeatable
    .tool_registry(ToolRegistry)                  // optional (composes with .tool())
    .mcp_client(Arc<McpClient>, &str).await?      // optional, async
    .context_budget(u32)                          // optional (max prompt tokens; heuristic guard)
    .max_iterations(usize)                        // optional (default: 10)
    .max_concurrent_tools(usize)                  // optional (default: 10)
    .tool_media_limits(usize, usize)              // optional (bytes per image and PDF from tools)
    .retry_config(RetryConfig)                    // optional (default: 2 retries, exp backoff)
    .metrics(Arc<MetricsCollector>)               // optional
    .with_approval_handler(Arc<dyn ToolApprovalHandler>) // optional
    .with_lifecycle_hook(Arc<dyn ToolLifecycleHook>)     // optional
    .build()?
```

| Method | Required | Default | Notes |
|--------|----------|---------|-------|
| `provider` | yes | — | |
| `system_prompt` | no | `None` | Prepended to every conversation |
| `inference_config` | no | all-`None` | Sets `max_tokens`, `temperature`, `model` for every call |
| `tool` | no | — | Repeatable; merged into `tool_registry` on build |
| `tool_registry` | no | empty | Composes with `tool` |
| `mcp_client` | no | — | Async; discovers tools at build time |
| `context_budget` | no | `None` | Max prompt tokens per call (heuristic); over-budget fails with `ContextBudgetExceeded` before the request |
| `max_iterations` | no | `10` | Max tool-call loop iterations |
| `max_concurrent_tools` | no | `10` | Semaphore cap for parallel tool calls |
| `tool_media_limits` | no | 3.75 MB, 4.5 MB | Largest image and PDF taken from a tool; `0` turns a kind off |
| `retry_config` | no | 2 retries | Exponential backoff on transient errors; `RetryConfig::disabled()` to turn off |
| `metrics` | no | `None` | Agent records LLM latency/tokens/errors + tool durations |
| `with_approval_handler` | no | `None` | Gates every tool execution; called before `execute`. Without one, every tool runs |
| `with_lifecycle_hook` | no | `None` | Observes tool start/end; skipped for denied calls |
| `build()` | — | — | Returns `Result<Agent, KovaError>` |

## Agent

### Stateless API (core)

```rust
// One agentic turn over caller-owned history. Stateless — the host owns history.
agent.run(messages: &[ConversationMessage]) -> Result<AgentResponse, KovaError>

// Same, with per-call InferenceConfig overrides (unset fields fall back to agent defaults).
agent.run_with_config(messages, overrides: InferenceConfig) -> Result<AgentResponse, KovaError>

// Constrain the final text to a JSON schema and parse it into T.
agent.run_structured::<T>(messages, format: ResponseFormat) -> Result<(T, AgentResponse), KovaError>

// Pull-based streaming: TextDelta / ThinkingDelta / ToolCallStarted /
// ToolCallFinished / TurnCompleted { response }.
agent.run_stream(messages) -> impl Stream<Item = Result<AgentEvent, KovaError>>

// Cancellable variants: the token (prelude re-export of tokio-util's
// CancellationToken) aborts the turn mid-provider-call or mid-tool-execution
// with KovaError::Cancelled; no messages are produced.
agent.run_cancellable(messages, cancel: CancellationToken) -> Result<AgentResponse, KovaError>
agent.run_stream_cancellable(messages, cancel: CancellationToken) -> impl Stream<...>

// Cancellation plus an Inbox for messages that arrive mid-turn.
agent.run_with(messages, options: RunOptions) -> Result<AgentResponse, KovaError>
agent.run_stream_with(messages, options: RunOptions) -> impl Stream<...>
```

```rust
pub struct AgentResponse {
    pub text: String,                          // final assistant text
    pub new_messages: Vec<ConversationMessage>, // everything the turn produced — persist this
    pub stop_reason: StopReason,
    pub usage: UsageStats,                     // summed across all provider calls in the turn
    pub context_tokens: u32,                   // prompt size of the final call, cached tokens included
    pub llm_calls: u64,
    pub thinking: Option<String>,
}
```

Typical stateless usage:

```rust
let mut history = vec![/* user message */];
let response = agent.run(&history).await?;
history.extend(response.new_messages);
```

### Mid-turn input

```rust
#[async_trait]
pub trait Inbox: Send + Sync {
    // Appended before the next provider call. Must not block.
    fn take(&self) -> Vec<ConversationMessage>;
    // The model ended its turn: messages continue it, an empty list finishes it.
    async fn wait(&self) -> Vec<ConversationMessage>;
}

let options = RunOptions { inbox: Some(inbox), ..Default::default() };
let response = agent.run_with(&history, options).await?;
```

## Providers

No provider, embedding or MCP client follows a redirect. A 3xx answer is
`KovaError::Redirected { status }`, which is not retried, so configure the final
URL. Errors name only the scheme, host and port of an endpoint, and `Debug` of
the configs shows no secrets. Text a server puts in its own error body is passed
on and logged as it is.

### OpenAI-Compatible

```rust
use kova_sdk::provider::openai::{OpenAiCompatibleProvider, OpenAiProviderConfig};
use std::time::Duration;

let config = OpenAiProviderConfig::new("https://api.openai.com", "gpt-4")
    .with_api_key("sk-...")
    .with_timeout(Duration::from_secs(600))
    .with_max_tokens(4096)
    .with_temperature(0.7)
    // OpenAI o-series reasoning models:
    .with_reasoning_effort("high")
    // Azure:
    .with_api_version("2024-02-01")
    .with_chat_completions_path("/openai/deployments/gpt-4/chat/completions")
    .with_models_path("/openai/deployments/models");

let provider = Arc::new(OpenAiCompatibleProvider::new(config)?);
```

| Field | Default | Description |
|-------|---------|-------------|
| `base_url` | required | API base URL |
| `model` | required | Model identifier |
| `api_key` | `None` | Bearer token |
| `timeout` | 300s | Longest silence to accept; an answer that keeps arriving may take longer |
| `max_tokens` | `None` | Max completion tokens |
| `temperature` | `None` | Sampling temperature |
| `chat_completions_path` | `/v1/chat/completions` | Chat endpoint path |
| `models_path` | `/v1/models` | Models list endpoint path |
| `api_version` | `None` | Query param (e.g. Azure `api-version`) |
| `reasoning_effort` | `None` | `"low"` / `"medium"` / `"high"` — o-series models only |

### Anthropic (native Messages API)

```rust
use kova_sdk::provider::anthropic::{AnthropicProvider, AnthropicProviderConfig};

let config = AnthropicProviderConfig::new("claude-opus-4-8")
    .with_api_key(std::env::var("ANTHROPIC_API_KEY")?)
    .with_effort("high");          // optional: output_config.effort
    // .with_adaptive_thinking(false) // thinking: {"type":"adaptive"} is on by default
    // .with_cache(false)             // automatic prompt caching is on by default

let provider = Arc::new(AnthropicProvider::new(config)?);
```

Automatic prompt caching places a top-level `cache_control: {"type": "ephemeral"}`
on every request, so the stable prefix (system prompt, tools, prior turns) is
served from Anthropic's cache; per-call reads/writes surface as
`UsageStats::cache_read_tokens` / `cache_creation_tokens`. Signed thinking
blocks round-trip through history as `ContentBlock::Thinking` — required for
tool loops with extended thinking. `count_tokens` calls the native
`/v1/messages/count_tokens` endpoint instead of the default offline heuristic.

| Field | Default | Description |
|-------|---------|-------------|
| `base_url` | `https://api.anthropic.com` | API base URL |
| `model` | required | Model identifier, e.g. `"claude-opus-4-8"` |
| `api_key` | `None` | Sent as `x-api-key` |
| `timeout` | 300s | Longest silence to accept; an answer that keeps arriving may take longer |
| `default_max_tokens` | 32000 | Used when the request's `InferenceConfig` sets no `max_tokens` — the Messages API requires one |
| `adaptive_thinking` | `true` | Sends `thinking: {"type": "adaptive"}` |
| `effort` | `None` | `output_config.effort`: `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"` |
| `cache` | `true` | Automatic prompt caching via `cache_control` |
| `api_version` | `"2023-06-01"` | `anthropic-version` header |

### AWS Bedrock

```rust
use kova_sdk::provider::bedrock::{BedrockProvider, BedrockProviderConfig};

// Default credential chain
let config = BedrockProviderConfig::new("us-east-1", "anthropic.claude-sonnet-4-20250514-v1:0");
let provider = Arc::new(BedrockProvider::new(config).await?);

// Named profile
let config = BedrockProviderConfig::new("us-west-2", "anthropic.claude-sonnet-4-20250514-v1:0")
    .with_profile("my-profile");

// Explicit credentials
let config = BedrockProviderConfig::new("us-east-1", "anthropic.claude-sonnet-4-20250514-v1:0")
    .with_credentials("AKIA...", "secret", Some("session-token".into()));

// Custom endpoint (LocalStack)
let config = BedrockProviderConfig::new("us-east-1", "my-model")
    .with_endpoint_url("http://localhost:4566");

// Extended thinking on Claude models (passes additionalModelRequestFields)
let config = BedrockProviderConfig::new("us-east-1", "anthropic.claude-sonnet-4-20250514-v1:0")
    .with_additional_model_request_fields(serde_json::json!({ "budgetTokens": 5000 }));
```

**Credential resolution order:** explicit → named profile → default AWS chain.

| Field | Default | Description |
|-------|---------|-------------|
| `region` | required | AWS region |
| `model_id` | required | Bedrock model ID |
| `profile` | `None` | AWS named profile |
| `access_key_id` | `None` | Explicit access key |
| `secret_access_key` | `None` | Explicit secret key |
| `session_token` | `None` | STS session token |
| `timeout` | 300s | Longest silence to accept; an answer that keeps arriving may take longer |
| `endpoint_url` | `None` | Override endpoint |
| `additional_model_request_fields` | `None` | Arbitrary JSON passed as `additionalModelRequestFields` |

Bedrock logs the size of requests, responses and stream frames, never their
content. The agent's retry warnings log the provider's error text.

### Google Gemini

```rust
use kova_sdk::provider::gemini::{GeminiProvider, GeminiProviderConfig};
use std::time::Duration;

let config = GeminiProviderConfig::new("gemini-2.0-flash")
    .with_api_key("AIza...")
    .with_timeout(Duration::from_secs(600))
    // Override base URL for testing with a mock server:
    .with_base_url("http://localhost:8080")
    // Override API version (defaults to "v1beta"):
    .with_api_version("v1beta");

// Enable extended thinking on thinking-capable models:
// -1 = dynamic/unlimited, 0 = disabled (default), positive = token cap
let config = GeminiProviderConfig::new("gemini-2.5-flash")
    .with_api_key("AIza...")
    .with_thinking_budget(5000);

let provider = Arc::new(GeminiProvider::new(config)?);
```

| Field | Default | Description |
|-------|---------|-------------|
| `model` | required | Gemini model ID, e.g. `"gemini-2.0-flash"` |
| `api_key` | `None` | Sent as `x-goog-api-key` header |
| `timeout` | 300s | Longest silence to accept; an answer that keeps arriving may take longer |
| `base_url` | `https://generativelanguage.googleapis.com` | API base URL |
| `api_version` | `"v1beta"` | URL path segment before `/models/` |
| `thinking_budget` | `None` (disabled) | Token budget for extended thinking: `-1` unlimited, `0` off, positive = cap |

Streaming uses `alt=sse` to reuse the shared SSE parser. Chain-of-thought parts from thinking models (`thought: true`) are filtered from user-visible `content` and placed in `ModelResponse::thinking`; `thoughtSignature` is preserved as `provider_metadata` on tool-use blocks.

### Ollama

```rust
use kova_sdk::provider::ollama::{OllamaProvider, OllamaProviderConfig, OllamaThink};

// Local instance (default: http://localhost:11434)
let config = OllamaProviderConfig::new("llama3.2");
let provider = Arc::new(OllamaProvider::new(config)?);

// Remote instance
let config = OllamaProviderConfig::new("llama3.2")
    .with_base_url("http://my-server:11434")
    .with_timeout(Duration::from_secs(600))
    .with_keep_alive("10m");

// Thinking-capable model (qwen3, deepseek-r1, etc.)
let config = OllamaProviderConfig::new("qwen3")
    .with_think(OllamaThink::High);

// Extra generation options
use serde_json::json;
let mut opts = serde_json::Map::new();
opts.insert("temperature".into(), json!(0.7));
opts.insert("num_ctx".into(), json!(8192));
let config = OllamaProviderConfig::new("llama3.2")
    .with_extra_options(opts);
```

| Field | Default | Description |
|-------|---------|-------------|
| `model` | required | Ollama model identifier, e.g. `"llama3.2"`, `"qwen3"`, `"deepseek-r1"` |
| `base_url` | `http://localhost:11434` | Ollama server URL |
| `timeout` | 300s | Longest silence to accept; an answer that keeps arriving may take longer |
| `keep_alive` | `None` | Model keep-alive duration, e.g. `"5m"` or `"0"` to unload immediately |
| `think` | `None` | `OllamaThink::Enabled` / `High` / `Medium` / `Low` — requires a thinking model |
| `extra_options` | `None` | Merged into the `options` object (e.g. `top_k`, `seed`, `num_ctx`) |

No API key is required. Streaming uses NDJSON over `/api/chat`; `list_models` uses `/api/tags`. Tool calls are supported. When `think` is set, reasoning text arrives as `StreamEvent::ThinkingDelta`.

### Custom Provider

```rust
use kova_sdk::provider::LlmProvider;
use kova_sdk::models::*;
use kova_sdk::error::KovaError;
use async_trait::async_trait;
use std::pin::Pin;
use futures::Stream;

#[async_trait]
impl LlmProvider for MyProvider {
    async fn chat_completion(
        &self,
        messages: &[ConversationMessage],
        tools: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<ModelResponse, KovaError> { todo!() }

    async fn chat_completion_stream(
        &self,
        messages: &[ConversationMessage],
        tools: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent, KovaError>> + Send>>, KovaError> {
        todo!()
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>, KovaError> { todo!() }

    // Optional — returns the messages unchanged by default. Override it if you replace
    // content before sending, or forward it if you wrap another provider, so that the
    // context budget measures what is sent.
    // fn prepare_messages<'a>(&self, messages: &'a [ConversationMessage]) -> Result<Cow<'a, [ConversationMessage]>, KovaError> { todo!() }

    // Optional — defaults to an offline ~4-chars/token heuristic. Override
    // only if your provider has a native counting endpoint (as Anthropic does).
    // async fn count_tokens(&self, messages: &[ConversationMessage], tools: &[ToolDefinition]) -> Result<u32, KovaError> { todo!() }
}
```

kova checks [media](#images-and-pdfs) in its own providers only. A custom one has to send,
refuse or replace `ContentBlock::Media` and the `media` of tool results itself.

## Images and PDFs

User messages and tool results can hold images (JPEG, PNG, GIF, WebP) and PDFs:

```rust
use kova_sdk::media::Media;

let message = ConversationMessage {
    role: Role::User,
    content: vec![
        ContentBlock::Text { text: "What does this invoice add up to?".into() },
        ContentBlock::Media(Media::from_bytes(std::fs::read("invoice.pdf")?)?),
    ],
};
```

`Media::from_bytes` recognises the format by its first bytes and fails with
`KovaError::InvalidMedia` for anything else. `Media::image_url` and
`Media::pdf_url` take an `http(s)` URL that the *provider* fetches. kova makes no
request to it.

| Provider | Image | Image URL | PDF | PDF URL | From tools |
|---|---|---|---|---|---|
| Anthropic | yes | yes | yes | yes | in the tool result |
| OpenAI-compatible | yes | yes | yes | no | relayed |
| Gemini | no GIF | yes | yes | yes | relayed |
| Bedrock | yes | no | yes | no | relayed |
| Ollama | no GIF | no | no | no | in the tool result |

The table is what each API documents. What a model accepts can be less, and kova
keeps no list of models. These mappings have not been confirmed with live calls
for this version; [run the live tests](contributing.md#live-tests) for the
providers and models you depend on.

### Media that cannot be sent

Media from the user that the provider cannot take fails the call with
`KovaError::UnsupportedMedia { provider, kind, reason }` before any request, and is
not retried. An answer that ignored the image would look valid. This includes
messages from an `Inbox`. Media in system or assistant messages always fails.

Every provider config takes a `MediaPolicy`:

```rust
use kova_sdk::media::MediaPolicy;

let config = OllamaProviderConfig::new("qwen3").with_media(MediaPolicy {
    images: false,          // this model has no vision
    omit_unsupported: true, // send a note such as "[image omitted: …]" instead of failing
    ..Default::default()
});
```

### Media from tools

Return it in `ToolResult::media`. MCP `image` items and embedded image or PDF
resources arrive there too; other MCP content becomes a note in the text, and
links are not followed.

```rust
Ok(ToolResult {
    content: "Screenshot taken".into(),
    media: vec![Media::from_bytes(png)?],
    ..Default::default()
})
```

- Media over 3.75 MB (image) or 4.5 MB (PDF), or after the tenth item of one
  result, is replaced by a text note. Change the sizes with
  `AgentBuilder::tool_media_limits(max_image_bytes, max_pdf_bytes)`; `0` turns a
  kind off, for example to keep MCP images from the model.
- Bedrock takes 20 images and 5 PDFs per message. What the tools of one round return
  beyond that becomes a note too.
- Media that the API cannot take also becomes a note, and the turn goes on. Media that
  the API takes but the model rejects ends the turn with the provider's error.
- *Relayed* means that the media follows the tool results in a user message, after
  a label that names the tool. Anthropic gets the media of a failed result this way
  too. The message exists in the request only, never in `new_messages`.
- `AgentEvent::ToolCallFinished` carries the media, so a host can show it.

**Strict role order.** Some OpenAI-compatible servers, such as Mistral, may refuse a
user message right after tool results, which ends the turn. This is not confirmed. If
yours does, keep tool media from the model with `tool_media_limits(0, 0)`.

**Relayed media has the authority of the user.** Text inside an image can try to
instruct the model, and the label only lowers that risk. Approve tools
accordingly.

### History, size and privacy

- Media stays in the history and is sent again with every request.
  `media::omit_older_media(&mut messages, keep)` replaces all but the newest
  `keep` items by notes. kova never drops media itself.
- Serialized history holds the bytes as base64. kova 0.12 cannot read messages
  with media.
- `heuristic_count_tokens` counts 2,000 tokens per image and 3,000 per started
  100 KB of PDF. Both are rough. The context budget counts only what the provider
  would be sent.
- Several large items can exceed a provider's request limit, and a damaged file, too
  many pixels or too many pages are only noticed by the provider. Both end the turn
  with the provider's own error, also for media from tools.
- `Debug` output, logs and errors written by kova show neither bytes nor URL paths. A
  provider's own error text is passed on and may repeat a URL.
- A self-hosted server such as vLLM fetches URLs from inside its own network. Check
  URLs that come from your users, or send bytes.

## Structured Output

Constrain a turn's final text to a JSON schema and parse it in one call:

```rust
use kova_sdk::models::ResponseFormat;

#[derive(serde::Deserialize)]
struct Route { route: String, confidence: f64 }

let format = ResponseFormat::named("route", serde_json::json!({
    "type": "object",
    "properties": {
        "route": {"type": "string"},
        "confidence": {"type": "number"}
    },
    "required": ["route", "confidence"],
    "additionalProperties": false
}));

let (route, response) = agent.run_structured::<Route>(&messages, format).await?;
```

`response_format` can also be set on `InferenceConfig` directly (or per call via
`run_with_config`). Mapping is native per provider — OpenAI `response_format`
(strict), Anthropic `output_config.format`, Gemini `responseSchema`, Ollama
`format`; Bedrock rejects it (no native support).

## Tools

### Defining a Tool

```rust
use kova_sdk::tool::Tool;
use kova_sdk::models::ToolResult;
use kova_sdk::error::KovaError;
use async_trait::async_trait;
use serde_json::{json, Value};

struct GetWeather;

#[async_trait]
impl Tool for GetWeather {
    fn name(&self) -> &str { "get_weather" }
    fn description(&self) -> &str { "Get current weather for a city" }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "City name" }
            },
            "required": ["city"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let city = args["city"].as_str().unwrap_or("unknown");
        Ok(ToolResult { content: format!("72°F, sunny in {city}"), ..Default::default() })
    }
}
```

### ToolRegistry

```rust
use kova_sdk::tool::registry::ToolRegistry;

let registry = ToolRegistry::new();
registry.register(Arc::new(GetWeather)).await;

let tool  = registry.get("get_weather").await;           // Option<Arc<dyn Tool>>
let names = registry.list().await;                        // Vec<String>
let defs  = registry.tool_definitions().await;           // Vec<ToolDefinition> for the LLM
```

`register` replaces a tool of the same name and logs a warning.

### Approval

`ToolApprovalHandler::approve(tool_name, args)` is asked before each call. **Without
a handler every tool runs.** `ApprovedForSession` is remembered by tool name for the
life of the agent: given for `shell`, it approves every later command, whatever its
arguments.

### Built-in Tools (`tools` / `web-tools` features)

`kova_sdk::tools` ships ready-made tools. Enable the feature and register them
against an injected `ToolPolicy`:

```toml
kova-sdk = { version = "0.13", features = ["web-tools"] }
```

| Feature | Tools |
|---------|-------|
| `tools` | `read_file`, `list_dir`, `search`, `edit_file`, `write_file`, `patch_file`, `shell` |
| `web-tools` (implies `tools`) | adds `fetch_webpage` and the `fetch_text` SSRF-guarded HTTP helper |

```rust
use std::sync::Arc;
use std::time::Duration;
use kova_sdk::tools::{ToolPolicy, WebPolicy, register_all_tools_with_policy};

let policy = Arc::new(ToolPolicy {
    workspace_root: Some("/srv/project".into()), // file tools confined here; shell runs here
    protected_paths: vec!["/srv/project/.secrets".into()], // never read/written
    shell_timeout: Duration::from_secs(60),
    web: WebPolicy::default(),                    // HTTPS-only, no private hosts, capped
});

let mut builder = AgentBuilder::new().provider(provider);
for tool in register_all_tools_with_policy(policy) {
    builder = builder.tool(tool);
}
let agent = builder.build()?;
```

`register_all_tools()` is a shorthand that uses `ToolPolicy::default()` (unconfined
— suitable only for trusted, non-interactive use).

**Policy fields**

| Field | Effect |
|-------|--------|
| `workspace_root: Option<PathBuf>` | Confines file reads/writes; relative paths resolve here; `shell` cwd. `None` = unconfined |
| `protected_paths: Vec<PathBuf>` | Paths, with everything below them, that the file tools may never touch (host config, secrets). They need not exist yet. A relative one is protected under `workspace_root` and under the working directory |
| `shell_timeout: Duration` | Wall-clock cap per `shell` call; on expiry the command is killed along with everything it started |
| `read_file_media: bool` | Let `read_file` return images (up to 3.75 MB) and PDFs (4.5 MB), recognised by content. Off by default, because it sends the files to the provider |
| `web: WebPolicy` | `allow_private_hosts`, `https_only`, `allowed_urls`/`denied_urls` ([`WebRule`](#web-rules)), `allowlist_only`, byte/char caps, `default_format`, `user_agent` |

The tools are **config-agnostic**: all constraints come from `ToolPolicy`, so a
host maps its own configuration onto these structs rather than the tools reaching
into host state.

#### File tools

A path is resolved once, the way the operating system would, links and `..`
included, and the resolved path is both checked and opened. Links that stay inside
the workspace work. If `workspace_root` or a protected path cannot be resolved,
every file tool call is refused. Only regular files are read or written;
`read_file`, `edit_file` and `patch_file` take files up to 10 MiB, and `search`
skips files over 1 MiB and stops after 200,000 directory entries.

`resolve_for_containment(path) -> Result<PathBuf, KovaError>` gives your own tools
the same resolution: check the result, open the result, and treat an error as a
refusal. `normalize_path` is textual only; do not guard a boundary with it.

#### Web rules

```rust
use kova_sdk::tools::{WebPolicy, WebRule};

let web = WebPolicy {
    allowed_urls: vec!["example.com".parse()?, "*.example.com".parse()?],
    denied_urls: vec!["example.com/private".parse()?],
    ..WebPolicy::default()
};
```

A `WebRule` is `[scheme://]host[:port][/path]`. Invalid text is a `KovaError::Build`.

| Part | Meaning | If omitted |
|---|---|---|
| scheme | `http`, `https`, `*` | any (`https_only` still applies) |
| host | exact, `*.example.com` (subdomains, not `example.com` itself), or `*` | not allowed |
| port | a number or `*` | allow: the URL scheme's default port; deny: every port |
| path | prefix of whole segments from the root | any path |

- `/docs` covers `/docs` and below, not `/docsx`. `/docs/*` and `/docs/` cover only what is below `/docs/`. `/` and `/*` mean any path. No other wildcards. Paths are case-sensitive.
- Letter case, international names, spellings of an IP address and trailing dots make no difference to a host.
- Userinfo and the query of a URL are ignored; a rule cannot contain them.
- Paths are compared percent-decoded, with repeated slashes as one. Servers disagree on what a URL path names if it has an encoded slash or backslash, a semicolon (path parameters), or percent-encoding below percent-encoding (`%252e`). Such a path is not matched by an allow rule that has a path, and is matched by a deny rule that has one.
- A rule path with any of these, or with square brackets, is an error. Write a literal bracket as `%5B` or `%5D`.
- A deny match wins. With `allowlist_only` and no allow rules, everything is refused.

#### Web requests

The web tools ignore proxy settings, refuse hosts that resolve to non-public
addresses (unless `allow_private_hosts`) and connect only to the address they
checked. `fetch_webpage` checks every redirect hop again. Refusals and errors show
only scheme, host and port; the `Source:` line of a successful result shows the
whole final URL, userinfo and query included.

`fetch_webpage` checks an HTML page before it extracts and converts it. A page that
is nested more than about 200 levels deep, or would take too much work or memory, is
returned as plain text with a note at the start. If even that takes too long, the
result is an error. JSON-LD blocks are never read, so a title given only there is not used. The `By`
line appears only if a `<meta>` tag names the author. An author line in the text of
the page is treated like any other text: it stays if it is in the part that the
extraction picks as the article. Often it is not; `raw` keeps it.

Pages are converted on tokio's blocking threads, at most one per CPU at a time. If a
page is not done after 20 seconds, including the wait for its turn, the result is an
error. A conversion that has begun cannot be stopped: after this error, or if you cancel
the call, it goes on and counts towards the limit until it is done. JSON bodies up to
256 KiB are indented, longer ones are returned as they are.

`fetch_text(url, &web)` and `fetch_text_with_headers` enforce `https_only`,
`allow_private_hosts` and `max_response_bytes` (a longer body is cut, without a
marker). They do **not** apply `allowed_urls`, `denied_urls`, `allowlist_only` or
`max_content_chars`, or check the HTTP status. They do not follow redirects.

#### Limits

- `shell` is not confined: it ignores `workspace_root` and `protected_paths` and inherits the environment. File containment only matters where `shell` needs approval or is not registered.
- Protect files that run later, such as `.git/hooks`, build scripts, CI configuration and shell startup files. Writing one inside the workspace is otherwise allowed.
- Another process can swap a directory in a path between the check and the open. (On Unix, a swapped last component is not followed.)
- A hard link to a file outside the root looks like an ordinary file. So does a hard link to a file inside a protected directory, although one to a protected file itself is refused on Unix.
- An alias that starts below a protected path is not recognised, such as a bind mount of one of its subdirectories.
- On Windows protected paths are compared by name only, and short names of paths that do not exist yet are not covered. The Windows behaviour is untested.
- On Windows, a network path (`\\host\share`) given to a file tool makes the system contact that host while the path is checked, before the call is refused.
- Deny rules name hosts: the same server under another name or address is not covered. Path rules depend on how the server reads paths: one that ignores letter case, for example, serves a denied path under another spelling.
- A path that leaves the root and comes back (`../x/y/../../root/file`) is refused if `x` is a file or may not be searched, and accepted if it is a directory or missing. So a model can find out whether a path outside the root is a file, but not read or list anything there.
- The work of converting an HTML page is estimated, not measured. An unusual page can still keep one CPU busy for a few seconds or longer, even after its call has failed. While several such pages are converted, other `fetch_webpage` calls can fail because they waited too long. Dropping the tokio runtime also waits for a conversion that is still running; `Runtime::shutdown_timeout` limits that wait.
- The limits on the work and memory of converting a page are fixed. A higher `max_response_bytes` does not raise them, so with one well above the default of 2 MiB even ordinary large pages can be returned as plain text.
- Unoptimised builds convert more slowly and need a thread stack of at least 1 MiB; tokio's default is 2 MiB.
- Text a remote server writes, such as an error that repeats a URL, is passed on.
- Networks that need a proxy cannot use the web tools.


## MCP

```rust
use kova_sdk::mcp::{McpClient, McpTransport};

// Stdio transport (spawn subprocess)
let client = Arc::new(McpClient::connect(McpTransport::Stdio {
    command: "npx".into(),
    args: vec!["-y".into(), "@modelcontextprotocol/server-filesystem".into()],
    env: Default::default(),
}).await?);

// HTTP+SSE transport (legacy: static headers, no initialize handshake)
let client = Arc::new(McpClient::connect(McpTransport::HttpSse {
    url: "http://localhost:8080".into(),
    headers: Default::default(),
}).await?);

// Streamable HTTP transport (MCP 2025: handshake, Mcp-Session-Id, JSON or SSE)
let client = Arc::new(McpClient::connect(McpTransport::StreamableHttp {
    url: "https://mcp.example.com/mcp".into(),
    headers: Default::default(),
    auth: None, // or Some(Arc::new(my_token_provider)) for OAuth
}).await?);

// Discover tools / call a tool directly
let tools = client.tools_list().await?;
let result = client.tools_call("read_file", json!({"path": "/tmp/test.txt"})).await?;

// Register with agent
let agent = AgentBuilder::new()
    .provider(provider)
    .mcp_client(client, "my_server").await?
    .build()?;
```

Each tool is registered as `<server_name>__<tool_name>`. `build()` fails with
`KovaError::Build` if that name belongs to a different tool, and leaves the
registry unchanged. The same `McpClient` can be registered again on a shared
registry; a new client needs a fresh one.

Neither HTTP transport follows redirects, and URLs are sent as configured,
trailing slash included.

### Authenticated transports (`TokenProvider`)

`StreamableHttp` can carry a refreshable bearer token. Implement `TokenProvider`
to supply it; the transport attaches `Authorization: Bearer <token()>` to each
request and, on a `401`, calls `refresh()` once and retries. kova owns no OAuth
logic — the host drives the flow and persists tokens.

```rust
use kova_sdk::mcp::TokenProvider;

#[async_trait::async_trait]
impl TokenProvider for MyTokenStore {
    async fn token(&self) -> Result<String, KovaError> { /* current bearer */ }
    async fn refresh(&self) -> Result<String, KovaError> { /* refresh + persist */ }
}
```

### Resilience

- `client.reconnect()` re-establishes the connection from the stored transport (respawns stdio children, re-runs the `initialize` handshake) and clears the tools/list cache.
- `tools_list()`/`tools_call()` auto-recover: a dead transport (`KovaError::Connection`) triggers one reconnect-and-retry. Server-reported JSON-RPC errors (`KovaError::Mcp`) never do.
- `tools_list()` results are cached until reconnect.
- `tools_call_with_timeout(name, args, timeout)` overrides the client's default per-request timeout for one call.
- `connect()` retries transient failures once (500ms backoff).

## Streaming

Pull-based — no handler to register. `run_stream` yields `AgentEvent`s:

```rust
use futures::StreamExt;
use kova_sdk::agent::AgentEvent;

let stream = agent.run_stream(&history);
futures::pin_mut!(stream);
while let Some(event) = stream.next().await {
    match event? {
        AgentEvent::ThinkingDelta { text } => eprint!("{text}"),
        AgentEvent::TextDelta { text } => print!("{text}"),
        AgentEvent::ToolCallStarted { name, .. } => eprintln!("⚙ {name}…"),
        AgentEvent::TurnCompleted { response } => history.extend(response.new_messages),
        _ => {}
    }
}
```

## Embeddings

kova ships no vector store — `EmbeddingProvider` is the input seam for retrieval
systems built on top; chunking, indexing, and search stay with the host.

```rust
use kova_sdk::embedding::EmbeddingProvider;
use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;

let embedder = OpenAiEmbeddingProvider::new("https://api.openai.com", "text-embedding-3-small")?
    .with_api_key("sk-...")
    .with_dimensions(512); // optional: request reduced-dimension vectors

let vectors = embedder.embed(&["hello world".into(), "second doc".into()]).await?;
```

```rust
use kova_sdk::embedding::ollama::OllamaEmbeddingProvider;

// POST /api/embed against a local or remote Ollama instance — no API key
let embedder = OllamaEmbeddingProvider::new("http://localhost:11434", "nomic-embed-text")?;
let vectors = embedder.embed(&["hello world".into()]).await?;
```

| Method | Description |
|--------|-------------|
| `embed(&[String]) -> Vec<Vec<f32>>` | One vector per input, in the same order |
| `dimensions() -> Option<usize>` | Vector width when known up front; `None` = discover from the first call |

## Telemetry

```rust
use kova_sdk::telemetry::{TelemetryConfig, ExporterConfig, OtlpProtocol};

// Basic (no telemetry feature needed)
TelemetryConfig::builder().log_level(tracing::Level::DEBUG).build().init()?;

// OTLP gRPC (requires `telemetry` feature)
TelemetryConfig::builder()
    .log_level(tracing::Level::INFO)
    .exporter(ExporterConfig::Otlp {
        endpoint: "http://localhost:4317".into(),
        protocol: OtlpProtocol::Grpc,
    })
    .sampling_rate(0.5)
    .build()
    .init()?;

// MetricsCollector — always available
use kova_sdk::telemetry::MetricsCollector;

let m = MetricsCollector::new();
m.record_llm_request(150.0, 100, 50);   // latency_ms, input_tokens, output_tokens
m.record_tool_invocation(25.0, true);   // duration_ms, success
m.record_llm_error();

println!("requests: {}", m.llm_request_count());
println!("tokens:   {}", m.total_tokens());
println!("errors:   {}", m.error_count());
```

## Error Handling

```rust
use kova_sdk::error::{KovaError, ProviderErrorClass};

match result {
    Err(KovaError::Provider { message, status_code, class }) => { /* LLM API error */ }
    Err(KovaError::Connection(msg))                  => { /* Network unreachable */ }
    Err(KovaError::Redirected { status })            => { /* Configure the final URL */ }
    Err(KovaError::ToolExecution { tool_name, .. })  => { /* Tool panicked/failed */ }
    Err(KovaError::ToolNotFound(name))               => { /* LLM called unknown tool */ }
    Err(KovaError::Timeout(duration))                => { /* The provider went silent */ }
    Err(KovaError::Mcp(msg))                         => { /* MCP protocol error */ }
    Err(KovaError::Build(msg))                       => { /* Builder misconfiguration */ }
    Err(KovaError::Stream(msg))                      => { /* Streaming error */ }
    Err(KovaError::MaxIterations(n))                 => { /* Tool loop hit cap */ }
    Err(KovaError::Cancelled)                        => { /* Turn cancelled via CancellationToken */ }
    Err(KovaError::ContextBudgetExceeded { measured, budget }) => { /* Prompt over AgentBuilder::context_budget */ }
    Err(KovaError::InvalidMedia(msg))                => { /* Not an image, PDF or http(s) URL */ }
    Err(KovaError::UnsupportedMedia { provider, kind, reason }) => { /* Nothing was sent */ }
    Err(KovaError::Serialization(e))                 => { /* JSON error */ }
    Err(KovaError::Io(e))                            => { /* I/O error */ }
    _ => {}
}
```

### Provider error classification

`KovaError::Provider` carries a `class: ProviderErrorClass` so applications can
react precisely without inspecting messages or status codes:

```rust
match err.provider_class() {
    Some(ProviderErrorClass::AuthInvalid)              => { /* 401 — prompt for a new key */ }
    Some(ProviderErrorClass::AuthForbidden)            => { /* 403 — key lacks access */ }
    Some(ProviderErrorClass::RateLimited { retry_after }) => { /* 429 — back off */ }
    Some(ProviderErrorClass::Overloaded)               => { /* 408/5xx/529 — transient, retryable */ }
    Some(ProviderErrorClass::InvalidRequest)           => { /* 400/413/422 — incl. context length */ }
    Some(ProviderErrorClass::NotFound)                 => { /* 404 — unknown model/endpoint */ }
    Some(ProviderErrorClass::Other) | None             => { /* everything else */ }
}
```

Constructors: `KovaError::provider_http(status, retry_after, message)` (classifies
from the status), `KovaError::provider_invalid(message)` (malformed responses),
`KovaError::provider_auth(message)` (pre-HTTP credential failures, e.g. an empty
AWS credential chain). `err.is_retryable()` is true for `RateLimited` and
`Overloaded` classes plus connection failures and timeouts. Bedrock exception
types (`ThrottlingException`, `AccessDeniedException`, …) are normalized to
statuses before classification.

## Data Types

| Type | Description |
|------|-------------|
| `Role` | `User`, `Assistant`, `System`, `Tool` |
| `ContentBlock` | `Text { text }`, `ToolUse { id, name, input, provider_metadata }`, `ToolResult { tool_use_id, content, is_error, media }`, `Media(Media)`, `Thinking { thinking, signature }` (Anthropic only; round-trips verbatim in history) |
| `ConversationMessage` | `role: Role` + `content: Vec<ContentBlock>` |
| `ModelResponse` | `content`, `stop_reason`, `usage: Option<UsageStats>`, `thinking: Option<String>` |
| `StopReason` | `EndTurn`, `ToolUse`, `MaxTokens`, `Unknown(String)` |
| `UsageStats` | `input_tokens`, `output_tokens`, `total_tokens`, `thinking_tokens: Option<u32>`, `cache_read_tokens: Option<u32>`, `cache_creation_tokens: Option<u32>` (`None` = provider doesn't report it) |
| `InferenceConfig` | `model`, `max_tokens`, `temperature`, `top_p`, `stop_sequences: Option<Vec<String>>`, `response_format: Option<ResponseFormat>` (all `Option`) |
| `ResponseFormat` | `name: Option<String>` + `schema: Value` — a JSON-schema constraint on the final text; construct via `ResponseFormat::new(schema)` or `::named(name, schema)` |
| `ToolDefinition` | `name`, `description`, `parameters` (JSON Schema `Value`) |
| `ToolResult` | `content: String`, `is_error: bool`, `media: Vec<Media>` |
| `Media` | An image or PDF, as bytes or URL; see [Images and PDFs](#images-and-pdfs) |
| `StreamEvent` | `ContentDelta { text }`, `ThinkingDelta { text }`, `ThinkingBlock { thinking, signature }` (Anthropic; feeds history, not display), `ToolUseDelta { … }`, `StopEvent`, `Error`, `UsageEvent { input_tokens, output_tokens, thinking_tokens, cache_read_tokens, cache_creation_tokens }` |
| `ModelInfo` | `id`, `object`, `created`, `owned_by` |
