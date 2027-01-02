# Changelog

All notable changes to the `kova-sdk` library are documented here.

## 0.13.0 — Images and PDFs as input

### Added
- `ContentBlock::Media` with the new `media::Media` type: images (JPEG, PNG, GIF, WebP) and PDFs in user messages, as bytes or as a URL the provider fetches, on all five providers. See [what each provider accepts](api-reference.md#images-and-pdfs).
- Tools can return media in `ToolResult::media`. Where an API does not take it in tool results, it follows in a labelled user message.
- MCP images and embedded image or PDF resources reach the model. They were dropped without a trace before, as was the text of embedded resources; content kova cannot pass on is now named in a note.
- `ToolPolicy::read_file_media` lets `read_file` return images and PDFs (off by default).
- `MediaPolicy`, set with `with_media` on each provider config: turn images or PDFs off for a model, or send a note instead of failing.
- `AgentBuilder::tool_media_limits` and `media::omit_older_media` to limit size and cost.
- `LlmProvider::prepare_messages`, with a default: the conversation as the provider sends it, which the context budget measures. Forward it in a provider that wraps another.
- `KovaError::InvalidMedia` and `KovaError::UnsupportedMedia`.

### Breaking changes and how to migrate
- **`ToolResult` has a `media` field** and implements `Default`. Write `ToolResult { content, is_error, ..Default::default() }`, or use `tool_result` and `tool_error` (feature `tools`).
- **`ContentBlock::ToolResult` has a `media` field.** Add `media: vec![]` where you build one and `..` where you match one.
- **`ContentBlock` has a `Media` variant.** An exhaustive `match` needs an arm. A custom `LlmProvider` must handle it, and `media` in tool results, itself: kova checks media only in its own providers, and a wildcard arm would drop it silently.
- **`AgentEvent::ToolCallFinished` has a `media` field.** Add `..` to patterns that list all fields, and `media: vec![]` where you build the event yourself.
- **`McpClient::tools_call` and `tools_call_with_timeout` return `ToolResult`**, no longer `(String, bool)`: use `result.content` and `result.is_error`.
- **`ToolPolicy` has a `read_file_media` field, and every provider config a `media` field.** Only literals and patterns that list all fields change.
- **`KovaError` has two more variants.** An exhaustive `match` needs arms for them.

### Before you upgrade
- MCP images now reach the model, which costs tokens and fails on models without vision. OpenAI-compatible servers with a strict role order, such as Mistral, may refuse them as well. To keep the old behaviour, set `AgentBuilder::tool_media_limits(0, 0)`, or turn images off in the provider's `MediaPolicy`.
- Sessions stored by 0.12 load unchanged, and sessions without media can still be read by 0.12. Sessions with media cannot, so a rollback loses access to them.

### Notes
- Requests without media are the same as in 0.12.
- New direct dependency, already in the dependency tree: `base64`.
- The provider mappings follow the documentation and are not yet confirmed with live calls. GIF is refused on Gemini and Ollama for that reason.

## 0.12.0 — Tighter tool and client boundaries

### Security
Upgrade if you use the built-in tools, restrict web access with URL rules, or point a client at an endpoint you do not fully control. Up to 0.11.1:

- the file tools could be led outside `workspace_root` or into `protected_paths`;
- provider, embedding and MCP clients followed redirects, so keys and prompts could reach another host;
- web URL rules could cover more or less than they appeared to, and `fetch_text` did not apply `https_only` or the response size cap;
- secrets and content could show up in `Debug` output, error messages and logs;
- `search` and `shell` could use unbounded time or memory;
- `fetch_webpage` could abort the host process, or keep it busy without end, on a deeply nested or otherwise unusual page;
- an MCP tool could silently replace another tool of the same name.

`shell` is not confined and inherits the host's environment, and without an approval handler every tool runs. File containment only holds against a model whose `shell` calls you approve or do not register. See the [limits](api-reference.md#limits).

### Breaking changes and how to migrate
- **`WebPolicy::allowed_urls` and `denied_urls` are `Vec<WebRule>`**, no longer `Vec<glob::Pattern>`. Parse with `"example.com".parse::<WebRule>()?`; invalid text is a `KovaError::Build`. The syntax is in the [API reference](api-reference.md#web-rules). Rewrite your patterns, do not just re-parse them: several still parse and now mean something else.

  | Old glob | New rule | What changes |
  |---|---|---|
  | `https://example.com/*` | `https://example.com` | Unchanged text also works. An allow rule covers the default port only; add `:*` for others. A deny rule covers every port. |
  | `https://*.example.com/*` | `https://*.example.com` | Subdomains only. Add `https://example.com` for the domain itself. |
  | `*example.com*` | `example.com` and `*.example.com` | Two rules. Wildcards inside a host label are errors. As a deny rule the glob also covered `myexample.com`, `example.com.other.net` and URLs with the name in the path or query. The new rules do not; deny each other host by name. |
  | `*/secret*` | `*/secret` | Covers `/secret` and everything below it, but not `/secretx`, and no longer `/a/secret`: a path starts at the root. |
  | `*/admin/*` | `*/admin/*` | Unchanged text is accepted but covers less: only what is below `/admin/` at the root, no longer `/a/admin/b`. Add a rule for every place where the directory occurs. |
  | `*.exe` | none | Unchanged text is accepted but now names the hosts below `exe`, so as a deny rule it covers no file at all. Rules cannot match the end of a path. |
  | `*/[ab]c` | `*/ac` and `*/bc` | Square brackets in a path are errors. Write a literal bracket as `%5B` or `%5D`. |
  | `https://example.com/docs/*` | `https://example.com/docs/*` | Covers what is below `/docs/`, not `/docs` itself. |
  | `https://example.com/docs*` | `https://example.com/docs` | Covers `/docs` and below, not `/docsx`. |
  | `http://localhost:*/*` | `http://localhost:*` | Any port. |
  | `*?token=*` | none | Rules cannot match the query or userinfo. |

  Wildcards in the middle of a path are gone. A deny rule that covers less than before gives no error, so test each migrated deny rule against a URL it must refuse. Where a deny rule cannot say what you need, list what is allowed in `allowed_urls` and set `allowlist_only`.

  Some URL paths can be read in more than one way by servers: those with an encoded slash or backslash, a semicolon, or percent-encoding below percent-encoding. An allow rule with a path does not accept them, and a deny rule with a path refuses them on its host. A rule path written that way is an error.
- **`resolve_for_containment` returns `Result<PathBuf, KovaError>`.** Treat an error as a refusal. `normalize_path` is unchanged, but do not use it to guard a boundary.
- **New variant `KovaError::Redirected { status }`.** Exhaustive matches need an arm for it.
- **Provider, embedding and MCP clients never follow redirects.** Any 3xx answer is `Redirected`, and is not retried. Configure the final URL, gateways and MCP servers included.
- **MCP URLs are sent as configured**, trailing slash included. It used to be removed.
- **`AgentBuilder::build()` fails on an MCP tool name conflict** with another MCP tool, a `.tool()` tool or a tool already in the registry. Use another server name. Rebuilding on a shared registry works with the same `McpClient`; with a new one, use a fresh registry. A tool that a server lists twice is taken once, with a warning.

### Changed (behavior)

File tools:
- If `workspace_root` or a protected path cannot be resolved (a link cycle, no permission), every file tool call is refused.
- A relative protected path is protected under `workspace_root` as well as under the working directory.
- `edit_file` and `patch_file` refuse files over 10 MiB, as `read_file` does.
- Devices, FIFOs and other special files are refused; `search` skips them.
- `search` looks at no more than 200,000 directory entries and says when it stopped early, even with no matches. A directory reached directly and through a link is reported once. Cancelling the turn stops it.
- `shell` keeps the first and last 128 KiB of each stream. If the last 100 lines of a longer stream do not fit in that, the tail can start inside a line.

Web tools:
- Proxy settings are ignored. Networks that need a proxy can no longer use `fetch_webpage`, `fetch_text` or `fetch_text_with_headers`.
- `fetch_text*` enforce `https_only` (on by default) and cut the body at `max_response_bytes`. An `Authorization` header you pass replaces the one made from userinfo in the URL.
- More address ranges are non-public, among them multicast, benchmarking, documentation, 6to4 and local NAT64. NAT64 `64:ff9b::/96` is judged by the IPv4 address in it.
- `fetch_webpage` returns a page as plain text, with a note at the start, if it is nested more than about 200 levels deep or would take too much work or memory to extract and convert. Before, such a page could end the process. A page that cannot be read as plain text in time either is an error.
- `fetch_webpage` no longer reads JSON-LD metadata. A title that a page gives only there is not used, so titles can differ, for example by including the site name.
- `fetch_webpage` shows a `By` line only if a `<meta>` tag names the author. It no longer guesses the author from JSON-LD or the text of the page. An author line in the text is treated like any other text: it stays if the extraction picks it as part of the article, which often it does not. `raw=true` keeps it.
- `fetch_webpage` converts pages on tokio's blocking threads, at most one per CPU at a time, so other tasks keep running. If a page is not done after 20 seconds, including the wait for its turn, the result is an error. The conversion itself cannot be stopped and keeps its place until it is done, so several unusual pages can make other calls fail for a while. See the [limits](api-reference.md#limits). A failure inside an HTML library is a tool error, no longer a panic in the turn.
- `fetch_webpage` indents JSON only up to 256 KiB. Longer bodies are returned as they are.
- Refusals and errors show only the scheme, host and port of a URL. The `Source:` line of a successful `fetch_webpage` result still shows the whole final URL, userinfo and query included, so the model can cite it.

Secrets and logs:
- `Debug` of the provider configs and `McpTransport` shows no keys, tokens or header, argument, environment or extra-field values, and only the scheme, host and port of URLs. The Bedrock config and the embedding providers now implement `Debug` the same way.
- Errors from provider, embedding and MCP requests no longer contain the URL path, query or userinfo.
- Bedrock logs sizes instead of request, response and stream content. The agent's retry warnings still log the provider's error text, Bedrock's included.
- `ToolRegistry::register` and `from_tools` still replace a tool of the same name, and now log a warning.

### Notes
- New direct dependencies, all already in the dependency tree: `icu_normalizer` and `percent-encoding` (`tools`), `encoding_rs` and `html5ever` (`web-tools`).

## 0.11.1 — Stopping means stopping

### Fixed
- **A stopped or timed-out `shell` command takes everything it started with it** (Unix). Only `sh` itself used to be killed, so `cargo build && cargo test` carried on in the background after the model had been told it was killed. A command that ends by itself may still leave a background process running.
- A provider stream ends with its first error. After a timeout it used to yield the same error forever, so a consumer that kept reading never finished.
- Running into the timeout in the middle of a stream is reported as `KovaError::Timeout`, not as a connection error.

### Changed (behavior)
- **The provider `timeout` limits silence, not the whole answer.** It restarts with every byte received, so a long answer is no longer cut off while it is still arriving. A request that isn't streamed is silent until it is done, so there it still bounds the whole answer.
- Every provider defaults to 300 seconds. It was 30 for OpenAI-compatible providers, 60 for Gemini and Bedrock, and 120 for Ollama.
- `shell` commands run in a session of their own, without a terminal. A program that wants to ask for a password (`sudo`, `ssh`) fails at once instead of waiting, and Ctrl-C in the host's terminal no longer reaches the command: the host stops it by dropping the call, so it should handle the signal.

## 0.11.0 — Mid-turn input

### Added
- **`Inbox`** — messages that reach an agent while its turn is running. The loop drains `take()` before every provider call and awaits `wait()` when the model ends its turn; messages returned there carry the turn on with a fresh `max_iterations` budget, an empty list finishes it. Delivered messages are part of `AgentResponse::new_messages` and are announced on streams as `AgentEvent::InputReceived`.
- **`RunOptions { cancel, inbox }`** with `Agent::run_with` / `Agent::run_stream_with`. The `*_cancellable` methods delegate to them.
- **`ToolContext { call_id }`** and `Tool::call(&ctx, args)`, which the loop now invokes. It defaults to `execute(args)`, so existing tools are unaffected. Tools that wrap another tool must forward `call`.
- `AgentResponse::context_tokens` — the prompt size of the turn's final provider call, cached tokens included. `UsageStats::prompt_tokens()` computes the same for any usage record.

### Changed (behavior)
- `max_iterations` now means the same on both loops: that many tool rounds may run, and the call after the last one may still answer. The blocking loop used to fail with `MaxIterations` even when that call had produced a final answer. A round over the limit is refused before its tools run; it used to be executed and then discarded.
- Bedrock requests merge consecutive messages of the same role, so parallel tool results share one user message.

### Fixed
- Tool call ids made up for Gemini and Ollama stay unique when a stored conversation is resumed by another process. They restarted at zero, so a resumed history could hold two calls with one id.

### Removed
- `Agent::last_turn_input_tokens()` — it left out cached tokens, so it read near zero with prompt caching on. Use `AgentResponse::context_tokens`.

## 0.10.2 — Security dependency updates

### Security
- `serde_json` 1.0.157 fixes RUSTSEC-2026-0649, RUSTSEC-2026-0650 (stack overflow parsing untrusted JSON), and RUSTSEC-2026-0659. The requirement is raised to `1.0.157` so downstream builds cannot resolve an affected version.
- `url` 2.5.9 (transitive) fixes RUSTSEC-2026-0592.
- `opentelemetry-stdout` 0.33.2 drops the unmaintained `chrono` (RUSTSEC-2026-0543), and the yanked `serde` 1.0.229 and `pin-project-lite` 0.2.17 are replaced.

### Changed
- `dom_smoothie` 0.19 → 0.20, plus a general `Cargo.lock` refresh including the AWS SDK stack.
- `htmd` stays on 0.5: from 0.6 it escapes `&` in link URLs, which would change `fetch_webpage` Markdown output.

### Removed
- Unused direct dependencies: `pin-project-lite`, `aws-smithy-runtime-api`, `http`, and the dev-dependency `tokio-test`.

### Notes
- No API or behavior changes.

## 0.10.0 — Mid-stream provider errors surface as classified errors

### Fixed
- **Error envelopes inside HTTP-200 streams are no longer swallowed or misreported.** Providers sometimes write an error into an otherwise-successful stream (a context overflow in LM Studio, a quota error from Gemini, a crashed llama runner in Ollama). The OpenAI-compatible, Gemini, and Ollama stream adapters now detect `{"error": ...}` payloads before the typed parse and fail the stream with the provider's message. Gemini was the worst case: its all-optional response type accepted an error chunk as an empty response, so the turn silently ended with no text.
- **Anthropic mid-stream `error` events are classified.** The error `type` maps to the HTTP status the API documents for it (`overloaded_error` → 529, `rate_limit_error` → 429, `invalid_request_error` → 400, …), so `is_retryable()` and `provider_class()` behave the same as for a failed HTTP response.
- **Non-streaming HTTP error bodies are unwrapped.** `KovaError::Provider::message` now holds the provider's error message instead of the raw JSON body. Recognised shapes: `{"error": {"message", "code"?}}` (OpenAI, LM Studio, llama.cpp, Gemini), Anthropic's `{"type": "error", "error": {..}}`, and Ollama's `{"error": "<text>", "status"?}`. Unrecognised bodies are kept verbatim, as before.
- SSE parse failures (`KovaError::Stream("SSE parse error: …")`) now include the first 200 characters of the offending payload, so the failure can be diagnosed.

### Changed (behavior)
- Stream errors reported by the provider now reach callers as `KovaError::Provider { class, status_code, .. }` instead of `KovaError::Stream`. This applies to `run_stream` and to the `StreamEvent::Error` path in the agent loop. The class is derived from a numeric status when the payload carries one and is `ProviderErrorClass::Other` otherwise. `KovaError::Stream` is now reserved for transport/framing failures (malformed SSE/NDJSON, broken byte stream). Callers that matched on `Stream` to detect provider failures should match `Provider`.
- The Anthropic adapter no longer emits `StreamEvent::Error`; an `error` event ends the stream with an `Err` item instead.

### Notes
- Repository moved to trunk-based branching: `development` is gone, CI and Dependabot target `main`, and releases are cut from tags on `main` (with `release/x.y` branches for backports). See docs/contributing.md.

## 0.9.3 — Security dependency updates

### Security
- Refreshed `Cargo.lock` to pick up patched transitive dependencies, including the AWS SDK stack (`aws-sdk-*`, `aws-smithy-*`, `aws-sigv4`), `hyper-util` / `hyper-rustls`, `rustls`, `quinn`, `thiserror` 2.0.21, and `zerocopy`. Dropped the stale `http` 0.2 / `http-body` 0.4 duplicates.

### Notes
- No API or behavior changes.

## 0.9.2 — Dependency bumps + docs refresh

### Changed
- Dependency updates: `aws-config` 1.12, `aws-credential-types` 1.3, `async-trait` 0.1.92, `thiserror` 2.0.20, plus the transitive AWS SDK / smithy refresh.

### Docs
- README, `docs/api-reference.md`, `docs/design.md`, and `docs/contributing.md` updated for the 0.9 stateless core. This adds per-provider config tables (OpenAI-compatible, Anthropic) and documents Anthropic's native `count_tokens`.

### Notes
- No API or behavior changes.

## 0.9.1 — Dependency bumps

### Changed
- `aws-smithy-eventstream` requirement raised from `0.60.20` to `0.61.1` (Bedrock streaming).
- Dependency updates: `bytes` 1.12, `aws-config` 1.9, `aws-credential-types` 1.3, `aws-smithy-runtime-api` 1.13, plus a general `Cargo.lock` refresh.

### Notes
- No API or behavior changes.

## 0.9.0 — Stateless core: memory, orchestrator, and push-streaming removed

### Removed (breaking)
- **`memory` module** — `MemoryStore` trait + `InMemoryStore`. The agent is stateless; conversation persistence, sessions, and compaction belong to the host. `AgentBuilder::memory` is gone.
- **`orchestrator` module** — `Orchestrator`, `OrchestratorPattern`, `OrchestratorOutput`. Multi-agent composition (sequential/parallel/router) is an application concern, not an SDK one (muaz's `pipeline` engine owns it).
- **Session/chat layer** — `Agent::chat`, `chat_response`, and `chat_stream`. Use `run` / `run_stream` over caller-owned history.
- **Push-based streaming** — the `StreamingHandler` trait and `AgentBuilder::streaming_handler`. The only consumer was `chat_stream`; the pull-based `run_stream` (yielding `AgentEvent`s) is the streaming surface hosts use.
- `KovaError::Memory` and `KovaError::Orchestration` variants (no remaining producers).

### Notes
- No functional change to `run` / `run_stream` / `run_structured` / `run_cancellable`. The `streaming` module retains its internal SSE / line-framing helpers used by the providers.

## 0.8.0 — Native Anthropic provider + provider error classification + MCP resilience + cancellation

### Added
- **Native Anthropic provider** (`provider::anthropic`, feature `anthropic`, on by default) — speaks the Messages API (`POST /v1/messages`) directly: streaming SSE, tool use, adaptive extended thinking, and automatic prompt caching. `AnthropicProviderConfig::new(model)` with builders `with_api_key`, `with_adaptive_thinking(bool)` (default on — sends `thinking: {"type": "adaptive"}`), `with_effort("low|medium|high|xhigh|max")` (`output_config.effort`), `with_cache(bool)` (default on — top-level `cache_control: {"type": "ephemeral"}` auto-marks the last cacheable block, so system prompt + tools + history are served from cache on repeat turns), `with_default_max_tokens` (the Messages API requires `max_tokens`; default 32k).
- `ContentBlock::Thinking { thinking, signature }` — reasoning blocks now round-trip verbatim in conversation history. Anthropic requires signed thinking blocks to be passed back unchanged when a tool-use turn continues; the agent loop preserves them (streamed turns included, via the new `StreamEvent::ThinkingBlock`). Other providers drop `Thinking` blocks when building requests, so cross-provider history stays valid.
- `UsageStats::cache_read_tokens` / `cache_creation_tokens` (and the same fields on `StreamEvent::UsageEvent`) — prompt-cache reads/writes reported per call and aggregated per turn. Populated by Anthropic (`cache_read_input_tokens` / `cache_creation_input_tokens`), OpenAI-compatible (`prompt_tokens_details.cached_tokens`, reads only), and Bedrock (`cacheReadInputTokens` / `cacheWriteInputTokens`); `None` elsewhere means "unknown".
- **Structured output** — `InferenceConfig::response_format: Option<ResponseFormat>` (`{ name, schema }`) constrains the final text to a JSON schema, mapped natively per provider: OpenAI `response_format: {type: "json_schema", …, strict: true}`, Anthropic `output_config.format`, Gemini `responseMimeType: "application/json"` + sanitized `responseSchema`, Ollama `format`. Bedrock has no native equivalent and rejects requests that set it (route structured steps elsewhere). `Agent::run_structured::<T>(messages, format)` runs a turn with the constraint applied and parses the final text into `T`, returning it alongside the full `AgentResponse`.
- **Token counting + context budgets** — `LlmProvider::count_tokens(messages, tools)` (default: the offline `provider::heuristic_count_tokens`, ~4 chars/token; Anthropic overrides it with the native `/v1/messages/count_tokens` endpoint) and `AgentBuilder::context_budget(max_prompt_tokens)` — checked with the heuristic before every provider call in a turn; exceeding fails with the new `KovaError::ContextBudgetExceeded { measured, budget }` instead of sending a doomed request. kova imposes no default budget; hosts supply the numbers.
- **Embeddings** — `EmbeddingProvider` trait (`embed(&[String]) -> Vec<Vec<f32>>`, optional `dimensions()`), with `embedding::openai::OpenAiEmbeddingProvider` (`/v1/embeddings`, optional reduced `dimensions`) and `embedding::ollama::OllamaEmbeddingProvider` (`/api/embed`). kova ships no vector store — this is the input seam for host-side retrieval.
- **Bedrock prompt caching** — `BedrockProviderConfig::with_cache(true)` places a `cachePoint` after the system prompt and after the last message, mirroring the Anthropic provider's automatic placement. Opt-in because only cachePoint-capable Bedrock models (Anthropic Claude, Amazon Nova) accept it; cache usage fields are always read regardless.
- `Agent::run_cancellable` / `Agent::run_stream_cancellable` — the stateless core primitives now accept a `tokio_util::sync::CancellationToken` (re-exported in the prelude). Cancellation races the in-flight provider call/stream and tool executions (dropped tool futures kill spawned processes via `kill_on_drop`); a cancelled turn returns the new `KovaError::Cancelled` and produces no messages. `run`/`run_stream` delegate with a never-cancelled token; the memory-backed `chat*` layer is intentionally not cancellable (pending removal — muaz owns session state).
- `ProviderErrorClass` — `AuthInvalid` (401), `AuthForbidden` (403), `RateLimited { retry_after }` (429, with the `Retry-After` header when sent), `Overloaded` (408/500/502/503/504/529), `InvalidRequest` (400/413/422), `NotFound` (404), `Other`. Exposed on `KovaError::Provider { class }`, via `err.provider_class()`, and in the prelude.
- Constructors `KovaError::provider_http`, `provider_invalid`, `provider_auth` — all provider errors are now built through these, so classification is uniform across OpenAI-compatible, Gemini, Bedrock (exception types normalized to statuses first), and Ollama. Bedrock credential-chain failures classify as `AuthInvalid`.

- `McpClient::reconnect()` — tears down the connection and re-establishes it from the stored transport (respawns the stdio child, re-runs the `initialize` handshake). `tools_list`/`tools_call` do this automatically: a dead transport (`KovaError::Connection`) triggers one reconnect-and-retry, so a crashed MCP child no longer bricks the session. Connect itself retries transient failures once with a 500ms backoff.
- `tools/list` caching on `McpClient` — repeated agent builds against the same client don't re-query the server; the cache invalidates on `reconnect()`.
- `McpClient::tools_call_with_timeout(name, args, timeout)` — per-call timeout override for tools known to run long (or that must fail fast).

### Changed (breaking)
- OpenAI-compatible usage now reports `input_tokens` **excluding** cached prompt tokens (they arrive in `cache_read_tokens` instead), so `input_tokens + cache_read_tokens` is the full prompt on every provider — the uniform contract Anthropic and Bedrock already follow natively.
- `KovaError::Provider` gained the required `class` field; construct via the new constructors instead of struct literals.
- `KovaError::is_retryable()` now derives from the class (`RateLimited`/`Overloaded`); behavior is unchanged for all previously retryable statuses.
- MCP transport-level I/O failures (dead child process, broken HTTP stream) now surface as `KovaError::Connection` instead of `KovaError::Mcp`; server-reported JSON-RPC errors remain `Mcp`. Callers matching on `Mcp` for connectivity problems must match `Connection`.

## 0.7.0

## Streamable HTTP transport + OAuth tokens

### Added
- `McpTransport::StreamableHttp { url, headers, auth }` — the MCP 2025 Streamable-HTTP transport. Unlike `HttpSse`, it performs the `initialize` / `notifications/initialized` handshake, tracks the server's `Mcp-Session-Id` and echoes it on every request, sends `Accept: application/json, text/event-stream`, and parses both plain-JSON and SSE (`event: message` / `data:`) responses.
- `TokenProvider` trait (`async fn token()`, `async fn refresh()`) — a pluggable bearer-token source for `StreamableHttp`. The transport attaches `Authorization: Bearer <token()>` to each request and, on a `401`, calls `refresh()` once and retries. kova owns no OAuth logic; the host supplies tokens (e.g. via an OAuth flow + token store). `auth: Option<Arc<dyn TokenProvider>>` is `None` for unauthenticated servers.

### Notes
- Additive, backward-compatible: `Stdio` and `HttpSse` are unchanged. `HttpSse` remains the legacy static-header path (no `initialize` handshake); prefer `StreamableHttp` for modern remote servers.

## 0.6.0 — Thinking-token accounting

### Added
- `UsageStats::thinking_tokens: Option<u32>` — reasoning/thinking token count when the provider reports it separately. It is a *subset* of `output_tokens` (not additive). `None` means the provider gives no separate count, surfaced as "unknown" rather than a misleading `0`. Aggregated across all provider calls in a turn: `None + None` stays `None`, any reported value makes the running total `Some`.
- `StreamEvent::UsageEvent::thinking_tokens: Option<u32>` — reasoning tokens carried on streaming usage events, mirrored onto `UsageStats::thinking_tokens`.

### Changed
- Providers that report reasoning tokens now surface them: **OpenAI** (o-series, via `completion_tokens_details.reasoning_tokens`) and **Gemini** (`thoughtsTokenCount`). **Bedrock** and **Ollama** fold reasoning into `output_tokens` and report `thinking_tokens: None`.

## 0.5.0 — MCP server configuration

### Added
- `McpTransport::Stdio { env: HashMap<String, String> }` — extra environment variables set on the spawned MCP server process, on top of the inherited parent environment.
- `McpTransport::HttpSse { headers: HashMap<String, String> }` — extra HTTP headers sent with every JSON-RPC request to an HTTP+SSE MCP server (e.g. `Authorization` bearer tokens).

## 0.4.0 — Built-in tools

### Added
- **Built-in tools** (`kova_sdk::tools`), opt-in behind two feature flags so the core stays dependency-light:
  - `tools` — filesystem and shell tools: `read_file`, `list_dir`, `search` (regex + glob), `edit_file`, `write_file`, `patch_file` (unified diff), and `shell`. Light deps (`glob`, `regex`, `diffy`).
  - `web-tools` (implies `tools`) — `fetch_webpage` (readability extraction → Markdown/text, content-type dispatch) plus `tools::fetch_text`, a public SSRF-guarded HTTP-GET helper for building further network tools against trusted endpoints. Adds `scraper`/`dom_smoothie`/`htmd` and enables `tokio/net`.
- `ToolPolicy` / `WebPolicy` — injected, config-agnostic guardrails. `ToolPolicy` confines filesystem reads/writes to a `workspace_root`, blocks `protected_paths`, and bounds `shell_timeout`; `WebPolicy::default()` owns safe network defaults (HTTPS-only, no private hosts, response/content caps). Hosts map their own config onto these structs — the tools never read host configuration.
- `register_all_tools()` / `register_all_tools_with_policy(Arc<ToolPolicy>)` — build the full tool set (web tools included only under `web-tools`).
- `tools::tool_result` / `tools::tool_error` helpers, and `tools::normalize_path` / `tools::resolve_for_containment` (symlink-aware path containment).
- **SSRF defense** in the web tools: hostnames resolving to loopback/private/link-local/CGNAT addresses are rejected (unless `allow_private_hosts`), the HTTP client is pinned to the validated IP to defeat DNS rebinding, and redirects are followed manually with every guardrail re-checked per hop.

## 0.3.0 - Stateless agent loop

### Added
- **Stateless core loop**: `Agent::run(&[ConversationMessage]) -> AgentResponse` — caller-supplied history in, full result out, no memory-store involvement. `AgentResponse` carries `text`, `new_messages` (everything the turn produced, for the caller to persist), `stop_reason`, aggregated `usage` across all provider calls in the turn, `llm_calls`, and `thinking`.
- `Agent::run_with_config(messages, overrides)` — per-call `InferenceConfig` overrides; unset fields fall back to the agent's defaults.
- `Agent::run_stream(messages) -> impl Stream<Item = Result<AgentEvent, _>>` — pull-based streaming with `TextDelta`, `ThinkingDelta`, `ToolCallStarted`, `ToolCallFinished`, and `TurnCompleted` events. No `StreamingHandler` registration required.
- `Agent::chat_response(conversation_id, text) -> AgentResponse` — session-backed variant of `chat` returning the full response.
- **Retries**: `RetryConfig` (default: 2 retries, exponential backoff capped at 10 s) applied to every provider call and stream establishment; only errors where `KovaError::is_retryable()` is true are retried. Configure via `AgentBuilder::retry_config`, disable with `RetryConfig::disabled()`.
- **Provider feature flags**: `openai`, `gemini`, `ollama`, `bedrock` (all default). `default-features = false, features = ["openai"]` skips compiling the AWS dependency stack entirely.
- `KovaError::status_code()` and `KovaError::is_retryable()` helpers.
- `InferenceConfig::top_p` and `InferenceConfig::stop_sequences`, wired through all four providers.
- `StreamEvent::ToolUseDelta::index` — provider-assigned correlation key (OpenAI `index`, Bedrock `contentBlockIndex`) for matching argument deltas to tool calls.
- `kova_sdk::prelude` — one-line import of the common types.
- `AgentBuilder::metrics(Arc<MetricsCollector>)` — the agent records LLM latency/tokens/errors and tool durations automatically.
- `McpClient::connect_with_timeout` — per-request timeout (default 30 s) bounding the MCP handshake, `tools/list`, and every `tools/call`.
- Approval decisions `ApprovedForSession` / `DeniedAlways` are now enforced by the agent for its lifetime (handler consulted once per tool).
- `ApprovalDecision::DeniedWithReason(String)` — deny a single call and pass a free-text reason back to the model as part of the error tool result, so it can adapt (e.g. "use the staging database instead"). `UsageStats` now derives `Default`.
- `Orchestrator::execute_in_namespace` — explicit conversation namespace for deliberate continuation; `execute()` now isolates each run.

### Changed
- **Memory writes are transactional per turn**: `chat`/`chat_stream` persist the user message and produced messages only after the turn succeeds. A failed turn leaves the conversation unchanged (previously a mid-turn failure left dangling user messages or orphaned tool-use blocks in the store).
- `InMemoryStore` truncation is now tool-pair safe: history is cut at a user-message boundary so tool results are never orphaned (providers reject such histories).
- `ToolRegistry` methods (`register`, `get`, `list`, `tool_definitions`) are now synchronous; `tool_definitions` returns a cached `Arc<Vec<ToolDefinition>>` invalidated on registration.
- `MetricsCollector` histograms are fixed-bucket with constant memory (previously unbounded `Vec<f64>`); snapshot getters return `HistogramSnapshot` instead of raw samples.
- Streamed tool-call argument deltas are correlated by provider `index`, falling back to `id`, then to the most recent call — fixes duplicated/merged calls with providers that repeat ids or interleave parallel calls.
- Provider streaming decodes bytes line-wise (`BytesMut`), fixing UTF-8 corruption when multi-byte characters split across network chunks, and making buffering O(1) per line. The three per-provider SSE/NDJSON adapters were unified into one shared adapter.
- Provider methods attach tracing spans with `.instrument()` instead of holding span guards across `.await` (fixes corrupted OTEL traces).
- MCP stdio child processes are killed on drop and their stderr is logged via `tracing` instead of discarded.
- `AgentBuilder::tool()` and `tool_registry()` now compose instead of erroring when combined.
- SSE parsing follows the spec: at most one leading space stripped after `data:`, CRLF handled explicitly.

### Removed
- `KovaError::Http(reqwest::Error)` — unused; provider transport errors map to `Connection`/`Timeout`/`Provider`.

## 0.2.0 — New providers for Gemini and Ollama

### Added
- `OllamaProvider` — new first-party provider for locally-running Ollama instances. Implements `LlmProvider` with `chat_completion`, `chat_completion_stream`, and `list_models`. No API key required; connects to `http://localhost:11434` by default.
- `OllamaProviderConfig` — fluent builder with `new(model)`, `with_base_url`, `with_timeout` (default 120 s), `with_keep_alive`, `with_think`, and `with_extra_options`. Streaming uses NDJSON over the `/api/chat` endpoint.
- `OllamaThink` — enum controlling Ollama reasoning mode: `Enabled` (basic), `High`, `Medium`, `Low`. Pass via `OllamaProviderConfig::with_think(OllamaThink::High)`. Requires a thinking-capable model (e.g. `qwen3`, `deepseek-r1`).
- `GeminiProvider` — new first-party provider for the Google Gemini API (`generativelanguage.googleapis.com`). Implements `LlmProvider` with `chat_completion`, `chat_completion_stream`, and `list_models`. Authenticates via `x-goog-api-key` header.
- `GeminiProviderConfig` — fluent builder with `new(model)`, `with_api_key`, `with_timeout`, `with_base_url` (useful for mock servers), and `with_api_version`. Defaults to `v1beta` and a 60 s timeout.
- `GeminiProviderConfig::with_thinking_budget(budget: i32)` — controls the extended-thinking token budget: `-1` = dynamic/unlimited, `0` = disabled (default), positive value = hard cap. Only affects thinking-capable models (e.g. `gemini-2.5-flash`).
- `OpenAiProviderConfig::with_reasoning_effort(effort)` — sets the `reasoning_effort` field for OpenAI o-series models. Accepted values: `"low"`, `"medium"`, `"high"`. Has no effect on non-reasoning models.
- `BedrockProviderConfig::with_additional_model_request_fields(fields: serde_json::Value)` — passes arbitrary key/value pairs as `additionalModelRequestFields` in the Bedrock Converse API request. Use this for model-specific parameters not covered by `InferenceConfig` (e.g. `{"budgetTokens": 5000}` for extended thinking on Claude models).
- `ModelResponse::thinking: Option<String>` — reasoning/chain-of-thought text produced by thinking models. Not stored in conversation history and not re-submitted to the LLM on subsequent turns.
- `StreamEvent::ThinkingDelta { text }` — emitted when a model outputs chain-of-thought reasoning. All four providers surface this event. Also emitted by the non-streaming `chat` path when the response contains thinking text, so a `StreamingHandler` can display reasoning in both modes.
- `Agent::last_turn_input_tokens() -> u32` — returns the input token count reported by the provider for the most recently completed turn. Returns `0` until the first turn completes or if the provider does not report usage.
- `StreamEvent::UsageEvent { input_tokens, output_tokens }` — emitted at the end of streaming turns so callers can track token consumption per call. Supported by all four providers.
- `StopReason::as_str()` — returns a string representation suitable for logging and span attributes.
- `TelemetryConfig::service_name` field (default `"kova"`) and `TelemetryConfigBuilder::service_name()` builder method — sets the `service.name` OTEL resource attribute on all exporter backends.
- `llm.input_tokens`, `llm.output_tokens`, `llm.stop_reason`, and `llm.iterations` span attributes on `agent.chat` and `agent.chat_stream` spans.

### Changed
- Thinking/reasoning output from all providers is now surfaced in `ModelResponse::thinking` and never stored in conversation history. Affected providers: Bedrock (`ReasoningContent`), Gemini (`thought: true` parts), OpenAI (`reasoning_content`), Ollama (`thinking` field).
- `agent.chat` (non-streaming) now forwards thinking text to any registered `StreamingHandler` via `ThinkingDelta` events so reasoning is visible in both streaming and blocking modes.
- Bedrock streaming now emits `StreamEvent::UsageEvent` from `Metadata` events (previously dropped) and `StreamEvent::ThinkingDelta` from `ReasoningContent` deltas (previously dropped).

## 0.1.0 — Initial release

### Added
- `Agent` with blocking (`chat`) and streaming (`chat_stream`) agentic loops.
- `AgentBuilder` fluent API with validation.
- `LlmProvider` trait + `OpenAiCompatibleProvider` (OpenAI, Azure, Ollama, vLLM, LM Studio).
- `LlmProvider` trait + `BedrockProvider` (AWS Bedrock Converse / ConverseStream, SigV4).
- `Tool` trait + `ToolRegistry` (thread-safe, `Arc<RwLock<HashMap>>`).
- `MemoryStore` trait + `InMemoryStore` (unbounded and capped variants).
- `McpClient` with stdio and HTTP+SSE transports (JSON-RPC 2.0).
- `McpTool` adapter — wraps MCP tool definitions into the `Tool` trait.
- `StreamingHandler` trait + SSE line parser.
- `Orchestrator` with Sequential, Parallel, and Router patterns.
- `TelemetryConfig` with feature-gated OTEL (OTLP gRPC/HTTP, Jaeger, stdout).
- `MetricsCollector` (always available, no feature flag required).
- `KovaError` unified error enum (14 variants, `thiserror 2`).
- Compile-time `Send + Sync` assertions.
- Integration tests: agent, tools, streaming, orchestrator, Bedrock, concurrency, property-based.
- Mock implementations: `MockLlmProvider`, mock tools.

### Changed
- Split monolithic `tests/property_tests.rs` into 8 concern-specific files (`models_property_tests.rs`, `tool_registry_property_tests.rs`, `tool_calling_property_tests.rs`, `memory_property_tests.rs`, `agent_memory_property_tests.rs`, `streaming_property_tests.rs`, `mcp_property_tests.rs`, `orchestration_property_tests.rs`).
- Tightened visibility modifiers: `streaming::sse` module and its `SseLine`, `parse_sse_line`, `parse_sse_data` symbols narrowed from `pub` to `pub(crate)`; `bedrock::config::encode_path_segment` narrowed from `pub(crate)` to `pub(super)`; `BedrockProvider::sign_request` narrowed from `pub(crate)` to private.
- Moved `prop_sse_line_parsing_roundtrip` proptest into the `sse` module's `#[cfg(test)]` block.
