mod builder;
mod options;
pub use builder::AgentBuilder;
pub use options::{Inbox, RunOptions};

use std::sync::Arc;

use futures::StreamExt;
use futures::future::join_all;
use tokio::sync::Semaphore;
use tracing::Instrument;

use crate::error::{KovaError, ProviderErrorClass};
use crate::media::{Media, ToolMediaLimits};
use crate::models::{
    ContentBlock, ConversationMessage, InferenceConfig, ModelResponse, ResponseFormat, Role,
    StopReason, StreamEvent, ToolDefinition, ToolResult, UsageStats,
};
use crate::provider::{LlmProvider, RetryConfig};
use crate::telemetry::MetricsCollector;
use crate::tool::approval::{ApprovalDecision, ToolApprovalHandler};
use crate::tool::registry::ToolRegistry;
use crate::tool::{ToolContext, ToolLifecycleHook};
use tokio_util::sync::CancellationToken;

/// The result of one complete agentic turn.
///
/// Produced by [`Agent::run`]. `new_messages` carries everything the turn
/// appended to the conversation — assistant messages (including tool-use
/// blocks) and tool results — so callers can persist it to their own history.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentResponse {
    /// Final assistant text.
    pub text: String,
    /// All messages produced during the turn, in order. Does not include
    /// the caller's input messages.
    pub new_messages: Vec<ConversationMessage>,
    /// Stop reason of the final provider response.
    pub stop_reason: StopReason,
    /// Token usage summed across every provider call in the turn.
    /// All zeros when the provider does not report usage.
    pub usage: UsageStats,
    /// Prompt size of the turn's final provider call, cached tokens included —
    /// how full the context window is. Zero when usage is not reported.
    pub context_tokens: u32,
    /// Number of provider calls made during the turn.
    pub llm_calls: u64,
    /// Chain-of-thought text from the final response, if the model produced
    /// any. Never part of `new_messages`.
    pub thinking: Option<String>,
}

/// Events yielded by [`Agent::run_stream`] while a turn executes.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    /// Incremental assistant text.
    TextDelta { text: String },
    /// Incremental chain-of-thought text from thinking models.
    ThinkingDelta { text: String },
    /// The model requested a tool invocation. Emitted once the call's
    /// arguments are fully accumulated, before execution begins.
    ToolCallStarted {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    /// A tool invocation finished (successfully or with an error result).
    ToolCallFinished {
        id: String,
        name: String,
        result: String,
        is_error: bool,
        /// Images and PDFs the tool returned.
        media: Vec<Media>,
    },
    /// A message from the run's [`Inbox`] joined the conversation.
    InputReceived { message: ConversationMessage },
    /// The turn finished; carries the complete [`AgentResponse`].
    TurnCompleted { response: AgentResponse },
}

/// An AI agent that uses an LLM provider to generate responses.
///
/// Constructed via [`AgentBuilder`]. The agent is `Send + Sync` and can be
/// safely shared across async tasks.
///
/// The core primitive is [`run`](Self::run): caller-supplied history in,
/// [`AgentResponse`] out, no hidden state. The agent holds no conversation
/// state — the host owns and persists history.
pub struct Agent {
    provider: Arc<dyn LlmProvider>,
    tool_registry: ToolRegistry,
    system_prompt: Option<String>,
    max_iterations: usize,
    context_budget: Option<u32>,
    max_concurrent_tools: usize,
    tool_media_limits: ToolMediaLimits,
    inference_config: InferenceConfig,
    approval_handler: Option<Arc<dyn ToolApprovalHandler>>,
    lifecycle_hook: Option<Arc<dyn ToolLifecycleHook>>,
    /// Remembered `ApprovedForSession` / `DeniedAlways` decisions, keyed by
    /// tool name. `true` = approved for the rest of this agent's lifetime,
    /// `false` = denied without re-asking the handler.
    approval_cache: Arc<std::sync::RwLock<std::collections::HashMap<String, bool>>>,
    metrics: Option<Arc<MetricsCollector>>,
    retry_config: RetryConfig,
}

impl Agent {
    // ── Public API ────────────────────────────────────────────────────

    /// Run one agentic turn over caller-supplied conversation history.
    ///
    /// `messages` is the conversation so far (ending
    /// with the latest user message); the returned
    /// [`AgentResponse::new_messages`] contains everything the turn produced,
    /// for the caller to append to their own history.
    ///
    /// The configured system prompt is prepended automatically. If the LLM
    /// responds with tool calls, the agent resolves each tool, executes it
    /// (concurrently, bounded by `max_concurrent_tools`), and loops until no
    /// tool calls remain or `max_iterations` tool rounds are exhausted.
    pub async fn run(&self, messages: &[ConversationMessage]) -> Result<AgentResponse, KovaError> {
        self.run_cancellable(messages, CancellationToken::new())
            .await
    }

    /// Like [`run`](Self::run), aborting cleanly when `cancel` fires.
    ///
    /// Cancellation is checked between loop iterations and races the in-flight
    /// provider call and tool executions; a cancelled turn returns
    /// [`KovaError::Cancelled`] and produces no messages (in-flight tool
    /// futures are dropped, killing spawned processes).
    pub async fn run_cancellable(
        &self,
        messages: &[ConversationMessage],
        cancel: CancellationToken,
    ) -> Result<AgentResponse, KovaError> {
        self.run_with(
            messages,
            RunOptions {
                cancel,
                ..Default::default()
            },
        )
        .await
    }

    /// Like [`run`](Self::run), with a cancellation token and an [`Inbox`].
    ///
    /// Inbox messages are appended before each provider call and appear in
    /// [`AgentResponse::new_messages`].
    pub async fn run_with(
        &self,
        messages: &[ConversationMessage],
        options: RunOptions,
    ) -> Result<AgentResponse, KovaError> {
        let span = tracing::info_span!(
            "agent.run",
            otel.status_code = tracing::field::Empty,
            llm.stop_reason = tracing::field::Empty,
            llm.iterations = tracing::field::Empty,
        );
        self.run_inner(messages, self.inference_config.clone(), options)
            .instrument(span)
            .await
    }

    /// Like [`run`](Self::run), with per-call inference overrides.
    ///
    /// Fields set in `overrides` replace the agent's configured
    /// [`InferenceConfig`] for this turn only; unset fields fall back to the
    /// agent's defaults.
    pub async fn run_with_config(
        &self,
        messages: &[ConversationMessage],
        overrides: InferenceConfig,
    ) -> Result<AgentResponse, KovaError> {
        let span = tracing::info_span!(
            "agent.run",
            otel.status_code = tracing::field::Empty,
            llm.stop_reason = tracing::field::Empty,
            llm.iterations = tracing::field::Empty,
        );
        let config = InferenceConfig {
            model: overrides
                .model
                .or_else(|| self.inference_config.model.clone()),
            max_tokens: overrides.max_tokens.or(self.inference_config.max_tokens),
            temperature: overrides.temperature.or(self.inference_config.temperature),
            top_p: overrides.top_p.or(self.inference_config.top_p),
            stop_sequences: overrides
                .stop_sequences
                .or_else(|| self.inference_config.stop_sequences.clone()),
            response_format: overrides
                .response_format
                .or_else(|| self.inference_config.response_format.clone()),
        };
        self.run_inner(messages, config, RunOptions::default())
            .instrument(span)
            .await
    }

    /// Run one turn with the final text constrained to `format`'s JSON schema,
    /// parsed into `T`.
    ///
    /// Returns the parsed value alongside the full [`AgentResponse`] (for
    /// usage accounting and history persistence). A final text that fails to
    /// parse as `T` is an error — with a schema-native provider that only
    /// happens on truncation (`max_tokens`) or refusal.
    pub async fn run_structured<T: serde::de::DeserializeOwned>(
        &self,
        messages: &[ConversationMessage],
        format: ResponseFormat,
    ) -> Result<(T, AgentResponse), KovaError> {
        let overrides = InferenceConfig {
            response_format: Some(format),
            ..Default::default()
        };
        let response = self.run_with_config(messages, overrides).await?;
        let value: T = serde_json::from_str(response.text.trim()).map_err(|e| {
            KovaError::provider_invalid(format!(
                "structured output did not match the requested schema: {e} (text: {})",
                response.text.chars().take(200).collect::<String>()
            ))
        })?;
        Ok((value, response))
    }

    /// Run one agentic turn over caller-supplied history, yielding
    /// [`AgentEvent`]s as the turn progresses.
    ///
    /// The pull-based sibling of [`run`](Self::run): text and thinking
    /// arrive as deltas, tool execution is announced via
    /// `ToolCallStarted`/`ToolCallFinished`, and the final event is
    /// `TurnCompleted` carrying the full [`AgentResponse`] (including
    /// `new_messages` for the caller to persist).
    ///
    /// ```ignore
    /// let mut events = std::pin::pin!(agent.run_stream(&history));
    /// while let Some(event) = events.next().await {
    ///     match event? {
    ///         AgentEvent::TextDelta { text } => print!("{text}"),
    ///         AgentEvent::TurnCompleted { response } => history.extend(response.new_messages),
    ///         _ => {}
    ///     }
    /// }
    /// ```
    pub fn run_stream<'a>(
        &'a self,
        messages: &'a [ConversationMessage],
    ) -> impl futures::Stream<Item = Result<AgentEvent, KovaError>> + Send + 'a {
        self.run_stream_cancellable(messages, CancellationToken::new())
    }

    /// Like [`run_stream`](Self::run_stream), aborting cleanly when `cancel`
    /// fires: the stream yields [`KovaError::Cancelled`] and ends. Cancellation
    /// races the in-flight provider stream and tool executions, so a stop takes
    /// effect mid-response, not just between iterations.
    pub fn run_stream_cancellable<'a>(
        &'a self,
        messages: &'a [ConversationMessage],
        cancel: CancellationToken,
    ) -> impl futures::Stream<Item = Result<AgentEvent, KovaError>> + Send + 'a {
        self.run_stream_with(
            messages,
            RunOptions {
                cancel,
                ..Default::default()
            },
        )
    }

    /// The streaming sibling of [`run_with`](Self::run_with). Each inbox
    /// message is announced with [`AgentEvent::InputReceived`].
    pub fn run_stream_with<'a>(
        &'a self,
        messages: &'a [ConversationMessage],
        options: RunOptions,
    ) -> impl futures::Stream<Item = Result<AgentEvent, KovaError>> + Send + 'a {
        async_stream::try_stream! {
            let cancel = options.cancel.clone();
            let tool_defs = self.tool_registry.tool_definitions();
            let config = self.inference_config.clone();

            let mut working = self.seed_messages(messages);
            let new_start = working.len();
            let mut usage = UsageStats::default();
            let mut llm_calls: u64 = 0;
            let mut tool_rounds = 0;
            loop {
                if cancel.is_cancelled() {
                    Err(KovaError::Cancelled)?;
                }
                for message in options.take_input() {
                    working.push(message.clone());
                    yield AgentEvent::InputReceived { message };
                }
                self.check_context_budget(&working, &tool_defs)?;
                llm_calls += 1;

                let start = std::time::Instant::now();
                let stream_result = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => Err(KovaError::Cancelled),
                    r = self.open_stream_with_retry(&working, &tool_defs, &config) => r,
                };
                if stream_result.is_err()
                    && let Some(m) = &self.metrics
                {
                    m.record_llm_error();
                }
                let mut stream = stream_result?;

                let mut acc = StreamAccumulator::default();
                loop {
                    // Cancellation races the next stream event so a stop takes
                    // effect mid-response; it surfaces below as Cancelled.
                    let next = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => None,
                        n = stream.next() => n,
                    };
                    let Some(event_result) = next else {
                        if cancel.is_cancelled() {
                            Err(KovaError::Cancelled)?;
                        }
                        break;
                    };
                    match event_result {
                        Ok(event) => match &event {
                            StreamEvent::ContentDelta { text } => {
                                acc.text.push_str(text);
                                if !text.is_empty() {
                                    yield AgentEvent::TextDelta { text: text.clone() };
                                }
                            }
                            StreamEvent::ThinkingDelta { text } => {
                                if !text.is_empty() {
                                    yield AgentEvent::ThinkingDelta { text: text.clone() };
                                }
                            }
                            StreamEvent::ToolUseDelta {
                                id,
                                name,
                                input_delta,
                                provider_metadata,
                                index,
                            } => {
                                acc.merge_tool_use_delta(
                                    id,
                                    name.as_deref(),
                                    input_delta.as_deref(),
                                    provider_metadata,
                                    *index,
                                );
                            }
                            StreamEvent::StopEvent { stop_reason } => {
                                acc.stop_reason = stop_reason.clone();
                            }
                            StreamEvent::UsageEvent {
                                input_tokens,
                                output_tokens,
                                thinking_tokens,
                                cache_read_tokens,
                                cache_creation_tokens,
                            } => {
                                acc.input_tokens = Some(*input_tokens);
                                acc.output_tokens = Some(*output_tokens);
                                acc.thinking_tokens = *thinking_tokens;
                                acc.cache_read_tokens = *cache_read_tokens;
                                acc.cache_creation_tokens = *cache_creation_tokens;
                            }
                            StreamEvent::ThinkingBlock {
                                thinking,
                                signature,
                            } => {
                                acc.thinking_blocks.push(ContentBlock::Thinking {
                                    thinking: thinking.clone(),
                                    signature: signature.clone(),
                                });
                            }
                            StreamEvent::Error { message } => {
                                if let Some(m) = &self.metrics {
                                    m.record_llm_error();
                                }
                                Err(KovaError::Provider {
                                    message: message.clone(),
                                    status_code: None,
                                    class: ProviderErrorClass::Other,
                                })?;
                            }
                        },
                        Err(e) => {
                            if let Some(m) = &self.metrics {
                                m.record_llm_error();
                            }
                            Err(e)?;
                        }
                    }
                }
                if !acc.tool_calls.is_empty() {
                    acc.stop_reason = StopReason::ToolUse;
                }

                if let Some(m) = &self.metrics {
                    m.record_llm_request(
                        start.elapsed().as_secs_f64() * 1000.0,
                        acc.input_tokens.unwrap_or(0) as u64,
                        acc.output_tokens.unwrap_or(0) as u64,
                    );
                }
                let call_usage = UsageStats {
                    input_tokens: acc.input_tokens.unwrap_or(0),
                    output_tokens: acc.output_tokens.unwrap_or(0),
                    total_tokens: acc.input_tokens.unwrap_or(0)
                        + acc.output_tokens.unwrap_or(0),
                    thinking_tokens: acc.thinking_tokens,
                    cache_read_tokens: acc.cache_read_tokens,
                    cache_creation_tokens: acc.cache_creation_tokens,
                };
                Self::accumulate_usage(&mut usage, Some(&call_usage));

                match acc.stop_reason {
                    StopReason::ToolUse if tool_rounds == self.max_iterations => {
                        return Err(KovaError::MaxIterations(self.max_iterations))?;
                    }
                    StopReason::ToolUse => {
                        let content_blocks =
                            Self::build_tool_use_content(&acc.thinking_blocks, &acc.text, &acc.tool_calls);
                        working.push(ConversationMessage {
                            role: Role::Assistant,
                            content: content_blocks,
                        });

                        let tool_uses = Self::parse_streamed_tool_calls(acc.tool_calls);
                        let names: std::collections::HashMap<String, String> = tool_uses
                            .iter()
                            .map(|(id, name, _)| (id.clone(), name.clone()))
                            .collect();
                        for (id, name, input) in &tool_uses {
                            yield AgentEvent::ToolCallStarted {
                                id: id.clone(),
                                name: name.clone(),
                                input: input.clone(),
                            };
                        }
                        // Dropping the in-flight futures on cancel kills any
                        // spawned tool processes (`kill_on_drop`).
                        let tool_messages = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => None,
                            msgs = self.execute_tools(tool_uses) => Some(msgs),
                        };
                        let Some(tool_messages) = tool_messages else {
                            return Err(KovaError::Cancelled)?;
                        };
                        for msg in &tool_messages {
                            for block in &msg.content {
                                if let ContentBlock::ToolResult {
                                    tool_use_id,
                                    content,
                                    is_error,
                                    media,
                                } = block
                                {
                                    yield AgentEvent::ToolCallFinished {
                                        id: tool_use_id.clone(),
                                        name: names
                                            .get(tool_use_id)
                                            .cloned()
                                            .unwrap_or_default(),
                                        result: content.clone(),
                                        is_error: *is_error,
                                        media: media.clone(),
                                    };
                                }
                            }
                        }
                        working.extend(tool_messages);
                        tool_rounds += 1;
                    }
                    StopReason::EndTurn | StopReason::MaxTokens | StopReason::Unknown(_) => {
                        let Some(input) = options.wait_input().await else {
                            return Err(KovaError::Cancelled)?;
                        };
                        // An empty assistant message is invalid mid-conversation.
                        if input.is_empty() || !acc.text.is_empty() {
                            working.push(ConversationMessage {
                                role: Role::Assistant,
                                content: vec![ContentBlock::Text {
                                    text: acc.text.clone(),
                                }],
                            });
                        }
                        if !input.is_empty() {
                            for message in input {
                                working.push(message.clone());
                                yield AgentEvent::InputReceived { message };
                            }
                            tool_rounds = 0;
                            continue;
                        }
                        yield AgentEvent::TurnCompleted {
                            response: AgentResponse {
                                text: acc.text,
                                new_messages: working.split_off(new_start),
                                stop_reason: acc.stop_reason,
                                usage,
                                context_tokens: call_usage.prompt_tokens(),
                                llm_calls,
                                thinking: None,
                            },
                        };
                        return;
                    }
                }
            }
        }
    }

    // ── Non-streaming agentic loop ────────────────────────────────────

    // `max_iterations` bounds tool rounds, so a turn makes at most
    // `max_iterations + 1` provider calls per batch of input.
    async fn run_inner(
        &self,
        messages: &[ConversationMessage],
        config: InferenceConfig,
        options: RunOptions,
    ) -> Result<AgentResponse, KovaError> {
        let cancel = &options.cancel;
        let tool_defs = self.tool_registry.tool_definitions();

        // Working set: system prompt + caller history + everything this turn
        // produces. Messages past `new_start` become `new_messages`.
        let mut working = self.seed_messages(messages);
        let new_start = working.len();
        let mut usage = UsageStats::default();
        let mut llm_calls: u64 = 0;
        let mut tool_rounds = 0;

        loop {
            working.extend(options.take_input());
            self.check_context_budget(&working, &tool_defs)?;
            let response = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(KovaError::Cancelled),
                r = self.timed_chat_completion(&working, &tool_defs, &config) => r?,
            };
            Self::accumulate_usage(&mut usage, response.usage.as_ref());
            llm_calls += 1;

            match response.stop_reason {
                StopReason::ToolUse if tool_rounds == self.max_iterations => {
                    return Err(KovaError::MaxIterations(self.max_iterations));
                }
                StopReason::ToolUse => {
                    let tool_uses = Self::extract_tool_uses(&response.content);
                    working.push(ConversationMessage {
                        role: Role::Assistant,
                        content: response.content,
                    });
                    // Dropping the in-flight futures on cancel kills any
                    // spawned tool processes (`kill_on_drop`).
                    let tool_messages = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(KovaError::Cancelled),
                        msgs = self.execute_tools(tool_uses) => msgs,
                    };
                    working.extend(tool_messages);
                    tool_rounds += 1;
                }
                StopReason::EndTurn | StopReason::MaxTokens | StopReason::Unknown(_) => {
                    let Some(input) = options.wait_input().await else {
                        return Err(KovaError::Cancelled);
                    };
                    let text = Self::collect_text(&response.content);
                    if input.is_empty() || !text.is_empty() {
                        working.push(ConversationMessage {
                            role: Role::Assistant,
                            content: response.content,
                        });
                    }
                    if !input.is_empty() {
                        working.extend(input);
                        tool_rounds = 0;
                        continue;
                    }
                    let span = tracing::Span::current();
                    span.record("llm.stop_reason", response.stop_reason.as_str());
                    span.record("llm.iterations", llm_calls);
                    return Ok(AgentResponse {
                        text,
                        new_messages: working.split_off(new_start),
                        stop_reason: response.stop_reason,
                        usage,
                        context_tokens: response
                            .usage
                            .as_ref()
                            .map(UsageStats::prompt_tokens)
                            .unwrap_or(0),
                        llm_calls,
                        thinking: response.thinking,
                    });
                }
            }
        }
    }

    // ── Provider helpers ──────────────────────────────────────────────

    /// Call the provider, retrying transient failures per the configured
    /// [`RetryConfig`], and record latency/token/error metrics when a
    /// `MetricsCollector` is registered.
    async fn timed_chat_completion(
        &self,
        messages: &[ConversationMessage],
        tool_defs: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<ModelResponse, KovaError> {
        let mut attempt: u32 = 0;
        loop {
            let start = std::time::Instant::now();
            let result = self
                .provider
                .chat_completion(messages, tool_defs, config)
                .await;
            if let Some(metrics) = &self.metrics {
                match &result {
                    Ok(response) => {
                        let (input, output) = response
                            .usage
                            .as_ref()
                            .map(|u| (u.input_tokens as u64, u.output_tokens as u64))
                            .unwrap_or((0, 0));
                        metrics.record_llm_request(
                            start.elapsed().as_secs_f64() * 1000.0,
                            input,
                            output,
                        );
                    }
                    Err(_) => metrics.record_llm_error(),
                }
            }
            match result {
                Err(e) if e.is_retryable() && attempt < self.retry_config.max_retries => {
                    let delay = self.retry_config.backoff(attempt);
                    tracing::warn!(
                        error = %e,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        "Retrying provider call after transient failure"
                    );
                    tokio::time::sleep(delay).await;
                    attempt += 1;
                }
                other => return other,
            }
        }
    }

    /// Open a streaming response, retrying transient failures to *establish*
    /// the stream. Mid-stream failures are never retried.
    async fn open_stream_with_retry(
        &self,
        messages: &[ConversationMessage],
        tool_defs: &[ToolDefinition],
        config: &InferenceConfig,
    ) -> Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<StreamEvent, KovaError>> + Send>>,
        KovaError,
    > {
        let mut attempt: u32 = 0;
        loop {
            match self
                .provider
                .chat_completion_stream(messages, tool_defs, config)
                .await
            {
                Err(e) if e.is_retryable() && attempt < self.retry_config.max_retries => {
                    if let Some(m) = &self.metrics {
                        m.record_llm_error();
                    }
                    let delay = self.retry_config.backoff(attempt);
                    tracing::warn!(
                        error = %e,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        "Retrying provider stream after transient failure"
                    );
                    tokio::time::sleep(delay).await;
                    attempt += 1;
                }
                other => return other,
            }
        }
    }

    // ── Session helpers ───────────────────────────────────────────────

    /// Build the request prefix: system prompt (if set) followed by the
    /// caller-supplied conversation.
    fn seed_messages(&self, messages: &[ConversationMessage]) -> Vec<ConversationMessage> {
        let system = self.system_prompt.iter().map(|p| ConversationMessage {
            role: Role::System,
            content: vec![ContentBlock::Text { text: p.clone() }],
        });
        system.chain(messages.iter().cloned()).collect()
    }

    /// Enforce the configured context budget against the working prompt,
    /// using the offline heuristic (never a network call — this runs before
    /// every provider call in the loop).
    fn check_context_budget(
        &self,
        working: &[ConversationMessage],
        tool_defs: &[ToolDefinition],
    ) -> Result<(), KovaError> {
        if let Some(budget) = self.context_budget {
            let sent = self.provider.prepare_messages(working)?;
            let measured = crate::provider::heuristic_count_tokens(&sent, tool_defs);
            if measured > budget {
                return Err(KovaError::ContextBudgetExceeded { measured, budget });
            }
        }
        Ok(())
    }

    fn accumulate_usage(acc: &mut UsageStats, usage: Option<&UsageStats>) {
        if let Some(u) = usage {
            acc.input_tokens += u.input_tokens;
            acc.output_tokens += u.output_tokens;
            acc.total_tokens += u.total_tokens;
            // `None` from both sides stays `None` ("unknown"); any reported
            // value makes the running total `Some` and adds in.
            if acc.thinking_tokens.is_some() || u.thinking_tokens.is_some() {
                acc.thinking_tokens =
                    Some(acc.thinking_tokens.unwrap_or(0) + u.thinking_tokens.unwrap_or(0));
            }
            if acc.cache_read_tokens.is_some() || u.cache_read_tokens.is_some() {
                acc.cache_read_tokens =
                    Some(acc.cache_read_tokens.unwrap_or(0) + u.cache_read_tokens.unwrap_or(0));
            }
            if acc.cache_creation_tokens.is_some() || u.cache_creation_tokens.is_some() {
                acc.cache_creation_tokens = Some(
                    acc.cache_creation_tokens.unwrap_or(0) + u.cache_creation_tokens.unwrap_or(0),
                );
            }
        }
    }

    // ── Content helpers ───────────────────────────────────────────────

    fn extract_tool_uses(content: &[ContentBlock]) -> Vec<(String, String, serde_json::Value)> {
        content
            .iter()
            .filter_map(|block| {
                if let ContentBlock::ToolUse {
                    id, name, input, ..
                } = block
                {
                    Some((id.clone(), name.clone(), input.clone()))
                } else {
                    None
                }
            })
            .collect()
    }

    fn collect_text(content: &[ContentBlock]) -> String {
        content
            .iter()
            .filter_map(|block| {
                if let ContentBlock::Text { text } = block {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Parse a JSON string into a tool input `Value`, falling back to `{}` on failure.
    fn parse_tool_input(json_str: &str) -> serde_json::Value {
        serde_json::from_str(json_str)
            .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new()))
    }

    fn build_tool_use_content(
        thinking_blocks: &[ContentBlock],
        text: &str,
        tool_calls: &[StreamedToolCall],
    ) -> Vec<ContentBlock> {
        // Thinking blocks come first — Anthropic requires the signed thinking
        // block to precede the tool_use blocks it reasoned about.
        let mut blocks = thinking_blocks.to_vec();
        if !text.is_empty() {
            blocks.push(ContentBlock::Text {
                text: text.to_string(),
            });
        }
        for call in tool_calls {
            blocks.push(ContentBlock::ToolUse {
                id: call.id.clone(),
                name: call.name.clone(),
                input: Self::parse_tool_input(&call.input_json),
                provider_metadata: call.provider_metadata.clone(),
            });
        }
        blocks
    }

    fn parse_streamed_tool_calls(
        calls: Vec<StreamedToolCall>,
    ) -> Vec<(String, String, serde_json::Value)> {
        calls
            .into_iter()
            .map(|c| (c.id, c.name, Self::parse_tool_input(&c.input_json)))
            .collect()
    }

    // ── Tool execution ────────────────────────────────────────────────

    /// Execute the requested tools concurrently (bounded by
    /// `max_concurrent_tools`) and return their results as `Role::Tool`
    /// messages in the same order as `tool_uses`. Tool failures become
    /// error-flagged results for the LLM, never `Err`.
    async fn execute_tools(
        &self,
        tool_uses: Vec<(String, String, serde_json::Value)>,
    ) -> Vec<ConversationMessage> {
        let semaphore = Arc::new(Semaphore::new(self.max_concurrent_tools));
        let registry = self.tool_registry.clone();
        let approval_handler = self.approval_handler.clone();
        let lifecycle_hook = self.lifecycle_hook.clone();
        let approval_cache = Arc::clone(&self.approval_cache);
        let metrics_collector = self.metrics.clone();
        let media_limits = self.tool_media_limits;
        let failed = |content| ToolResult {
            content,
            is_error: true,
            media: vec![],
        };

        let futures: Vec<_> = tool_uses
            .into_iter()
            .map(|(tool_use_id, tool_name, input)| {
                let ctx = ToolContext::new(&tool_use_id);
                let sem = Arc::clone(&semaphore);
                let reg = registry.clone();
                let approval = approval_handler.clone();
                let hook = lifecycle_hook.clone();
                let cache = Arc::clone(&approval_cache);
                let metrics = metrics_collector.clone();
                let span = tracing::info_span!(
                    "tool.execute",
                    tool.name = %tool_name,
                    otel.status_code = tracing::field::Empty,
                );
                async move {
                    // The semaphore lives for the duration of this call and is
                    // never closed; if acquisition fails anyway, surface an
                    // error result to the LLM instead of panicking.
                    let permit = sem.acquire().await;
                    if permit.is_err() {
                        tracing::Span::current().record("otel.status_code", "ERROR");
                        return (
                            tool_use_id,
                            failed(format!("Tool execution unavailable: {}", tool_name)),
                        );
                    }
                    let start = std::time::Instant::now();

                    let result = match reg.get(&tool_name) {
                        None => {
                            tracing::Span::current().record("otel.status_code", "ERROR");
                            tracing::warn!(tool.name = %tool_name, "Tool not found");
                            failed(format!("Tool not found: {}", tool_name))
                        }
                        Some(tool) => {
                            // None = approved; Some(reason) = denied with the
                            // message to surface to the model.
                            let denial: Option<String> = if let Some(handler) = &approval {
                                let cached = cache
                                    .read()
                                    .ok()
                                    .and_then(|c| c.get(&tool_name).copied());
                                match cached {
                                    Some(true) => None,
                                    Some(false) => {
                                        Some(format!("Tool execution denied: {}", tool_name))
                                    }
                                    None => match handler.approve(&tool_name, &input).await {
                                        ApprovalDecision::Approved => None,
                                        ApprovalDecision::ApprovedForSession => {
                                            if let Ok(mut c) = cache.write() {
                                                c.insert(tool_name.clone(), true);
                                            }
                                            None
                                        }
                                        ApprovalDecision::Denied => {
                                            Some(format!("Tool execution denied: {}", tool_name))
                                        }
                                        ApprovalDecision::DeniedWithReason(reason) => Some(
                                            format!(
                                                "Tool execution denied: {}. Reason: {}",
                                                tool_name, reason
                                            ),
                                        ),
                                        ApprovalDecision::DeniedAlways => {
                                            if let Ok(mut c) = cache.write() {
                                                c.insert(tool_name.clone(), false);
                                            }
                                            Some(format!("Tool execution denied: {}", tool_name))
                                        }
                                    },
                                }
                            } else {
                                None
                            };

                            if let Some(denial_msg) = denial {
                                tracing::Span::current().record("otel.status_code", "ERROR");
                                tracing::info!(tool.name = %tool_name, "Tool execution denied");
                                failed(denial_msg)
                            } else {
                                if let Some(ref h) = hook {
                                    h.on_tool_start(&tool_name, &input).await;
                                }
                                let mut result = match tool.call(&ctx, input).await {
                                    Ok(result) => result,
                                    Err(err) => {
                                        tracing::Span::current().record("otel.status_code", "ERROR");
                                        tracing::warn!(tool.name = %tool_name, error = %err, "Tool execution failed");
                                        failed(err.to_string())
                                    }
                                };
                                media_limits.apply(&mut result);
                                if let Some(ref h) = hook {
                                    h.on_tool_end(&tool_name, &result.content, result.is_error)
                                        .await;
                                }
                                result
                            }
                        }
                    };

                    let is_error = result.is_error;
                    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                    if let Some(m) = &metrics {
                        m.record_tool_invocation(duration_ms, !is_error);
                    }
                    let duration_ms = duration_ms as u64;
                    tracing::info!(tool.name = %tool_name, duration_ms, success = !is_error, "Tool execution complete");
                    (tool_use_id, result)
                }
                .instrument(span)
            })
            .collect();

        let results = join_all(futures).await;

        results
            .into_iter()
            .map(|(tool_use_id, result)| ConversationMessage {
                role: Role::Tool,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id,
                    content: result.content,
                    is_error: result.is_error,
                    media: result.media,
                }],
            })
            .collect()
    }

    // ── Streaming helpers ─────────────────────────────────────────────
}

// ── Private streaming types ───────────────────────────────────────────

/// A single tool call accumulated from streaming deltas.
struct StreamedToolCall {
    index: Option<u32>,
    id: String,
    name: String,
    input_json: String,
    provider_metadata: Option<serde_json::Value>,
}

/// State accumulated while consuming a streaming response.
struct StreamAccumulator {
    text: String,
    tool_calls: Vec<StreamedToolCall>,
    /// Complete reasoning blocks (with provider signatures) to round-trip
    /// verbatim in the assistant message when the turn continues with tools.
    thinking_blocks: Vec<ContentBlock>,
    stop_reason: StopReason,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    thinking_tokens: Option<u32>,
    cache_read_tokens: Option<u32>,
    cache_creation_tokens: Option<u32>,
}

impl Default for StreamAccumulator {
    fn default() -> Self {
        Self {
            text: String::new(),
            tool_calls: Vec::new(),
            thinking_blocks: Vec::new(),
            stop_reason: StopReason::EndTurn,
            input_tokens: None,
            output_tokens: None,
            thinking_tokens: None,
            cache_read_tokens: None,
            cache_creation_tokens: None,
        }
    }
}

impl StreamAccumulator {
    /// Merge a `ToolUseDelta` into the accumulated tool calls.
    ///
    /// Correlation, in priority order:
    /// 1. provider `index` (OpenAI / Bedrock) — deltas for one call share it
    /// 2. `id` — for providers that repeat the id on every delta
    /// 3. fall back to the most recent call (continuation deltas with no key)
    fn merge_tool_use_delta(
        &mut self,
        id: &str,
        name: Option<&str>,
        input_delta: Option<&str>,
        provider_metadata: &Option<serde_json::Value>,
        index: Option<u32>,
    ) {
        let position = match index {
            Some(idx) => self.tool_calls.iter().position(|c| c.index == Some(idx)),
            None if !id.is_empty() => self.tool_calls.iter().position(|c| c.id == id),
            None if self.tool_calls.is_empty() => None,
            None => Some(self.tool_calls.len() - 1),
        };

        match position {
            Some(pos) => {
                let call = &mut self.tool_calls[pos];
                if call.id.is_empty() && !id.is_empty() {
                    call.id = id.to_string();
                }
                if call.name.is_empty()
                    && let Some(n) = name
                {
                    call.name = n.to_string();
                }
                if let Some(delta) = input_delta {
                    call.input_json.push_str(delta);
                }
                if call.provider_metadata.is_none() {
                    call.provider_metadata = provider_metadata.clone();
                }
            }
            None => {
                self.tool_calls.push(StreamedToolCall {
                    index,
                    id: id.to_string(),
                    name: name.unwrap_or_default().to_string(),
                    input_json: input_delta.unwrap_or_default().to_string(),
                    provider_metadata: provider_metadata.clone(),
                });
            }
        }
    }
}

#[cfg(test)]
mod accumulator_tests {
    use super::*;

    fn merge(
        acc: &mut StreamAccumulator,
        id: &str,
        name: Option<&str>,
        delta: Option<&str>,
        index: Option<u32>,
    ) {
        acc.merge_tool_use_delta(id, name, delta, &None, index);
    }

    #[test]
    fn openai_style_indexed_deltas_accumulate_per_call() {
        let mut acc = StreamAccumulator::default();
        merge(&mut acc, "call_a", Some("search"), None, Some(0));
        merge(&mut acc, "call_b", Some("fetch"), None, Some(1));
        // Interleaved continuation deltas carry only the index.
        merge(&mut acc, "", None, Some("{\"q\":"), Some(0));
        merge(&mut acc, "", None, Some("{\"url\":"), Some(1));
        merge(&mut acc, "", None, Some("\"cats\"}"), Some(0));
        merge(&mut acc, "", None, Some("\"x\"}"), Some(1));

        assert_eq!(acc.tool_calls.len(), 2);
        assert_eq!(acc.tool_calls[0].id, "call_a");
        assert_eq!(acc.tool_calls[0].input_json, "{\"q\":\"cats\"}");
        assert_eq!(acc.tool_calls[1].id, "call_b");
        assert_eq!(acc.tool_calls[1].input_json, "{\"url\":\"x\"}");
    }

    #[test]
    fn repeated_id_without_index_merges_instead_of_duplicating() {
        let mut acc = StreamAccumulator::default();
        merge(&mut acc, "call_a", Some("search"), Some("{\"q\":"), None);
        merge(&mut acc, "call_a", None, Some("\"cats\"}"), None);

        assert_eq!(acc.tool_calls.len(), 1);
        assert_eq!(acc.tool_calls[0].input_json, "{\"q\":\"cats\"}");
        assert_eq!(acc.tool_calls[0].name, "search");
    }

    #[test]
    fn empty_id_without_index_continues_most_recent_call() {
        let mut acc = StreamAccumulator::default();
        merge(&mut acc, "call_a", Some("search"), None, None);
        merge(&mut acc, "", None, Some("{}"), None);

        assert_eq!(acc.tool_calls.len(), 1);
        assert_eq!(acc.tool_calls[0].input_json, "{}");
    }

    #[test]
    fn distinct_ids_without_index_create_separate_calls() {
        let mut acc = StreamAccumulator::default();
        merge(&mut acc, "call_a", Some("search"), Some("{}"), None);
        merge(&mut acc, "call_b", Some("fetch"), Some("{}"), None);

        assert_eq!(acc.tool_calls.len(), 2);
    }

    #[test]
    fn late_id_and_name_fill_in_indexed_call() {
        let mut acc = StreamAccumulator::default();
        merge(&mut acc, "", None, Some("{"), Some(0));
        merge(&mut acc, "call_a", Some("search"), Some("}"), Some(0));

        assert_eq!(acc.tool_calls.len(), 1);
        assert_eq!(acc.tool_calls[0].id, "call_a");
        assert_eq!(acc.tool_calls[0].name, "search");
        assert_eq!(acc.tool_calls[0].input_json, "{}");
    }
}
