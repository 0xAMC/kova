//! Mid-turn input (`Inbox`), tool call context and context size, held to the
//! same behaviour on the streaming and non-streaming loops.

mod mock;

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::{Stream, StreamExt, stream};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use kova_sdk::agent::{Agent, AgentBuilder, AgentEvent, AgentResponse, Inbox, RunOptions};
use kova_sdk::error::KovaError;
use kova_sdk::models::*;
use kova_sdk::provider::LlmProvider;
use kova_sdk::tool::{Tool, ToolContext};

use mock::provider::{make_text_response, make_tool_call_response};
use mock::tool::MockTool;

// ── Fixtures ───────────────────────────────────────────────────────

/// Serves one script over both provider entry points and keeps the requests.
struct Scripted {
    responses: Mutex<VecDeque<ModelResponse>>,
    requests: Mutex<Vec<Vec<ConversationMessage>>>,
}

impl Scripted {
    fn new(responses: Vec<ModelResponse>) -> Arc<Self> {
        Arc::new(Self {
            responses: Mutex::new(responses.into()),
            requests: Mutex::default(),
        })
    }

    fn next(&self, messages: &[ConversationMessage]) -> ModelResponse {
        self.requests.lock().unwrap().push(messages.to_vec());
        let mut responses = self.responses.lock().unwrap();
        responses.pop_front().expect("script exhausted")
    }

    fn request(&self, n: usize) -> Vec<ConversationMessage> {
        self.requests.lock().unwrap()[n].clone()
    }
}

#[async_trait]
impl LlmProvider for Scripted {
    async fn chat_completion(
        &self,
        messages: &[ConversationMessage],
        _tools: &[ToolDefinition],
        _config: &InferenceConfig,
    ) -> Result<ModelResponse, KovaError> {
        Ok(self.next(messages))
    }

    async fn chat_completion_stream(
        &self,
        messages: &[ConversationMessage],
        _tools: &[ToolDefinition],
        _config: &InferenceConfig,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamEvent, KovaError>> + Send>>, KovaError> {
        let response = self.next(messages);
        let mut events = Vec::new();
        for block in response.content {
            events.push(match block {
                ContentBlock::Text { text } => StreamEvent::ContentDelta { text },
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => StreamEvent::ToolUseDelta {
                    id,
                    name: Some(name),
                    input_delta: Some(input.to_string()),
                    provider_metadata: None,
                    index: None,
                },
                other => panic!("unscripted block {other:?}"),
            });
        }
        if let Some(u) = response.usage {
            events.push(StreamEvent::UsageEvent {
                input_tokens: u.input_tokens,
                output_tokens: u.output_tokens,
                thinking_tokens: u.thinking_tokens,
                cache_read_tokens: u.cache_read_tokens,
                cache_creation_tokens: u.cache_creation_tokens,
            });
        }
        events.push(StreamEvent::StopEvent {
            stop_reason: response.stop_reason,
        });
        Ok(Box::pin(stream::iter(events.into_iter().map(Ok))))
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>, KovaError> {
        Ok(vec![])
    }
}

/// `queued` is handed over by `take`; `at_end` one batch per `wait`.
#[derive(Default)]
struct TestInbox {
    queued: Mutex<Vec<ConversationMessage>>,
    at_end: Mutex<VecDeque<Vec<ConversationMessage>>>,
}

#[async_trait]
impl Inbox for TestInbox {
    fn take(&self) -> Vec<ConversationMessage> {
        std::mem::take(&mut self.queued.lock().unwrap())
    }

    async fn wait(&self) -> Vec<ConversationMessage> {
        self.at_end.lock().unwrap().pop_front().unwrap_or_default()
    }
}

/// Puts a message in the inbox when called, so it lands mid-turn.
struct Mailer(Arc<TestInbox>);

#[async_trait]
impl Tool for Mailer {
    fn name(&self) -> &str {
        "mailer"
    }
    fn description(&self) -> &str {
        "queues a message"
    }
    fn parameters_schema(&self) -> Value {
        json!({"type": "object"})
    }
    async fn execute(&self, _args: Value) -> Result<ToolResult, KovaError> {
        self.0.queued.lock().unwrap().push(user("mid-turn"));
        Ok(ToolResult {
            content: "queued".into(),
            is_error: false,
            media: vec![],
        })
    }
}

fn user(text: &str) -> ConversationMessage {
    ConversationMessage {
        role: Role::User,
        content: vec![ContentBlock::Text { text: text.into() }],
    }
}

fn call(id: &str, tool: &str) -> ModelResponse {
    make_tool_call_response(vec![(id.into(), tool.into(), json!({}))])
}

fn roles(messages: &[ConversationMessage]) -> Vec<Role> {
    messages.iter().map(|m| m.role.clone()).collect()
}

#[derive(Debug, Clone, Copy)]
enum Loop {
    Blocking,
    Streaming,
}

const BOTH: [Loop; 2] = [Loop::Blocking, Loop::Streaming];

/// Run one turn, also returning the announced inbox messages (streaming only).
async fn run(
    which: Loop,
    agent: &Agent,
    options: RunOptions,
) -> Result<(AgentResponse, Vec<ConversationMessage>), KovaError> {
    let history = [user("go")];
    if let Loop::Blocking = which {
        return Ok((agent.run_with(&history, options).await?, Vec::new()));
    }
    let events = agent.run_stream_with(&history, options);
    futures::pin_mut!(events);
    let mut announced = Vec::new();
    while let Some(event) = events.next().await {
        match event? {
            AgentEvent::InputReceived { message } => announced.push(message),
            AgentEvent::TurnCompleted { response } => return Ok((response, announced)),
            _ => {}
        }
    }
    panic!("stream ended without completing");
}

fn with_inbox(inbox: Arc<TestInbox>) -> RunOptions {
    RunOptions {
        inbox: Some(inbox),
        ..Default::default()
    }
}

// ── Inbox ──────────────────────────────────────────────────────────

#[tokio::test]
async fn queued_input_joins_before_the_next_call() {
    for which in BOTH {
        let provider = Scripted::new(vec![call("c1", "mailer"), make_text_response("done")]);
        let inbox = Arc::new(TestInbox::default());
        let agent = AgentBuilder::new()
            .provider(provider.clone())
            .tool(Arc::new(Mailer(inbox.clone())))
            .build()
            .unwrap();

        let (response, announced) = run(which, &agent, with_inbox(inbox)).await.unwrap();

        // After the tool result, never between a call and its result.
        let expected = [Role::User, Role::Assistant, Role::Tool, Role::User];
        assert_eq!(roles(&provider.request(1)), expected, "{which:?}");
        assert!(response.new_messages.contains(&user("mid-turn")));
        if let Loop::Streaming = which {
            assert_eq!(announced, [user("mid-turn")]);
        }
    }
}

#[tokio::test]
async fn input_at_turn_end_continues_the_turn() {
    for which in BOTH {
        let provider = Scripted::new(vec![
            make_text_response("waiting"),
            make_text_response("all in"),
        ]);
        let inbox = Arc::new(TestInbox::default());
        inbox.at_end.lock().unwrap().push_back(vec![user("report")]);
        let agent = AgentBuilder::new()
            .provider(provider.clone())
            .build()
            .unwrap();

        let (response, announced) = run(which, &agent, with_inbox(inbox)).await.unwrap();

        assert_eq!(response.text, "all in", "{which:?}");
        assert_eq!(response.llm_calls, 2);
        assert_eq!(
            roles(&response.new_messages),
            [Role::Assistant, Role::User, Role::Assistant]
        );
        if let Loop::Streaming = which {
            assert_eq!(announced, [user("report")]);
        }
    }
}

#[tokio::test]
async fn a_silent_turn_end_leaves_no_empty_message_behind() {
    for which in BOTH {
        let provider = Scripted::new(vec![make_text_response(""), make_text_response("ok")]);
        let inbox = Arc::new(TestInbox::default());
        inbox.at_end.lock().unwrap().push_back(vec![user("report")]);
        let agent = AgentBuilder::new().provider(provider).build().unwrap();

        let (response, _) = run(which, &agent, with_inbox(inbox)).await.unwrap();
        assert_eq!(
            roles(&response.new_messages),
            [Role::User, Role::Assistant],
            "{which:?}"
        );
    }
}

#[tokio::test]
async fn input_at_turn_end_restores_the_round_budget() {
    for which in BOTH {
        let script = || {
            vec![
                call("c1", "noop"),
                make_text_response("first"),
                call("c2", "noop"),
                make_text_response("second"),
            ]
        };
        let build = || {
            AgentBuilder::new()
                .provider(Scripted::new(script()))
                .tool(Arc::new(MockTool::new("noop", "ok")))
                .max_iterations(1)
                .build()
                .unwrap()
        };
        let inbox = Arc::new(TestInbox::default());
        inbox.at_end.lock().unwrap().push_back(vec![user("more")]);
        let (response, _) = run(which, &build(), with_inbox(inbox)).await.unwrap();
        assert_eq!(response.text, "second", "{which:?}");
    }
}

#[tokio::test]
async fn cancel_interrupts_the_wait_for_input() {
    struct Never(Arc<Notify>);
    #[async_trait]
    impl Inbox for Never {
        fn take(&self) -> Vec<ConversationMessage> {
            Vec::new()
        }
        async fn wait(&self) -> Vec<ConversationMessage> {
            self.0.notify_one();
            std::future::pending().await
        }
    }

    for which in BOTH {
        let agent = AgentBuilder::new()
            .provider(Scripted::new(vec![make_text_response("waiting")]))
            .build()
            .unwrap();
        let waiting = Arc::new(Notify::new());
        let cancel = CancellationToken::new();
        let options = RunOptions {
            cancel: cancel.clone(),
            inbox: Some(Arc::new(Never(waiting.clone()))),
        };
        let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(run(which, &agent, options), async {
                waiting.notified().await;
                cancel.cancel();
            })
        })
        .await
        .expect("must abort promptly");
        assert!(matches!(result, Err(KovaError::Cancelled)), "{which:?}");
    }
}

// ── Round limit ────────────────────────────────────────────────────

#[tokio::test]
async fn the_last_allowed_round_can_still_be_answered() {
    for which in BOTH {
        let tool = Arc::new(MockTool::new("noop", "ok"));
        let build = |script| {
            AgentBuilder::new()
                .provider(Scripted::new(script))
                .tool(tool.clone())
                .max_iterations(1)
                .build()
                .unwrap()
        };

        let agent = build(vec![call("c1", "noop"), make_text_response("done")]);
        let (response, _) = run(which, &agent, RunOptions::default()).await.unwrap();
        assert_eq!(response.text, "done", "{which:?}");

        // A round over the limit is refused, not run and thrown away.
        let before = tool.call_count();
        let agent = build(vec![call("c1", "noop"), call("c2", "noop")]);
        let result = run(which, &agent, RunOptions::default()).await;
        assert!(matches!(result, Err(KovaError::MaxIterations(1))));
        assert_eq!(tool.call_count() - before, 1, "{which:?}");
    }
}

// ── Tool context ───────────────────────────────────────────────────

#[tokio::test]
async fn a_tool_learns_its_call_id() {
    struct WhoAmI;
    #[async_trait]
    impl Tool for WhoAmI {
        fn name(&self) -> &str {
            "whoami"
        }
        fn description(&self) -> &str {
            "echoes its call id"
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }
        async fn execute(&self, _args: Value) -> Result<ToolResult, KovaError> {
            unreachable!("the loop goes through call()")
        }
        async fn call(&self, ctx: &ToolContext, _args: Value) -> Result<ToolResult, KovaError> {
            Ok(ToolResult {
                content: ctx.call_id.clone(),
                is_error: false,
                media: vec![],
            })
        }
    }

    for which in BOTH {
        let provider = Scripted::new(vec![call("call-7", "whoami"), make_text_response("ok")]);
        let agent = AgentBuilder::new()
            .provider(provider)
            .tool(Arc::new(WhoAmI))
            .build()
            .unwrap();
        let (response, _) = run(which, &agent, RunOptions::default()).await.unwrap();
        assert!(
            response.new_messages.iter().any(|m| matches!(
                &m.content[0],
                ContentBlock::ToolResult { content, .. } if content == "call-7"
            )),
            "{which:?}"
        );
    }
}

// ── Context size ───────────────────────────────────────────────────

#[tokio::test]
async fn context_tokens_is_the_last_prompt_including_cache() {
    let usage = |input, read, creation| {
        Some(UsageStats {
            input_tokens: input,
            output_tokens: 1,
            total_tokens: input + 1,
            thinking_tokens: None,
            cache_read_tokens: read,
            cache_creation_tokens: creation,
        })
    };
    for which in BOTH {
        let mut first = call("c1", "noop");
        first.usage = usage(1_000, None, None);
        let mut last = make_text_response("ok");
        last.usage = usage(10, Some(900), Some(200));
        let agent = AgentBuilder::new()
            .provider(Scripted::new(vec![first, last]))
            .tool(Arc::new(MockTool::new("noop", "ok")))
            .build()
            .unwrap();

        let (response, _) = run(which, &agent, RunOptions::default()).await.unwrap();
        assert_eq!(response.context_tokens, 1_110, "{which:?}");
        assert_eq!(response.usage.input_tokens, 1_010);
    }
}
