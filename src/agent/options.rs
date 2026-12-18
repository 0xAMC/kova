use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::models::ConversationMessage;

/// Messages that reach an agent while its turn is already running.
///
/// The loop drains the inbox before every provider call, and consults it once
/// more when the model ends its turn.
#[async_trait]
pub trait Inbox: Send + Sync {
    /// Messages to append before the next provider call. Must not block.
    fn take(&self) -> Vec<ConversationMessage>;

    /// The model ended its turn. Resolve with messages to carry on with a
    /// fresh `max_iterations` budget, or with none to finish.
    async fn wait(&self) -> Vec<ConversationMessage>;
}

/// Per-run options for [`Agent::run_with`](super::Agent::run_with) and
/// [`Agent::run_stream_with`](super::Agent::run_stream_with).
#[derive(Clone, Default)]
pub struct RunOptions {
    /// Aborts the turn with `KovaError::Cancelled` when fired.
    pub cancel: CancellationToken,
    /// Source of messages that arrive mid-turn.
    pub inbox: Option<Arc<dyn Inbox>>,
}

impl RunOptions {
    pub(super) fn take_input(&self) -> Vec<ConversationMessage> {
        self.inbox.as_ref().map(|i| i.take()).unwrap_or_default()
    }

    /// `None` when cancelled while waiting.
    pub(super) async fn wait_input(&self) -> Option<Vec<ConversationMessage>> {
        let Some(inbox) = &self.inbox else {
            return Some(Vec::new());
        };
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => None,
            input = inbox.wait() => Some(input),
        }
    }
}
