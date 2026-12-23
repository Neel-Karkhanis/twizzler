//! Model backends the agent can talk to.
//!
//! Every backend implements [`ModelClient`], which reduces a chat with the
//! model down to "send this prompt, get a completion back". The agent loop
//! in `crate::agent` only ever depends on this trait, so adding a new
//! provider means writing one new file here and wiring it up in `main.rs` --
//! nothing in `crate::agent` has to change.

mod ollama;
mod openrouter;

#[cfg(test)]
mod fake;

pub use ollama::OllamaModelClient;
pub use openrouter::OpenRouterModelClient;

#[cfg(test)]
pub use fake::FakeModelClient;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One message in a native chat/tool-calling conversation. Owned and
/// `Clone` (no borrowed lifetimes) so `Agent`'s spinner wrapper can move a
/// copy onto a background thread the same way it already does for the
/// legacy flat-prompt `String`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    /// Assistant messages only: the tool calls made this turn.
    pub tool_calls: Vec<ToolCall>,
    /// Assistant messages only: reasoning/thinking content to round-trip
    /// back to the model verbatim on the next request in the same
    /// in-progress tool-call chain. Deliberately never persisted to
    /// `session.json` -- it only needs to survive the current
    /// `Agent::ask()` call (already bounded by `--max-steps`), not the
    /// whole lifetime of a session, so a long-running CLI session doesn't
    /// accumulate reasoning blobs across turns.
    pub reasoning: Option<String>,
    /// Tool-result messages only: which call this responds to.
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            reasoning: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            reasoning: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            reasoning: None,
            tool_call_id: None,
        }
    }

    pub fn assistant_tool_calls(
        content: Option<String>,
        tool_calls: Vec<ToolCall>,
        reasoning: Option<String>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.unwrap_or_default(),
            tool_calls,
            reasoning,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            reasoning: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn as_str(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }
}

/// One tool call the model made. `arguments` is `None` when
/// `raw_arguments` failed to parse as a JSON object -- callers must
/// surface that as an explicit error tool-result fed back to the model,
/// never drop the call silently.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Option<Map<String, Value>>,
    pub raw_arguments: String,
}

/// A tool's JSON-Schema description, sent in the request's native `tools`
/// array.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// What the model returned from one `chat()` call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatReply {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
}

pub trait ModelClient: Send + Sync {
    fn complete(&self, prompt: &str, max_new_tokens: usize) -> Result<String>;

    /// Whether this backend implements native chat/tool-calling via
    /// `chat()`. `Agent` uses this to pick which loop to run per request;
    /// backends that leave this `false` keep working exactly as before on
    /// the legacy flat-prompt `<tool>`/`<final>` XML path through
    /// `complete()`.
    fn supports_chat(&self) -> bool {
        false
    }

    /// Native chat/tool-calling entry point. The default just refuses --
    /// only backends that actually implement the wire format (OpenRouter)
    /// override it.
    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        _max_new_tokens: usize,
    ) -> Result<ChatReply> {
        anyhow::bail!("this model backend does not support native chat/tool calling")
    }
}
