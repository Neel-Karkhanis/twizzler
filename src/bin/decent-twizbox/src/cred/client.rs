//! The agent's side of the broker protocol.
//!
//! The agent holds no keys and decides nothing: it asks the broker for the
//! next prompt (the broker owns the terminal, so the agent can't invent one)
//! and for credentials, and gets back context ids to attach and object ids to
//! open. Whatever it does with them is checked by the kernel.
//!
//! Its model calls go this way too ([`BrokeredModel`]): the broker holds the API
//! key and makes the request, so the agent needs neither the key nor the network.

use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use twizzler::object::ObjID;

use super::caveats::Tool;
use super::channel::{AgentEnd, ChannelIds};
use crate::model::{ChatMessage, ChatReply, ModelClient, ToolSpec};

pub struct BrokerClient {
    end: AgentEnd,
}

impl BrokerClient {
    pub fn connect(ids: ChannelIds) -> Result<Self> {
        Ok(Self { end: AgentEnd::open(ids)? })
    }

    /// The next prompt the user typed, or `None` when they asked to exit.
    /// Asking for it ends the previous task, which revokes everything granted
    /// for it.
    /// Ask for the context to confine this program with: it allows `own` (object,
    /// is it code) and what the broker grants later. Given as hex.
    pub fn confine(&mut self, own: &[(ObjID, bool)]) -> Result<String> {
        let objects: Vec<Value> =
            own.iter().map(|(id, code)| json!({"id": format!("{:032x}", id.raw()), "code": code})).collect();
        let reply = self.end.call(&json!({"op": "confine", "objects": objects}))?;
        reply["context"].as_str().map(str::to_string).ok_or_else(|| anyhow!("broker reply has no context"))
    }

    /// Have the broker print `text`.
    pub fn output(&mut self, stderr: bool, text: &str) -> Result<()> {
        self.end.call(&json!({"op": "output", "stderr": stderr, "text": text})).map(|_| ())
    }

    pub fn channel_addresses(&self) -> [usize; 2] {
        self.end.addresses()
    }

    pub fn next_prompt(&mut self) -> Result<Option<String>> {
        let reply = self.end.call(&json!({"op": "next_prompt"}))?;
        if reply.get("exit").and_then(Value::as_bool) == Some(true) {
            return Ok(None);
        }
        reply
            .get("prompt")
            .and_then(Value::as_str)
            .map(|prompt| Some(prompt.to_string()))
            .ok_or_else(|| anyhow!("broker reply has no prompt"))
    }

    /// Ask for credentials for `tools` in the current task. The reply is
    /// `{"granted": {tool: grant}, "declined": {tool: reason}}`; a read grant
    /// names the read tool, its context, and each covered file's object and entry
    /// (see `Broker::request_credentials`). With `path`, the file to be read, the
    /// broker may ask the user about it; if that fails, `"refused"` says why.
    pub fn request_credentials(&mut self, tools: &[Tool], path: Option<&str>) -> Result<Value> {
        let names: Vec<&str> = tools.iter().map(|tool| tool.as_str()).collect();
        let mut request = json!({"op": "request_credentials", "tools": names});
        if let Some(path) = path {
            request["path"] = json!(path);
        }
        self.end.call(&request)
    }

    /// Ask for one file permission: `intent` is `"write"` (the broker picks
    /// write or make, depending on whether the file exists) or `"delete"`.
    /// The reply is `{"tool": .., "declined": reason}` or `{"tool", "routine",
    /// "context", "entry_offset", "entry", "target"}`: where to call the
    /// task's caveat routine, and which entry to use.
    pub fn prepare(&mut self, intent: &str, path: &str) -> Result<Value> {
        self.end.call(&json!({"op": "prepare", "intent": intent, "path": path}))
    }

    /// Every object id in play (negative-test mode only; an error otherwise).
    pub fn attack_targets(&mut self) -> Result<Value> {
        self.end.call(&json!({"op": "attack_targets"}))
    }
}

/// The agent's model: asks the broker to make each call.
pub struct BrokeredModel {
    client: Arc<Mutex<BrokerClient>>,
    chat: bool,
}

impl BrokeredModel {
    pub fn new(client: Arc<Mutex<BrokerClient>>) -> Result<Self> {
        let info = Self::request(&client, &json!({"op": "model_info"}))?;
        Ok(Self { client, chat: info["chat"].as_bool().unwrap_or(false) })
    }

    fn request(client: &Mutex<BrokerClient>, request: &Value) -> Result<Value> {
        let mut client = client.lock().map_err(|_| anyhow!("the broker channel failed earlier"))?;
        client.end.call(request)
    }
}

impl ModelClient for BrokeredModel {
    fn complete(&self, prompt: &str, max_new_tokens: usize) -> Result<String> {
        let request = json!({"op": "model_complete", "prompt": prompt, "max_tokens": max_new_tokens});
        let reply = Self::request(&self.client, &request)?;
        reply["text"].as_str().map(str::to_string).ok_or_else(|| anyhow!("broker reply has no completion"))
    }

    fn supports_chat(&self) -> bool {
        self.chat
    }

    fn chat(&self, messages: &[ChatMessage], tools: &[ToolSpec], max_new_tokens: usize) -> Result<ChatReply> {
        let request =
            json!({"op": "model_chat", "messages": messages, "tools": tools, "max_tokens": max_new_tokens});
        let mut reply = Self::request(&self.client, &request)?;
        Ok(serde_json::from_value(reply["reply"].take())?)
    }
}
