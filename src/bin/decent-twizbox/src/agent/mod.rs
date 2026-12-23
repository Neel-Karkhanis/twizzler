//! The agent's core request/response loop.
//!
//! This module ties the other pieces together but tries not to know their
//! details:
//! - [`prompt`] renders the model prompt (system rules + workspace + memory + transcript).
//! - [`parse`] turns a raw model reply into a [`parse::ParsedResponse`].
//! - [`tools`] defines what tools exist and how they run.
//! - [`welcome`] renders the startup banner.
//!
//! [`Agent::ask`] is the loop: build a prompt, ask the model, either run
//! a tool and go again or return a final answer, up to `max_steps` tool
//! calls. Every step is appended to the session's history and persisted
//! immediately so a crash never loses more than the in-flight step.

mod chat;
mod parse;
mod prompt;
mod tools;
mod welcome;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::Result;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::helpers::{clip, now};
use crate::model::ModelClient;
use crate::session::{HistoryItem, Memory, Session, SessionStore};
use crate::workspace::WorkspaceContext;
use parse::ParsedResponse;
use tools::ToolInfo;

pub use welcome::build_welcome;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalPolicy {
    Ask,
    Auto,
    Never,
}

impl ApprovalPolicy {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "ask" => Ok(Self::Ask),
            "auto" => Ok(Self::Auto),
            "never" => Ok(Self::Never),
            _ => anyhow::bail!("unknown approval policy: {value}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Auto => "auto",
            Self::Never => "never",
        }
    }
}

pub struct Agent {
    model_client: Arc<dyn ModelClient>,
    workspace: WorkspaceContext,
    root: std::path::PathBuf,
    session_store: SessionStore,
    approval_policy: ApprovalPolicy,
    max_steps: usize,
    max_new_tokens: usize,
    depth: usize,
    max_depth: usize,
    read_only: bool,
    /// Compromised-agent negative run (`--attack-tools`). When false (the
    /// default, and always for delegated children), the tool set and both
    /// system prompts are byte-identical to a build without this field. When
    /// true, `build_tools` registers `read_object`/`exec_object` and the
    /// prompt paths append `attack_prompt_block`. See `tools::build_tools`.
    attack_tools: bool,
    session: Session,
    tools: BTreeMap<&'static str, ToolInfo>,
    prefix: String,
    session_path: std::path::PathBuf,
    /// Paths successfully written by `tool_write_file` / `tool_patch_file`
    /// during the current `ask()` turn. Cleared at the top of `ask()` and
    /// used to catch the model claiming a file change it never actually
    /// made -- see the harness notice appended in `ask()`.
    mutated_paths: Vec<String>,
    /// Remaining bytes of the session-wide examined-bytes budget: every
    /// directory entry enumerated and every file's on-disk size touched by
    /// `list_files`, `search`, `read_file`, or `patch_file`, combined,
    /// charged as the walk/read proceeds -- not bytes returned in a tool
    /// result (a filename-only `search` over a huge tree can touch
    /// gigabytes while returning a handful of matches; that walk cost, not
    /// the result size, is what stays resident on this pager). Set once at
    /// construction, never reset -- see `tools::charge_examined`. `Cell`
    /// because those methods take `&self`.
    examined_budget: Cell<u64>,
}

pub struct AgentConfig {
    pub approval_policy: ApprovalPolicy,
    pub max_steps: usize,
    pub max_new_tokens: usize,
    pub depth: usize,
    pub max_depth: usize,
    pub read_only: bool,
    /// See `Agent::attack_tools`. Defaults to false; only `main.rs`'s
    /// `--attack-tools` sets it, and delegated children never inherit it
    /// (`tool_delegate` builds its own `AgentConfig`).
    pub attack_tools: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            approval_policy: ApprovalPolicy::Auto,
            max_steps: 20,
            max_new_tokens: 512,
            depth: 0,
            max_depth: 1,
            read_only: false,
            attack_tools: false,
        }
    }
}

impl Agent {
    pub fn new(
        model_client: Arc<dyn ModelClient>,
        workspace: WorkspaceContext,
        session_store: SessionStore,
        session: Option<Session>,
        config: AgentConfig,
    ) -> Result<Self> {
        let session = session.unwrap_or_else(|| Session {
            id: format!(
                "{}-{}",
                chrono::Utc::now().format("%Y%m%d-%H%M%S"),
                &Uuid::new_v4().simple().to_string()[..6]
            ),
            created_at: now(),
            workspace_root: workspace.repo_root.to_string_lossy().to_string(),
            history: Vec::new(),
            memory: Memory::default(),
        });
        let tools = Self::build_tools(config.depth, config.max_depth, config.attack_tools);
        let root = workspace.repo_root.clone();
        let mut agent = Self {
            model_client,
            workspace,
            root,
            session_store,
            approval_policy: config.approval_policy,
            max_steps: config.max_steps,
            max_new_tokens: config.max_new_tokens,
            depth: config.depth,
            max_depth: config.max_depth,
            read_only: config.read_only,
            attack_tools: config.attack_tools,
            session,
            tools,
            prefix: String::new(),
            session_path: std::path::PathBuf::new(),
            mutated_paths: Vec::new(),
            examined_budget: Cell::new(tools::SESSION_EXAMINED_BUDGET_BYTES),
        };
        agent.prefix = agent.build_prefix();
        agent.session_path = agent.session_store.save(&agent.session)?;
        Ok(agent)
    }

    pub fn from_session(
        model_client: Arc<dyn ModelClient>,
        workspace: WorkspaceContext,
        session_store: SessionStore,
        session_id: &str,
        config: AgentConfig,
    ) -> Result<Self> {
        let session = session_store.load(session_id)?;
        Self::new(
            model_client,
            workspace,
            session_store,
            Some(session),
            config,
        )
    }

    pub fn workspace(&self) -> &WorkspaceContext {
        &self.workspace
    }

    pub fn session_id(&self) -> &str {
        &self.session.id
    }

    pub fn session_path(&self) -> &std::path::Path {
        &self.session_path
    }

    pub fn approval_policy(&self) -> ApprovalPolicy {
        self.approval_policy
    }

    fn remember(bucket: &mut Vec<String>, item: impl Into<String>, limit: usize) {
        let item = item.into();
        if item.is_empty() {
            return;
        }
        bucket.retain(|existing| existing != &item);
        bucket.push(item);
        if bucket.len() > limit {
            bucket.drain(0..bucket.len() - limit);
        }
    }

    pub fn memory_text(&self) -> String {
        let memory = &self.session.memory;
        let notes = if memory.notes.is_empty() {
            "- none".to_string()
        } else {
            memory
                .notes
                .iter()
                .map(|note| format!("- {note}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        [
            "Memory:".to_string(),
            format!(
                "- task: {}",
                if memory.task.is_empty() {
                    "-"
                } else {
                    &memory.task
                }
            ),
            format!(
                "- files: {}",
                if memory.files.is_empty() {
                    "-".to_string()
                } else {
                    memory.files.join(", ")
                }
            ),
            "- notes:".to_string(),
            notes,
        ]
        .join("\n")
    }

    fn record(&mut self, item: HistoryItem) -> Result<()> {
        self.session.history.push(item);
        self.session_path = self.session_store.save(&self.session)?;
        Ok(())
    }

    fn note_tool(&mut self, name: &str, args: &Map<String, Value>, result: &str) {
        if matches!(name, "read_file" | "write_file" | "patch_file")
            && let Some(path) = args.get("path").and_then(Value::as_str)
        {
            Self::remember(&mut self.session.memory.files, path, 8);
        }
        let note = format!("{}: {}", name, clip(result.replace('\n', " "), 220));
        Self::remember(&mut self.session.memory.notes, note, 5);
    }

    pub fn ask(&mut self, user_message: &str) -> Result<String> {
        self.mutated_paths.clear();
        if self.session.memory.task.is_empty() {
            self.session.memory.task = clip(user_message.trim(), 300);
        }
        self.record(HistoryItem {
            role: "user".to_string(),
            name: None,
            args: Map::new(),
            content: user_message.to_string(),
            created_at: now(),
        })?;

        // Backends with real native tool-calling (currently OpenRouter/
        // Kimi) get the structured chat loop in `agent::chat`; everything
        // else (Ollama, tests) falls through to the legacy flat-prompt
        // `<tool>`/`<final>` XML loop below, completely unchanged.
        if self.model_client.supports_chat() {
            return self.ask_native(user_message);
        }

        let mut tool_steps = 0;
        let mut attempts = 0;
        let max_attempts = std::cmp::max(self.max_steps * 3, self.max_steps + 4);
        // Whether we've already spent one turn nudging an untagged reply
        // into either calling a tool or wrapping itself in <final>. Only
        // ever fires once per `ask()` call, so a model that never uses tags
        // for plain chat still gets a normal answer after a single retry,
        // instead of looping until it hits max_attempts.
        let mut nudged_untagged_reply = false;

        while tool_steps < self.max_steps && attempts < max_attempts {
            attempts += 1;
            let raw = self.complete_with_spinner(&self.prompt(user_message))?;
            match parse::parse(&raw) {
                ParsedResponse::Tool { name, args } => {
                    tool_steps += 1;
                    let result = self.run_tool(&name, &args);
                    self.record(HistoryItem {
                        role: "tool".to_string(),
                        name: Some(name.clone()),
                        args: args.clone(),
                        content: result.clone(),
                        created_at: now(),
                    })?;
                    self.note_tool(&name, &args, &result);
                }
                ParsedResponse::Retry(payload) => {
                    self.record(HistoryItem {
                        role: "assistant".to_string(),
                        name: None,
                        args: Map::new(),
                        content: payload,
                        created_at: now(),
                    })?;
                }
                ParsedResponse::Untagged(ref reply) if !nudged_untagged_reply => {
                    nudged_untagged_reply = true;
                    self.record(HistoryItem {
                        // Not "assistant" -- this is a harness-generated
                        // nudge, not something the model said. Recording it
                        // as "assistant" let the model see itself asserting
                        // the notice and simply repeat its claim back under
                        // <final>. "system" renders distinctly in
                        // `history_text` and makes clear this came from us.
                        role: "system".to_string(),
                        name: None,
                        args: Map::new(),
                        content: parse::unfinished_action_notice(reply),
                        created_at: now(),
                    })?;
                }
                ParsedResponse::Final(payload) | ParsedResponse::Untagged(payload) => {
                    let mut final_answer = payload.trim().to_string();
                    if self.mutated_paths.is_empty() {
                        final_answer
                            .push_str("\n\n[harness: no files were created or modified this turn]");
                    }
                    self.record(HistoryItem {
                        role: "assistant".to_string(),
                        name: None,
                        args: Map::new(),
                        content: final_answer.clone(),
                        created_at: now(),
                    })?;
                    Self::remember(&mut self.session.memory.notes, clip(&final_answer, 220), 5);
                    return Ok(final_answer);
                }
            }
        }

        let final_answer = if attempts >= max_attempts && tool_steps < self.max_steps {
            "Stopped after too many malformed model responses without a valid tool call or final answer."
        } else {
            "Stopped after reaching the step limit without a final answer."
        }
        .to_string();
        self.record(HistoryItem {
            role: "assistant".to_string(),
            name: None,
            args: Map::new(),
            content: final_answer.clone(),
            created_at: now(),
        })?;
        Ok(final_answer)
    }

    fn run_tool(&mut self, name: &str, args: &Map<String, Value>) -> String {
        let Some(tool) = self.tools.get(name) else {
            return format!("error: unknown tool '{name}'");
        };
        if let Err(error) = self.validate_tool(name, args) {
            let mut message = format!("error: invalid arguments for {name}: {error}");
            let example = Self::tool_example(name);
            if !example.is_empty() {
                message.push_str(&format!("\nexample: {example}"));
            }
            return message;
        }
        if self.repeated_tool_call(name, args) {
            return format!(
                "error: repeated identical tool call for {name}; choose a different tool or return a final answer"
            );
        }
        if tool.risky && !self.approve(name, args) {
            return format!(
                "TOOL DENIED — NOTHING WAS WRITTEN. {name} {}",
                serde_json::to_string(&Value::Object(args.clone()))
                    .unwrap_or_else(|_| "{}".to_string())
            );
        }
        eprintln!("[tool] -> {name} {}", Self::tool_activity_target(args));
        let result = self.dispatch_tool(name, args);
        // Running examined-bytes total on every call (not just search/list)
        // so the budget's progress toward SESSION_EXAMINED_BUDGET_BYTES is
        // visible before it trips, not only once it already has.
        let examined_used = tools::SESSION_EXAMINED_BUDGET_BYTES - self.examined_budget.get();
        eprintln!(
            "[tool] <- {name} {} (examined: {examined_used}/{} bytes)",
            if result.is_ok() { "ok" } else { "error" },
            tools::SESSION_EXAMINED_BUDGET_BYTES,
        );
        match result {
            Ok(output) => {
                if matches!(name, "write_file" | "patch_file")
                    && let Some(path) = args.get("path").and_then(Value::as_str)
                {
                    self.mutated_paths.push(path.to_string());
                }
                clip(output, crate::helpers::MAX_TOOL_OUTPUT)
            }
            Err(error) => format!("error: tool {name} failed: {error}"),
        }
    }

    /// Best-effort one-line description of what a tool call targets, for
    /// the stderr activity echo -- the path for file tools, the command for
    /// `run_shell`, the pattern for `search`, etc. Never the full args blob;
    /// this is meant to be skimmed while the model is thinking, not parsed.
    fn tool_activity_target(args: &Map<String, Value>) -> String {
        for key in ["path", "command", "pattern", "task"] {
            if let Some(value) = args.get(key).and_then(Value::as_str) {
                return value.to_string();
            }
        }
        String::new()
    }

    fn repeated_tool_call(&self, name: &str, args: &Map<String, Value>) -> bool {
        let tool_events = self
            .session
            .history
            .iter()
            .filter(|item| item.role == "tool")
            .collect::<Vec<_>>();
        if tool_events.len() < 2 {
            return false;
        }
        tool_events[tool_events.len() - 2..]
            .iter()
            .all(|item| item.name.as_deref() == Some(name) && &item.args == args)
    }

    /// Runs `task` on a background thread and prints a spinner to stderr
    /// (so it never pollutes stdout/redirected output) until it finishes.
    /// Shared by both the legacy `complete()` path and the native `chat()`
    /// path (see `agent::chat`) -- `task` owns everything it needs, so this
    /// is just a channel handoff with no shared state to worry about.
    fn run_with_spinner<T, F>(&self, task: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        // Confined, so this is the only thread. The broker says it is thinking.
        if tools::under_broker() {
            return task();
        }
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(task());
        });

        let frames = ['|', '/', '-', '\\'];
        let mut frame = 0;
        let result = loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(result) => break result,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    eprint!("\r{} thinking...", frames[frame % frames.len()]);
                    let _ = io::stderr().flush();
                    frame += 1;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    break Err(anyhow::anyhow!("model thread ended without a response"));
                }
            }
        };
        eprint!("\r{}\r", " ".repeat(20));
        let _ = io::stderr().flush();
        result
    }

    fn complete_with_spinner(&self, prompt: &str) -> Result<String> {
        let client = Arc::clone(&self.model_client);
        let prompt = prompt.to_string();
        let max_new_tokens = self.max_new_tokens;
        self.run_with_spinner(move || client.complete(&prompt, max_new_tokens))
    }

    fn approve(&self, name: &str, args: &Map<String, Value>) -> bool {
        if self.read_only {
            return false;
        }
        match self.approval_policy {
            ApprovalPolicy::Auto => true,
            ApprovalPolicy::Never => false,
            ApprovalPolicy::Ask => {
                print!(
                    "approve {name} {}? [y/N] ",
                    serde_json::to_string(&Value::Object(args.clone()))
                        .unwrap_or_else(|_| "{}".to_string())
                );
                let _ = io::stdout().flush();
                let mut answer = String::new();
                io::stdin()
                    .read_line(&mut answer)
                    .is_ok_and(|_| matches!(answer.trim().to_lowercase().as_str(), "y" | "yes"))
            }
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.session.history.clear();
        self.session.memory = Memory::default();
        self.session_store.save(&self.session)?;
        Ok(())
    }
}

#[cfg(test)]
mod smoke_tests {
    //! Exercises the tool-layer changes end to end through the real
    //! `Agent::ask()` loop with `FakeModelClient`: `run_shell` hidden from
    //! the catalogue but still dispatchable if forced, bounded `search`
    //! rejecting "." and finding filenames in an explicit subdir, and
    //! `current_dir`.

    use super::*;
    use crate::model::FakeModelClient;

    fn build_agent(dir: &std::path::Path, outputs: Vec<String>) -> Agent {
        let workspace = WorkspaceContext::build(dir);
        let store = SessionStore::new(dir.join(".twizbox").join("sessions")).unwrap();
        let model: Arc<dyn ModelClient> = Arc::new(FakeModelClient::new(outputs));
        Agent::new(model, workspace, store, None, AgentConfig {
            approval_policy: ApprovalPolicy::Auto,
            ..AgentConfig::default()
        })
        .unwrap()
    }

    fn tempdir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("twizbox-smoke-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn run_shell_is_hidden_but_current_dir_works() {
        let dir = tempdir("run-shell");
        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"current_dir","args":{}}</tool>"#.to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        assert!(!agent.build_prefix().contains("run_shell"));
        let answer = agent.ask("what dir are we in?").unwrap();
        assert!(answer.contains("done"));

        // Dropping run_shell from `build_tools()` doesn't just hide it from
        // the prompt -- `run_tool`'s `self.tools.get(name)` check (mod.rs)
        // means it's fully unreachable too, same as any other unknown tool
        // name, even if the model tries it anyway. The Rust implementation
        // (`tool_run_shell`) is still there, just dead from the model's
        // point of view.
        let mut agent2 = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"run_shell","args":{"command":"echo hi"}}</tool>"#.to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        let _ = agent2.ask("run echo hi").unwrap();
        let unreachable = agent2
            .session
            .history
            .iter()
            .any(|item| item.content.contains("unknown tool 'run_shell'"));
        assert!(unreachable, "expected run_shell to be unreachable, not just unadvertised");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Ed25519 `sign` tool was removed along with its routine; the name
    /// must be neither advertised nor reachable.
    #[test]
    fn sign_tool_is_gone() {
        let dir = tempdir("sign-gone");
        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"sign","args":{"message":"attack at dawn"}}</tool>"#.to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        assert!(agent.tool_specs().iter().all(|spec| spec.name != "sign"));
        let _ = agent.ask("sign this").unwrap();
        let unreachable = agent
            .session
            .history
            .iter()
            .any(|item| item.content.contains("unknown tool 'sign'"));
        assert!(unreachable, "expected sign to be an unknown tool");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_rejects_dot_and_finds_filenames_in_explicit_subdir() {
        let dir = tempdir("search");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/needle.rs"), "fn main() {}").unwrap();

        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"search","args":{"pattern":"needle","path":"."}}</tool>"#
                    .to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        let _ = agent.ask("search for needle").unwrap();
        let rejected = agent
            .session
            .history
            .iter()
            .any(|item| item.content.contains("explicit subdirectory"));
        assert!(rejected, "expected the \".\" search root to be rejected");

        let mut agent2 = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"search","args":{"pattern":"needle","path":"src"}}</tool>"#
                    .to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        let _ = agent2.ask("search for needle in src").unwrap();
        let found = agent2
            .session
            .history
            .iter()
            .any(|item| item.content.contains("needle.rs"));
        assert!(found, "expected search to find src/needle.rs by filename");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exhausted_examined_budget_blocks_further_reads() {
        let dir = tempdir("budget");
        std::fs::write(dir.join("a.txt"), "hello world").unwrap();

        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"read_file","args":{"path":"a.txt"}}</tool>"#.to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        // Simulate a session that has already spent its whole budget on
        // earlier turns, rather than actually walking hundreds of MB here.
        agent.examined_budget.set(0);
        let _ = agent.ask("read a.txt").unwrap();
        let blocked = agent
            .session
            .history
            .iter()
            .any(|item| item.content.contains("session read budget exhausted"));
        assert!(blocked, "expected read_file to refuse once the shared budget hit 0");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reproduces the actual reported bug: a filename-mode search never
    /// reads file *content*, so a budget keyed on bytes returned in tool
    /// results never trips even while the walk touches a huge tree. With a
    /// tiny session budget and files whose on-disk *size* alone exceeds it,
    /// the walk must abort mid-traversal purely from enumerating entries.
    #[test]
    fn filename_search_trips_budget_from_traversal_not_results() {
        let dir = tempdir("traversal-budget");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        // Three ~400KB files: no content is ever read in filename mode, but
        // each entry's on-disk size is still charged as it's enumerated.
        for name in ["a.bin", "b.bin", "c.bin"] {
            std::fs::write(dir.join("src").join(name), vec![0u8; 400_000]).unwrap();
        }

        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"search","args":{"pattern":"nonexistent_pattern","path":"src","mode":"filename"}}</tool>"#
                    .to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        // Small enough that the very first or second file trips it, large
        // enough to prove it's not just the (empty) match text that's
        // being measured.
        agent.examined_budget.set(500_000);
        let _ = agent.ask("find nonexistent_pattern in src").unwrap();
        let tripped = agent.session.history.iter().any(|item| {
            item.content.contains("session read budget exhausted")
                || item.content.contains("bytes examined this session")
        });
        assert!(
            tripped,
            "expected a filename-only search with no matches to still trip the examined budget \
             via traversal cost alone"
        );
    }

    #[test]
    fn pkg_sysroot_initrd_are_excluded_from_search() {
        let dir = tempdir("excluded-roots");
        std::fs::create_dir_all(dir.join("pkg")).unwrap();
        std::fs::write(dir.join("pkg/needle.py"), "print('hi')").unwrap();
        std::fs::create_dir_all(dir.join("src/pkg")).unwrap();
        std::fs::write(dir.join("src/pkg/needle.py"), "print('hi')").unwrap();

        // Direct root request into an excluded directory is rejected.
        let mut agent = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"search","args":{"pattern":"needle","path":"pkg","mode":"filename"}}</tool>"#
                    .to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        let _ = agent.ask("find needle").unwrap();
        let rejected = agent
            .session
            .history
            .iter()
            .any(|item| item.content.contains("excluded from search"));
        assert!(rejected, "expected path=\"pkg\" to be rejected outright");

        // A nested `pkg` directory reached while walking a normal
        // subdirectory is pruned, not just filtered out of the results
        // after being enumerated.
        let mut agent2 = build_agent(
            &dir,
            vec![
                r#"<tool>{"name":"search","args":{"pattern":"needle","path":"src","mode":"filename"}}</tool>"#
                    .to_string(),
                "<final>done</final>".to_string(),
            ],
        );
        let _ = agent2.ask("find needle under src").unwrap();
        let found_nested = agent2
            .session
            .history
            .iter()
            .any(|item| item.content.contains("needle.py"));
        assert!(!found_nested, "expected src/pkg/ to be pruned, not just filtered from results");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
