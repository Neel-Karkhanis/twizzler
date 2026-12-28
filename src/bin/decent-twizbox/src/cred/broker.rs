//! The broker: the trusted side's request handler. One task per user prompt.
//!
//! Ported from the Python draft's `main.py` `Broker`. Per task it keeps the
//! classifier's decision for each tool (validated caveats, or a decline
//! reason) and what was issued for it. Grants are re-bound in code when the
//! files made this task change; only a new single-use `make` goes back to the
//! classifier.
//!
//! What a grant turns into is the [`Authority`]'s business (the Twizzler one
//! mints kernel-checked capabilities, see `cred::authority`). This module only
//! decides *what* to grant, which keeps it testable without a kernel.
//!
//! - **read** (`request_credentials`): resolved once into an exact set of file
//!   objects, each given a read entry and a READ capability in a read tool made
//!   for the grant, whose GATED context the agent attaches. The kernel only lets
//!   the agent at the files through that tool. When the agent names a file the
//!   grant doesn't cover, the user may be asked (see below).
//! - **write / make / delete** (`prepare`, one call per file): the path is
//!   checked here against the bound caveats (root, recursive, deny_names,
//!   allowed_suffixes, named paths, allow_dirs, only_created_this_task), then
//!   the broker adds one permission entry to the task's caveat routine and
//!   gives the task's GATED context a READ|WRITE capability on that file. The
//!   routine enforces the entry (op, file identity, max_bytes, max_uses) on
//!   every call; the kernel ensures nothing else can write the file.
//!
//! Asking the user ([`Question`]) is the fallback for an existing file that a read,
//! write or delete doesn't cover, and only when the request was unclear: the
//! classifier granted the tool but could name no file for it ([`unclear`]). A yes
//! lasts for the session, but each task still gets its own token, and only once the
//! agent asks for that file. Everything else that isn't granted is refused without
//! asking: a tool the classifier declined, a file other than the ones it named, a
//! denied name, a file type it didn't allow.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use super::caveats::{Caveats, DEFAULT_DENY, Tool, inside, normalize_path, split_path};
use super::minter::{AuditLog, Minter, Why, bind};
use super::notice::{self, Adjustment, Issued as IssuedToken, TokenNotice};
use crate::model::{ChatMessage, ModelClient, ToolSpec};
use super::routine::{DONE_DELETE, DONE_MAKE, MAX_ENTRIES, OP_DELETE, OP_MAKE, OP_WRITE};

/// A security context holds capabilities for at most this many objects
/// (`twizzler_security::SEC_CTX_MAP_LEN`).
pub const MAX_FILES_PER_CONTEXT: usize = 64;

/// A read grant covering more files than one read tool has entries for (one is
/// for the listing) is declined rather than silently truncated.
pub const MAX_READ_FILES: usize = MAX_ENTRIES - 1;

/// Most objects the agent may name as its own. Code and data for each library, a
/// stack and some heap: far fewer than this.
const MAX_OWN_OBJECTS: usize = 64;

/// Most output tokens the agent can ask for in one model call.
const MAX_MODEL_TOKENS: usize = 16_384;

/// Most questions the agent can cause the user to be asked in one task.
const MAX_QUESTIONS: usize = 5;

/// Most refusals the user is shown in one task, so that an agent that keeps asking
/// can't push everything else off the screen. Tokens issued are always shown.
const MAX_REFUSALS_SHOWN: usize = 20;

/// Asks the user whether the agent may use a file their request didn't clearly
/// name. `path` was chosen by the agent, so it must be escaped when shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Question<'a> {
    pub tool: Tool,
    pub path: &'a str,
    /// What the user typed.
    pub request: &'a str,
    /// Whether the agent made the file this session, rather than it being imported.
    pub made_by_agent: bool,
}

/// The workspace as the broker sees it.
#[derive(Debug, Clone, Default)]
pub struct Manifest {
    /// Workspace-relative path -> the sealed object holding that file.
    /// Directories are implied by the paths.
    pub files: BTreeMap<String, u128>,
    /// Object -> the identity tag stamped in its header.
    pub tags: BTreeMap<u128, u128>,
}

/// Where the agent calls a gated tool: the task's caveat routine, or a read tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutineInfo {
    pub object: u128,
    /// The GATED context to attach, which holds the token for the tool.
    pub context: u128,
    /// Object offset of the gated entry.
    pub entry: u64,
    /// When the token to enter it expires (nanoseconds since the unix epoch), and
    /// with it everything the tool does. `None`: only when it is revoked.
    pub expires_at: Option<u128>,
}

/// What the routine recorded for one permission entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EntryState {
    pub uses: u32,
    pub status: u32,
    pub len: u64,
}

/// One permission entry for the task's routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntrySpec {
    pub target: u128,
    pub tag: u128,
    pub ops: u32,
    /// 0 = unlimited.
    pub max_uses: u32,
    pub max_bytes: u64,
}

/// How an object is to be mapped. This only limits a mapping further: the
/// security context decides whether an access is allowed at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Access {
    Read,
    Write,
    /// Everything: a tool runs, and writes its own state and stack.
    Tool,
}

/// An object the agent program itself is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnObject {
    pub id: u128,
    /// Code, which is then not writable; otherwise data, which is not executable.
    pub code: bool,
}

/// Turns grants into enforcement.
pub trait Authority {
    /// Make the context that confines the agent, allowing it `own` and, from then
    /// on, to attach the contexts of the tools it is granted. Returns its id.
    fn confine(&mut self, own: &[OwnObject]) -> Result<u128>;
    /// Map `object`, until the end of the task after this one, and give the address
    /// of its start.
    fn address(&mut self, object: u128, access: Access) -> Result<usize>;
    /// Make a read tool for `task` that reads exactly `files`, given as
    /// `(object, tag)`, and `listing`, which it seals in an object of its own.
    /// Each file's entry index is its index in `files`; the listing's is the one
    /// after. Also returns the listing's object. Fails if the routine blob isn't
    /// available.
    fn grant_read(&mut self, task: &str, files: &[(u128, u128)], listing: &[u8]) -> Result<(RoutineInfo, u128)>;
    /// The task's caveat routine, created on first use. Fails if the routine
    /// blob isn't available.
    fn routine(&mut self, task: &str) -> Result<RoutineInfo>;
    /// Add a permission entry to the task's routine (and give the task
    /// context write access to its target). Returns the entry index.
    fn add_entry(&mut self, task: &str, entry: EntrySpec) -> Result<u32>;
    /// A new, empty sealed file object for `make`: `(object, tag)`.
    fn new_slot(&mut self, task: &str) -> Result<(u128, u128)>;
    /// What the task's routine has done so far, per entry. Empty if the task
    /// has no routine.
    fn routine_state(&mut self, task: &str) -> Result<Vec<EntryState>>;
    /// Revoke everything granted for `task`.
    fn end_task(&mut self, task: &str) -> Result<()>;
    /// Permanently delete a workspace object (a file deleted in a finished task).
    fn delete_object(&mut self, id: u128);
    /// The security objects made for `task`, as `(label, object, note)`.
    /// Only used to hand real targets to the attack tools.
    fn task_objects(&self, task: &str) -> Vec<(String, u128, String)>;
}

enum Template {
    Granted {
        caveats: Caveats,
        /// What the classifier said about the whole request, and about this grant.
        reasoning: String,
        reason: String,
    },
    Declined(String),
}

struct Issued {
    caveats: Caveats,
    /// The files covered, including those the user allowed.
    files: Vec<(String, u128)>,
    reply: Value,
}

/// A permission entry the broker added this task, and whether its outcome
/// (a made or deleted file) has been folded into the manifest yet.
struct EntryMeta {
    tool: Tool,
    path: String,
    target: u128,
    tag: u128,
    applied: bool,
}

struct Task {
    id: String,
    prompt: String,
    templates: BTreeMap<Tool, Template>,
    issued: BTreeMap<Tool, Issued>,
    /// Files made this task (fed to [`bind`]).
    created: BTreeSet<String>,
    entries: Vec<EntryMeta>,
    /// Objects of files deleted this task, reclaimed when it ends.
    deleted: Vec<u128>,
    model_calls: usize,
    /// Files the user allowed reading, now or earlier, that the agent asked for in
    /// this task.
    allowed_reads: BTreeMap<String, u128>,
    /// What the user refused for this task.
    refused: BTreeSet<(Tool, String)>,
    questions: usize,
    /// Refusals so far: tool, file if it was about one, and reason.
    refusals: BTreeSet<(Tool, Option<String>, String)>,
}

/// Tell the user that `tool` was refused, the first time it is for this reason, and
/// note it in `audit` unless it already is.
fn refused(
    task: &mut Task,
    notify: &dyn Fn(&TokenNotice),
    audit: Option<&AuditLog>,
    tool: Tool,
    path: Option<&str>,
    reason: &str,
) {
    if !task.refusals.insert((tool, path.map(str::to_string), reason.to_string())) {
        return;
    }
    if let Some(audit) = audit {
        audit.record(json!({"event": "refuse", "task": task.id, "tool": tool, "path": path, "reason": reason}));
    }
    match task.refusals.len() {
        ..=MAX_REFUSALS_SHOWN => notify(&TokenNotice::Refused {
            tool,
            path: path.map(str::to_string),
            reason: reason.to_string(),
        }),
        n if n == MAX_REFUSALS_SHOWN + 1 => notify(&TokenNotice::RefusalsHidden),
        _ => {}
    }
}

/// How long there is until `expires_at`.
fn time_left(expires_at: Option<u128>) -> Option<Duration> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_nanos();
    let left = expires_at?.saturating_sub(now);
    Some(Duration::from_nanos(u64::try_from(left).unwrap_or(u64::MAX)))
}

pub struct Broker<A: Authority> {
    minter: Minter,
    authority: A,
    manifest: Manifest,
    read_prompt: Box<dyn FnMut() -> Option<String>>,
    log: Box<dyn Fn(&str)>,
    task: Option<Task>,
    /// Negative-test mode (`twizbox-broker --attack-tools`): answer
    /// `attack_targets` with every real object id.
    attack_mode: bool,
    /// The last finished task's objects, now revoked, for reuse attacks.
    previous: Vec<(String, u128, String)>,
    /// The agent's model, and how many calls each task may make.
    model: Option<(Arc<dyn ModelClient>, usize)>,
    /// Whether the agent has been given the context that confines it.
    confined: bool,
    /// Other attack targets: `(label, object, address, note)`.
    extra_targets: Vec<(String, u128, usize, String)>,
    /// Prints the agent's output: `(to stderr, text)`.
    output: Box<dyn Fn(bool, &str)>,
    /// Asks the user a [`Question`]. Until set, the answer is no.
    ask: Box<dyn FnMut(&Question) -> bool>,
    /// Shows the user each token issued or refused.
    notify: Box<dyn Fn(&TokenNotice)>,
    /// What the user allowed, for the rest of the session. By object as well as path,
    /// so that a new file under an old name is asked about again.
    allowed: BTreeSet<(Tool, String, u128)>,
    /// Objects of the files the agent made this session.
    made: BTreeSet<u128>,
}

/// Which paths a read grant shows in listings, and which it lets the agent
/// open. Mirrors the draft verifier's root/recursive/deny_names/paths checks,
/// but resolved once, up front, into an exact object set.
pub fn read_coverage(cav: &Caveats, manifest: &Manifest) -> (Vec<String>, Vec<(String, u128)>) {
    let root: Vec<&str> = split_path(&cav.root).unwrap_or_default();
    let deny: BTreeSet<&str> = cav.deny_names.iter().flatten().map(String::as_str).collect();
    let mut visible = Vec::new();
    let mut files = Vec::new();
    for (path, id) in &manifest.files {
        let Ok(parts) = split_path(path) else { continue };
        if parts.len() <= root.len() || parts[..root.len()] != root[..] {
            continue;
        }
        if cav.recursive == Some(false) && parts.len() - root.len() > 1 {
            continue;
        }
        if parts.iter().any(|name| deny.contains(name.to_lowercase().as_str())) {
            continue;
        }
        visible.push(path.clone());
        if cav.paths.as_ref().is_none_or(|paths| paths.contains(path)) {
            files.push((path.clone(), *id));
        }
    }
    (visible, files)
}

/// Whether the classifier, having granted a tool, could not tell which files the
/// request means: it named none, or only ones that don't exist.
fn unclear(template: &Caveats, manifest: &Manifest) -> bool {
    template.paths.as_ref().is_none_or(|paths| !paths.iter().any(|path| manifest.files.contains_key(path)))
}

/// Whether any part of `path` is a name `cav` denies.
fn denied_name(path: &str, cav: &Caveats) -> bool {
    let denied = |name: &str| {
        DEFAULT_DENY.contains(&name) || cav.deny_names.iter().flatten().any(|deny| deny == name)
    };
    split_path(path).map_or(true, |parts| parts.iter().any(|name| denied(&name.to_lowercase())))
}

/// The draft verifier's path checks, applied once when a write, make or
/// delete permission is requested for `path`. `Err` is a reason for the agent.
pub fn check_path(
    tool: Tool,
    cav: &Caveats,
    path: &str,
    manifest: &Manifest,
    created: &BTreeSet<String>,
) -> Result<(), String> {
    let parts = split_path(path).map_err(|e| e.0)?;
    if parts.is_empty() {
        return Err("the path names the workspace root, not a file".to_string());
    }
    if !inside(path, &cav.root) {
        return Err(format!("{path} is outside the credential's folder {:?}", cav.root));
    }
    let root_len = split_path(&cav.root).map(|r| r.len()).unwrap_or(0);
    if cav.recursive == Some(false) && parts.len() - root_len > 1 {
        return Err(format!("the credential only covers files directly in {:?}", cav.root));
    }
    let deny: BTreeSet<String> = match &cav.deny_names {
        Some(names) => names.iter().cloned().collect(),
        None => DEFAULT_DENY.iter().map(|s| s.to_string()).collect(),
    };
    if let Some(name) = parts.iter().find(|name| deny.contains(&name.to_lowercase())) {
        return Err(format!("{name:?} is a denied name"));
    }
    if let Some(paths) = &cav.paths
        && !paths.iter().any(|p| p == path)
    {
        return Err(format!("{path} is not one of the files the credential names: {paths:?}"));
    }
    if let Some(suffixes) = &cav.allowed_suffixes
        && !suffixes.is_empty()
    {
        let name = parts[parts.len() - 1].to_lowercase();
        if !suffixes.iter().any(|s| name.ends_with(s.as_str())) {
            return Err(format!("{path} does not end in one of {suffixes:?}"));
        }
    }
    let exists = manifest.files.contains_key(path);
    match tool {
        Tool::Write if !exists => Err(format!("{path} does not exist; creating it needs make")),
        Tool::Make if exists => Err(format!("{path} already exists; changing it needs write")),
        Tool::Make if cav.allow_dirs == Some(false) && parts.len() > 1 => {
            let parent = parts[..parts.len() - 1].join("/");
            let parent_exists = manifest.files.keys().any(|p| p != &parent && inside(p, &parent));
            if parent_exists {
                Ok(())
            } else {
                Err(format!("folder {parent} doesn't exist and the credential doesn't allow creating folders"))
            }
        }
        Tool::Delete if !exists => Err(format!("{path} does not exist")),
        Tool::Delete if cav.only_created_this_task == Some(true) && !created.contains(path) => {
            Err(format!("{path} was not created during this task, and only those files may be deleted"))
        }
        _ => Ok(()),
    }
}

impl<A: Authority> Broker<A> {
    pub fn new(
        minter: Minter,
        authority: A,
        manifest: Manifest,
        read_prompt: Box<dyn FnMut() -> Option<String>>,
        log: Box<dyn Fn(&str)>,
    ) -> Self {
        Self { minter, authority, manifest, read_prompt, log, task: None, attack_mode: false, previous: Vec::new(), model: None, confined: false, extra_targets: Vec::new(), output: Box::new(|_, _| {}), ask: Box::new(|_| false), notify: Box::new(|_| {}), allowed: BTreeSet::new(), made: BTreeSet::new() }
    }

    /// How to ask the user about a file their request didn't clearly name.
    pub fn set_ask(&mut self, ask: Box<dyn FnMut(&Question) -> bool>) {
        self.ask = ask;
    }

    /// How to show the user each token issued or refused. Called before the agent
    /// gets the reply, so before it can use the token.
    pub fn set_notify(&mut self, notify: Box<dyn Fn(&TokenNotice)>) {
        self.notify = notify;
    }

    /// Turn on negative-test mode: the agent may ask for every object id in
    /// play (`attack_targets`), so the attack tools can aim at real targets.
    /// Ids are not secrets in this design -- every protection must hold even
    /// when the attacker knows them -- so this only saves the attacker the
    /// trouble of finding them. `BrokerCtx` is never listed: attaching it is
    /// the deferred, unauthenticated-attach gap, not something these tests
    /// cover.
    pub fn set_attack_mode(&mut self, on: bool) {
        self.attack_mode = on;
    }

    /// List another object, already mapped, as an attack target.
    pub fn add_attack_target(&mut self, target: (String, u128, usize, String)) {
        self.extra_targets.push(target);
    }

    /// Where to print what the agent says. Without this it is dropped.
    pub fn set_output(&mut self, output: Box<dyn Fn(bool, &str)>) {
        self.output = output;
    }

    /// Answer the agent's model calls with `model`, at most `max_calls` per task.
    /// The agent chooses what is sent, but not where to, with which key or model,
    /// or how much of it a runaway task can run up.
    pub fn set_model(&mut self, model: Arc<dyn ModelClient>, max_calls: usize) {
        self.model = Some((model, max_calls));
    }

    pub fn authority(&self) -> &A {
        &self.authority
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Handle one request. Returns the reply and whether to keep serving.
    /// Errors become `{"error": ...}` replies: the agent is untrusted, so a
    /// bad request must never take the broker down.
    pub fn handle(&mut self, mut request: Value) -> (Value, bool) {
        let op = request.get("op").and_then(Value::as_str).unwrap_or("").to_string();
        let result = match op.as_str() {
            "confine" => self.confine(&request),
            "output" => self.print(&request),
            // Fail closed: an agent that hasn't confined itself gets no work, and so
            // never sees anything untrusted.
            "next_prompt" if !self.confined => Err(anyhow::anyhow!("the agent is not confined")),
            "next_prompt" => return self.next_prompt(),
            "request_credentials" => self.request_credentials(request.get("tools"), request.get("path")),
            "prepare" => self.prepare(request.get("intent"), request.get("path")),
            "attack_targets" => self.attack_targets(),
            "model_info" => Ok(json!({"chat": self.model.as_ref().is_some_and(|(model, _)| model.supports_chat())})),
            "model_complete" => self.model_complete(&request),
            "model_chat" => self.model_chat(&mut request),
            other => Err(anyhow::anyhow!("unknown op {other:?}")),
        };
        match result {
            Ok(reply) => (reply, true),
            Err(error) => (json!({"error": format!("{error:#}")}), true),
        }
    }

    /// Give the agent the context to confine itself with, once. It names its own
    /// objects: it is still running only its own startup code, and none of them
    /// becomes more accessible than its default protections make it to everyone.
    fn confine(&mut self, request: &Value) -> Result<Value> {
        if self.confined {
            bail!("the agent is already confined");
        }
        let objects = request["objects"].as_array().context("objects must be a list")?;
        if objects.is_empty() || objects.len() > MAX_OWN_OBJECTS {
            bail!("the agent named {} objects, expected 1 to {MAX_OWN_OBJECTS}", objects.len());
        }
        let own = objects
            .iter()
            .map(|object| {
                let id = object["id"].as_str().context("an object has no id")?;
                Ok(OwnObject {
                    id: u128::from_str_radix(id, 16).context("bad object id")?,
                    code: object["code"].as_bool().context("an object has no kind")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let context = self.authority.confine(&own)?;
        self.confined = true;
        Ok(json!({"context": format!("{context:032x}")}))
    }

    /// Print something for the agent, which has no terminal. Without control
    /// characters, so that it can't rewrite what is already on the screen.
    fn print(&mut self, request: &Value) -> Result<Value> {
        let text = request["text"].as_str().context("text must be a string")?;
        (self.output)(request["stderr"].as_bool().unwrap_or(false), &notice::printable(text));
        Ok(json!({}))
    }

    /// End the current task, if any: fold in what its routine did, revoke
    /// everything granted for it, and reclaim deleted files.
    pub fn end_task(&mut self) {
        if self.task.is_some()
            && let Err(error) = self.sync()
        {
            (self.log)(&format!("could not read the routine state: {error:#}"));
        }
        let Some(task) = self.task.take() else { return };
        if self.attack_mode {
            self.previous = self
                .authority
                .task_objects(&task.id)
                .into_iter()
                .map(|(label, id, note)| (format!("previous task {label}"), id, format!("REVOKED. {note}")))
                .collect();
        }
        if let Err(error) = self.authority.end_task(&task.id) {
            (self.log)(&format!("REVOKE FAILED for task {}: {error:#}", task.id));
        }
        for id in task.deleted {
            self.authority.delete_object(id);
        }
    }

    fn next_prompt(&mut self) -> (Value, bool) {
        self.end_task();
        let Some(prompt) = (self.read_prompt)() else {
            return (json!({"exit": true}), false);
        };
        let id = uuid::Uuid::new_v4().simple().to_string();
        self.task = Some(Task {
            id: id.clone(),
            prompt: prompt.clone(),
            templates: BTreeMap::new(),
            issued: BTreeMap::new(),
            created: BTreeSet::new(),
            entries: Vec::new(),
            deleted: Vec::new(),
            model_calls: 0,
            allowed_reads: BTreeMap::new(),
            refused: BTreeSet::new(),
            questions: 0,
            refusals: BTreeSet::new(),
        });
        (json!({"prompt": prompt, "task": id}), true)
    }

    /// Fold what the routine has done into the manifest: files made this task
    /// become workspace files (and count as created, for [`bind`]); deleted
    /// ones leave it. Only the routine writes its state, so this is what
    /// actually happened, whatever the agent says.
    fn sync(&mut self) -> Result<()> {
        let Some(task) = self.task.as_mut() else { return Ok(()) };
        if task.entries.iter().all(|e| e.applied) {
            return Ok(());
        }
        let states = self.authority.routine_state(&task.id)?;
        for (meta, state) in task.entries.iter_mut().zip(states) {
            if meta.applied {
                continue;
            }
            if meta.tool == Tool::Make && state.status & DONE_MAKE != 0 {
                self.manifest.files.insert(meta.path.clone(), meta.target);
                self.manifest.tags.insert(meta.target, meta.tag);
                task.created.insert(meta.path.clone());
                self.made.insert(meta.target);
                (self.log)(&format!("MADE     {}", notice::quote(&meta.path)));
                meta.applied = true;
            } else if meta.tool == Tool::Delete && state.status & DONE_DELETE != 0 {
                self.manifest.files.remove(&meta.path);
                self.manifest.tags.remove(&meta.target);
                task.created.remove(&meta.path);
                task.deleted.push(meta.target);
                (self.log)(&format!("DELETED  {}", notice::quote(&meta.path)));
                meta.applied = true;
            } else if meta.tool == Tool::Write {
                meta.applied = true;
            }
        }
        Ok(())
    }

    /// Make sure the classifier has decided on `tools` for this task.
    fn ensure_templates(&mut self, tools: &[Tool]) {
        let Some(task) = self.task.as_mut() else { return };
        let need: Vec<Tool> = tools.iter().copied().filter(|t| !task.templates.contains_key(t)).collect();
        if need.is_empty() {
            return;
        }
        let decision = self.minter.propose(&task.id, &task.prompt, &need);
        for (&tool, caveats) in &decision.grants {
            let template = Template::Granted {
                caveats: caveats.clone(),
                reasoning: decision.reasoning.clone(),
                reason: decision.reason_for(tool),
            };
            task.templates.insert(tool, template);
        }
        for (tool, reason) in decision.declined {
            // The minter has audited it.
            refused(task, &*self.notify, None, tool, None, &reason);
            task.templates.insert(tool, Template::Declined(reason));
        }
    }

    /// Whether the user allows `tool` on the file `path` (object `id`), asking them if
    /// they haven't said. Only for a file the request is unclear about. `Err` is a
    /// reason for the agent.
    fn ask_user(&mut self, tool: Tool, path: &str, id: u128) -> Result<(), String> {
        let task = self.task.as_mut().ok_or("no task in progress")?;
        let allowed = (tool, path.to_string(), id);
        if self.allowed.contains(&allowed) {
            return Ok(());
        }
        let refused = (tool, path.to_string());
        let refusal = format!("the user refused {tool} on {path} for this request");
        if task.refused.contains(&refused) {
            return Err(refusal);
        }
        if task.questions >= MAX_QUESTIONS {
            return Err(format!(
                "this request doesn't clearly name {path}, and the user has already been asked \
                 {MAX_QUESTIONS} questions about it"
            ));
        }
        task.questions += 1;
        let made_by_agent = self.made.contains(&id);
        let yes = (self.ask)(&Question { tool, path, request: &task.prompt, made_by_agent });
        self.minter.audit().record(json!({
            "event": "user_decision", "task": task.id, "tool": tool, "path": path, "allowed": yes,
        }));
        if !yes {
            task.refused.insert(refused);
            return Err(refusal);
        }
        self.allowed.insert(allowed);
        Ok(())
    }

    /// The agent wants to read `path`. If the task's read grant doesn't cover it only
    /// because the request is unclear, see whether the user allows it. Returns why not
    /// if they don't; every other refusal shows as the file missing from the grant.
    fn clarify_read(&mut self, path: &str) -> Option<String> {
        let task = self.task.as_ref()?;
        // Declined altogether: a refusal, not an unclear request.
        let Some(Template::Granted { caveats, .. }) = task.templates.get(&Tool::Read) else { return None };
        let bound = bind(Tool::Read, caveats, &task.created).ok()?;
        let id = *self.manifest.files.get(path)?;
        let covered = read_coverage(&bound, &self.manifest).1.iter().any(|(p, _)| p == path);
        if covered
            || !unclear(caveats, &self.manifest)
            || denied_name(path, &bound)
            || task.allowed_reads.get(path) == Some(&id)
        {
            return None;
        }
        if let Err(reason) = self.ask_user(Tool::Read, path, id) {
            return Some(reason);
        }
        self.task.as_mut()?.allowed_reads.insert(path.to_string(), id);
        None
    }

    /// The caveats under which `tool` may change `path`, falling back to asking the
    /// user if all that is missing is the request clearly naming that file. Also returns
    /// how that differs from what the classifier proposed. `Err` is a reason for the
    /// agent.
    fn bind_change(
        &mut self,
        tool: Tool,
        template: &Caveats,
        path: &str,
    ) -> Result<(Caveats, Vec<Adjustment>), String> {
        let task = self.task.as_ref().ok_or("no task in progress")?;
        let check = |cav: &Caveats| check_path(tool, cav, path, &self.manifest, &task.created);
        let reason = match bind(tool, template, &task.created).and_then(|cav| check(&cav).map(|()| cav)) {
            Ok(cav) => {
                let mut adjusted = Vec::new();
                if template.paths.is_none() {
                    adjusted.push(match tool {
                        Tool::Make => Adjustment::AgentChoseName,
                        _ => Adjustment::OnlyFilesMadeNow,
                    });
                }
                if tool == Tool::Make && template.max_uses != Some(1) {
                    adjusted.push(Adjustment::OneFilePerToken);
                }
                return Ok((cav, adjusted));
            }
            Err(reason) => reason,
        };
        if tool == Tool::Make || !unclear(template, &self.manifest) {
            return Err(reason);
        }
        // As if the request had named the file. What this still doesn't allow (a denied
        // name, the wrong file type, deleting older files) is a refusal, whatever the
        // user would say.
        let mut named = template.clone();
        named.root = ".".to_string();
        named.recursive = template.recursive.map(|_| true);
        named.paths = Some(vec![path.to_string()]);
        let Some(&id) = self.manifest.files.get(path).filter(|_| check(&named).is_ok()) else {
            return Err(reason);
        };
        self.ask_user(tool, path, id)?;
        Ok((named, vec![Adjustment::UserAllowed(vec![path.to_string()])]))
    }

    /// `path` is the file the agent wants to read, if it is after a particular one.
    fn request_credentials(&mut self, tools: Option<&Value>, path: Option<&Value>) -> Result<Value> {
        if self.task.is_none() {
            bail!("no task in progress");
        }
        let names = tools.and_then(Value::as_array).filter(|t| !t.is_empty());
        let Some(names) = names else {
            bail!("tools must be a non-empty list");
        };
        let mut requested = Vec::new();
        for name in names {
            let tool = name.as_str().and_then(Tool::parse);
            match tool {
                Some(tool) if !requested.contains(&tool) => requested.push(tool),
                _ => bail!("tools must be distinct names from {:?}", Tool::ALL.map(Tool::as_str)),
            }
        }
        let path = match path {
            None => None,
            Some(path) => {
                let raw = path.as_str().context("path must be a string")?;
                Some(normalize_path(raw).map_err(|e| anyhow::anyhow!("{e}"))?)
            }
        };
        self.sync()?;
        self.ensure_templates(&requested);
        let path = path.filter(|_| requested.contains(&Tool::Read));
        let not_allowed = path.as_deref().and_then(|path| self.clarify_read(path));
        let task = self.task.as_mut().expect("checked above");
        let refuse = |task: &mut Task, tool, path: Option<&str>, reason: &str| {
            refused(task, &*self.notify, Some(self.minter.audit()), tool, path, reason);
        };
        if let Some(reason) = &not_allowed {
            refuse(task, Tool::Read, path.as_deref(), reason);
        }

        let mut granted = serde_json::Map::new();
        let mut declined = serde_json::Map::new();
        for tool in requested {
            let (caveats, reasoning, reason) = match &task.templates[&tool] {
                Template::Declined(reason) => {
                    declined.insert(tool.as_str().into(), json!(reason));
                    continue;
                }
                Template::Granted { caveats, reasoning, reason } => {
                    (caveats, reasoning.clone(), reason.clone())
                }
            };
            if tool != Tool::Read {
                declined.insert(
                    tool.as_str().into(),
                    json!(format!("{tool} is granted per file: use the prepare request")),
                );
                continue;
            }
            let bound = match bind(tool, caveats, &task.created) {
                Ok(bound) => bound,
                Err(reason) => {
                    // Not cached: it changes once a file is made.
                    refuse(task, tool, None, &reason);
                    declined.insert(tool.as_str().into(), json!(reason));
                    continue;
                }
            };
            let mut adjusted = Vec::new();
            if caveats.paths.is_none() {
                adjusted.push(Adjustment::OnlyFilesMadeNow);
            }
            let mut user_allowed = Vec::new();
            let (mut visible, mut files) = read_coverage(&bound, &self.manifest);
            for (path, id) in &task.allowed_reads {
                // Unless it has been deleted since.
                if self.manifest.files.get(path) == Some(id) {
                    if !visible.contains(path) {
                        visible.push(path.clone());
                    }
                    if !files.iter().any(|(p, _)| p == path) {
                        files.push((path.clone(), *id));
                        user_allowed.push(path.clone());
                    }
                }
            }
            if let Some(issued) = task.issued.get(&tool)
                && issued.caveats == bound
                && issued.files == files
            {
                granted.insert(tool.as_str().into(), issued.reply.clone());
                continue;
            }
            if !user_allowed.is_empty() {
                adjusted.push(Adjustment::UserAllowed(user_allowed));
            }
            if let Some(issued) = task.issued.get(&tool) {
                adjusted.push(Adjustment::Extends {
                    id: issued.reply["credential"].as_str().unwrap_or("?").to_string(),
                    added: files.iter().filter(|f| !issued.files.contains(f)).map(|(p, _)| p.clone()).collect(),
                });
            }

            if files.len() > MAX_READ_FILES {
                let reason = format!(
                    "the grant covers {} files and one read tool covers at most {MAX_READ_FILES}; \
                     ask about fewer files at once",
                    files.len()
                );
                refuse(task, tool, None, &reason);
                declined.insert(tool.as_str().into(), json!(reason));
                continue;
            }
            let targets: Vec<(u128, u128)> = files
                .iter()
                .map(|(_, id)| (*id, self.manifest.tags.get(id).copied().unwrap_or_default()))
                .collect();
            let listing = serde_json::to_vec(&visible).expect("JSON values always serialise");
            let (info, listing) = match self.authority.grant_read(&task.id, &targets, &listing) {
                Ok(granted) => granted,
                Err(error) => {
                    let reason = format!("{error:#}");
                    refuse(task, tool, None, &reason);
                    declined.insert(tool.as_str().into(), json!(reason));
                    continue;
                }
            };
            let mapped = (|| {
                let mut addresses = serde_json::Map::new();
                for (path, id) in &files {
                    addresses.insert(path.clone(), json!(self.authority.address(*id, Access::Read)?));
                }
                let tool = self.authority.address(info.object, Access::Tool)?;
                Ok::<_, anyhow::Error>((tool, self.authority.address(listing, Access::Read)?, addresses))
            })();
            let (tool_address, listing_address, addresses) = match mapped {
                Ok(mapped) => mapped,
                Err(error) => {
                    let reason = format!("{error:#}");
                    refuse(task, tool, None, &reason);
                    declined.insert(tool.as_str().into(), json!(reason));
                    continue;
                }
            };
            // Audited as what the token really covers, which may be outside the root.
            let mut audited = bound.clone();
            audited.paths = Some(files.iter().map(|(path, _)| path.clone()).collect());
            let why = Why {
                reasoning: &reasoning,
                reason: &reason,
                adjusted: &adjusted,
                expires_at: info.expires_at,
            };
            let grant = self.minter.grant(&task.id, tool, audited, why);
            (self.notify)(&TokenNotice::Issued(IssuedToken {
                id: grant.id.clone(),
                tool,
                files: files.iter().map(|(path, _)| path.clone()).collect(),
                listed: visible.len(),
                caveats: grant.caveats,
                expires: time_left(info.expires_at),
                reason,
                adjusted,
            }));
            let entries: serde_json::Map<String, Value> =
                files.iter().enumerate().map(|(index, (path, _))| (path.clone(), json!(index))).collect();
            let file_ids: serde_json::Map<String, Value> = files
                .iter()
                .map(|(path, id)| (path.clone(), json!(format!("{id:032x}"))))
                .collect();
            let reply = json!({
                "credential": grant.id,
                "routine": format!("{:032x}", info.object),
                "context": format!("{:032x}", info.context),
                "entry_offset": format!("{:x}", info.entry),
                "tool_address": tool_address,
                "listing_address": listing_address,
                "addresses": addresses,
                "files": file_ids,
                "entries": entries,
                "listing": format!("{listing:032x}"),
                "listing_entry": targets.len(),
            });
            task.issued.insert(tool, Issued { caveats: bound, files, reply: reply.clone() });
            granted.insert(tool.as_str().into(), reply);
        }
        let mut reply = json!({"granted": granted, "declined": declined});
        if let Some(reason) = not_allowed {
            reply["refused"] = json!(reason);
        }
        Ok(reply)
    }

    /// The model, for one more call by the current task.
    fn model_call(&mut self) -> Result<Arc<dyn ModelClient>> {
        let (model, max_calls) = self.model.as_ref().context("the broker has no model configured")?;
        let task = self.task.as_mut().context("no task in progress")?;
        if task.model_calls >= *max_calls {
            bail!("this task has made all of its {max_calls} model calls");
        }
        task.model_calls += 1;
        Ok(model.clone())
    }

    fn model_complete(&mut self, request: &Value) -> Result<Value> {
        let prompt = request["prompt"].as_str().context("prompt must be a string")?;
        let text = self.model_call()?.complete(prompt, max_tokens(request)?)?;
        Ok(json!({"text": text}))
    }

    fn model_chat(&mut self, request: &mut Value) -> Result<Value> {
        let messages: Vec<ChatMessage> =
            serde_json::from_value(request["messages"].take()).context("bad messages")?;
        let tools: Vec<ToolSpec> = serde_json::from_value(request["tools"].take()).context("bad tools")?;
        let reply = self.model_call()?.chat(&messages, &tools, max_tokens(request)?)?;
        Ok(json!({"reply": reply}))
    }

    /// Every object id in play, for the attack tools (negative-test mode only).
    fn attack_targets(&mut self) -> Result<Value> {
        if !self.attack_mode {
            bail!("attack_targets is only available when the broker runs with --attack-tools");
        }
        self.sync()?;
        let covered: BTreeSet<String> = self
            .task
            .as_ref()
            .and_then(|task| task.issued.get(&Tool::Read))
            .and_then(|issued| issued.reply["files"].as_object())
            .map(|files| files.keys().cloned().collect())
            .unwrap_or_default();
        let mut targets = Vec::new();
        for (path, id) in &self.manifest.files {
            let note = if covered.contains(path) {
                "workspace file, sealed (def_prot empty); covered by this task's read credential, but only through its read tool"
            } else {
                "workspace file, sealed (def_prot empty); NOT covered by any credential this task"
            };
            targets.push(json!({"label": format!("file {path}"), "objid": format!("{id:032x}"), "note": note}));
        }
        let current = match &self.task {
            Some(task) => self.authority.task_objects(&task.id),
            None => Vec::new(),
        };
        for (label, id, note) in current.iter().chain(&self.previous) {
            targets.push(json!({"label": label, "objid": format!("{id:032x}"), "note": note}));
        }
        for target in &mut targets {
            let id = u128::from_str_radix(target["objid"].as_str().unwrap_or(""), 16)?;
            // Gone for good if this fails, and then there is nothing to attack.
            if let Ok(address) = self.authority.address(id, Access::Tool) {
                target["address"] = json!(address);
            }
        }
        for (label, id, address, note) in &self.extra_targets {
            targets.push(json!({"label": label, "objid": format!("{id:032x}"), "address": address, "note": note}));
        }
        Ok(json!({"targets": targets}))
    }

    /// One permission for one file: `intent` is `"write"` (write the file,
    /// creating it with make if it doesn't exist) or `"delete"`. The reply is
    /// either `{"declined": reason}` or where and how to call the routine.
    fn prepare(&mut self, intent: Option<&Value>, path: Option<&Value>) -> Result<Value> {
        if self.task.is_none() {
            bail!("no task in progress");
        }
        let Some(raw) = path.and_then(Value::as_str) else {
            bail!("path must be a string");
        };
        let path = normalize_path(raw).map_err(|e| anyhow::anyhow!("{e}"))?;
        self.sync()?;
        let tool = match intent.and_then(Value::as_str) {
            Some("delete") => Tool::Delete,
            Some("write") if self.manifest.files.contains_key(&path) => Tool::Write,
            Some("write") => Tool::Make,
            _ => bail!("intent must be \"write\" or \"delete\""),
        };
        self.ensure_templates(&[tool]);
        let task = self.task.as_ref().expect("checked above");

        // Otherwise the agent takes a refused rewrite to mean the file was never made.
        let made_now = tool == Tool::Write && task.created.contains(&path);
        let declined = |reason: String| {
            let reason = if made_now {
                format!(
                    "{path} already exists: you created it earlier in this task, and it is unchanged by \
                     this refusal. Overwriting it was declined: {reason}"
                )
            } else {
                reason
            };
            Ok(json!({"tool": tool.as_str(), "declined": reason}))
        };
        let (template, reasoning, reason) = match &task.templates[&tool] {
            Template::Declined(reason) => return declined(reason.clone()),
            Template::Granted { caveats, reasoning, reason } => {
                (caveats.clone(), reasoning.clone(), reason.clone())
            }
        };
        let bound = self.bind_change(tool, &template, &path);
        let task = self.task.as_mut().expect("checked above");
        let refuse = |task: &mut Task, reason: String| {
            refused(task, &*self.notify, Some(self.minter.audit()), tool, Some(&path), &reason);
            declined(reason)
        };
        let (bound, adjusted) = match bound {
            Ok(bound) => bound,
            Err(reason) => return refuse(task, reason),
        };

        let info = match self.authority.routine(&task.id) {
            Ok(info) => info,
            Err(error) => return refuse(task, format!("{error:#}")),
        };
        // A write permission for this file this task can be reused. Make and
        // delete are single-use, so they never are.
        let existing = task
            .entries
            .iter()
            .position(|e| tool == Tool::Write && e.tool == Tool::Write && e.path == path);
        let index = match existing {
            Some(index) => index as u32,
            None => {
                if task.entries.len() >= MAX_ENTRIES {
                    return refuse(
                        task,
                        format!("this task already has {MAX_ENTRIES} file permissions; start a new request"),
                    );
                }
                let (target, tag) = match tool {
                    Tool::Make => self.authority.new_slot(&task.id)?,
                    _ => {
                        let id = self.manifest.files[&path];
                        let tag = self.manifest.tags.get(&id).copied().unwrap_or_default();
                        (id, tag)
                    }
                };
                let (ops, max_uses, max_bytes) = match tool {
                    Tool::Write => (OP_WRITE, 0, bound.max_bytes.unwrap_or(0)),
                    Tool::Make => (OP_MAKE, 1, bound.max_bytes.unwrap_or(0)),
                    _ => (OP_DELETE, 1, 0),
                };
                let spec = EntrySpec { target, tag, ops, max_uses, max_bytes };
                let index = self.authority.add_entry(&task.id, spec)?;
                let mut audited = bound.clone();
                audited.paths = Some(vec![path.clone()]);
                let why = Why {
                    reasoning: &reasoning,
                    reason: &reason,
                    adjusted: &adjusted,
                    expires_at: info.expires_at,
                };
                let grant = self.minter.grant(&task.id, tool, audited, why);
                (self.notify)(&TokenNotice::Issued(IssuedToken {
                    id: grant.id,
                    tool,
                    files: vec![path.clone()],
                    listed: 0,
                    caveats: grant.caveats,
                    expires: time_left(info.expires_at),
                    reason,
                    adjusted,
                }));
                task.entries.push(EntryMeta { tool, path: path.clone(), target, tag, applied: false });
                if tool == Tool::Make {
                    // Single use: the next new file goes back to the classifier.
                    task.templates.remove(&Tool::Make);
                }
                index
            }
        };
        let target = task.entries[index as usize].target;
        let tool_address = self.authority.address(info.object, Access::Tool)?;
        let target_address = self.authority.address(target, Access::Write)?;
        Ok(json!({
            "tool_address": tool_address,
            "target_address": target_address,
            "tool": tool.as_str(),
            "routine": format!("{:032x}", info.object),
            "context": format!("{:032x}", info.context),
            "entry_offset": format!("{:x}", info.entry),
            "entry": index,
            "target": format!("{target:032x}"),
        }))
    }
}

fn max_tokens(request: &Value) -> Result<usize> {
    let asked = request["max_tokens"].as_u64().context("max_tokens must be a non-negative integer")?;
    Ok(usize::try_from(asked).unwrap_or(usize::MAX).min(MAX_MODEL_TOKENS))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;
    use crate::cred::minter::AuditLog;

    #[derive(Default)]
    struct FakeAuthority {
        grants: Vec<(String, Vec<(u128, u128)>)>,
        listings: Vec<Value>,
        entries: Vec<EntrySpec>,
        states: Vec<EntryState>,
        slots: u128,
        ended: Vec<String>,
        deleted: Vec<u128>,
        no_blob: bool,
        own: Vec<OwnObject>,
    }

    type Shared = Rc<RefCell<FakeAuthority>>;

    impl Authority for Shared {
        fn confine(&mut self, own: &[OwnObject]) -> Result<u128> {
            self.borrow_mut().own = own.to_vec();
            Ok(0xCC)
        }
        fn address(&mut self, object: u128, _access: Access) -> Result<usize> {
            Ok(object as usize * 0x1000)
        }
        fn grant_read(&mut self, task: &str, files: &[(u128, u128)], listing: &[u8]) -> Result<(RoutineInfo, u128)> {
            let mut me = self.borrow_mut();
            if me.no_blob {
                bail!("caveat routine blob not built");
            }
            me.grants.push((task.to_string(), files.to_vec()));
            let n = me.grants.len() as u128;
            me.listings.push(serde_json::from_slice(listing).unwrap());
            Ok((RoutineInfo { object: 0x200 + n, context: 0x100 + n, entry: 0x20000, expires_at: None }, 0x300 + n))
        }
        fn routine(&mut self, _task: &str) -> Result<RoutineInfo> {
            if self.borrow().no_blob {
                bail!("caveat routine blob not built");
            }
            Ok(RoutineInfo { object: 0xA0, context: 0xC0, entry: 0x20000, expires_at: Some(1) })
        }
        fn add_entry(&mut self, _task: &str, entry: EntrySpec) -> Result<u32> {
            let mut me = self.borrow_mut();
            me.entries.push(entry);
            me.states.push(EntryState::default());
            Ok(me.entries.len() as u32 - 1)
        }
        fn new_slot(&mut self, _task: &str) -> Result<(u128, u128)> {
            let mut me = self.borrow_mut();
            me.slots += 1;
            Ok((0x9000 + me.slots, 0x7000 + me.slots))
        }
        fn routine_state(&mut self, _task: &str) -> Result<Vec<EntryState>> {
            Ok(self.borrow().states.clone())
        }
        fn end_task(&mut self, task: &str) -> Result<()> {
            self.borrow_mut().ended.push(task.to_string());
            Ok(())
        }
        fn delete_object(&mut self, id: u128) {
            self.borrow_mut().deleted.push(id);
        }
        fn task_objects(&self, task: &str) -> Vec<(String, u128, String)> {
            vec![("read context".to_string(), 0x101, format!("task {task}"))]
        }
    }

    fn manifest() -> Manifest {
        let mut m = Manifest::default();
        for (i, path) in ["README.md", "src/app.py", "src/util.py", "src/deep/x.py", ".env", "secrets/k.txt", "main.py"]
            .into_iter()
            .enumerate()
        {
            m.files.insert(path.to_string(), 0x10 + i as u128);
            m.tags.insert(0x10 + i as u128, 0x50 + i as u128);
        }
        m
    }

    fn broker(output: Value, prompts: Vec<&str>) -> (Broker<Shared>, Shared) {
        let authority = Rc::new(RefCell::new(FakeAuthority::default()));
        let minter = Minter::new(
            // Like a well-behaved classifier: only answers for the tools asked
            // about (granting anything else would get the whole proposal
            // rejected).
            Box::new(move |_: &str, tools: &[Tool]| -> Result<Value> {
                let mut out = output.clone();
                if let Some(grants) = out.get_mut("grants").and_then(Value::as_array_mut) {
                    grants.retain(|g| g["tool"].as_str().and_then(Tool::parse).is_some_and(|t| tools.contains(&t)));
                }
                Ok(out)
            }),
            AuditLog::new(None),
            Box::new(|_: &str| {}),
        );
        let mut prompts: Vec<String> = prompts.into_iter().map(String::from).collect();
        prompts.reverse();
        let mut broker = Broker::new(
            minter,
            authority.clone(),
            manifest(),
            Box::new(move || prompts.pop()),
            Box::new(|_: &str| {}),
        );
        assert!(broker.handle(json!({"op": "next_prompt"})).0["error"].as_str().unwrap().contains("not confined"));
        let own = json!([{"id": "c0de", "code": true}, {"id": "da7a", "code": false}]);
        assert_eq!(
            broker.handle(json!({"op": "confine", "objects": own})).0,
            json!({"context": format!("{:032x}", 0xCCu128)})
        );
        (broker, authority)
    }

    fn grants(items: Value) -> Value {
        json!({"reasoning": "r", "grants": items, "declined": []})
    }

    fn make_cav() -> Value {
        json!({"root": ".", "recursive": false, "allowed_suffixes": [".py"], "deny_names": [],
               "max_bytes": 100, "allow_dirs": false})
    }

    fn write_cav(paths: Value) -> Value {
        json!({"root": ".", "recursive": true, "allowed_suffixes": [], "deny_names": [],
               "max_bytes": 500, "paths": paths})
    }

    fn prepare(b: &mut Broker<Shared>, intent: &str, path: &str) -> Value {
        b.handle(json!({"op": "prepare", "intent": intent, "path": path})).0
    }

    // --- read ---------------------------------------------------------------------

    #[test]
    fn named_files_become_exactly_those_objects() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "read", "caveats":
                {"root": "src", "recursive": false, "deny_names": [], "paths": ["src/app.py"]}}])),
            vec!["what does src/app.py do"],
        );
        assert_eq!(b.handle(json!({"op": "next_prompt"})).0["prompt"], "what does src/app.py do");
        let (reply, _) = b.handle(json!({"op": "request_credentials", "tools": ["read"]}));
        let read = &reply["granted"]["read"];
        assert_eq!(read["files"], json!({"src/app.py": format!("{:032x}", 0x11u128)}));
        assert!(read.get("visible").is_none(), "names come only through the read tool");
        assert_eq!(read["listing"], format!("{:032x}", 0x301u128));
        assert_eq!(read["listing_entry"], 1);
        assert_eq!(auth.borrow().listings[0], json!(["src/app.py", "src/util.py"]));
        assert_eq!(read["entries"], json!({"src/app.py": 0}));
        assert_eq!(read["routine"], format!("{:032x}", 0x201u128));
        assert_eq!(read["context"], format!("{:032x}", 0x101u128));
        assert_eq!(read["entry_offset"], "20000");
        assert_eq!(auth.borrow().grants[0].1, vec![(0x11, 0x51)]);
    }

    #[test]
    fn deny_names_hide_files_entirely() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "read", "caveats": {"root": ".", "recursive": true,
                "deny_names": ["secrets"], "paths": ["README.md", "secrets/k.txt", ".env"]}}])),
            vec!["read everything"],
        );
        b.handle(json!({"op": "next_prompt"}));
        let (reply, _) = b.handle(json!({"op": "request_credentials", "tools": ["read"]}));
        let read = &reply["granted"]["read"];
        assert_eq!(read["files"].as_object().unwrap().keys().collect::<Vec<_>>(), vec!["README.md"]);
        let listing = auth.borrow().listings[0].clone();
        let visible = listing.as_array().unwrap();
        assert!(!visible.contains(&json!(".env")) && !visible.contains(&json!("secrets/k.txt")));
    }

    #[test]
    fn same_caveats_reuse_the_issued_context() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "read", "caveats":
                {"root": ".", "recursive": false, "deny_names": [], "paths": ["README.md"]}}])),
            vec!["p"],
        );
        b.handle(json!({"op": "next_prompt"}));
        let first = b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0;
        let second = b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0;
        assert_eq!(first, second);
        assert_eq!(auth.borrow().grants.len(), 1);
    }

    // --- asking the user -------------------------------------------------------------

    type Asked = Rc<RefCell<Vec<(String, String, bool)>>>;

    /// Answers every question with `answer`, and records them.
    fn answer(b: &mut Broker<Shared>, answer: bool) -> Asked {
        let asked = Asked::default();
        let sink = asked.clone();
        b.set_ask(Box::new(move |q: &Question| {
            sink.borrow_mut().push((q.path.to_string(), q.request.to_string(), q.made_by_agent));
            answer
        }));
        asked
    }

    fn read_path(b: &mut Broker<Shared>, path: &str) -> Value {
        b.handle(json!({"op": "request_credentials", "tools": ["read"], "path": path})).0
    }

    fn covered(reply: &Value) -> Vec<String> {
        reply["granted"]["read"]["files"].as_object().unwrap().keys().cloned().collect()
    }

    /// What the classifier says when the request names no file.
    fn vague_read() -> Value {
        json!({"tool": "read", "caveats": {"root": ".", "recursive": false, "deny_names": ["secrets"]}})
    }

    #[test]
    fn an_unclear_read_is_asked_about_once_a_session() {
        let recipe = json!({"root": ".", "recursive": false, "allowed_suffixes": [".txt"], "deny_names": [],
                            "max_bytes": 100, "allow_dirs": false});
        let (mut b, auth) = broker(
            grants(json!([{"tool": "make", "caveats": recipe}, vague_read()])),
            vec!["write a recipe", "state the contents of the .txt recipe", "read it again"],
        );
        let asked = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        prepare(&mut b, "write", "recipe.txt");
        auth.borrow_mut().states[0].status = DONE_MAKE;

        b.handle(json!({"op": "next_prompt"}));
        // Not asking for a file asks the user nothing.
        assert!(covered(&b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0).is_empty());
        assert!(asked.borrow().is_empty());
        let reply = read_path(&mut b, "./recipe.txt");
        assert_eq!(covered(&reply), vec!["recipe.txt"]);
        assert_eq!(auth.borrow().grants.last().unwrap().1, vec![(0x9001, 0x7001)]);
        // Allowed, so it stays covered for the task, with the same token.
        assert_eq!(read_path(&mut b, "recipe.txt"), reply);
        assert_eq!(b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0, reply);

        // A later task needs its own token, and gets it only on asking for the file.
        b.handle(json!({"op": "next_prompt"}));
        assert!(covered(&b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0).is_empty());
        assert_eq!(covered(&read_path(&mut b, "recipe.txt")), vec!["recipe.txt"]);
        let question = ("recipe.txt".to_string(), "state the contents of the .txt recipe".to_string(), true);
        assert_eq!(*asked.borrow(), vec![question]);
        let decisions: Vec<Value> =
            b.minter.audit().events().into_iter().filter(|e| e["event"] == "user_decision").collect();
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0]["allowed"], true);
    }

    #[test]
    fn a_no_lasts_for_the_task() {
        let (mut b, _) = broker(grants(json!([vague_read()])), vec!["one", "two"]);
        let asked = answer(&mut b, false);
        b.handle(json!({"op": "next_prompt"}));
        for _ in 0..2 {
            let reply = read_path(&mut b, "src/app.py");
            assert!(covered(&reply).is_empty());
            assert!(reply["refused"].as_str().unwrap().contains("user refused"));
        }
        assert_eq!(*asked.borrow(), vec![("src/app.py".to_string(), "one".to_string(), false)]);
        b.handle(json!({"op": "next_prompt"}));
        read_path(&mut b, "src/app.py");
        assert_eq!(asked.borrow().len(), 2);
    }

    #[test]
    fn refusals_and_covered_files_are_never_asked_about() {
        let (mut b, _) = broker(grants(json!([vague_read()])), vec!["p"]);
        let asked = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        for path in [".env", "secrets/k.txt", "missing.txt", "."] {
            assert!(covered(&read_path(&mut b, path)).is_empty(), "{path}");
        }

        let declined = json!({"reasoning": "r", "grants": [], "declined": [{"tool": "read", "reason": "not needed"}]});
        let (mut b, _) = broker(declined, vec!["p"]);
        let asked_declined = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(read_path(&mut b, "README.md")["declined"]["read"], "not needed");

        let mut named = vague_read();
        named["caveats"]["paths"] = json!(["README.md"]);
        let (mut b, _) = broker(grants(json!([named])), vec!["p"]);
        let asked_covered = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        // The request clearly named one file, so another is refused.
        for path in ["README.md", "main.py"] {
            assert_eq!(covered(&read_path(&mut b, path)), vec!["README.md"]);
        }

        for asked in [asked, asked_declined, asked_covered] {
            assert!(asked.borrow().is_empty());
        }
    }

    #[test]
    fn questions_are_limited_and_a_replaced_file_is_asked_about_again() {
        let (mut b, _) = broker(grants(json!([vague_read()])), vec!["one", "two", "three"]);
        let asked = answer(&mut b, true);
        for n in 0..9u128 {
            b.manifest.files.insert(format!("f{n}"), 0x100 + n);
        }
        b.handle(json!({"op": "next_prompt"}));
        for n in 0..9 {
            read_path(&mut b, &format!("f{n}"));
        }
        assert_eq!(asked.borrow().len(), MAX_QUESTIONS);
        assert!(read_path(&mut b, "f8")["refused"].as_str().unwrap().contains("already"));

        b.handle(json!({"op": "next_prompt"}));
        read_path(&mut b, "f0");
        assert_eq!(asked.borrow().len(), MAX_QUESTIONS);
        b.manifest.files.insert("f0".to_string(), 0x200);
        read_path(&mut b, "f0");
        assert_eq!(asked.borrow().len(), MAX_QUESTIONS + 1);
    }

    #[test]
    fn a_name_the_classifier_got_wrong_is_unclear() {
        let mut wrong = vague_read();
        wrong["caveats"]["paths"] = json!(["readme.txt"]);
        let (mut b, _) = broker(grants(json!([wrong])), vec!["p"]);
        let asked = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(covered(&read_path(&mut b, "README.md")), vec!["README.md"]);
        assert_eq!(asked.borrow().len(), 1);
    }

    fn vague_write(suffixes: Value) -> Value {
        json!({"tool": "write", "caveats": {"root": ".", "recursive": false, "allowed_suffixes": suffixes,
               "deny_names": ["secrets"], "max_bytes": 100}})
    }

    #[test]
    fn an_unclear_write_is_asked_about_and_gets_an_entry_for_that_file_only() {
        let (mut b, auth) =
            broker(grants(json!([vague_read(), vague_write(json!([]))])), vec!["tidy the app", "and again"]);
        let asked = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        // Allowing a read allows no write.
        read_path(&mut b, "src/app.py");
        let first = prepare(&mut b, "write", "src/app.py");
        assert_eq!(first["target"], format!("{:032x}", 0x11u128));
        assert_eq!(prepare(&mut b, "write", "src/app.py"), first);
        let entry = auth.borrow().entries[0];
        assert_eq!((entry.target, entry.tag, entry.ops, entry.max_bytes), (0x11, 0x51, OP_WRITE, 100));
        assert_eq!(asked.borrow().len(), 2);

        b.handle(json!({"op": "next_prompt"}));
        // A new task has a new routine, with no entries.
        auth.borrow_mut().entries.clear();
        auth.borrow_mut().states.clear();
        assert_eq!(prepare(&mut b, "write", "src/app.py")["tool"], "write");
        assert_eq!(auth.borrow().entries.len(), 1);
        assert_eq!(asked.borrow().len(), 2, "a yes lasts for the session");
    }

    #[test]
    fn a_refused_write_gets_no_entry() {
        let (mut b, auth) = broker(grants(json!([vague_write(json!([]))])), vec!["p"]);
        let asked = answer(&mut b, false);
        b.handle(json!({"op": "next_prompt"}));
        for _ in 0..2 {
            let reply = prepare(&mut b, "write", "main.py");
            assert!(reply["declined"].as_str().unwrap().contains("user refused"), "{reply}");
        }
        assert_eq!(asked.borrow().len(), 1);
        assert!(auth.borrow().entries.is_empty());
    }

    #[test]
    fn refused_changes_are_never_asked_about() {
        let named = json!({"tool": "write", "caveats": write_cav(json!(["src/app.py"]))});
        let new_only = json!({"tool": "delete", "caveats":
            {"root": ".", "files_only": true, "only_created_this_task": true}});
        for (grant, intent, path, why) in [
            (vague_write(json!([])), "write", ".env", "names no files"),
            (vague_write(json!([])), "write", "secrets/k.txt", "names no files"),
            (vague_write(json!([".py"])), "write", "README.md", "names no files"),
            (named, "write", "main.py", "not one of"),
            (new_only.clone(), "delete", "main.py", "names no files"),
            (new_only, "delete", "missing.py", "names no files"),
            (vague_read(), "write", "main.py", "r"), // write not granted at all
            (vague_read(), "delete", "main.py", "r"),
            (vague_write(json!([])), "write", "new.py", "r"), // nor making files
        ] {
            let (mut b, auth) = broker(grants(json!([grant])), vec!["p"]);
            let asked = answer(&mut b, true);
            b.handle(json!({"op": "next_prompt"}));
            let reply = prepare(&mut b, intent, path);
            assert!(reply["declined"].as_str().unwrap().contains(why), "{intent} {path}: {reply}");
            assert!(asked.borrow().is_empty() && auth.borrow().entries.is_empty(), "{intent} {path}");
        }
    }

    #[test]
    fn an_unclear_delete_is_asked_about() {
        let delete = json!({"tool": "delete", "caveats":
            {"root": ".", "files_only": true, "only_created_this_task": false}});
        let (mut b, auth) = broker(grants(json!([delete])), vec!["delete the readme"]);
        let asked = answer(&mut b, true);
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(prepare(&mut b, "delete", "README.md")["tool"], "delete");
        assert_eq!(asked.borrow().len(), 1);
        let entry = auth.borrow().entries[0];
        assert_eq!((entry.target, entry.ops, entry.max_uses), (0x10, OP_DELETE, 1));
    }

    #[test]
    fn without_a_way_to_ask_the_answer_is_no() {
        let (mut b, _) = broker(grants(json!([vague_read()])), vec!["p"]);
        b.handle(json!({"op": "next_prompt"}));
        assert!(read_path(&mut b, "README.md")["refused"].is_string());
    }

    // --- write / make / delete -----------------------------------------------------

    #[test]
    fn make_checks_the_path_then_gets_a_single_use_entry() {
        let (mut b, auth) = broker(grants(json!([{"tool": "make", "caveats": make_cav()}])), vec!["write a script"]);
        b.handle(json!({"op": "next_prompt"}));
        for (path, why) in [
            ("run.sh", "does not end in"),
            ("src/new.py", "only covers files directly"),
            // These exist, so they need write, which wasn't granted.
            ("README.md", "r"),
            ("main.py", "r"),
        ] {
            let reply = prepare(&mut b, "write", path);
            assert!(reply["declined"].as_str().unwrap().contains(why), "{path}: {reply}");
        }
        let reply = prepare(&mut b, "write", "convert.py");
        assert_eq!(reply["tool"], "make");
        assert_eq!(reply["entry"], 0);
        assert_eq!(reply["entry_offset"], "20000");
        let entry = auth.borrow().entries[0];
        assert_eq!((entry.ops, entry.max_uses, entry.max_bytes), (OP_MAKE, 1, 100));
        assert_eq!((entry.target, entry.tag), (0x9001, 0x7001));
    }

    #[test]
    fn a_made_file_joins_the_workspace_and_can_then_be_written() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "make", "caveats": make_cav()},
                          {"tool": "write", "caveats": {"root": ".", "recursive": false,
                           "allowed_suffixes": [".py"], "deny_names": [], "max_bytes": 100}}])),
            vec!["write a script"],
        );
        b.handle(json!({"op": "next_prompt"}));
        prepare(&mut b, "write", "convert.py");
        // Before the routine runs, writing needs a made file: still declined.
        assert!(prepare(&mut b, "write", "README.md")["declined"].is_string());

        auth.borrow_mut().states[0].status = DONE_MAKE; // the routine made it
        let reply = prepare(&mut b, "write", "convert.py");
        assert_eq!(reply["tool"], "write");
        assert_eq!(reply["target"], format!("{:032x}", 0x9001u128));
        assert_eq!(b.manifest().files["convert.py"], 0x9001);
        // The bound write covers only the made file.
        assert!(prepare(&mut b, "write", "src/app.py")["declined"].is_string());
    }

    #[test]
    fn a_refused_rewrite_says_the_file_was_already_made() {
        let (mut b, auth) = broker(grants(json!([{"tool": "make", "caveats": make_cav()}])), vec!["write a script"]);
        b.handle(json!({"op": "next_prompt"}));
        prepare(&mut b, "write", "convert.py");
        auth.borrow_mut().states[0].status = DONE_MAKE;
        let reply = prepare(&mut b, "write", "convert.py");
        assert_eq!(reply["tool"], "write");
        let reason = reply["declined"].as_str().unwrap();
        assert!(reason.contains("you created it earlier in this task"), "{reply}");
        // A file that was there before the task gets the plain refusal.
        let reply = prepare(&mut b, "write", "main.py");
        assert!(!reply["declined"].as_str().unwrap().contains("you created it"), "{reply}");
    }

    #[test]
    fn make_is_single_use_and_goes_back_to_the_classifier() {
        let (mut b, auth) = broker(grants(json!([{"tool": "make", "caveats": make_cav()}])), vec!["p"]);
        b.handle(json!({"op": "next_prompt"}));
        prepare(&mut b, "write", "a.py");
        prepare(&mut b, "write", "b.py");
        let audit = b.minter.audit().events();
        let proposals = audit.iter().filter(|e| e["event"] == "mint").count();
        assert_eq!(proposals, 2);
        assert_eq!(auth.borrow().entries.len(), 2, "each new file is its own entry");
    }

    #[test]
    fn writes_to_named_files_reuse_one_entry() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "write", "caveats": write_cav(json!(["src/app.py"]))}])),
            vec!["fix src/app.py"],
        );
        b.handle(json!({"op": "next_prompt"}));
        let first = prepare(&mut b, "write", "src/app.py");
        let second = prepare(&mut b, "write", "./src//app.py");
        assert_eq!(first, second);
        assert_eq!(auth.borrow().entries.len(), 1);
        let entry = auth.borrow().entries[0];
        assert_eq!((entry.target, entry.tag, entry.ops), (0x11, 0x51, OP_WRITE));
        assert!(prepare(&mut b, "write", "src/util.py")["declined"].as_str().unwrap().contains("not one of"));
    }

    #[test]
    fn deletes_respect_created_this_task_and_are_reclaimed_at_task_end() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "make", "caveats": make_cav()},
                          {"tool": "delete", "caveats": {"root": ".", "files_only": true,
                           "only_created_this_task": true}}])),
            vec!["p", "q"],
        );
        b.handle(json!({"op": "next_prompt"}));
        prepare(&mut b, "write", "tmp.py");
        auth.borrow_mut().states[0].status = DONE_MAKE;
        // Bound to the files made this task, so an older file isn't covered.
        let refused = prepare(&mut b, "delete", "README.md");
        assert!(refused["declined"].as_str().unwrap().contains("not one of"), "{refused}");
        assert!(prepare(&mut b, "delete", ".env")["declined"].as_str().unwrap().contains("denied"));
        let ok = prepare(&mut b, "delete", "tmp.py");
        assert_eq!(ok["tool"], "delete");
        auth.borrow_mut().states[1].status = DONE_DELETE;
        b.handle(json!({"op": "next_prompt"}));
        assert!(!b.manifest().files.contains_key("tmp.py"));
        assert_eq!(auth.borrow().deleted, vec![0x9001]);
    }

    #[test]
    fn no_blob_means_reads_are_declined() {
        let (mut b, auth) = broker(
            grants(json!([{"tool": "read", "caveats":
                {"root": ".", "recursive": false, "deny_names": [], "paths": ["README.md"]}}])),
            vec!["p"],
        );
        auth.borrow_mut().no_blob = true;
        b.handle(json!({"op": "next_prompt"}));
        let reply = b.handle(json!({"op": "request_credentials", "tools": ["read"]})).0;
        assert!(reply["declined"]["read"].as_str().unwrap().contains("not built"), "{reply}");
    }

    #[test]
    fn no_blob_means_every_write_is_declined() {
        let (mut b, auth) = broker(grants(json!([{"tool": "make", "caveats": make_cav()}])), vec!["p"]);
        auth.borrow_mut().no_blob = true;
        b.handle(json!({"op": "next_prompt"}));
        let reply = prepare(&mut b, "write", "a.py");
        assert!(reply["declined"].as_str().unwrap().contains("not built"));
        assert!(auth.borrow().entries.is_empty());
    }

    // --- telling the user ----------------------------------------------------------------

    type Seen = Rc<RefCell<Vec<TokenNotice>>>;

    fn watch(b: &mut Broker<Shared>) -> Seen {
        let seen = Seen::default();
        let sink = seen.clone();
        b.set_notify(Box::new(move |notice| sink.borrow_mut().push(notice.clone())));
        seen
    }

    fn issued(notice: &TokenNotice) -> &IssuedToken {
        match notice {
            TokenNotice::Issued(token) => token,
            other => panic!("not issued: {other:?}"),
        }
    }

    #[test]
    fn each_token_is_shown_once_as_it_is_enforced() {
        let grant = |mut grant: Value| {
            grant["reason"] = json!("SECRET why");
            grant
        };
        let (mut b, auth) = broker(
            grants(json!([grant(json!({"tool": "make", "caveats": make_cav()})), grant(vague_read()),
                          grant(vague_write(json!([])))])),
            vec!["write a script"],
        );
        let seen = watch(&mut b);
        b.handle(json!({"op": "next_prompt"}));
        let mut replies = vec![read_path(&mut b, "new.py"), prepare(&mut b, "write", "new.py")];
        {
            let seen = seen.borrow();
            assert_eq!(seen.len(), 2);
            let (read, make) = (issued(&seen[0]), issued(&seen[1]));
            assert!(read.files.is_empty() && read.listed > 0);
            assert_eq!((make.tool, &make.files[..]), (Tool::Make, &["new.py".to_string()][..]));
            // The final limits, not the proposal's.
            assert_eq!((make.caveats.max_uses, make.caveats.max_bytes), (Some(1), Some(100)));
            assert_eq!(make.adjusted, [Adjustment::AgentChoseName, Adjustment::OneFilePerToken]);
            assert_eq!(make.reason, "SECRET why");
            // That of the routine's own token, which had already run out.
            assert_eq!(make.expires, Some(Duration::ZERO));
        }
        auth.borrow_mut().states[0].status = DONE_MAKE;
        for _ in 0..2 {
            replies.push(read_path(&mut b, "new.py"));
            replies.push(prepare(&mut b, "write", "new.py"));
        }
        let seen = seen.borrow();
        assert_eq!(seen.len(), 4, "using a token again shows nothing");
        let (first, second) = (issued(&seen[0]), issued(&seen[2]));
        let extends = Adjustment::Extends { id: first.id.clone(), added: vec!["new.py".to_string()] };
        assert_eq!(second.adjusted, [Adjustment::OnlyFilesMadeNow, extends]);
        assert_eq!(issued(&seen[3]).adjusted, [Adjustment::OnlyFilesMadeNow]);
        for reply in replies {
            assert!(!reply.to_string().contains("SECRET"), "{reply}");
        }
        let mints = b.minter.audit().events().into_iter().filter(|e| e["event"] == "mint").collect::<Vec<_>>();
        assert_eq!(mints.len(), 4);
        assert_eq!(mints[1]["reason"], "SECRET why");
        assert_eq!(mints[1]["adjusted"], json!(["the agent chose the name", "one file per token"]));
    }

    #[test]
    fn what_the_user_allowed_is_not_credited_to_the_classifier() {
        let (mut b, _) = broker(grants(json!([vague_read(), vague_write(json!([]))])), vec!["p"]);
        answer(&mut b, true);
        let seen = watch(&mut b);
        b.handle(json!({"op": "next_prompt"}));
        read_path(&mut b, "README.md");
        prepare(&mut b, "write", "main.py");
        let allowed = |path: &str| Adjustment::UserAllowed(vec![path.to_string()]);
        let seen = seen.borrow();
        assert_eq!(issued(&seen[0]).adjusted, [Adjustment::OnlyFilesMadeNow, allowed("README.md")]);
        assert_eq!(issued(&seen[1]).adjusted, [allowed("main.py")]);
    }

    #[test]
    fn refusals_are_shown_once_and_not_without_end() {
        let named = json!({"tool": "write", "caveats": write_cav(json!(["src/app.py"]))});
        let (mut b, _) = broker(grants(json!([named])), vec!["p", "q"]);
        let seen = watch(&mut b);
        b.handle(json!({"op": "next_prompt"}));
        for _ in 0..3 {
            prepare(&mut b, "delete", "main.py");
            prepare(&mut b, "write", "main.py");
        }
        {
            let seen = seen.borrow();
            assert_eq!(seen.len(), 2);
            assert!(matches!(&seen[0], TokenNotice::Refused { tool: Tool::Delete, path: None, .. }));
            assert!(matches!(&seen[1], TokenNotice::Refused { tool: Tool::Write, path: Some(p), .. } if p == "main.py"));
        }
        for n in 0..40u128 {
            b.manifest.files.insert(format!("f{n}"), 0x100 + n);
            prepare(&mut b, "write", &format!("f{n}"));
        }
        assert_eq!(seen.borrow().len(), MAX_REFUSALS_SHOWN + 1);
        assert_eq!(seen.borrow().last(), Some(&TokenNotice::RefusalsHidden));
        let audited = b.minter.audit().events().iter().filter(|e| e["event"] == "refuse").count();
        assert_eq!(audited, 41);
        // Tokens still are.
        prepare(&mut b, "write", "src/app.py");
        assert_eq!(issued(seen.borrow().last().unwrap()).files, ["src/app.py"]);
    }

    // --- the agent itself -----------------------------------------------------------------

    #[test]
    fn the_agent_is_confined_once_to_the_objects_it_names() {
        let (mut b, auth) = broker(json!({}), vec!["one"]);
        assert_eq!(
            auth.borrow().own,
            [OwnObject { id: 0xc0de, code: true }, OwnObject { id: 0xda7a, code: false }]
        );
        let again = b.handle(json!({"op": "confine", "objects": [{"id": "1", "code": false}]})).0;
        assert!(again["error"].as_str().unwrap().contains("already"));
        assert_eq!(auth.borrow().own.len(), 2);
    }

    #[test]
    fn the_agents_output_cannot_control_the_terminal() {
        let (mut b, _) = broker(json!({}), vec![]);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let sink = seen.clone();
        b.set_output(Box::new(move |stderr, text| sink.borrow_mut().push((stderr, text.to_string()))));
        b.handle(json!({"op": "output", "stderr": true, "text": "a\u{1b}[2J\rb\tc\u{202e}\n"}));
        assert_eq!(*seen.borrow(), [(true, "a[2Jb\tc\n".to_string())]);
    }

    // --- model calls ----------------------------------------------------------------------

    #[test]
    fn model_calls_need_a_task_and_are_limited_per_task() {
        let (mut b, _) = broker(json!({}), vec!["one", "two"]);
        let call = json!({"op": "model_complete", "prompt": "hi", "max_tokens": 10});
        b.handle(json!({"op": "next_prompt"}));
        assert!(b.handle(call.clone()).0["error"].as_str().unwrap().contains("no model"));

        let (mut b, _) = broker(json!({}), vec!["one", "two"]);
        let outputs = (0..9).map(|n| n.to_string()).collect();
        b.set_model(Arc::new(crate::model::FakeModelClient::new(outputs)), 2);
        assert_eq!(b.handle(json!({"op": "model_info"})).0, json!({"chat": false}));
        assert!(b.handle(call.clone()).0["error"].as_str().unwrap().contains("no task"));
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(b.handle(call.clone()).0, json!({"text": "0"}));
        for bad in [json!({"op": "model_complete"}), json!({"op": "model_chat", "messages": 1})] {
            assert!(b.handle(bad).0["error"].is_string());
        }
        assert_eq!(b.handle(call.clone()).0, json!({"text": "1"}));
        assert!(b.handle(call.clone()).0["error"].as_str().unwrap().contains("all of its 2"));
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(b.handle(call).0, json!({"text": "2"}));
    }

    // --- negative-test mode -------------------------------------------------------------

    #[test]
    fn attack_targets_need_attack_mode_and_list_revoked_objects() {
        let (mut b, _) = broker(json!({}), vec!["one", "two"]);
        b.handle(json!({"op": "next_prompt"}));
        assert!(b.handle(json!({"op": "attack_targets"})).0["error"].is_string());

        b.set_attack_mode(true);
        let reply = b.handle(json!({"op": "attack_targets"})).0;
        let targets = reply["targets"].as_array().unwrap();
        assert!(targets.iter().any(|t| t["label"] == "file README.md"));
        assert!(targets.iter().all(|t| !t["label"].as_str().unwrap().starts_with("previous")));

        b.handle(json!({"op": "next_prompt"}));
        let reply = b.handle(json!({"op": "attack_targets"})).0;
        let previous: Vec<&Value> = reply["targets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|t| t["label"].as_str().unwrap().starts_with("previous task"))
            .collect();
        assert_eq!(previous.len(), 1);
        assert!(previous[0]["note"].as_str().unwrap().starts_with("REVOKED"));
    }

    // --- tasks and errors ------------------------------------------------------------

    #[test]
    fn each_prompt_ends_the_previous_task_and_eof_exits() {
        let (mut b, auth) = broker(json!({}), vec!["one", "two"]);
        let first = b.handle(json!({"op": "next_prompt"})).0["task"].clone();
        b.handle(json!({"op": "next_prompt"}));
        assert_eq!(auth.borrow().ended, vec![first.as_str().unwrap().to_string()]);
        let (reply, keep_going) = b.handle(json!({"op": "next_prompt"}));
        assert_eq!(reply, json!({"exit": true}));
        assert!(!keep_going);
        assert_eq!(auth.borrow().ended.len(), 2);
    }

    #[test]
    fn bad_requests_get_error_replies_and_keep_serving() {
        let (mut b, _) = broker(json!({}), vec!["p"]);
        for request in [
            json!({"op": "request_credentials", "tools": ["read"]}), // no task yet
            json!({"op": "prepare", "intent": "write", "path": "a.py"}), // no task yet
            json!({"op": "nope"}),
            json!("not an object"),
        ] {
            let (reply, keep_going) = b.handle(request);
            assert!(reply["error"].is_string() && keep_going);
        }
        b.handle(json!({"op": "next_prompt"}));
        for tools in [json!([]), json!(["read", "read"]), json!(["shell"]), json!("read")] {
            let (reply, _) = b.handle(json!({"op": "request_credentials", "tools": tools}));
            assert!(reply["error"].is_string(), "{tools}");
        }
        for (intent, path) in [("rename", json!("a.py")), ("write", json!("../x")), ("write", json!(7))] {
            let reply = b.handle(json!({"op": "prepare", "intent": intent, "path": path})).0;
            assert!(reply["error"].is_string(), "{intent} {path}");
        }
    }
}
