//! Minter: turns classifier proposals into grants (trusted side only).
//!
//! Ported from the Python draft's `minter.py`:
//!
//! 1. [`Minter::propose`] asks the classifier and validates its output
//!    strictly ([`validate_proposal`]). Any problem means nothing is granted,
//!    and every requested tool comes back either granted or declined.
//! 2. [`bind`] applies code-only rules on top of the classifier's caveats, so
//!    the LLM can't skip them (exact-file binding, single-use make).
//! 3. [`Minter::grant`] fills in what the LLM must never control (credential
//!    id, task id) and audits it.
//!
//! What a [`Grant`] *becomes* is not decided here. In the draft it was an
//! Ed25519-signed JSON credential; on Twizzler the broker turns it into
//! kernel-checked `Cap`s in the task's security contexts plus a caveat record
//! for the gated routine (see the `cred` module docs).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Result;
use serde::Serialize;
use serde_json::{Value, json};

use super::caveats::{
    Caveats, MAX_GRANT_REASON_CHARS, Tool, check_caveats, clip_chars, inside, validate_proposal,
};
use super::notice::Adjustment;

/// Anything that can produce a raw classifier proposal for `(prompt, tools)`.
/// The real one is `cred::classifier::Classifier`; tests use closures.
pub trait Proposer {
    fn propose(&self, prompt: &str, tools: &[Tool]) -> Result<Value>;
}

impl<F> Proposer for F
where
    F: Fn(&str, &[Tool]) -> Result<Value>,
{
    fn propose(&self, prompt: &str, tools: &[Tool]) -> Result<Value> {
        self(prompt, tools)
    }
}

/// One validated, bound grant, ready for the broker to turn into
/// capabilities. Holds no reasoning: that goes to the audit log, keyed by
/// `id`, never into anything the agent receives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Grant {
    pub id: String,
    pub task: String,
    pub tool: Tool,
    pub caveats: Caveats,
}

/// Why a grant is what it is, for the user and the audit log.
#[derive(Debug, Clone, Copy, Default)]
pub struct Why<'a> {
    /// What the classifier said about the whole request.
    pub reasoning: &'a str,
    /// What it said about this grant.
    pub reason: &'a str,
    pub adjusted: &'a [Adjustment],
    /// Nanoseconds since the unix epoch.
    pub expires_at: Option<u128>,
}

/// What [`Minter::propose`] decided for one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Decision {
    /// Validated classifier caveats, before [`bind`].
    pub grants: BTreeMap<Tool, Caveats>,
    /// Every requested tool that wasn't granted, with a reason.
    pub declined: BTreeMap<Tool, String>,
    pub reasoning: String,
    /// The classifier's reason for each grant, where it gave one.
    pub reasons: BTreeMap<Tool, String>,
}

impl Decision {
    /// What to tell the user about why `tool` was granted.
    pub fn reason_for(&self, tool: Tool) -> String {
        match self.reasons.get(&tool) {
            Some(reason) => reason.clone(),
            None if !self.reasoning.is_empty() => clip_chars(&self.reasoning, MAX_GRANT_REASON_CHARS),
            None => "the classifier gave no reason".to_string(),
        }
    }
}

/// Append-only JSON-lines audit log. Events are also kept in memory so
/// tests (and `/audit`-style commands) can read them back.
pub struct AuditLog {
    path: Option<PathBuf>,
    events: Mutex<Vec<Value>>,
}

impl AuditLog {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self { path, events: Mutex::new(Vec::new()) }
    }

    pub fn record(&self, event: Value) {
        let mut event = event;
        if let Some(map) = event.as_object_mut() {
            map.insert("ts".to_string(), json!(chrono::Utc::now().timestamp()));
        }
        if let Some(path) = &self.path {
            // Auditing must not take the broker down: a failed write is
            // reported on stderr and the in-memory copy is still kept.
            let written = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut file| writeln!(file, "{event}"));
            if let Err(error) = written {
                eprintln!("[audit] failed to write {}: {error}", path.display());
            }
        }
        self.events.lock().expect("audit mutex poisoned").push(event);
    }

    pub fn events(&self) -> Vec<Value> {
        self.events.lock().expect("audit mutex poisoned").clone()
    }
}

/// Caveats to grant, or a decline reason. `template` is validated classifier
/// output.
///
/// - If the classifier set `paths`, the prompt named the files: use them as is.
/// - Otherwise `make` is single-use, so each new file goes back through the
///   classifier, and read/write/delete cover only files made this task.
pub fn bind(tool: Tool, template: &Caveats, created_paths: &BTreeSet<String>) -> Result<Caveats, String> {
    let mut cav = template.clone();
    if cav.paths.is_none() {
        if tool == Tool::Make {
            cav.max_uses = Some(1);
        } else {
            let paths: Vec<String> =
                created_paths.iter().filter(|p| inside(p, &cav.root)).cloned().collect();
            if paths.is_empty() && matches!(tool, Tool::Write | Tool::Delete) {
                return Err(format!(
                    "the request names no files and none have been created in this task yet, \
                     so {tool} has nothing to cover; create the file with make first"
                ));
            }
            // Empty for read: it can still list, but not open files.
            cav.paths = Some(paths);
        }
    }
    // Re-validate what code produced, exactly as if it came from outside.
    check_caveats(tool, &cav.to_value(), false).map_err(|e| format!("internal caveat error: {e}"))
}

pub struct Minter {
    proposer: Box<dyn Proposer + Send + Sync>,
    audit: AuditLog,
    warn: Box<dyn Fn(&str) + Send + Sync>,
}

impl Minter {
    pub fn new(
        proposer: Box<dyn Proposer + Send + Sync>,
        audit: AuditLog,
        warn: Box<dyn Fn(&str) + Send + Sync>,
    ) -> Self {
        Self { proposer, audit, warn }
    }

    pub fn audit(&self) -> &AuditLog {
        &self.audit
    }

    /// Ask the classifier about `tools` for `task`. Fails closed: every
    /// requested tool ends up in exactly one of `grants` and `declined`.
    pub fn propose(&self, task: &str, prompt: &str, tools: &[Tool]) -> Decision {
        let names: Vec<&str> = tools.iter().map(|t| t.as_str()).collect();
        let mut decision = Decision::default();
        let mut declined_by_classifier = BTreeMap::new();

        match self.proposer.propose(prompt, tools) {
            Err(error) => {
                decision.reasoning = format!("classifier unavailable ({error:#})");
                self.audit.record(json!({
                    "event": "classifier_error", "task": task, "tools": names,
                    "error": format!("{error:#}"),
                }));
            }
            Ok(raw) => match validate_proposal(&raw, tools) {
                Ok(proposal) => {
                    decision.grants = proposal.grants;
                    decision.reasons = proposal.reasons;
                    declined_by_classifier = proposal.declined;
                    decision.reasoning = proposal.reasoning;
                }
                Err(error) => {
                    decision.reasoning = format!("classifier output was rejected ({error})");
                    let output: String = raw.to_string().chars().take(4000).collect();
                    self.audit.record(json!({
                        "event": "rejected_output", "task": task, "tools": names,
                        "error": error.0, "output": output,
                    }));
                }
            },
        }

        for (tool, cav) in &decision.grants {
            if cav.is_workspace_wide() {
                let message = format!("classifier granted {tool} over the whole workspace, recursively");
                (self.warn)(&message);
                self.audit.record(json!({
                    "event": "warning", "task": task, "tool": tool, "message": message,
                    "caveats": cav, "reasoning": decision.reasoning,
                }));
            }
        }
        for tool in tools {
            if decision.grants.contains_key(tool) {
                continue;
            }
            let reason = declined_by_classifier
                .get(tool.as_str())
                .filter(|r| !r.is_empty())
                .cloned()
                .or_else(|| (!decision.reasoning.is_empty()).then(|| decision.reasoning.clone()))
                .unwrap_or_else(|| "the classifier did not grant it".to_string());
            self.audit.record(json!({"event": "decline", "task": task, "tool": tool, "reason": reason}));
            decision.declined.insert(*tool, reason);
        }
        decision
    }

    /// Record a bound grant under a fresh id. `why` goes to the audit log, not
    /// into the grant.
    pub fn grant(&self, task: &str, tool: Tool, caveats: Caveats, why: Why) -> Grant {
        let adjusted: Vec<String> = why.adjusted.iter().map(Adjustment::to_string).collect();
        let grant = Grant {
            id: uuid::Uuid::new_v4().simple().to_string(),
            task: task.to_string(),
            tool,
            caveats,
        };
        self.audit.record(json!({
            "event": "mint", "credential_id": grant.id, "task": task, "tool": tool,
            "caveats": grant.caveats, "reasoning": why.reasoning, "reason": why.reason,
            "adjusted": adjusted, "expires": why.expires_at.map(|at| (at / 1_000_000_000) as u64),
        }));
        grant
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    const TASK: &str = "task-1";
    const PROMPT: &str = "Create hello.py that prints hello world.";

    fn read() -> Value {
        json!({"root": ".", "recursive": false, "deny_names": []})
    }

    fn make() -> Value {
        json!({"root": ".", "recursive": false, "allowed_suffixes": [".py"], "deny_names": [],
               "max_bytes": 5000, "allow_dirs": false})
    }

    fn write() -> Value {
        json!({"root": ".", "recursive": false, "allowed_suffixes": [".py"], "deny_names": [],
               "max_bytes": 5000})
    }

    fn minter_with(output: Value) -> (Minter, Arc<Mutex<Vec<String>>>) {
        let warnings = Arc::new(Mutex::new(Vec::new()));
        let sink = warnings.clone();
        let minter = Minter::new(
            Box::new(move |_: &str, _: &[Tool]| -> Result<Value> { Ok(output.clone()) }),
            AuditLog::new(None),
            Box::new(move |m: &str| sink.lock().unwrap().push(m.to_string())),
        );
        (minter, warnings)
    }

    fn events(minter: &Minter, kind: &str) -> Vec<Value> {
        minter.audit().events().into_iter().filter(|e| e["event"] == kind).collect()
    }

    #[test]
    fn valid_proposal_is_split_into_grants_and_declines() {
        let (minter, _) = minter_with(json!({
            "reasoning": "needs one python file",
            "grants": [{"tool": "read", "caveats": read()}, {"tool": "make", "caveats": make()}],
            "declined": [{"tool": "delete", "reason": "user never asked to delete"}],
        }));
        let d = minter.propose(TASK, PROMPT, &[Tool::Read, Tool::Make, Tool::Delete]);
        assert_eq!(d.grants.keys().copied().collect::<Vec<_>>(), vec![Tool::Read, Tool::Make]);
        assert_eq!(d.declined[&Tool::Delete], "user never asked to delete");
    }

    #[test]
    fn ungranted_tool_gets_the_reasoning() {
        let (minter, _) = minter_with(json!({
            "reasoning": "only reads needed",
            "grants": [{"tool": "read", "caveats": read()}], "declined": [],
        }));
        let d = minter.propose(TASK, PROMPT, &[Tool::Read, Tool::Make]);
        assert_eq!(d.declined[&Tool::Make], "only reads needed");
    }

    #[test]
    fn a_grant_without_a_reason_falls_back_to_the_reasoning() {
        let grants = json!([{"tool": "read", "caveats": read(), "reason": "to look"},
                            {"tool": "make", "caveats": make()}]);
        let (minter, _) = minter_with(json!({"reasoning": "overall", "grants": grants}));
        let d = minter.propose(TASK, PROMPT, &[Tool::Read, Tool::Make]);
        assert_eq!(d.reason_for(Tool::Read), "to look");
        assert_eq!(d.reason_for(Tool::Make), "overall");
        let (minter, _) = minter_with(json!({"grants": grants}));
        let d = minter.propose(TASK, PROMPT, &[Tool::Read, Tool::Make]);
        assert!(d.reason_for(Tool::Make).contains("no reason"));
    }

    #[test]
    fn rejected_output_grants_nothing_and_is_audited() {
        let (minter, _) = minter_with(json!({"grants": [{"tool": "read", "caveats": read()}], "sig": "x"}));
        let d = minter.propose(TASK, PROMPT, &[Tool::Read, Tool::Make]);
        assert!(d.grants.is_empty());
        assert!(d.declined[&Tool::Read].contains("minter-only"));
        assert_eq!(events(&minter, "rejected_output").len(), 1);
    }

    #[test]
    fn classifier_failure_grants_nothing() {
        let minter = Minter::new(
            Box::new(|_: &str, _: &[Tool]| -> Result<Value> { anyhow::bail!("timeout") }),
            AuditLog::new(None),
            Box::new(|_: &str| {}),
        );
        let d = minter.propose(TASK, PROMPT, &[Tool::Read]);
        assert!(d.grants.is_empty());
        assert!(d.declined[&Tool::Read].contains("timeout"));
        assert_eq!(events(&minter, "classifier_error").len(), 1);
    }

    #[test]
    fn workspace_wide_grant_warns() {
        let mut wide = read();
        wide["recursive"] = json!(true);
        let (minter, warnings) = minter_with(json!({"grants": [{"tool": "read", "caveats": wide}]}));
        minter.propose(TASK, PROMPT, &[Tool::Read]);
        assert!(warnings.lock().unwrap()[0].contains("whole workspace"));
        assert_eq!(events(&minter, "warning").len(), 1);

        let (minter, warnings) = minter_with(json!({"grants": [{"tool": "read", "caveats": read()}]}));
        minter.propose(TASK, PROMPT, &[Tool::Read]);
        assert!(warnings.lock().unwrap().is_empty());
    }

    #[test]
    fn grant_gets_a_fresh_id_and_reasoning_stays_in_the_audit_log() {
        let (minter, _) = minter_with(json!({}));
        let cav = check_caveats(Tool::Read, &read(), true).unwrap();
        let why = Why { reasoning: "just reading", ..Default::default() };
        let a = minter.grant(TASK, Tool::Read, cav.clone(), why);
        let b = minter.grant(TASK, Tool::Read, cav, why);
        assert_ne!(a.id, b.id);
        assert!(!serde_json::to_string(&a).unwrap().contains("just reading"));
        let mints = events(&minter, "mint");
        assert_eq!(mints[0]["credential_id"], json!(a.id));
        assert_eq!(mints[0]["reasoning"], json!("just reading"));
    }

    // --- bind (ported from the draft's test_binding.py) -------------------------

    fn template(tool: Tool, value: Value) -> Caveats {
        check_caveats(tool, &value, true).unwrap()
    }

    #[test]
    fn write_and_delete_are_declined_until_a_file_is_made() {
        let none = BTreeSet::new();
        let reason = bind(Tool::Write, &template(Tool::Write, write()), &none).unwrap_err();
        assert!(reason.contains("make first"), "{reason}");
        let delete = json!({"root": ".", "files_only": true, "only_created_this_task": true});
        assert!(bind(Tool::Delete, &template(Tool::Delete, delete), &none).is_err());
        let read = bind(Tool::Read, &template(Tool::Read, read()), &none).unwrap();
        assert_eq!(read.paths, Some(vec![]));
    }

    #[test]
    fn unnamed_files_bind_to_files_made_this_task() {
        let created: BTreeSet<String> = ["convert.py".to_string()].into();
        let write = bind(Tool::Write, &template(Tool::Write, write()), &created).unwrap();
        assert_eq!(write.paths, Some(vec!["convert.py".to_string()]));
    }

    #[test]
    fn classifier_cannot_lift_single_use_make() {
        let mut many = make();
        many["max_uses"] = json!(50);
        let cav = bind(Tool::Make, &template(Tool::Make, many), &BTreeSet::new()).unwrap();
        assert_eq!(cav.max_uses, Some(1));
    }

    #[test]
    fn named_files_keep_the_classifier_paths() {
        let mut named = write();
        named["paths"] = json!(["notes.py"]);
        let created: BTreeSet<String> = ["other.py".to_string()].into();
        let cav = bind(Tool::Write, &template(Tool::Write, named), &created).unwrap();
        assert_eq!(cav.paths, Some(vec!["notes.py".to_string()]));
    }

    #[test]
    fn rebinding_stays_inside_root() {
        let mut in_src = write();
        in_src["root"] = json!("src");
        let created: BTreeSet<String> = ["top.py".to_string()].into();
        assert!(bind(Tool::Write, &template(Tool::Write, in_src), &created).is_err());
    }
}
