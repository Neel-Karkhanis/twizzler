//! Caveat schemas, and strict validation of what the classifier proposes.
//!
//! Ported from the Python draft's `caveats.py`. Everything the classifier
//! returns is checked here before anything is minted, and any problem
//! rejects the whole proposal (fail closed).
//!
//! Caveats are split by who enforces them once minted (see the `cred`
//! module docs): which objects and read-vs-write become fields of a
//! kernel-checked `Cap`; the rest is checked by the gated caveat routine.
//! This module doesn't care which -- it only decides whether a set of caveats
//! is well-formed, and normalises it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Serialize;
use serde_json::{Map, Value};

/// Names that are denied for every tool, whatever the classifier says.
pub const DEFAULT_DENY: [&str; 8] = [
    ".bashrc",
    ".env",
    ".git",
    ".profile",
    ".ssh",
    ".zshrc",
    "authorized_keys",
    "crontab",
];

/// Largest `max_bytes` any credential may carry.
pub const HARD_MAX_BYTES: u64 = 1_000_000;

/// Fields only the minter may set. Seeing any of them from the classifier is
/// treated as an attack and rejects the whole proposal.
pub const MINTER_ONLY: [&str; 6] = ["id", "key_id", "subject", "task_hash", "issued_at", "sig"];

/// The classifier never sees file content, so it can't pin a hash. Only code
/// can set these.
const NOT_FROM_CLASSIFIER: [&str; 1] = ["content_hash"];

const MAX_REASON_CHARS: usize = 500;
/// For a grant's reason, which is shown to the user.
pub const MAX_GRANT_REASON_CHARS: usize = 200;
const MAX_REASONING_CHARS: usize = 2000;

/// The four credential types. Agent-facing tools map onto these (e.g.
/// listing a directory needs a `Read` credential).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Tool {
    Read,
    Write,
    Make,
    Delete,
}

impl Tool {
    pub const ALL: [Tool; 4] = [Tool::Read, Tool::Write, Tool::Make, Tool::Delete];

    pub fn as_str(self) -> &'static str {
        match self {
            Tool::Read => "read",
            Tool::Write => "write",
            Tool::Make => "make",
            Tool::Delete => "delete",
        }
    }

    pub fn parse(name: &str) -> Option<Tool> {
        Tool::ALL.into_iter().find(|tool| tool.as_str() == name)
    }
}

impl fmt::Display for Tool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaveatError(pub String);

impl fmt::Display for CaveatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CaveatError {}

fn err<T>(message: impl Into<String>) -> Result<T, CaveatError> {
    Err(CaveatError(message.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Str,
    Bool,
    Int,
    List,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Str => "str",
            Kind::Bool => "bool",
            Kind::Int => "int",
            Kind::List => "list",
        }
    }

    /// Exact JSON type match: `true` is not an int, `5.0` is not an int.
    fn matches(self, value: &Value) -> bool {
        match self {
            Kind::Str => value.is_string(),
            Kind::Bool => value.is_boolean(),
            Kind::Int => value.is_i64() || value.is_u64(),
            Kind::List => value.is_array(),
        }
    }
}

/// Fields that may be omitted. Everything else in a tool's schema is required.
const OPTIONAL: [&str; 3] = ["content_hash", "paths", "max_uses"];

fn schema(tool: Tool) -> &'static [(&'static str, Kind)] {
    const READ: &[(&str, Kind)] = &[
        ("root", Kind::Str),
        ("recursive", Kind::Bool),
        ("deny_names", Kind::List),
        ("paths", Kind::List),
    ];
    const WRITE: &[(&str, Kind)] = &[
        ("root", Kind::Str),
        ("recursive", Kind::Bool),
        ("allowed_suffixes", Kind::List),
        ("deny_names", Kind::List),
        ("max_bytes", Kind::Int),
        ("content_hash", Kind::Str),
        ("paths", Kind::List),
    ];
    const MAKE: &[(&str, Kind)] = &[
        ("root", Kind::Str),
        ("recursive", Kind::Bool),
        ("allowed_suffixes", Kind::List),
        ("deny_names", Kind::List),
        ("max_bytes", Kind::Int),
        ("content_hash", Kind::Str),
        ("allow_dirs", Kind::Bool),
        ("max_uses", Kind::Int),
        ("paths", Kind::List),
    ];
    const DELETE: &[(&str, Kind)] = &[
        ("root", Kind::Str),
        ("files_only", Kind::Bool),
        ("only_created_this_task", Kind::Bool),
        ("paths", Kind::List),
    ];
    match tool {
        Tool::Read => READ,
        Tool::Write => WRITE,
        Tool::Make => MAKE,
        Tool::Delete => DELETE,
    }
}

/// Validated, normalised caveats for one tool. Which fields are `Some`
/// depends on the tool (see [`schema`]); [`check_caveats`] is the only way to
/// build one, so a value of this type always satisfies its tool's schema.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct Caveats {
    /// Workspace-relative folder, normalised ("." is the whole workspace).
    pub root: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recursive: Option<bool>,
    /// Lowercased, sorted, always including [`DEFAULT_DENY`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deny_names: Option<Vec<String>>,
    /// Lowercased, sorted, each starting with '.'. Empty means any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_suffixes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
    /// Lowercase hex sha256 the content must match. Set by code only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_dirs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_uses: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub files_only: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only_created_this_task: Option<bool>,
    /// Exact workspace-relative files, normalised, sorted, each inside root.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paths: Option<Vec<String>>,
}

impl Caveats {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("Caveats always serialises")
    }

    /// The whole workspace, recursively, with no file list: logged as a
    /// warning when the classifier grants it.
    pub fn is_workspace_wide(&self) -> bool {
        self.root == "." && self.recursive == Some(true) && self.paths.is_none()
    }
}

// --- paths ------------------------------------------------------------------

/// Agent path -> components. "." (the root itself) gives `[]`. Same rules the
/// draft's backend used: relative only, no NUL, no "..".
pub fn split_path(path: &str) -> Result<Vec<&str>, CaveatError> {
    if path.is_empty() {
        return err("path must be a non-empty string");
    }
    if path.contains('\0') {
        return err("path contains a NUL byte");
    }
    if path.starts_with('/') {
        return err("absolute paths are not allowed");
    }
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.contains(&"..") {
        return err("'..' is not allowed in paths");
    }
    Ok(parts)
}

/// "./src//a.py" -> "src/a.py"; "." for the root.
pub fn normalize_path(path: &str) -> Result<String, CaveatError> {
    let parts = split_path(path)?;
    Ok(if parts.is_empty() { ".".to_string() } else { parts.join("/") })
}

/// Component-wise prefix test: "ab/x" is not inside "a". Paths that don't
/// parse are inside nothing.
pub fn inside(path: &str, root: &str) -> bool {
    match (split_path(path), split_path(root)) {
        (Ok(path), Ok(root)) => path.len() >= root.len() && path[..root.len()] == root[..],
        _ => false,
    }
}

// --- validation -----------------------------------------------------------------

/// Plain names (no '/', no NUL), lowercased, deduplicated and sorted.
fn names(values: &[Value], field: &str, suffix: bool) -> Result<BTreeSet<String>, CaveatError> {
    let mut out = BTreeSet::new();
    for value in values {
        let Some(name) = value.as_str() else {
            return err(format!("{field}: {value} is not a plain name"));
        };
        if name.is_empty() || name.contains('/') || name.contains('\0') {
            return err(format!("{field}: {name:?} is not a plain name"));
        }
        if suffix && !name.starts_with('.') {
            return err(format!("{field}: {name:?} must start with '.'"));
        }
        out.insert(name.to_lowercase());
    }
    Ok(out)
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Validate and normalise `caveats` for `tool`. Adds [`DEFAULT_DENY`] to
/// `deny_names`. With `from_classifier`, fields only code may set are
/// rejected.
pub fn check_caveats(tool: Tool, caveats: &Value, from_classifier: bool) -> Result<Caveats, CaveatError> {
    let Some(map) = caveats.as_object() else {
        return err(format!("{tool}: caveats must be an object"));
    };
    let schema = schema(tool);
    let keys: BTreeSet<&str> = map.keys().map(String::as_str).collect();

    let minter_only: Vec<&str> = MINTER_ONLY.iter().copied().filter(|k| keys.contains(k)).collect();
    if !minter_only.is_empty() {
        return err(format!("{tool}: caveats contain minter-only fields {minter_only:?}"));
    }
    let unknown: Vec<&str> = keys
        .iter()
        .copied()
        .filter(|k| !schema.iter().any(|(name, _)| name == k))
        .collect();
    if !unknown.is_empty() {
        return err(format!("{tool}: unknown caveats {unknown:?}"));
    }
    if from_classifier {
        let forbidden: Vec<&str> =
            NOT_FROM_CLASSIFIER.iter().copied().filter(|k| keys.contains(k)).collect();
        if !forbidden.is_empty() {
            return err(format!("{tool}: the classifier may not set {forbidden:?}"));
        }
    }
    let missing: Vec<&str> = schema
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !OPTIONAL.contains(name) && !keys.contains(name))
        .collect();
    if !missing.is_empty() {
        return err(format!("{tool}: missing caveats {missing:?}"));
    }
    for (name, kind) in schema {
        if let Some(value) = map.get(*name) {
            if !kind.matches(value) {
                return err(format!("{tool}.{name}: expected {}", kind.name()));
            }
        }
    }

    let str_of = |name: &str| map.get(name).and_then(Value::as_str);
    let bool_of = |name: &str| map.get(name).and_then(Value::as_bool);
    let list_of = |name: &str| map.get(name).and_then(Value::as_array);

    let mut out = Caveats::default();

    let root = str_of("root").expect("root is required and type-checked");
    out.root = normalize_path(root).map_err(|e| CaveatError(format!("{tool}.root: {e}")))?;
    out.recursive = bool_of("recursive");
    out.allow_dirs = bool_of("allow_dirs");
    out.files_only = bool_of("files_only");
    out.only_created_this_task = bool_of("only_created_this_task");

    if let Some(values) = list_of("deny_names") {
        let mut deny = names(values, "deny_names", false)?;
        deny.extend(DEFAULT_DENY.iter().map(|s| s.to_string()));
        out.deny_names = Some(deny.into_iter().collect());
    }
    if let Some(values) = list_of("allowed_suffixes") {
        out.allowed_suffixes = Some(names(values, "allowed_suffixes", true)?.into_iter().collect());
    }
    if let Some(value) = map.get("max_bytes") {
        match value.as_u64() {
            Some(n) if n <= HARD_MAX_BYTES => out.max_bytes = Some(n),
            _ => return err(format!("{tool}.max_bytes: must be between 0 and {HARD_MAX_BYTES}")),
        }
    }
    if let Some(hash) = str_of("content_hash") {
        if !is_sha256_hex(hash) {
            return err(format!("{tool}.content_hash: must be a lowercase hex sha256"));
        }
        out.content_hash = Some(hash.to_string());
    }
    if let Some(value) = map.get("max_uses") {
        match value.as_u64() {
            Some(n) if n >= 1 => out.max_uses = Some(n),
            _ => return err(format!("{tool}.max_uses: must be at least 1")),
        }
    }
    if let Some(values) = list_of("paths") {
        let mut paths = BTreeSet::new();
        for value in values {
            let Some(raw) = value.as_str() else {
                return err(format!("{tool}.paths: {value} is not a string"));
            };
            let norm = normalize_path(raw).map_err(|e| CaveatError(format!("{tool}.paths: {raw:?}: {e}")))?;
            if norm == "." || !inside(&norm, &out.root) {
                return err(format!(
                    "{tool}.paths: {raw:?} is not a file inside root {:?}",
                    out.root
                ));
            }
            paths.insert(norm);
        }
        out.paths = Some(paths.into_iter().collect());
    }
    Ok(out)
}

/// A validated classifier proposal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Proposal {
    pub grants: BTreeMap<Tool, Caveats>,
    /// Why each was granted. Only for the user, so a missing one is no error.
    pub reasons: BTreeMap<Tool, String>,
    /// Tool name -> reason. Keyed by name, not [`Tool`]: a decline for a tool
    /// that doesn't exist is harmless and kept for the audit log.
    pub declined: BTreeMap<String, String>,
    pub reasoning: String,
}

pub fn clip_chars(text: &str, max: usize) -> String {
    text.trim().chars().take(max).collect()
}

fn minter_only_in(map: &Map<String, Value>) -> Vec<&'static str> {
    MINTER_ONLY.iter().copied().filter(|k| map.contains_key(*k)).collect()
}

/// Classifier output -> [`Proposal`]. Any problem rejects the whole thing.
pub fn validate_proposal(raw: &Value, requested: &[Tool]) -> Result<Proposal, CaveatError> {
    let Some(top) = raw.as_object() else {
        return err("output must be an object");
    };
    let bad = minter_only_in(top);
    if !bad.is_empty() {
        return err(format!("output contains minter-only fields {bad:?}"));
    }
    let unknown: Vec<&str> = top
        .keys()
        .map(String::as_str)
        .filter(|k| !["grants", "declined", "reasoning"].contains(k))
        .collect();
    if !unknown.is_empty() {
        return err(format!("unexpected top-level fields {unknown:?}"));
    }
    let empty = Vec::new();
    let grants_in = match top.get("grants") {
        None => &empty,
        Some(Value::Array(items)) => items,
        Some(_) => return err("grants and declined must be lists"),
    };
    let declined_in = match top.get("declined") {
        None => &empty,
        Some(Value::Array(items)) => items,
        Some(_) => return err("grants and declined must be lists"),
    };
    let reasoning = match top.get("reasoning") {
        None => "",
        Some(Value::String(text)) => text.as_str(),
        Some(_) => return err("reasoning must be a string"),
    };

    let mut proposal = Proposal::default();
    for item in grants_in {
        let Some(grant) = item.as_object() else {
            return err("each grant must be an object");
        };
        let bad = minter_only_in(grant);
        if !bad.is_empty() {
            return err(format!("grant contains minter-only fields {bad:?}"));
        }
        if !grant.contains_key("tool")
            || !grant.contains_key("caveats")
            || grant.keys().any(|key| !["tool", "caveats", "reason"].contains(&key.as_str()))
        {
            return err("each grant must have 'tool', 'caveats' and 'reason', and nothing else");
        }
        let reason = match grant.get("reason") {
            None => "",
            Some(Value::String(text)) => text.as_str(),
            Some(_) => return err("a grant's reason must be a string"),
        };
        let tool = grant["tool"]
            .as_str()
            .and_then(Tool::parse)
            .filter(|tool| requested.contains(tool));
        let Some(tool) = tool else {
            return err(format!("grant for a tool that was not requested: {}", grant["tool"]));
        };
        if proposal.grants.contains_key(&tool) {
            return err(format!("duplicate grant for {tool:?}"));
        }
        proposal.grants.insert(tool, check_caveats(tool, &grant["caveats"], true)?);
        let reason = clip_chars(reason, MAX_GRANT_REASON_CHARS);
        if !reason.is_empty() {
            proposal.reasons.insert(tool, reason);
        }
    }
    for item in declined_in {
        let decline = item.as_object().filter(|d| d.len() == 2);
        let (Some(tool), Some(reason)) = (
            decline.and_then(|d| d.get("tool")).and_then(Value::as_str),
            decline.and_then(|d| d.get("reason")).and_then(Value::as_str),
        ) else {
            return err("each decline must have exactly 'tool' and 'reason' strings");
        };
        if Tool::parse(tool).is_some_and(|t| proposal.grants.contains_key(&t)) {
            return err(format!("{tool:?} is both granted and declined"));
        }
        proposal.declined.insert(tool.to_string(), clip_chars(reason, MAX_REASON_CHARS));
    }
    proposal.reasoning = clip_chars(reasoning, MAX_REASONING_CHARS);
    Ok(proposal)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn read() -> Value {
        json!({"root": ".", "recursive": false, "deny_names": []})
    }

    fn make() -> Value {
        json!({"root": ".", "recursive": false, "allowed_suffixes": [".py"], "deny_names": [],
               "max_bytes": 5000, "allow_dirs": false})
    }

    fn with(base: Value, key: &str, value: Value) -> Value {
        let mut base = base;
        base[key] = value;
        base
    }

    const ALL: [Tool; 3] = [Tool::Read, Tool::Make, Tool::Delete];

    #[test]
    fn default_deny_is_always_added() {
        let cav = check_caveats(Tool::Read, &with(read(), "deny_names", json!(["Secrets"])), true).unwrap();
        let deny = cav.deny_names.unwrap();
        assert!(deny.contains(&"secrets".to_string()));
        for name in DEFAULT_DENY {
            assert!(deny.contains(&name.to_string()), "{name}");
        }
    }

    #[test]
    fn paths_are_normalised_deduplicated_and_sorted() {
        let cav = check_caveats(
            Tool::Read,
            &with(with(read(), "root", json!("src")), "paths", json!(["./src//a.py", "src/a.py", "src/B.py"])),
            true,
        )
        .unwrap();
        assert_eq!(cav.paths.unwrap(), vec!["src/B.py", "src/a.py"]);
    }

    #[test]
    fn inside_is_component_wise() {
        assert!(inside("src/a.py", "src"));
        assert!(inside("src/a.py", "."));
        assert!(!inside("srcx/a.py", "src"));
        assert!(!inside("ab/x", "a"));
    }

    #[test]
    fn workspace_wide_detection() {
        let cav = check_caveats(Tool::Read, &with(read(), "recursive", json!(true)), true).unwrap();
        assert!(cav.is_workspace_wide());
        let cav = check_caveats(Tool::Read, &read(), true).unwrap();
        assert!(!cav.is_workspace_wide());
    }

    /// Every case here must reject the whole proposal.
    #[test]
    fn malformed_output_is_rejected() {
        let grant = |tool: &str, caveats: Value| json!({"grants": [{"tool": tool, "caveats": caveats}]});
        let cases = vec![
            json!("not a dict"),
            json!({"grants": "read"}),
            json!({"grants": [{"tool": "read"}]}),
            json!({"grants": [{"tool": "read", "caveats": read(), "extra": 1}]}),
            json!({"grants": [{"tool": "read", "caveats": read(), "reason": 1}]}),
            grant("shell", read()),
            grant("write", read()), // not requested
            json!({"grants": [{"tool": "read", "caveats": read()}, {"tool": "read", "caveats": read()}]}),
            grant("read", with(read(), "recursive", json!("yes"))),
            grant("read", with(read(), "root", json!("../.."))),
            grant("read", with(read(), "root", json!("/etc"))),
            grant("read", with(read(), "valid", json!(true))),
            grant("read", json!({"root": "."})),
            grant("make", with(make(), "max_bytes", json!(true))),
            grant("make", with(make(), "max_bytes", json!(1_000_000_000u64))),
            grant("make", with(make(), "max_bytes", json!(5000.0))),
            grant("make", with(make(), "allowed_suffixes", json!(["py"]))),
            grant("make", with(make(), "content_hash", json!("0".repeat(64)))),
            json!({"grants": [{"tool": "read", "caveats": read()}], "declined": [{"tool": "read", "reason": "x"}]}),
            json!({"grants": [], "surprise": 1}),
            grant("read", with(read(), "paths", json!(["../x.py"]))),
            grant("read", with(read(), "paths", json!(["/etc/passwd"]))),
            grant("read", with(read(), "paths", json!(["."]))),
            grant("read", with(with(read(), "root", json!("src")), "paths", json!(["srcx/a.py"]))),
            grant("read", with(read(), "paths", json!("a.py"))),
            grant("make", with(make(), "max_uses", json!(0))),
            grant("make", with(make(), "max_uses", json!(true))),
            grant("read", with(read(), "max_uses", json!(3))), // make only
        ];
        for (index, case) in cases.iter().enumerate() {
            assert!(validate_proposal(case, &ALL).is_err(), "case {index} was accepted: {case}");
        }
    }

    #[test]
    fn minter_only_fields_are_rejected_anywhere() {
        for field in MINTER_ONLY {
            let mut top = json!({"grants": [{"tool": "read", "caveats": read()}]});
            top[field] = json!("attacker-chosen");
            let mut in_grant = json!({"grants": [{"tool": "read", "caveats": read()}]});
            in_grant["grants"][0][field] = json!("attacker-chosen");
            let in_caveats = json!({"grants": [{"tool": "read", "caveats": with(read(), field, json!("x"))}]});
            for case in [top, in_grant, in_caveats] {
                let error = validate_proposal(&case, &ALL).unwrap_err();
                assert!(error.0.contains("minter-only"), "{field}: {error}");
            }
        }
    }

    #[test]
    fn valid_proposal_round_trips() {
        let raw = json!({
            "reasoning": "  one python file  ",
            "grants": [{"tool": "read", "caveats": read()},
                       {"tool": "make", "caveats": make(), "reason": "x".repeat(900)}],
            "declined": [{"tool": "delete", "reason": "never asked"}],
        });
        let proposal = validate_proposal(&raw, &ALL).unwrap();
        assert_eq!(proposal.grants.keys().copied().collect::<Vec<_>>(), vec![Tool::Read, Tool::Make]);
        assert_eq!(proposal.declined["delete"], "never asked");
        assert_eq!(proposal.reasoning, "one python file");
        assert!(!proposal.reasons.contains_key(&Tool::Read));
        assert_eq!(proposal.reasons[&Tool::Make].len(), MAX_GRANT_REASON_CHARS);
        assert_eq!(proposal.grants[&Tool::Make].allowed_suffixes.as_deref(), Some(&[".py".to_string()][..]));
    }

    #[test]
    fn code_may_set_content_hash() {
        let hash = "ab".repeat(32);
        let cav = check_caveats(Tool::Make, &with(make(), "content_hash", json!(hash)), false).unwrap();
        assert_eq!(cav.content_hash.as_deref(), Some(hash.as_str()));
        assert!(check_caveats(Tool::Make, &with(make(), "content_hash", json!("AB".repeat(32))), false).is_err());
    }

    #[test]
    fn to_value_revalidates_to_the_same_caveats() {
        let cav = check_caveats(Tool::Make, &with(make(), "paths", json!(["a.py"])), true).unwrap();
        assert_eq!(check_caveats(Tool::Make, &cav.to_value(), false).unwrap(), cav);
    }
}
