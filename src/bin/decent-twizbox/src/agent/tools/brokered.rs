//! The agent under `twizbox-broker` (`--broker`).
//!
//! In broker mode the read tools (`list_files`, `read_file`, `search`) never
//! touch the filesystem. Each call asks the broker for this task's read
//! credential, attaches the GATED context it names, and has the read tool it
//! names read the sealed workspace objects. The agent can't read them itself:
//! the context's READ capabilities only work inside the tool, and the kernel
//! only lets the agent into the tool at its entry, with that context attached.
//! Without the token the call faults. Nothing on this side checks permissions --
//! the harness only avoids asking for files the credential doesn't cover, so
//! the normal path is never refused.
//!
//! Writes (`write_file`, `patch_file`) go through the task's caveat routine:
//! the broker checks the path against the task's credential and adds a
//! permission entry, the agent attaches the task's GATED context, and calls
//! the routine's gated entry, which checks the entry and does the write. The
//! agent itself has no write access to any workspace file.
//!
//! Even file names come through a gate: the broker seals the listing a read
//! credential shows, and only the read tool can read it.
//!
//! None of this could be skipped by going around it: the whole program is confined
//! (see `confine`), so what isn't granted, files or not, is refused by the kernel.
//!
//! State lives in a thread-local, not in `Agent`: delegated child agents
//! (`tool_delegate`) build their own `Agent` on the same thread and must share
//! the same broker session.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use twizzler::object::ObjID;
use twizzler_abi::syscall::sys_sctx_attach;
use twizzler_rt_abi::error::{NamingError, TwzError};

use super::confine;
use crate::cred::caveats::{Tool, inside, normalize_path, split_path};
use crate::cred::channel::ChannelIds;
use crate::cred::client::{BrokerClient, BrokeredModel};
use crate::cred::routine::{GatedTool, OP_MAKE, OP_READ, OP_WRITE};

/// The only tools there are in broker mode, besides the attack tools. Everything
/// else is refused, so a tool added to the agent has no effect there until it is
/// given a brokered version.
pub const TOOLS: [&str; 7] =
    ["list_files", "read_file", "search", "write_file", "patch_file", "current_dir", "delegate"];

struct Session {
    /// Shared with [`BrokeredModel`], which is called from another thread.
    client: Arc<Mutex<BrokerClient>>,
    /// Contexts already attached to this thread (attach is per context, and
    /// attaching twice is an error).
    attached: BTreeSet<ObjID>,
    /// This task's caveat routine, once a write has been prepared:
    /// used by the `call_routine` attack tool.
    routine: Option<GatedTool>,
    /// The same for the last read tool granted this task.
    read_tool: Option<GatedTool>,
}

impl Session {
    fn client(&self) -> Result<MutexGuard<'_, BrokerClient>> {
        self.client.lock().map_err(|_| anyhow!("the broker channel failed earlier"))
    }
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Connect to the broker, confine this program (see `confine`), and return the
/// model the broker provides. Call once, on the thread that runs the agent.
pub fn connect(ids: ChannelIds) -> Result<BrokeredModel> {
    let client = Arc::new(Mutex::new(BrokerClient::connect(ids)?));
    let context = {
        let mut client = client.lock().map_err(|_| anyhow!("the broker channel failed"))?;
        let own = confine::own_objects(&client.channel_addresses())?;
        client.confine(&own)?
    };
    SESSION.with(|s| *s.borrow_mut() = Some(Session { client: client.clone(), attached: BTreeSet::new(), routine: None, read_tool: None }));
    confine::enter(hex_id(&Value::String(context))?)?;
    BrokeredModel::new(client)
}

/// Have the broker print `text`. Returns whether there is one.
pub fn print(stderr: bool, text: &str) -> bool {
    SESSION.with(|s| {
        // Can't print while a request is being made, which nothing here does.
        let Ok(s) = s.try_borrow() else { return true };
        let Some(session) = s.as_ref() else { return false };
        if let Ok(mut client) = session.client() {
            // Nowhere to report a failure to.
            let _ = client.output(stderr, text);
        }
        true
    })
}

/// Whether this thread is running under the broker.
pub fn active() -> bool {
    SESSION.with(|s| s.borrow().is_some())
}

/// The next prompt from the broker, or `None` to exit. Ends the previous
/// task; the broker revokes its contexts, and the kernel detaches them.
pub fn next_prompt() -> Result<Option<String>> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        session.attached.clear();
        session.routine = None;
        session.read_tool = None;
        session.client()?.next_prompt()
    })
}

/// Attach `context` to this thread unless it already is.
fn attach(session: &mut Session, context: ObjID) -> Result<()> {
    if !session.attached.contains(&context) {
        match sys_sctx_attach(context) {
            Ok(()) | Err(TwzError::Naming(NamingError::AlreadyBound)) => {}
            Err(error) => bail!("failed to attach context {context}: {error:?}"),
        }
        session.attached.insert(context);
    }
    Ok(())
}

/// Write `content` to `path` through the task's caveat routine. Returns which
/// tool the broker granted ("write" for an existing file, "make" for a new
/// one). A declined permission is an `Err` carrying the broker's reason.
pub fn write(path: &str, content: &[u8]) -> Result<&'static str> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        let reply = session.client()?.prepare("write", path)?;
        let tool = match reply["tool"].as_str() {
            Some("make") => "make",
            Some("write") => "write",
            _ => bail!("broker reply names no tool"),
        };
        if let Some(reason) = reply["declined"].as_str() {
            bail!("no {tool} permission for {path}: {reason}");
        }
        let context = hex_id(&reply["context"])?;
        let target = address(&reply["target_address"])?;
        let entry = reply["entry"].as_u64().ok_or_else(|| anyhow!("broker reply has no entry"))? as u32;
        let routine = gated_tool(&reply)?;
        attach(session, context)?;
        session.routine = Some(routine);
        let op = if tool == "make" { OP_MAKE } else { OP_WRITE };
        routine.call(target, op, entry, content)?;
        Ok(tool)
    })
}

/// Negative tests (`call_routine`): call this task's caveat routine, or its read
/// tool, with whatever entry, target, op and content the caller likes, bypassing
/// the broker's path checks entirely. The routine's own checks are what's being
/// tested. Needs a write (or a read) to have been done this task, so that the
/// tool exists and its context is attached. Returns how many bytes it read.
pub fn call_routine_raw(read_tool: bool, entry: u32, target: ObjID, op: u32, content: &[u8]) -> Result<usize> {
    let tool = SESSION.with(|s| {
        s.borrow().as_ref().and_then(|session| if read_tool { session.read_tool } else { session.routine })
    });
    let Some(tool) = tool else {
        bail!("no such tool this task yet: do a write (or, for the read tool, a read) first");
    };
    let target = address_of(target).ok_or_else(|| anyhow!("the broker has not mapped {target}, and this process can't"))?;
    if op == OP_READ {
        return tool.read(target, entry).map(|bytes| bytes.len());
    }
    tool.call(target, op, entry, content).map(|()| 0)
}

/// Every object id the broker reports for negative tests (empty unless the
/// broker runs with `--attack-tools`).
pub fn attack_targets() -> Vec<(String, ObjID, String)> {
    attack_reply()
        .iter()
        .filter_map(|t| {
            let id = hex_id(&t["objid"]).ok()?;
            Some((t["label"].as_str()?.to_string(), id, t["note"].as_str().unwrap_or("").to_string()))
        })
        .collect()
}

fn attack_reply() -> Vec<Value> {
    let reply = SESSION.with(|s| {
        let mut s = s.borrow_mut();
        s.as_mut().map(|session| session.client()?.attack_targets())
    });
    match reply {
        Some(Ok(mut reply)) => reply["targets"].as_array_mut().map(std::mem::take).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Where the broker has mapped one of the attack targets.
pub fn address_of(object: ObjID) -> Option<usize> {
    let targets = attack_reply();
    let target = targets.iter().find(|t| hex_id(&t["objid"]).is_ok_and(|id| id == object))?;
    address(&target["address"]).ok()
}

/// This task's read credential, attached and ready to use.
pub struct ReadGrant {
    tool: GatedTool,
    /// Each covered file's address, and its entry in the tool's record.
    pub files: Files,
    /// The sealed listing and its entry.
    listing: (usize, u32),
    /// Why the file asked for isn't covered, if the user was asked about it.
    refused: Option<String>,
}

fn hex_id(value: &Value) -> Result<ObjID> {
    let text = value.as_str().ok_or_else(|| anyhow!("broker sent a non-string object id"))?;
    Ok(ObjID::from(u128::from_str_radix(text, 16).map_err(|_| anyhow!("broker sent a bad object id {text:?}"))?))
}

fn address(value: &Value) -> Result<usize> {
    value.as_u64().map(|address| address as usize).ok_or_else(|| anyhow!("broker sent no address"))
}

/// The gated tool a broker reply describes.
fn gated_tool(reply: &Value) -> Result<GatedTool> {
    let entry_offset = reply["entry_offset"]
        .as_str()
        .and_then(|hex| usize::from_str_radix(hex, 16).ok())
        .ok_or_else(|| anyhow!("broker reply has no entry offset"))?;
    Ok(GatedTool { start: address(&reply["tool_address"])?, entry_offset })
}

/// Ask the broker for this task's read credential and attach its context.
/// The broker answers repeat requests from its cache, so calling this per
/// tool call is cheap.
/// `path` is the file about to be read, if any: if the request didn't clearly name
/// it, the broker asks the user.
pub fn read_grant(path: Option<&str>) -> Result<ReadGrant> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        let reply = session.client()?.request_credentials(&[Tool::Read], path)?;
        if let Some(reason) = reply["declined"].get("read").and_then(Value::as_str) {
            bail!("no read credential for this task: {reason}");
        }
        let grant = &reply["granted"]["read"];
        if !grant.is_object() {
            bail!("broker granted nothing for read");
        }
        let context = hex_id(&grant["context"])?;
        let tool = gated_tool(grant)?;
        attach(session, context)?;
        session.read_tool = Some(tool);
        let mut files = BTreeMap::new();
        for (path, start) in grant["addresses"].as_object().into_iter().flatten() {
            let entry = grant["entries"][path.as_str()]
                .as_u64()
                .ok_or_else(|| anyhow!("broker reply has no entry for {path}"))?;
            files.insert(path.clone(), (address(start)?, entry as u32));
        }
        let listing_entry =
            grant["listing_entry"].as_u64().ok_or_else(|| anyhow!("broker reply has no listing entry"))?;
        let listing = (address(&grant["listing_address"])?, listing_entry as u32);
        let refused = reply["refused"].as_str().map(str::to_string);
        Ok(ReadGrant { tool, files, listing, refused })
    })
}

impl ReadGrant {
    /// Read a covered file, through the read tool.
    pub fn read(&self, path: &str) -> Result<Vec<u8>> {
        let Some(&(id, entry)) = self.files.get(path) else {
            if let Some(reason) = &self.refused {
                bail!("{reason}; don't retry");
            }
            return Err(not_readable(&self.files, &self.visible()?, path));
        };
        self.tool.read(id, entry).map_err(|error| anyhow!("can't read {path}: {error:#}"))
    }

    /// The paths this credential shows, covered or not, through the read tool.
    pub fn visible(&self) -> Result<Vec<String>> {
        let (id, entry) = self.listing;
        let listing = self.tool.read(id, entry).map_err(|error| anyhow!("can't list files: {error:#}"))?;
        Ok(serde_json::from_slice(&listing)?)
    }
}

type Files = BTreeMap<String, (usize, u32)>;

/// The workspace-relative form of a tool's path argument ("." for the root).
pub fn workspace_path(raw: &str) -> Result<String> {
    let raw = raw.trim().trim_start_matches("./");
    let raw = if raw.is_empty() || raw == "/" { "." } else { raw };
    normalize_path(raw).map_err(|error| anyhow!("{error}"))
}

/// `list_files` over the visible set: the entries directly under `dir`.
pub fn list(covered: &Files, visible: &[String], dir: &str) -> String {
    let depth = split_path(dir).map(|parts| parts.len()).unwrap_or(0);
    let mut dirs = BTreeSet::new();
    let mut files = BTreeSet::new();
    for path in visible {
        if path == dir || !inside(path, dir) {
            continue;
        }
        let parts = split_path(path).unwrap_or_default();
        let child = parts[..=depth].join("/");
        if parts.len() > depth + 1 {
            dirs.insert(child);
        } else {
            files.insert(child);
        }
    }
    if dirs.is_empty() && files.is_empty() {
        return "(empty, or nothing under this path is visible to this task's read credential)".to_string();
    }
    dirs.iter()
        .map(|d| format!("[D] {d}"))
        .chain(files.iter().map(|f| {
            let note = if covered.contains_key(f) { "" } else { "  (not readable this task)" };
            format!("[F] {f}{note}")
        }))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Why a path can't be opened, for the model.
fn not_readable(covered: &Files, visible: &[String], path: &str) -> anyhow::Error {
    if visible.iter().any(|p| p == path) {
        let covered: Vec<&str> = covered.keys().map(String::as_str).collect();
        anyhow!(
            "{path} exists but this task's read credential doesn't cover it (it covers: {}). \
             The credential was scoped to your request; don't retry, tell the user.",
            if covered.is_empty() { "no files".to_string() } else { covered.join(", ") }
        )
    } else {
        anyhow!("{path} is not in the workspace, or not visible to this task's read credential")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> (Files, Vec<String>) {
        let covered = [("src/app.py".to_string(), (0x4000_0000, 0))].into();
        (covered, ["README.md", "src/app.py", "src/util.py", "src/deep/x.py"].map(String::from).to_vec())
    }

    #[test]
    fn list_shows_direct_children_and_marks_uncovered_files() {
        let (covered, visible) = files();
        assert_eq!(list(&covered, &visible, "."), "[D] src\n[F] README.md  (not readable this task)");
        assert_eq!(
            list(&covered, &visible, "src"),
            "[D] src/deep\n[F] src/app.py\n[F] src/util.py  (not readable this task)"
        );
        assert!(list(&covered, &visible, "nope").starts_with("(empty"));
    }

    #[test]
    fn workspace_paths_normalise() {
        assert_eq!(workspace_path("./src//app.py").unwrap(), "src/app.py");
        assert_eq!(workspace_path("").unwrap(), ".");
        assert_eq!(workspace_path("/").unwrap(), ".");
        assert!(workspace_path("../x").is_err());
    }

    #[test]
    fn not_readable_distinguishes_visible_from_unknown() {
        let (covered, visible) = files();
        assert!(not_readable(&covered, &visible, "src/util.py").to_string().contains("covers: src/app.py"));
        assert!(not_readable(&covered, &visible, "missing.py").to_string().contains("not in the workspace"));
    }
}
