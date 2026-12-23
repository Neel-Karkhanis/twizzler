//! The gated caveat routine: shared layout, and how the agent calls it.
//!
//! Each task that is granted write/make/delete gets one **routine object**,
//! sealed (`def_prot = empty`) and reachable only through the task's GATED
//! `TaskCtx`:
//!
//! ```text
//! 0x00000  null page
//! 0x01000  RoutineBase (object base)
//! 0x02000  Record: one Entry per operation the broker permitted
//! 0x03000  State: lock, and per-entry use counts / status / length
//! 0x10000  private stack (grows down from 0x20000)
//! 0x20000  routine code (the caveat-routine blob); entry at CODE_OFFSET + entry
//! ```
//!
//! `TaskCtx` holds READ|WRITE|EXEC on the routine object, gated to exactly the
//! entry byte, plus READ|WRITE on each file the record names. The kernel
//! guarantees the rest of the agent can neither touch those files nor enter
//! the routine anywhere but its entry, and while the routine runs, the thread
//! is in `TaskCtx`.
//!
//! The routine finds its record, state and stack from its own instruction
//! pointer (objects are mapped at slot-aligned addresses), so the agent passes
//! it nothing it has to trust except the request itself, which it copies
//! before checking. It enforces, per call: the entry permits the operation;
//! the target really is the entry's file (the random tag the broker stamped
//! into the file's header must match the entry's tag); `max_bytes`;
//! `max_uses`; and one caller at a time (a lock in `State`).
//!
//! **Reading** works the same way, through a separate read tool: another object
//! holding the same code, and another GATED context. Its record has one read-only
//! entry per file the read credential covers, and its context has only READ on
//! those files. Each context holds the token for its own tool and no other, so
//! having one tool says nothing about the other, and either can be revoked alone.
//!
//! Path policy (root, recursive, deny_names, allowed_suffixes, named paths,
//! allow_dirs, only_created_this_task) is enforced by the broker before it
//! adds an entry -- trusted code either way, and the routine stays small
//! enough to audit as a flat blob.
//!
//! The layout below is duplicated in `caveat-routine/src/main.rs`; the two
//! must change together.

use anyhow::{Result, anyhow, bail};
use twizzler::object::ObjID;
use twizzler_abi::object::{MAX_SIZE, NULLPAGE_SIZE};
use twizzler_rt_abi::object::MapFlags;

use super::workspace::{FILE_DATA_OFFSET, MAX_FILE_BYTES};

// The routine hard-codes these; refuse to build against a different layout.
const _: () = assert!(MAX_SIZE == 1 << 30, "caveat-routine assumes 1 GiB object slots");
const _: () = assert!(NULLPAGE_SIZE == 0x1000, "caveat-routine assumes a 4 KiB null page");
const _: () = assert!(FILE_DATA_OFFSET == 0x2000, "caveat-routine writes file data at 0x2000");
const _: () = assert!(MAX_FILE_BYTES == 1_000_000, "caveat-routine caps files at 1,000,000 bytes");

pub const RECORD_OFFSET: usize = 0x2000;
pub const STATE_OFFSET: usize = 0x3000;
pub const STACK_BOTTOM: usize = 0x10000;
pub const STACK_TOP: usize = 0x20000;
pub const CODE_OFFSET: usize = 0x20000;

pub const ROUTINE_MAGIC: u64 = 0x7477_7a62_726f_7574; // "twzbrout"
pub const RECORD_MAGIC: u64 = 0x7477_7a62_7265_6364; // "twzbrecd"

/// Entries per record. The task context holds one cap for the routine object
/// and one per entry's file, so this stays under the 64-target context limit.
pub const MAX_ENTRIES: usize = 62;

pub const OP_WRITE: u32 = 1;
pub const OP_MAKE: u32 = 2;
pub const OP_DELETE: u32 = 4;
pub const OP_READ: u32 = 8;

/// Return codes: the low 8 bits. A successful read returns the file's length above
/// them.
pub const ST_OK: u64 = 0;
pub const ST_BUSY: u64 = 1;
pub const ST_BAD_RECORD: u64 = 2;
pub const ST_BAD_ENTRY: u64 = 3;
pub const ST_OP_NOT_ALLOWED: u64 = 4;
pub const ST_BAD_TARGET: u64 = 5;
pub const ST_TAG_MISMATCH: u64 = 6;
pub const ST_TOO_LARGE: u64 = 7;
pub const ST_USED_UP: u64 = 8;

pub fn status_message(status: u64) -> &'static str {
    match status {
        ST_OK => "ok",
        ST_BUSY => "the routine is already running on another thread",
        ST_BAD_RECORD => "the task's caveat record is missing or corrupt",
        ST_BAD_ENTRY => "no such permission entry",
        ST_OP_NOT_ALLOWED => "the credential does not permit this operation on this file",
        ST_BAD_TARGET => "the target is not a live workspace file object",
        ST_TAG_MISMATCH => "the target object is not the file this permission names",
        ST_TOO_LARGE => "the content is larger than the credential's max_bytes",
        ST_USED_UP => "this permission has already been used the maximum number of times",
        _ => "unknown status from the caveat routine",
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct RoutineBase {
    pub magic: u64,
}

impl twizzler::marker::BaseType for RoutineBase {
    fn fingerprint() -> u64 {
        ROUTINE_MAGIC
    }
}

/// One operation the broker permitted on one file. 48 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Entry {
    pub tag_lo: u64,
    pub tag_hi: u64,
    /// `OP_*` bits.
    pub ops: u32,
    /// 0 = unlimited.
    pub max_uses: u32,
    pub max_bytes: u64,
    pub _reserved: [u64; 2],
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct RecordHeader {
    pub magic: u64,
    /// Written last when an entry is added, so a reader never sees a count
    /// covering an unwritten entry.
    pub count: u32,
    pub _pad: u32,
}

pub const ENTRIES_OFFSET: usize = RECORD_OFFSET + core::mem::size_of::<RecordHeader>();

/// Per-entry outcome bits in `State::status`.
pub const DONE_WRITE: u32 = OP_WRITE;
pub const DONE_MAKE: u32 = OP_MAKE;
pub const DONE_DELETE: u32 = OP_DELETE;

/// Lives at `STATE_OFFSET`. Written only by the routine (and zeroed at
/// creation); read by the broker to learn what happened.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct State {
    pub lock: u32,
    pub _pad: u32,
    pub uses: [u32; MAX_ENTRIES],
    pub status: [u32; MAX_ENTRIES],
    pub len: [u64; MAX_ENTRIES],
}

const _: () = assert!(core::mem::size_of::<Entry>() == 48);
const _: () = assert!(ENTRIES_OFFSET + MAX_ENTRIES * 48 <= STATE_OFFSET);
const _: () = assert!(STATE_OFFSET + core::mem::size_of::<State>() <= STACK_BOTTOM);

/// What the agent hands the routine (a pointer to this, in its own memory). For a
/// read, `data` and `len` are the buffer to fill.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Request {
    pub op: u32,
    pub entry: u32,
    pub len: u64,
    pub data: *mut u8,
    /// The target file object's mapping start (slot-aligned).
    pub target: *mut u8,
}

pub type CaveatEntry = unsafe extern "C" fn(request: *const Request) -> u64;

/// The caveat-routine blob and its entry offset, built separately (see
/// `caveat-routine/README.md`) and embedded here. An empty blob means it
/// hasn't been built yet; the broker then declines every read and write.
const BLOB: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/caveat-routine/blob/caveat.blob"));
const ENTRY: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/caveat-routine/blob/entry_offset"));

/// `(blob, entry offset within it)`, or `None` if it isn't built.
pub fn blob() -> Option<(&'static [u8], usize)> {
    if BLOB.is_empty() {
        return None;
    }
    let text = ENTRY.trim();
    let offset = match text.strip_prefix("0x") {
        Some(hex) => usize::from_str_radix(hex, 16).ok()?,
        None => text.parse().ok()?,
    };
    (offset < BLOB.len()).then_some((BLOB, offset))
}

/// Where a gated tool is, as the broker reports it: its object, and the object
/// offset of its entry (`CODE_OFFSET` + the blob's entry offset). The context
/// holding the token for it must already be attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedTool {
    pub object: ObjID,
    pub entry_offset: usize,
}

impl GatedTool {
    /// Write, make or delete `target` with `data`.
    pub fn call(&self, target: ObjID, op: u32, entry: u32, data: &[u8]) -> Result<()> {
        // The routine only reads `data` for these.
        self.enter(target, op, entry, data.as_ptr().cast_mut(), data.len()).map(|_| ())
    }

    /// Read all of `target`.
    pub fn read(&self, target: ObjID, entry: u32) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; MAX_FILE_BYTES];
        let len = self.enter(target, OP_READ, entry, bytes.as_mut_ptr(), bytes.len())?;
        bytes.truncate(len);
        bytes.shrink_to_fit();
        Ok(bytes)
    }

    fn enter(&self, target: ObjID, op: u32, entry: u32, data: *mut u8, len: usize) -> Result<usize> {
        if len > MAX_FILE_BYTES {
            bail!("content is {len} bytes, more than the {MAX_FILE_BYTES}-byte limit");
        }
        if self.entry_offset < CODE_OFFSET || self.entry_offset >= MAX_SIZE {
            bail!("bad routine entry offset {:#x}", self.entry_offset);
        }
        let access = if op == OP_READ { MapFlags::READ } else { MapFlags::READ | MapFlags::WRITE };
        // WRITE for the routine's own state and stack: the kernel limits what
        // it can do to what the mapping allows, too.
        let code = twizzler_rt_abi::object::twz_rt_map_object(
            self.object,
            MapFlags::READ | MapFlags::WRITE | MapFlags::EXEC,
        )
        .map_err(|error| anyhow!("failed to map the caveat routine: {error:?}"))?;
        let file = twizzler_rt_abi::object::twz_rt_map_object(target, access)
            .map_err(|error| anyhow!("failed to map the target file: {error:?}"))?;
        let request = Request { op, entry, len: len as u64, data, target: file.start() };
        // SAFETY: an indirect call to the routine's gated entry. The kernel
        // authorises the instruction fetch (only at this exact offset, through
        // the attached context's gate) and everything the routine then touches;
        // the routine uses `request` and `data`, which outlive the call and are
        // writable for a read, and otherwise writes only inside `file` and its
        // own object.
        let result = unsafe {
            let entry_fn: CaveatEntry = core::mem::transmute(code.start().add(self.entry_offset));
            entry_fn(&request)
        };
        drop(file);
        drop(code);
        let status = result & 0xff;
        if status != ST_OK {
            bail!("caveat routine refused: {} (status {status})", status_message(status));
        }
        let read = (result >> 8) as usize;
        if read > len {
            bail!("the caveat routine returned a bad length");
        }
        Ok(read)
    }
}
