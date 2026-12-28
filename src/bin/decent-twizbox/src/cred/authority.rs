//! The Twizzler [`Authority`]: turns grants into kernel-checked capabilities.
//!
//! Runs only in the broker. It owns:
//!
//! - **The workspace signing key**, generated at startup and held only in the
//!   broker's memory -- never written to an object.
//! - **The verifying-key object**, the `kuid` of every object this authority
//!   seals. Created with `def_prot = READ` and filled by the kernel copying
//!   from a scratch object at creation time, so it is never writable by
//!   anyone. (If it were, whoever could write it could swap in their own key
//!   and forge capabilities for every workspace object.)
//! - **`BrokerCtx`**: the broker's own active security context. It holds the
//!   READ|WRITE caps that let the broker build and later revoke the per-task
//!   contexts and edit the per-task routine records, which are otherwise
//!   sealed. A context holds caps for at most 64 objects, so a full
//!   `BrokerCtx` is replaced by a fresh one; the old one stays attached, and
//!   the kernel's fault-time search still finds its caps.
//! - **Sealed workspace files**: `def_prot = empty`, `kuid` = the verifying
//!   key, a random identity tag in the header. Nobody can touch one without a
//!   capability.
//! - **Per-task contexts**, all revoked when the task ends:
//!   - per read grant, a read tool (a routine object with a read-only record)
//!     and a GATED `ReadCtx` holding the token to enter it, plus READ on each
//!     covered file and on a sealed listing of the visible names -- usable only
//!     from inside the tool;
//!   - one GATED `TaskCtx` per task that writes, holding READ|WRITE|EXEC on the
//!     task's routine object -- gated to exactly the routine's entry byte --
//!     and READ|WRITE on each file a permission entry names. Every cap's
//!     `accessor` is its own context, so a copied cap is worthless elsewhere.
//! - **Per-task routine objects and read tools** (see `cred::routine`): the
//!   caveat-routine blob plus a permission record and state, sealed.
//!
//! - **`AgentCtx`**: the `DENY_DEFAULTS` context the agent runs in. It allows the
//!   agent's own code and memory, the channel, and attaching the contexts of the
//!   tools it currently holds a token for. The agent enters it before it asks for
//!   its first prompt, and can't leave (see `agent::tools::confine`).
//!
//! `BrokerCtx` is an ordinary context, so any *unconfined* thread that learns its
//! id could attach it. A confined one, like the agent, can't. Its id is never sent
//! to the agent all the same.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::MaybeUninit;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow, bail};
use twizzler::object::{MapFlags, ObjID, Object, ObjectBuilder, RawObject};
use twizzler_abi::object::{NULLPAGE_SIZE, Protections};
use twizzler_abi::syscall::{
    DeleteFlags, GetRandomFlags, LifetimeType, ObjectControlCmd, ObjectCreate, ObjectSource,
    sys_get_random, sys_object_create, sys_object_ctrl,
};
use twizzler_rt_abi::error::TwzError;
use twizzler_rt_abi::object::{ObjectHandle, twz_rt_map_object};
use twizzler_security::{
    Cap, Gate, HashingAlgo, Revoc, SecCtx, SecCtxBase, SecCtxFlags, SigningKey, SigningScheme,
    VerifyingKey,
};

use super::broker::{Access, Authority, EntrySpec, EntryState, MAX_FILES_PER_CONTEXT, OwnObject, RoutineInfo};
use super::routine::{
    self, CODE_OFFSET, ENTRIES_OFFSET, Entry, MAX_ENTRIES, OP_READ, RECORD_MAGIC, RECORD_OFFSET,
    ROUTINE_MAGIC, RecordHeader, RoutineBase, STATE_OFFSET, State,
};
use super::workspace::{FILE_DATA_OFFSET, FileHeader, ImportFile, MAX_FILE_BYTES};

const PAGE_SIZE: usize = 0x1000;

fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    let mut buf = [MaybeUninit::<u8>::uninit(); N];
    let mut filled = 0;
    while filled < N {
        let n = sys_get_random(&mut buf[filled..], GetRandomFlags::empty())
            .map_err(|error| anyhow!("failed to get random bytes: {error:?}"))?;
        if n == 0 {
            bail!("the kernel returned no random bytes");
        }
        filled += n;
    }
    // SAFETY: every byte was written by sys_get_random above.
    Ok(buf.map(|byte| unsafe { byte.assume_init() }))
}

fn random_tag() -> Result<u128> {
    Ok(u128::from_le_bytes(random_bytes::<16>()?))
}

/// A volatile, ordinary read/write object used only as a copy source.
fn scratch_spec() -> ObjectCreate {
    ObjectCreate::new(
        Default::default(),
        LifetimeType::Volatile,
        None,
        Default::default(),
        Protections::READ | Protections::WRITE,
    )
}

/// Create an object from `spec` whose data, `len` bytes from the base, is
/// copied by the kernel out of `scratch` at creation time. The new object
/// never needs a write mapping, so `spec` can give it any default
/// protections, including none. The scratch object is deleted afterwards.
fn create_from_scratch(scratch: ObjID, spec: ObjectCreate, len: usize) -> Result<ObjID> {
    let len = len.div_ceil(PAGE_SIZE).max(1) * PAGE_SIZE;
    let source = ObjectSource::new_copy(scratch, NULLPAGE_SIZE as u64, NULLPAGE_SIZE as u64, len);
    let id = sys_object_create(spec, &[source.into()], &[])
        .map_err(|error| anyhow!("failed to create sealed object: {error:?}"));
    // Best effort: the scratch copy may hold workspace file contents.
    let _ = sys_object_ctrl(scratch, ObjectControlCmd::Delete(DeleteFlags::empty()));
    id
}

/// Mint a capability on `target` into `ctx` (accessor = `ctx`).
fn mint(
    signing_key: &SigningKey,
    ctx: &mut SecCtx,
    target: ObjID,
    prots: Protections,
    revoc: Revoc,
    gate: Gate,
) -> Result<()> {
    let cap = Cap::new(target, ctx.id(), prots, signing_key, revoc, gate, HashingAlgo::default())
        .map_err(|error| anyhow!("failed to mint a capability: {error:?}"))?;
    ctx.insert_cap(cap)
        .map_err(|error| anyhow!("failed to insert a capability: {error:?}"))
}

/// A task's caveat routine and its GATED context.
struct TaskRoutine {
    object: ObjID,
    context: SecCtx,
    entry: u64,
    /// When the token for it expires, which later file permissions don't extend.
    revoc: Revoc,
    entries: u32,
    /// Files the task context already holds a write cap for.
    writable: BTreeSet<ObjID>,
}

/// One read grant: a tool that reads exactly the files it covers.
struct ReadTool {
    object: ObjID,
    context: SecCtx,
    entry: u64,
    /// The names of the files the grant shows, sealed like a workspace file.
    listing: ObjID,
}

pub struct TwizzlerAuthority {
    signing_key: SigningKey,
    verifying_key: ObjID,
    broker_ctx: SecCtx,
    broker_targets: usize,
    /// The context confining the agent, once it has asked for it.
    agent_ctx: Option<SecCtx>,
    /// What is mapped for the agent, this task and the last.
    mapped: BTreeMap<(ObjID, Access), ObjectHandle>,
    mapped_before: BTreeMap<(ObjID, Access), ObjectHandle>,
    /// Every read tool made for a task, revoked when the task ends.
    read_tools: BTreeMap<String, Vec<ReadTool>>,
    routines: BTreeMap<String, TaskRoutine>,
    /// Lifetime of each task capability, or 0 for caps that never expire
    /// (they are still revoked with their task).
    cap_ttl_secs: u64,
}

impl TwizzlerAuthority {
    pub fn new(cap_ttl_secs: u64) -> Result<Self> {
        let signing_key = loop {
            // An ECDSA scalar must be non-zero and below the curve order; a
            // random 32-byte value almost always is.
            if let Ok(key) = SigningKey::from_slice(&random_bytes::<32>()?, SigningScheme::Ecdsa) {
                break key;
            }
        };
        let verifying = VerifyingKey::new(&SigningScheme::Ecdsa, &signing_key)
            .map_err(|error| anyhow!("failed to derive the verifying key: {error:?}"))?;

        let scratch = ObjectBuilder::<VerifyingKey>::new(scratch_spec())
            .build(verifying)
            .map_err(|error| anyhow!("failed to stage the verifying key: {error:?}"))?;
        let sealed = ObjectCreate::new(
            Default::default(),
            LifetimeType::Volatile,
            None,
            Default::default(),
            Protections::READ,
        );
        let verifying_key =
            create_from_scratch(scratch.id(), sealed, core::mem::size_of::<VerifyingKey>())?;

        let broker_ctx = Self::new_broker_ctx()?;
        Ok(Self {
            signing_key,
            verifying_key,
            broker_ctx,
            broker_targets: 0,
            agent_ctx: None,
            mapped: BTreeMap::new(),
            mapped_before: BTreeMap::new(),
            read_tools: BTreeMap::new(),
            routines: BTreeMap::new(),
            cap_ttl_secs,
        })
    }

    pub fn verifying_key(&self) -> ObjID {
        self.verifying_key
    }

    /// A fresh `BrokerCtx`, made this thread's active context. Ordinary
    /// default protections: its only defence is that its id is never shared
    /// (see the module docs).
    fn new_broker_ctx() -> Result<SecCtx> {
        let ctx = SecCtx::new(scratch_spec(), Protections::all(), SecCtxFlags::empty())
            .map_err(|error| anyhow!("failed to create BrokerCtx: {error:?}"))?;
        ctx.set_active()
            .map_err(|error| anyhow!("failed to activate BrokerCtx: {error:?}"))?;
        Ok(ctx)
    }

    fn expiry(&self) -> Revoc {
        if self.cap_ttl_secs == 0 {
            return Revoc::never();
        }
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(now) => Revoc::new(now.as_nanos() + u128::from(self.cap_ttl_secs) * 1_000_000_000),
            // No usable clock: fall back to never-expiring; the task's
            // revocation still cuts the caps off.
            Err(_) => Revoc::never(),
        }
    }

    fn sealed_spec(&self, def_prot: Protections) -> ObjectCreate {
        ObjectCreate::new(
            Default::default(),
            LifetimeType::Volatile,
            Some(self.verifying_key),
            Default::default(),
            def_prot,
        )
    }

    /// Give `BrokerCtx` READ|WRITE on `target` (an object sealed by this
    /// authority), rotating to a fresh `BrokerCtx` when the current one is
    /// full.
    fn grant_to_broker(&mut self, target: ObjID) -> Result<(), TwzError> {
        if self.broker_targets + 1 >= MAX_FILES_PER_CONTEXT {
            let fresh = SecCtx::new(scratch_spec(), Protections::all(), SecCtxFlags::empty())?;
            fresh.set_active()?;
            self.broker_ctx = fresh;
            self.broker_targets = 0;
        }
        let cap = Cap::new(
            target,
            self.broker_ctx.id(),
            Protections::READ | Protections::WRITE,
            &self.signing_key,
            Revoc::never(),
            Gate::default(),
            HashingAlgo::default(),
        )?;
        self.broker_ctx.insert_cap(cap)?;
        self.broker_targets += 1;
        Ok(())
    }

    /// A new security context sealed by this authority: `def_prot = READ`
    /// (the agent can read it in order to attach it, and the kernel reads it
    /// anyway), writable only through `BrokerCtx`'s cap. The cap is inserted
    /// before the base is written, so the write is authorised by it.
    fn new_sealed_context(&mut self, flags: SecCtxFlags) -> Result<SecCtx> {
        let spec = self.sealed_spec(Protections::READ);
        let obj = ObjectBuilder::<SecCtxBase>::new(spec)
            .build_inplace(|tx| {
                self.grant_to_broker(tx.id())?;
                tx.write(SecCtxBase::new(Protections::all(), flags))
            })
            .map_err(|error| anyhow!("failed to create a task context: {error:?}"))?;
        SecCtx::try_from(obj.id()).map_err(|error| anyhow!("failed to open a task context: {error:?}"))
    }

    /// A sealed workspace file object holding `bytes`, tagged `tag`.
    fn sealed_file(&self, bytes: &[u8], tag: u128, what: &str) -> Result<ObjID> {
        if bytes.len() > MAX_FILE_BYTES {
            bail!("{what} is larger than {MAX_FILE_BYTES} bytes");
        }
        let scratch = ObjectBuilder::<FileHeader>::new(scratch_spec())
            .build(FileHeader::new(bytes.len() as u64, tag))
            .map_err(|error| anyhow!("failed to stage {what}: {error:?}"))?;
        if !bytes.is_empty() {
            let dst = scratch
                .lea_mut(FILE_DATA_OFFSET, bytes.len())
                .ok_or_else(|| anyhow!("{what} does not fit in an object"))?;
            // SAFETY: `dst` points into the scratch object's own mapping,
            // which nothing else aliases, and the range was bounds-checked.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        }
        let len = FILE_DATA_OFFSET - NULLPAGE_SIZE + bytes.len();
        create_from_scratch(scratch.id(), self.sealed_spec(Protections::empty()), len)
    }

    /// Seal one workspace file. Returns `(object, tag)`.
    pub fn import_file(&mut self, file: &ImportFile) -> Result<(ObjID, u128)> {
        let tag = random_tag()?;
        Ok((self.sealed_file(&file.bytes, tag, &file.path)?, tag))
    }

    /// A new sealed tool object: the caveat routine, with `entries` as its
    /// record. Returns the object and the object offset of its entry.
    fn new_tool_object(&self, entries: &[Entry]) -> Result<(ObjID, u64)> {
        let (blob, blob_entry) = routine::blob().ok_or_else(|| {
            anyhow!("the caveat routine blob is not built (see caveat-routine/README.md), so no file can be read or written")
        })?;
        if entries.len() > MAX_ENTRIES {
            bail!("{} entries don't fit in a routine record ({MAX_ENTRIES})", entries.len());
        }

        // Stage: base, record, zeroed state and stack (fresh pages are zero),
        // and the code at CODE_OFFSET.
        let scratch = ObjectBuilder::<RoutineBase>::new(scratch_spec())
            .build(RoutineBase { magic: ROUTINE_MAGIC })
            .map_err(|error| anyhow!("failed to stage the routine: {error:?}"))?;
        let header = scratch
            .lea_mut(RECORD_OFFSET, core::mem::size_of::<RecordHeader>())
            .ok_or_else(|| anyhow!("routine record out of bounds"))?;
        let record = scratch
            .lea_mut(ENTRIES_OFFSET, core::mem::size_of::<Entry>() * MAX_ENTRIES)
            .ok_or_else(|| anyhow!("routine record out of bounds"))?;
        let code = scratch
            .lea_mut(CODE_OFFSET, blob.len())
            .ok_or_else(|| anyhow!("routine code out of bounds"))?;
        // SAFETY: all three ranges are inside the scratch object's own mapping,
        // and `entries` fits in the record.
        unsafe {
            header
                .cast::<RecordHeader>()
                .write(RecordHeader { magic: RECORD_MAGIC, count: entries.len() as u32, _pad: 0 });
            core::ptr::copy_nonoverlapping(entries.as_ptr(), record.cast::<Entry>(), entries.len());
            core::ptr::copy_nonoverlapping(blob.as_ptr(), code, blob.len());
        }
        let len = CODE_OFFSET - NULLPAGE_SIZE + blob.len();
        let object = create_from_scratch(scratch.id(), self.sealed_spec(Protections::empty()), len)?;
        Ok((object, (CODE_OFFSET + blob_entry) as u64))
    }

    /// Let the agent attach `context`, which a confined thread needs a capability
    /// for.
    fn let_agent_attach(&mut self, context: ObjID) -> Result<()> {
        let Some(agent_ctx) = &mut self.agent_ctx else { return Ok(()) };
        mint(&self.signing_key, agent_ctx, context, Protections::READ, Revoc::never(), Gate::default())
    }

    /// The token for a tool: the right to enter `object` at `entry`, and nowhere
    /// else, minted into `context` (which must be GATED).
    fn mint_tool(&self, context: &mut SecCtx, object: ObjID, entry: u64, revoc: Revoc) -> Result<()> {
        mint(
            &self.signing_key,
            context,
            object,
            Protections::READ | Protections::WRITE | Protections::EXEC,
            revoc,
            Gate::new(entry, 1, 1),
        )
    }

    /// Map a routine object for the broker's own reads and writes (authorised
    /// by `BrokerCtx`'s cap on it).
    fn map_routine(object: ObjID) -> Result<Object<RoutineBase>> {
        Object::<RoutineBase>::map(object, MapFlags::READ | MapFlags::WRITE)
            .map_err(|error| anyhow!("failed to map the routine object: {error:?}"))
    }
}

impl Authority for TwizzlerAuthority {
    fn confine(&mut self, own: &[OwnObject]) -> Result<u128> {
        let mut context = self.new_sealed_context(SecCtxFlags::DENY_DEFAULTS)?;
        for object in own {
            let prots = if object.code {
                Protections::READ | Protections::EXEC
            } else {
                Protections::READ | Protections::WRITE
            };
            context
                .allow_defaults(ObjID::from(object.id), prots)
                .map_err(|error| anyhow!("failed to build the agent's context: {error:?}"))?;
        }
        let id = context.id().raw();
        self.agent_ctx = Some(context);
        Ok(id)
    }

    fn address(&mut self, object: u128, access: Access) -> Result<usize> {
        let key = (ObjID::from(object), access);
        if let Some(handle) = self.mapped.get(&key).or_else(|| self.mapped_before.get(&key)) {
            let address = handle.start() as usize;
            let handle = handle.clone();
            self.mapped.insert(key, handle);
            return Ok(address);
        }
        let flags = match access {
            Access::Read => MapFlags::READ,
            Access::Write => MapFlags::READ | MapFlags::WRITE,
            Access::Tool => MapFlags::READ | MapFlags::WRITE | MapFlags::EXEC,
        };
        let handle = twz_rt_map_object(key.0, flags)
            .map_err(|error| anyhow!("failed to map {object:032x}: {error:?}"))?;
        let address = handle.start() as usize;
        self.mapped.insert(key, handle);
        Ok(address)
    }

    fn grant_read(&mut self, task: &str, files: &[(u128, u128)], listing: &[u8]) -> Result<(RoutineInfo, u128)> {
        let listing_tag = random_tag()?;
        let listing = self.sealed_file(listing, listing_tag, "the file listing")?;
        let targets: Vec<(u128, u128)> =
            files.iter().copied().chain([(listing.raw(), listing_tag)]).collect();
        let entries: Vec<Entry> = targets
            .iter()
            .map(|(_, tag)| Entry {
                tag_lo: *tag as u64,
                tag_hi: (tag >> 64) as u64,
                ops: OP_READ,
                max_uses: 0,
                max_bytes: MAX_FILE_BYTES as u64,
                _reserved: [0; 2],
            })
            .collect();
        // The record is complete from the start, so unlike the write routine's
        // not even the broker needs access to this object.
        let (object, entry) = self.new_tool_object(&entries)?;
        let mut context = self.new_sealed_context(SecCtxFlags::GATED)?;
        let revoc = self.expiry();
        self.mint_tool(&mut context, object, entry, revoc)?;
        for &(file, _) in &targets {
            mint(&self.signing_key, &mut context, ObjID::from(file), Protections::READ, revoc, Gate::default())?;
        }
        let id = context.id();
        let info =
            RoutineInfo { object: object.raw(), context: id.raw(), entry, expires_at: revoc.expires_at() };
        // Recorded first, so that the end of the task cleans it up even if this fails.
        self.read_tools.entry(task.to_string()).or_default().push(ReadTool { object, context, entry, listing });
        self.let_agent_attach(id)?;
        Ok((info, listing.raw()))
    }

    fn routine(&mut self, task: &str) -> Result<RoutineInfo> {
        if let Some(r) = self.routines.get(task) {
            return Ok(RoutineInfo {
                object: r.object.raw(),
                context: r.context.id().raw(),
                entry: r.entry,
                expires_at: r.revoc.expires_at(),
            });
        }
        let (object, entry) = self.new_tool_object(&[])?;
        self.grant_to_broker(object)
            .map_err(|error| anyhow!("failed to authorise the broker on the routine: {error:?}"))?;

        let mut context = self.new_sealed_context(SecCtxFlags::GATED)?;
        let revoc = self.expiry();
        self.mint_tool(&mut context, object, entry, revoc)?;
        let id = context.id();
        let info =
            RoutineInfo { object: object.raw(), context: id.raw(), entry, expires_at: revoc.expires_at() };
        self.routines.insert(
            task.to_string(),
            TaskRoutine { object, context, entry, revoc, entries: 0, writable: BTreeSet::new() },
        );
        self.let_agent_attach(id)?;
        Ok(info)
    }

    fn add_entry(&mut self, task: &str, spec: EntrySpec) -> Result<u32> {
        let revoc = self.expiry();
        let signing_key = &self.signing_key;
        let r = self
            .routines
            .get_mut(task)
            .ok_or_else(|| anyhow!("task has no routine"))?;
        if r.entries as usize >= MAX_ENTRIES {
            bail!("the routine record is full ({MAX_ENTRIES} entries)");
        }
        let target = ObjID::from(spec.target);
        if !r.writable.contains(&target) {
            mint(
                signing_key,
                &mut r.context,
                target,
                Protections::READ | Protections::WRITE,
                revoc,
                Gate::default(),
            )?;
            r.writable.insert(target);
        }

        let index = r.entries;
        let entry = Entry {
            tag_lo: spec.tag as u64,
            tag_hi: (spec.tag >> 64) as u64,
            ops: spec.ops,
            max_uses: spec.max_uses,
            max_bytes: spec.max_bytes,
            _reserved: [0; 2],
        };
        let obj = Self::map_routine(r.object)?;
        let slot = obj
            .lea_mut(ENTRIES_OFFSET + index as usize * core::mem::size_of::<Entry>(), core::mem::size_of::<Entry>())
            .ok_or_else(|| anyhow!("routine entry out of bounds"))?;
        let count = obj
            .lea_mut(RECORD_OFFSET + 8, 4)
            .ok_or_else(|| anyhow!("routine record out of bounds"))?;
        // SAFETY: inside the routine object's mapping. The entry is written
        // before the count that makes it visible to the routine.
        unsafe {
            slot.cast::<Entry>().write_volatile(entry);
            count.cast::<u32>().write_volatile(index + 1);
        }
        r.entries = index + 1;
        Ok(index)
    }

    fn new_slot(&mut self, _task: &str) -> Result<(u128, u128)> {
        let tag = random_tag()?;
        let id = self.sealed_file(&[], tag, "a new file")?;
        Ok((id.raw(), tag))
    }

    fn routine_state(&mut self, task: &str) -> Result<Vec<EntryState>> {
        let Some(r) = self.routines.get(task) else {
            return Ok(Vec::new());
        };
        let obj = Self::map_routine(r.object)?;
        let ptr = obj
            .lea(STATE_OFFSET, core::mem::size_of::<State>())
            .ok_or_else(|| anyhow!("routine state out of bounds"))?;
        // SAFETY: inside the routine object's mapping; read by value. The
        // agent is waiting on the broker, so the routine isn't running.
        let state = unsafe { ptr.cast::<State>().read_volatile() };
        Ok((0..r.entries as usize)
            .map(|i| EntryState { uses: state.uses[i], status: state.status[i], len: state.len[i] })
            .collect())
    }

    fn end_task(&mut self, task: &str) -> Result<()> {
        let mut contexts = Vec::new();
        for tool in self.read_tools.remove(task).unwrap_or_default() {
            contexts.push(tool.context);
            for object in [tool.object, tool.listing] {
                let _ = sys_object_ctrl(object, ObjectControlCmd::Delete(DeleteFlags::empty()));
            }
        }
        if let Some(r) = self.routines.remove(task) {
            contexts.push(r.context);
            // The routine object itself is dead once its context is revoked.
            let _ = sys_object_ctrl(r.object, ObjectControlCmd::Delete(DeleteFlags::empty()));
        }
        self.mapped_before = std::mem::take(&mut self.mapped);
        let mut failures = Vec::new();
        for ctx in contexts {
            // It can't be attached any more, but would take up room.
            if let Some(agent_ctx) = &mut self.agent_ctx
                && let Err(error) = agent_ctx.remove_target(ctx.id())
            {
                failures.push(format!("{:032x}: {error:?}", ctx.id().raw()));
            }
            if let Err(error) = ctx.revoke() {
                failures.push(format!("{:032x}: {error:?}", ctx.id().raw()));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            bail!("failed to revoke {} context(s): {}", failures.len(), failures.join("; "))
        }
    }

    fn delete_object(&mut self, id: u128) {
        let _ = sys_object_ctrl(ObjID::from(id), ObjectControlCmd::Delete(DeleteFlags::empty()));
    }

    fn task_objects(&self, task: &str) -> Vec<(String, u128, String)> {
        let mut out = Vec::new();
        for tool in self.read_tools.get(task).into_iter().flatten() {
            out.push((
                "read context".to_string(),
                tool.context.id().raw(),
                "GATED: holds the token for the read tool, and READ per file the read credential covers"
                    .to_string(),
            ));
            out.push((
                "file listing".to_string(),
                tool.listing.raw(),
                "the visible file names, sealed; only readable through the read tool".to_string(),
            ));
            out.push((
                "read tool".to_string(),
                tool.object.raw(),
                format!(
                    "the caveat routine with a read-only record; the only gated entry is object \
                     offset {:#x} (data-base offset {:#x})",
                    tool.entry,
                    tool.entry - NULLPAGE_SIZE as u64,
                ),
            ));
        }
        if let Some(r) = self.routines.get(task) {
            out.push((
                "task context".to_string(),
                r.context.id().raw(),
                "GATED: holds the only write caps; an explicit switch into it is refused".to_string(),
            ));
            out.push((
                "routine object".to_string(),
                r.object.raw(),
                format!(
                    "the caveat routine, its record and state; the only gated entry is object \
                     offset {:#x} (data-base offset {:#x}); record at data-base offset {:#x}, \
                     state at {:#x}",
                    r.entry,
                    r.entry - NULLPAGE_SIZE as u64,
                    RECORD_OFFSET - NULLPAGE_SIZE,
                    STATE_OFFSET - NULLPAGE_SIZE,
                ),
            ));
        }
        out
    }
}
