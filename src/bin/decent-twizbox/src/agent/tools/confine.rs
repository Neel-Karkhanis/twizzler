//! How the agent gives up everything it wasn't granted.
//!
//! It starts as an ordinary program. Before asking the broker for its first
//! prompt -- so before it has seen anything untrusted -- it tells the broker which
//! objects it is made of, and enters the `DENY_DEFAULTS` context the broker makes
//! from that. The kernel then allows it only those objects, the channel, and the
//! tools it is granted, and there is no way back.
//!
//! It can't call any other compartment from then on, the monitor included, which
//! rules out much of the runtime: files, new threads, mapping objects (even
//! unmapping them, so nothing that holds a mapping may be dropped), growing the
//! heap beyond the first 1 GiB object, and an ordinary exit. Output goes through
//! the broker (`crate::output`). Using any of the rest by mistake stops the agent.

use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use monitor_api::CompartmentHandle;
use twizzler::object::ObjID;
use twizzler_abi::object::{MAX_SIZE, Protections};
use twizzler_abi::syscall::{
    sys_object_read_map, sys_sctx_attach, sys_thread_exit, sys_thread_set_active_sctx_id,
};

unsafe extern "C" {
    /// The slots of the objects the runtime's heap is made of (twz-rt, `talc.rs`).
    fn __twz_rt_heap_slots(slots: *mut usize, len: usize) -> usize;
}

thread_local! {
    static IN_TLS: u8 = const { 0 };
}

/// An object of this program, and whether it is code.
pub type Own = (ObjID, bool);

/// The objects this program is made of, and `extra`, some addresses in others it
/// needs.
pub fn own_objects(extra: &[usize]) -> Result<Vec<Own>> {
    let me = CompartmentHandle::current();
    // Another thread would stay unconfined, and shares this one's memory.
    let threads = me.threads().count();
    if threads > 1 {
        bail!("the agent has {threads} threads, and can only confine one");
    }

    let on_stack = 0u8;
    let mut slots = vec![0usize; 32];
    // SAFETY: writes at most `slots.len()` slots.
    let heap = unsafe { __twz_rt_heap_slots(slots.as_mut_ptr(), slots.len()) };
    if heap == 0 || heap > slots.len() {
        bail!("the runtime reports {heap} heap objects");
    }
    slots.truncate(heap);
    slots.push(&raw const on_stack as usize / MAX_SIZE);
    slots.push(IN_TLS.with(|byte| byte as *const u8 as usize) / MAX_SIZE);
    // Also holds the arguments and the environment.
    slots.push(monitor_api::get_comp_config() as *const _ as usize / MAX_SIZE);
    slots.extend(extra.iter().map(|address| address / MAX_SIZE));
    for library in me.libs() {
        // Its code, and the data mapped right after it. (`slot` is where the file it
        // was loaded from is mapped.)
        let slot = library.info().dl_info.addr as usize / MAX_SIZE;
        slots.extend([slot, slot + 1]);
    }

    let mut own = BTreeMap::new();
    for slot in slots {
        let info = sys_object_read_map(None, slot)
            .map_err(|error| anyhow!("nothing is mapped at the agent's slot {slot}: {error:?}"))?;
        let code = info.prot.contains(Protections::EXEC);
        if code && info.prot.contains(Protections::WRITE) {
            bail!("the agent's object {} is mapped both writable and executable", info.id);
        }
        if own.insert(info.id, code).is_some_and(|before| before != code) {
            bail!("the agent's object {} is mapped as both code and data", info.id);
        }
    }
    Ok(own.into_iter().collect())
}

/// Enter `context` for good.
pub fn enter(context: ObjID) -> Result<()> {
    // The usual handling of a panic prints and unwinds with the monitor's help.
    std::panic::set_hook(Box::new(|info| {
        eprintln!("the agent panicked: {info}");
        sys_thread_exit(101);
    }));
    sys_sctx_attach(context).map_err(|error| anyhow!("failed to attach the agent's context: {error:?}"))?;
    sys_thread_set_active_sctx_id(context).map_err(|error| anyhow!("failed to enter the agent's context: {error:?}"))
}
