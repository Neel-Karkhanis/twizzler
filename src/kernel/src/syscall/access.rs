//! What the kernel may do on behalf of a thread in a `DENY_DEFAULTS` security context.
//!
//! The kernel runs syscalls with all of its own permissions, so without these checks such a thread
//! could have it read, write, copy or delete what the thread has no capability for. Threads in
//! other contexts are not affected.

use alloc::vec::Vec;
use core::{
    sync::atomic::{AtomicU32, AtomicU64},
    time::Duration,
};

use twizzler_abi::{
    object::{MAX_SIZE, NULLPAGE_SIZE, ObjID, Protections},
    syscall::{
        MapFlags, Syscall, ThreadControl, ThreadSpawnArgs, ThreadSync, ThreadSyncReference,
    },
};
use twizzler_rt_abi::{
    Result,
    error::{SecurityError, TwzError},
};

use super::{SyscallContext, create_user_ptr_ro, sync::sys_thread_sync};
use crate::{
    memory::VirtAddr,
    thread::{current_memory_context, current_thread_ref},
};

fn is_restricted() -> bool {
    current_thread_ref().is_some_and(|ct| ct.secctx.is_restricted())
}

/// Whether the current thread may have the kernel access `id` for it.
pub fn object_access_ok(id: ObjID, prots: Protections) -> bool {
    let Some(ct) = current_thread_ref() else {
        return true;
    };
    !ct.secctx.is_restricted() || ct.secctx.confined_access_ok(id, prots)
}

/// Whether the current thread may have the kernel access `len` items of type `T` at `ptr` for it.
///
/// This is checked before the access rather than on the page fault it causes: a fault may not
/// happen at all, and the kernel has no way to back out of one.
pub fn user_access_ok<T>(ptr: u64, len: u64, prots: Protections) -> bool {
    if !is_restricted() {
        return true;
    }
    if len == 0 {
        return ptr % align_of::<T>() as u64 == 0;
    }
    let Some(end) = len
        .checked_mul(size_of::<T>() as u64)
        .and_then(|bytes| ptr.checked_add(bytes))
    else {
        return false;
    };
    let is_user = |addr: u64| VirtAddr::new(addr).is_ok_and(|addr| !addr.is_kernel());
    if ptr % align_of::<T>() as u64 != 0 || !is_user(ptr) || !is_user(end - 1) {
        return false;
    }
    let Some(ctx) = current_memory_context() else {
        return false;
    };
    let first = ptr / MAX_SIZE as u64;
    let last = (end - 1) / MAX_SIZE as u64;
    (first..=last).all(|slot| {
        let Some(region) = ctx.lookup_slot(slot as usize) else {
            return false;
        };
        let start = if slot == first { ptr % MAX_SIZE as u64 } else { 0 };
        (start >= NULLPAGE_SIZE as u64 || region.flags.contains(MapFlags::NO_NULLPAGE))
            && region
                .mapping_settings(false, false)
                .perms()
                .contains(prots)
            && object_access_ok(region.object().id(), prots)
    })
}

fn sync_reference_ok(reference: ThreadSyncReference) -> bool {
    match reference {
        ThreadSyncReference::ObjectRef(id, offset) => {
            offset < MAX_SIZE && offset % 8 == 0 && object_access_ok(id, Protections::READ)
        }
        ThreadSyncReference::Virtual(addr) => {
            user_access_ok::<AtomicU64>(addr as u64, 1, Protections::READ)
        }
        ThreadSyncReference::Virtual32(addr) => {
            user_access_ok::<AtomicU32>(addr as u64, 1, Protections::READ)
        }
    }
}

/// [`sys_thread_sync`] for the current thread, refusing words a restricted one can't read: sleeping
/// compares a word with a value of the caller's choice, which is a way to read it. (The kernel also
/// sleeps on words of its own through that function, hence the check being out here.)
pub fn thread_sync(ops: &mut [ThreadSync], timeout: Option<&mut Duration>) -> Result<usize> {
    if !is_restricted() || ops.is_empty() {
        return sys_thread_sync(ops, timeout);
    }
    if ops.len() > 1024 {
        return Err(TwzError::INVALID_ARGUMENT);
    }
    // Check and use a copy: another thread could change the original in between.
    let mut copy = Vec::from(&*ops);
    let ok = copy.iter().all(|op| {
        sync_reference_ok(match op {
            ThreadSync::Sleep(sleep, _) => sleep.reference,
            ThreadSync::Wake(wake, _) => wake.reference,
        })
    });
    if !ok {
        return Err(SecurityError::GateDenied.into());
    }
    let result = sys_thread_sync(&mut copy, timeout);
    ops.copy_from_slice(&copy);
    result
}

/// Decide whether the current thread may make this syscall. If not, gives the values to return.
///
/// For a restricted thread this is a list of what is allowed, so that a syscall added later is
/// refused until someone has thought about it. Pointer arguments are checked where they are used,
/// by [`user_access_ok`]; [`Syscall::ThreadSync`] checks its objects in [`thread_sync`], and
/// [`Syscall::SctxAttach`] in [`crate::security::SecCtxMgr::attach`].
pub fn check_syscall<T: SyscallContext>(context: &T) -> core::result::Result<(), (u64, u64)> {
    if !is_restricted() {
        return Ok(());
    }
    let num = Syscall::from(context.num());
    let id = ObjID::from_parts([context.arg0(), context.arg1()]);
    let allowed = match num {
        Syscall::ThreadSync
        | Syscall::SysInfo
        | Syscall::GetRandom
        | Syscall::ReadClockInfo
        | Syscall::SctxAttach => true,
        // Only on itself, and nothing about upcalls: it doesn't get any (see
        // `Thread::send_upcall`).
        Syscall::ThreadCtrl => {
            id.raw() == 0
                && matches!(
                    context.arg2::<u64>().into(),
                    ThreadControl::Exit
                        | ThreadControl::Yield
                        | ThreadControl::SetTls
                        | ThreadControl::GetSelfId
                        | ThreadControl::GetActiveSctxId
                        | ThreadControl::SetActiveSctxId
                )
        }
        // The new thread is in the same security context, which other address spaces don't know.
        Syscall::Spawn => unsafe { create_user_ptr_ro::<ThreadSpawnArgs>(context.arg0()) }
            .is_some_and(|args| args.vm_context_handle.is_none()),
        Syscall::ObjectStat => object_access_ok(id, Protections::READ),
        Syscall::ObjectMap => Protections::from_bits(context.arg3::<u64>() as u16)
            .is_some_and(|prots| object_access_ok(id, prots | Protections::READ)),
        _ => false,
    };
    if allowed {
        return Ok(());
    }
    // These return an object ID, and mark an error by a zero in its first half.
    let code = match num {
        Syscall::Spawn | Syscall::ObjectCreate | Syscall::Kaction => 0,
        _ => 1,
    };
    Err((code, TwzError::Security(SecurityError::GateDenied).raw()))
}
