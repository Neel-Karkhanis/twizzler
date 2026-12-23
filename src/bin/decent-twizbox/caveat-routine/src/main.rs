//! The caveat routine: the only code that can read or write a workspace file.
//!
//! Built as a flat, position-independent code blob (see README.md) and
//! copied into a fresh routine object for each task. The agent enters it by
//! calling `caveat_entry`, the one offset the task context's gate admits; the
//! kernel then runs it in the task's GATED `TaskCtx`, which holds the write
//! capabilities for exactly the files the broker permitted. The read tool is the
//! same code in an object and a GATED context of its own, which hold only read
//! permissions, so the two can be granted and revoked separately.
//!
//! It never trusts a pointer for its own data: it finds its object (record,
//! state, private stack) from its own instruction pointer, because objects
//! are mapped at slot-aligned addresses. The only inputs are the agent's
//! request -- copied field by field before any check -- and the bytes and
//! target object it names, which are validated against the record.
//!
//! Layout constants mirror `decent-twizbox/src/cred/routine.rs` and
//! `cred/workspace.rs`; the two must change together.

#![no_std]
#![no_main]

// --- layout (see cred/routine.rs) ---------------------------------------------

const MAX_SIZE: usize = 1 << 30; // object slot size
const NULLPAGE_SIZE: usize = 0x1000;

const RECORD_OFFSET: usize = 0x2000;
const ENTRIES_OFFSET: usize = RECORD_OFFSET + 16;
const ENTRY_SIZE: usize = 48;
const STATE_OFFSET: usize = 0x3000;
const MAX_ENTRIES: u32 = 62;
const STATE_USES: usize = STATE_OFFSET + 8;
const STATE_STATUS: usize = STATE_USES + 4 * MAX_ENTRIES as usize;
const STATE_LEN: usize = STATE_STATUS + 4 * MAX_ENTRIES as usize;
const STACK_BOTTOM: usize = 0x10000;
const STACK_TOP: usize = 0x20000;

const RECORD_MAGIC: u64 = 0x7477_7a62_7265_6364;
const FILE_MAGIC: u64 = 0x7477_7a62_6669_6c65;
const DELETED_MAGIC: u64 = 0x7477_7a62_6465_6164;
const FILE_DATA_OFFSET: usize = 0x2000;
const MAX_FILE_BYTES: u64 = 1_000_000;

const OP_WRITE: u32 = 1;
const OP_MAKE: u32 = 2;
const OP_DELETE: u32 = 4;
const OP_READ: u32 = 8;

const ST_OK: u64 = 0;
const ST_BUSY: u64 = 1;
const ST_BAD_RECORD: u64 = 2;
const ST_BAD_ENTRY: u64 = 3;
const ST_OP_NOT_ALLOWED: u64 = 4;
const ST_BAD_TARGET: u64 = 5;
const ST_TAG_MISMATCH: u64 = 6;
const ST_TOO_LARGE: u64 = 7;
const ST_USED_UP: u64 = 8;

// --- memory access ----------------------------------------------------------------
// Volatile, field-sized accesses only: no struct copies the compiler could
// turn into library calls, and every read of agent memory happens exactly once.

#[inline(always)]
unsafe fn rd32(p: *const u8) -> u32 {
    unsafe { core::ptr::read_volatile(p as *const u32) }
}

#[inline(always)]
unsafe fn rd64(p: *const u8) -> u64 {
    unsafe { core::ptr::read_volatile(p as *const u64) }
}

#[inline(always)]
unsafe fn wr32(p: *mut u8, v: u32) {
    unsafe { core::ptr::write_volatile(p as *mut u32, v) }
}

#[inline(always)]
unsafe fn wr64(p: *mut u8, v: u64) {
    unsafe { core::ptr::write_volatile(p as *mut u64, v) }
}

#[inline(always)]
unsafe fn copy_bytes(dst: *mut u8, src: *const u8, n: usize) {
    // `rep movsb` instead of a loop LLVM could turn into a memcpy call.
    unsafe {
        core::arch::asm!(
            "rep movsb",
            inout("rdi") dst => _,
            inout("rsi") src => _,
            inout("rcx") n => _,
            options(nostack, preserves_flags),
        );
    }
}

// --- entry ----------------------------------------------------------------------

/// The gated entry. SysV: `rdi` = the request, return code in `rax` (for a read,
/// with the file's length above the low 8 bits).
///
/// 1. `r12` = this object's slot base, from RIP.
/// 2. Take the lock in `State` or return `ST_BUSY`: the private stack and the
///    use counts are shared, so only one thread may be inside at a time.
/// 3. Switch to the private stack (16-byte aligned at the call), run.
/// 4. Zero the whole private stack, restore the caller's stack, release the
///    lock, return. Returning faults the thread back out of the gated context
///    on its first instruction fetch in the agent's code.
#[unsafe(naked)]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.caveat_entry")]
pub unsafe extern "C" fn caveat_entry(request: *const u8) -> u64 {
    core::arch::naked_asm!(
        "push rbx",
        "push r12",
        "lea r12, [rip + 0]",
        "and r12, {slot_mask}",
        "xor eax, eax",
        "mov ecx, 1",
        "lock cmpxchg dword ptr [r12 + {state}], ecx",
        "jne 2f",
        "mov rbx, rsp",
        "lea rsp, [r12 + {stack_top}]",
        "mov rsi, rdi",
        "mov rdi, r12",
        "call {run}",
        "mov r8, rax",
        "lea rdi, [r12 + {stack_bottom}]",
        "mov ecx, {stack_size}",
        "xor eax, eax",
        "rep stosb",
        "mov rax, r8",
        "mov rsp, rbx",
        "mov dword ptr [r12 + {state}], 0",
        "pop r12",
        "pop rbx",
        "ret",
        "2:",
        "mov eax, {busy}",
        "pop r12",
        "pop rbx",
        "ret",
        slot_mask = const -(1i64 << 30),
        state = const STATE_OFFSET,
        stack_top = const STACK_TOP,
        stack_bottom = const STACK_BOTTOM,
        stack_size = const STACK_TOP - STACK_BOTTOM,
        busy = const ST_BUSY,
        run = sym run,
    );
}

/// Whether `[start, start + len)` overlaps `[base, base + MAX_SIZE)`.
#[inline(always)]
fn overlaps_slot(start: usize, len: usize, base: usize) -> bool {
    let end = start.saturating_add(len);
    start < base.saturating_add(MAX_SIZE) && end > base
}

/// Every check, then the operation. `base` is this routine object's slot base.
#[inline(never)]
extern "C" fn run(base: *mut u8, request: *const u8) -> u64 {
    unsafe {
        // Copy the request once; the agent may change its memory concurrently.
        let op = rd32(request);
        let entry = rd32(request.add(4));
        let len = rd64(request.add(8));
        let data = rd64(request.add(16)) as usize;
        let target = rd64(request.add(24)) as usize;

        if rd64(base.add(RECORD_OFFSET)) != RECORD_MAGIC {
            return ST_BAD_RECORD;
        }
        let count = rd32(base.add(RECORD_OFFSET + 8));
        if count > MAX_ENTRIES || entry >= count {
            return ST_BAD_ENTRY;
        }
        let e = base.add(ENTRIES_OFFSET + entry as usize * ENTRY_SIZE);
        let tag_lo = rd64(e);
        let tag_hi = rd64(e.add(8));
        let ops = rd32(e.add(16));
        let max_uses = rd32(e.add(20));
        let max_bytes = rd64(e.add(24));

        if !(op == OP_WRITE || op == OP_MAKE || op == OP_DELETE || op == OP_READ) || ops & op == 0 {
            return ST_OP_NOT_ALLOWED;
        }
        // The target must be a whole object mapping (slot-aligned), not this
        // object, and carry this entry's tag. Only the broker writes tags and
        // only this routine writes sealed files, so the agent can't forge one.
        if target == 0 || target & (MAX_SIZE - 1) != 0 || target == base as usize {
            return ST_BAD_TARGET;
        }
        let target = target as *mut u8;
        let header = target.add(NULLPAGE_SIZE);
        if rd64(header) != FILE_MAGIC {
            return ST_BAD_TARGET;
        }
        if rd64(header.add(16)) != tag_lo || rd64(header.add(24)) != tag_hi {
            return ST_TAG_MISMATCH;
        }
        let uses_p = base.add(STATE_USES + entry as usize * 4);
        let status_p = base.add(STATE_STATUS + entry as usize * 4);
        let len_p = base.add(STATE_LEN + entry as usize * 8);
        let uses = rd32(uses_p);
        if max_uses != 0 && uses >= max_uses {
            return ST_USED_UP;
        }

        let mut result = ST_OK;
        if op == OP_READ {
            // Here `data` and `len` are the buffer to fill.
            let file_len = rd64(header.add(8));
            if file_len > max_bytes || file_len > MAX_FILE_BYTES || file_len > len {
                return ST_TOO_LARGE;
            }
            // Never over this object: that would let the agent rewrite the
            // record, the state or the private stack with a file's contents.
            if overlaps_slot(data, file_len as usize, base as usize) {
                return ST_BAD_TARGET;
            }
            copy_bytes(data as *mut u8, target.add(FILE_DATA_OFFSET), file_len as usize);
            wr64(len_p, file_len);
            result |= file_len << 8;
        } else if op == OP_DELETE {
            wr64(header.add(8), 0);
            wr64(header, DELETED_MAGIC);
            wr64(len_p, 0);
        } else {
            if len > max_bytes || len > MAX_FILE_BYTES {
                return ST_TOO_LARGE;
            }
            // The source must not be this object: no copying the record, the
            // state or the private stack out into a file.
            if len != 0 && overlaps_slot(data, len as usize, base as usize) {
                return ST_BAD_TARGET;
            }
            copy_bytes(target.add(FILE_DATA_OFFSET), data as *const u8, len as usize);
            wr64(header.add(8), len);
            wr64(len_p, len);
        }
        wr32(status_p, rd32(status_p) | op);
        wr32(uses_p, uses.wrapping_add(1));
        result
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
