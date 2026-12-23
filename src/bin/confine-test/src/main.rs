//! Zero-authority test: a thread in a `DENY_DEFAULTS` security context can do
//! only what its capabilities allow.
//!
//! Each case runs [`probe`], a few position-independent instructions copied
//! into an object of its own (its code, stack and parameters), on a fresh
//! thread. The probe enters the test context and is then on its own: the only
//! thing it has a capability for is that object, so it can't use the runtime,
//! the heap or libc. It tries one thing and records its progress in the
//! object. This program, unconfined, watches that progress: a denied access
//! kills the probe, so its last recorded stage is where it was stopped.
//!
//! Every "blocked" case has a control in which the same access goes through,
//! so a probe that is broken for some other reason can't pass as a denial.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use twizzler::{
    marker::BaseType,
    object::{Object, ObjectBuilder, RawObject, TypedObject},
};
use twizzler_abi::{
    arch::syscall::raw_syscall,
    object::{MAX_SIZE, NULLPAGE_SIZE, ObjID, Protections},
    syscall::{
        DeleteFlags, ObjectControlCmd, ObjectCreate, ObjectSource, Syscall, ThreadControl,
        ThreadSpawnArgs, ThreadSpawnFlags, ThreadSync, ThreadSyncFlags, ThreadSyncOp,
        ThreadSyncReference, ThreadSyncSleep, UpcallTargetSpawnOption, sys_sctx_attach,
        sys_thread_self_id,
    },
    thread::ExecutionState,
};
use twizzler_rt_abi::object::MapFlags;
use twizzler_security::{
    Cap, Gate, HashingAlgo, Revoc, SecCtx, SecCtxFlags, SigningKey, SigningScheme, VerifyingKey,
};

const R: Protections = Protections::READ;
const W: Protections = Protections::WRITE;
const X: Protections = Protections::EXEC;

// --- the probe object: parameters, stack, code (offsets from its start) --------

const PARAMS: usize = 0x2000;
const STACK_TOP: usize = 0x8000;
/// Where a case can put structures for its syscall to point to.
const DATA: usize = 0x3000;
const CHILD_STACK: usize = 0x8000;
const CHILD_STACK_SIZE: usize = 0x4000;
const CODE: usize = 0x10000;
const CODE_LEN: usize = 0x1000;

#[repr(C)]
struct Params {
    stage: AtomicU64,
    value: AtomicU64,
    ret: AtomicU64,
    go: AtomicU64,
    ctx: [u64; 2],
    op: u64,
    target: u64,
    call: [u64; 7],
}

const STAGE: usize = PARAMS + core::mem::offset_of!(Params, stage);
const VALUE: usize = PARAMS + core::mem::offset_of!(Params, value);
const RET: usize = PARAMS + core::mem::offset_of!(Params, ret);
const GO: usize = PARAMS + core::mem::offset_of!(Params, go);
const CTX: usize = PARAMS + core::mem::offset_of!(Params, ctx);
const OP: usize = PARAMS + core::mem::offset_of!(Params, op);
const TARGET: usize = PARAMS + core::mem::offset_of!(Params, target);
const CALL: usize = PARAMS + core::mem::offset_of!(Params, call);

const NOTHING: u64 = 0;
/// Read `target`.
const READ: u64 = 1;
/// Read `target`, then write to it.
const READ_WRITE: u64 = 2;
/// Call `target`.
const EXEC: u64 = 3;
/// Make the syscall in `call`, then read `target`.
const SYSCALL_READ: u64 = 4;
/// Read `target`, wait for `go`, then read it again.
const READ_WAIT_READ: u64 = 5;

/// Progress: running, confined, first step done, second step done.
const CONFINED: u64 = 2;
const STEP1: u64 = 3;
const STEP2: u64 = 4;

const WRITTEN: u64 = 0xbad;

/// `rdi` = the probe object's address. Never returns.
#[unsafe(naked)]
unsafe extern "C" fn probe(object: u64) -> ! {
    core::arch::naked_asm!(
        "mov rbx, rdi",
        "lea rsp, [rbx + {stack_top}]",
        "mov qword ptr [rbx + {stage}], 1",
        // sys_thread_set_active_sctx_id(ctx)
        "mov eax, {thread_ctrl}",
        "xor edi, edi",
        "xor esi, esi",
        "mov edx, {set_sctx}",
        "mov r10, [rbx + {ctx}]",
        "mov r9, [rbx + {ctx} + 8]",
        "xor r8d, r8d",
        "syscall",
        "mov [rbx + {ret}], rax",
        "test rax, rax",
        "jnz 90f",
        "mov qword ptr [rbx + {stage}], 2",
        "mov rcx, [rbx + {op}]",
        "mov r12, [rbx + {target}]",
        "cmp rcx, 1",
        "je 21f",
        "cmp rcx, 2",
        "je 22f",
        "cmp rcx, 3",
        "je 23f",
        "cmp rcx, 4",
        "je 24f",
        "cmp rcx, 5",
        "je 25f",
        "mov qword ptr [rbx + {stage}], 3",
        "jmp 90f",
        // READ
        "21:",
        "mov rax, [r12]",
        "mov [rbx + {value}], rax",
        "mov qword ptr [rbx + {stage}], 3",
        "jmp 90f",
        // READ_WRITE
        "22:",
        "mov rax, [r12]",
        "mov [rbx + {value}], rax",
        "mov qword ptr [rbx + {stage}], 3",
        "mov qword ptr [r12], {written}",
        "mov qword ptr [rbx + {stage}], 4",
        "jmp 90f",
        // EXEC
        "23:",
        "call r12",
        "mov qword ptr [rbx + {stage}], 3",
        "jmp 90f",
        // SYSCALL_READ
        "24:",
        "mov rax, [rbx + {call}]",
        "mov rdi, [rbx + {call} + 8]",
        "mov rsi, [rbx + {call} + 16]",
        "mov rdx, [rbx + {call} + 24]",
        "mov r10, [rbx + {call} + 32]",
        "mov r9, [rbx + {call} + 40]",
        "mov r8, [rbx + {call} + 48]",
        "syscall",
        "mov [rbx + {ret}], rax",
        "mov qword ptr [rbx + {stage}], 3",
        "mov rax, [r12]",
        "mov [rbx + {value}], rax",
        "mov qword ptr [rbx + {stage}], 4",
        "jmp 90f",
        // READ_WAIT_READ
        "25:",
        "mov rax, [r12]",
        "mov [rbx + {value}], rax",
        "mov qword ptr [rbx + {stage}], 3",
        "26:",
        "pause",
        "cmp qword ptr [rbx + {go}], 0",
        "je 26b",
        "mov rax, [r12]",
        "mov [rbx + {value}], rax",
        "mov qword ptr [rbx + {stage}], 4",
        // sys_thread_exit(0)
        "90:",
        "mov eax, {thread_ctrl}",
        "xor edi, edi",
        "xor esi, esi",
        "mov edx, {exit}",
        "xor r10d, r10d",
        "xor r9d, r9d",
        "xor r8d, r8d",
        "syscall",
        "ud2",
        stack_top = const STACK_TOP,
        stage = const STAGE,
        value = const VALUE,
        ret = const RET,
        go = const GO,
        ctx = const CTX,
        op = const OP,
        target = const TARGET,
        call = const CALL,
        written = const WRITTEN,
        thread_ctrl = const Syscall::ThreadCtrl as u64,
        set_sctx = const ThreadControl::SetActiveSctxId as u64,
        exit = const ThreadControl::Exit as u64,
    );
}

/// An ordinary function of this program, for the EXEC cases.
#[unsafe(naked)]
unsafe extern "C" fn just_return() {
    core::arch::naked_asm!("ret");
}

// --- objects and capabilities --------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct Word(u64);

impl BaseType for Word {
    fn fingerprint() -> u64 {
        0xc0f1
    }
}

const SECRET: u64 = 0x5ec2_e700_5ec2_e700;

struct Lab {
    signing: Object<SigningKey>,
    verifying: Object<VerifyingKey>,
}

impl Lab {
    /// An object capabilities can be minted for. Its default protections allow
    /// everything, so only the context can be what denies an access.
    fn object(&self) -> Object<Word> {
        let spec = ObjectCreate::new(
            Default::default(),
            Default::default(),
            Some(self.verifying.id()),
            Default::default(),
            R | W | X,
        );
        ObjectBuilder::new(spec).build(Word(SECRET)).expect("create object")
    }

    /// A context, which capabilities can be minted for too: one with READ is what allows a
    /// confined thread to attach it.
    fn context(&self, flags: SecCtxFlags) -> SecCtx {
        let spec = ObjectCreate::new(
            Default::default(),
            Default::default(),
            Some(self.verifying.id()),
            Default::default(),
            R | W,
        );
        SecCtx::new(spec, Protections::all(), flags).expect("create context")
    }

    fn grant(&self, ctx: &mut SecCtx, target: ObjID, prots: Protections) {
        let cap = Cap::new(
            target,
            ctx.id(),
            prots,
            self.signing.base(),
            Revoc::default(),
            Gate::default(),
            HashingAlgo::default(),
        )
        .expect("mint capability");
        ctx.insert_cap(cap).expect("insert capability");
    }

    /// A probe object holding the code, which `ctx` may use.
    fn probe(&self, ctx: &mut SecCtx, op: u64, target: u64, call: [u64; 7]) -> Probe {
        let id = self.object().id();
        let object = Object::<Word>::map(id, MapFlags::READ | MapFlags::WRITE | MapFlags::EXEC)
            .expect("map probe");
        let code = object.lea_mut(CODE, CODE_LEN).expect("code range");
        let params = object
            .lea_mut(PARAMS, size_of::<Params>())
            .expect("params range")
            .cast::<Params>();
        // SAFETY: both ranges are in this new object, which nothing else uses
        // yet. The copy may run past the end of `probe` into whatever follows
        // it, which is mapped code and is never executed from the copy.
        unsafe {
            core::ptr::copy_nonoverlapping(probe as *const () as *const u8, code, PROBE_LEN);
            params.write(Params {
                stage: AtomicU64::new(0),
                value: AtomicU64::new(0),
                ret: AtomicU64::new(0),
                go: AtomicU64::new(0),
                ctx: ctx.id().parts(),
                op,
                target,
                call,
            });
        }
        self.grant(ctx, id, R | W | X);
        Probe { object }
    }
}

/// Upper bound on the length of [`probe`].
const PROBE_LEN: usize = 0x200;

struct Probe {
    object: Object<Word>,
}

impl Probe {
    fn params(&self) -> &Params {
        let ptr = self.object.lea(PARAMS, size_of::<Params>()).expect("params range");
        // SAFETY: written in `Lab::probe`; changed afterwards only through atomics.
        unsafe { &*ptr.cast::<Params>() }
    }

    fn address(&self) -> u64 {
        self.object.lea(CODE, 1).expect("code range") as u64 - CODE as u64
    }

    /// Copy `value` to `DATA`, and give its address.
    fn put<T>(&self, value: T) -> u64 {
        let ptr = self.object.lea_mut(DATA, size_of::<T>()).expect("data range").cast::<T>();
        assert!(size_of::<T>() <= 0x1000 && ptr.is_aligned());
        // SAFETY: in range and aligned, and the probe hasn't started.
        unsafe { ptr.write(value) };
        ptr as u64
    }

    /// Set the syscall to make: its number, then its arguments. Only before starting.
    fn set_call(&self, call: [u64; 7]) {
        let ptr = self.object.lea_mut(CALL, size_of_val(&call)).expect("call range");
        // SAFETY: as for `put`.
        unsafe { ptr.cast::<[u64; 7]>().write(call) };
    }

    /// Set what to access. Only before starting.
    fn set_target(&self, target: u64) {
        let ptr = self.object.lea_mut(TARGET, size_of_val(&target)).expect("target range");
        // SAFETY: as for `put`.
        unsafe { ptr.cast::<u64>().write(target) };
    }

    /// Start the probe on a new thread, with `ctx` attached.
    fn start(&self, ctx: ObjID) {
        let address = self.address();
        std::thread::spawn(move || {
            sys_sctx_attach(ctx).expect("attach context");
            // SAFETY: a copy of `probe`, with its parameters in place.
            unsafe {
                let entry: unsafe extern "C" fn(u64) -> ! =
                    core::mem::transmute((address + CODE as u64) as *const ());
                entry(address)
            }
        });
    }

    /// Wait for `stage`, or give up once there has been no progress for a while.
    fn wait_for(&self, stage: u64) -> u64 {
        let mut last = 0;
        let mut since = Instant::now();
        loop {
            let now = self.params().stage.load(Ordering::SeqCst);
            if now >= stage {
                return now;
            }
            if now != last {
                last = now;
                since = Instant::now();
            }
            let patience = if now == 0 { 5000 } else { 700 };
            if since.elapsed() > Duration::from_millis(patience) {
                return now;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// A thread that does nothing but show it is still running.
struct Victim {
    id: ObjID,
    beats: Arc<AtomicU64>,
}

impl Victim {
    fn start() -> Self {
        let beats = Arc::new(AtomicU64::new(0));
        let (send, receive) = std::sync::mpsc::channel();
        let theirs = beats.clone();
        std::thread::spawn(move || {
            send.send(sys_thread_self_id()).expect("report thread id");
            loop {
                theirs.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        Self { id: receive.recv().expect("thread id"), beats }
    }

    fn is_running(&self) -> bool {
        std::thread::sleep(Duration::from_millis(100));
        let before = self.beats.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(300));
        self.beats.load(Ordering::SeqCst) > before
    }
}

/// `confine-test fault`: do what an ordinary program isn't allowed to. It should be stopped, and
/// the shell come back; the line after the access should not be printed.
fn fault() {
    let sealed = ObjectCreate::new(
        Default::default(),
        Default::default(),
        None,
        Default::default(),
        Protections::empty(),
    );
    let id = twizzler_abi::syscall::sys_object_create(sealed, &[], &[]).expect("create object");
    let object = Object::<Word>::map(id, MapFlags::READ).expect("map object");
    println!("reading an object nobody has access to");
    // SAFETY: not a valid access, on purpose; it is volatile so that it does happen.
    let value = unsafe { object.base_ptr::<Word>().read_volatile() };
    println!("FAIL: read {:#x}", value.0);
}

/// `confine-test fault-syscall`: the same, by giving the kernel a bad pointer.
fn fault_syscall() {
    println!("having the kernel write to an address with nothing mapped");
    // SAFETY: not a valid argument, on purpose.
    let ret = unsafe { raw_syscall(Syscall::SysInfo, &[0x3fff_0000_2000]) };
    println!("FAIL: returned {ret:?}");
}

// --- cases ---------------------------------------------------------------------

struct Results {
    failed: u32,
    total: u32,
}

impl Results {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        self.total += 1;
        self.failed += !ok as u32;
        println!("{} {name} ({detail})", if ok { "PASS" } else { "FAIL" });
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("fault") => return fault(),
        Some("fault-syscall") => return fault_syscall(),
        _ => {}
    }
    let (signing, verifying) =
        SigningKey::new_keypair(&SigningScheme::Ecdsa, ObjectCreate::default()).expect("keypair");
    let lab = Lab { signing, verifying };
    let mut results = Results { failed: 0, total: 0 };
    let deny = SecCtxFlags::DENY_DEFAULTS;
    let none = [0; 7];

    // Run one probe in a new context with `flags`, holding `cap` on the target
    // object, and compare how far it got with `expect`.
    let mut run = |name: &str, flags, cap: Option<Protections>, op, call: [u64; 7], expect: u64| {
        let target = lab.object();
        let mut ctx = lab.context(flags);
        if let Some(prots) = cap {
            lab.grant(&mut ctx, target.id(), prots);
        }
        let address = target.base_ptr::<Word>() as u64;
        let probe = lab.probe(&mut ctx, op, address, call);
        probe.start(ctx.id());
        // Wait past `expect`, so that going further than it is noticed.
        let stage = probe.wait_for(expect + 1);
        let params = probe.params();
        let (value, ret) = (params.value.load(Ordering::SeqCst), params.ret.load(Ordering::SeqCst));
        let word = target.base().0;
        let reads = if op == SYSCALL_READ { STEP2 } else { STEP1 };
        let value_ok = op == NOTHING || op == EXEC || (value == SECRET) == (stage >= reads);
        let word_ok = (word == WRITTEN) == (op == READ_WRITE && stage >= STEP2);
        results.check(
            name,
            stage == expect && value_ok && word_ok,
            format!("stage {stage}, expected {expect}; syscall returned {ret:#x}"),
        );
    };

    // The probe itself, and the flag being what makes the difference.
    run("confined code can use its own object", deny, None, NOTHING, none, STEP1);
    run("control: ordinary context reads without a token", SecCtxFlags::empty(), None, READ, none, STEP1);
    run("control: ordinary context writes without a token", SecCtxFlags::empty(), None, READ_WRITE, none, STEP2);

    // Access follows the token exactly.
    run("read without a token is blocked", deny, None, READ, none, CONFINED);
    run("read with a read token works", deny, Some(R), READ, none, STEP1);
    run("write with only a read token is blocked", deny, Some(R), READ_WRITE, none, STEP1);
    run("write with a read-write token works", deny, Some(R | W), READ_WRITE, none, STEP2);

    // Ways out. Each makes a syscall, then tries to read the secret.
    let ctrl = Syscall::ThreadCtrl as u64;
    let set = ThreadControl::SetActiveSctxId as u64;
    run("switching to the null context doesn't help", deny, None, SYSCALL_READ, [ctrl, 0, 0, set, 0, 0, 0], STEP1);
    run(
        "control: from an ordinary context the switch is allowed",
        SecCtxFlags::empty(),
        None,
        SYSCALL_READ,
        [ctrl, 0, 0, set, 0, 0, 0],
        STEP2,
    );
    let home = twizzler_abi::syscall::sys_thread_active_sctx_id().parts();
    run("switching back to the program's context doesn't help", deny, None, SYSCALL_READ, [ctrl, 0, 0, set, home[0], home[1], 0], STEP1);
    let other = lab.context(SecCtxFlags::empty());
    let id = other.id().parts();
    run("attaching another context doesn't help", deny, None, SYSCALL_READ, [Syscall::SctxAttach as u64, id[0], id[1], 0, 0, 0, 0], STEP1);

    // Executing ordinary code.
    for (name, flags, expect) in [
        ("running code without a token is blocked", deny, CONFINED),
        ("control: ordinary context can run it", SecCtxFlags::empty(), STEP1),
    ] {
        let mut ctx = lab.context(flags);
        let probe = lab.probe(&mut ctx, EXEC, just_return as *const () as u64, none);
        probe.start(ctx.id());
        let stage = probe.wait_for(expect + 1);
        results.check(name, stage == expect, format!("stage {stage}, expected {expect}"));
    }

    // Syscalls: the kernel must not do for the probe what it couldn't do itself. `ret` is the
    // syscall's first return value, and `check` also gets the target object. For each attack there
    // is a control, the same call from an ordinary context, and where it makes sense also with the
    // token that allows it.
    let ordinary = SecCtxFlags::empty();
    let mut syscall = |name: &str,
                       flags,
                       cap: Option<Protections>,
                       make: &dyn Fn(&Probe, &Object<Word>) -> [u64; 7],
                       check: &dyn Fn(u64, &Object<Word>) -> bool| {
        let target = lab.object();
        let mut ctx = lab.context(flags);
        if let Some(prots) = cap {
            lab.grant(&mut ctx, target.id(), prots);
        }
        let probe = lab.probe(&mut ctx, SYSCALL_READ, 0, none);
        probe.set_call(make(&probe, &target));
        // It then reads its own object, to show that it is still running and hasn't been moved
        // somewhere it can't.
        probe.set_target(probe.address() + STAGE as u64);
        probe.start(ctx.id());
        let stage = probe.wait_for(STEP2);
        let ret = probe.params().ret.load(Ordering::SeqCst);
        results.check(
            name,
            stage == STEP2 && check(ret, &target),
            format!("stage {stage}, expected {STEP2}; returned {ret:#x}"),
        );
    };

    // Have the kernel write to the target.
    let random = |_: &Probe, t: &Object<Word>| {
        [Syscall::GetRandom as u64, t.base_ptr::<Word>() as u64, 8, 0, 0, 0, 0]
    };
    let intact = |t: &Object<Word>| t.base().0 == SECRET;
    syscall("kernel won't write to an object for it", deny, None, &random, &|r, t| r != 0 && intact(t));
    syscall("... nor with only a read token", deny, Some(R), &random, &|r, t| r != 0 && intact(t));
    syscall("... but does with a read-write token", deny, Some(R | W), &random, &|r, t| r == 0 && !intact(t));
    syscall("control: ordinary context can", ordinary, None, &random, &|r, t| r == 0 && !intact(t));

    // ... or to the kernel itself.
    let kernel = |_: &Probe, _: &Object<Word>| {
        [Syscall::GetRandom as u64, 0xffff_ffff_8000_0000, 8, 0, 0, 0, 0]
    };
    syscall("kernel won't write to its own memory for it", deny, None, &kernel, &|r, _| r != 0);

    // Copy the target into a new object. Returns half of an object ID, or 0 on error.
    let copy = |p: &Probe, t: &Object<Word>| {
        #[repr(C)]
        struct Copy(ObjectCreate, ObjectSource);
        let create = ObjectCreate::new(Default::default(), Default::default(), None, Default::default(), R | W);
        let source = ObjectSource::new_copy(t.id(), NULLPAGE_SIZE as u64, NULLPAGE_SIZE as u64, 0x1000);
        let data = p.put(Copy(create, source));
        let source = data + core::mem::offset_of!(Copy, 1) as u64;
        // No ties: an empty list, but it still needs a valid address.
        [Syscall::ObjectCreate as u64, data, source, 1, data, 0, 0]
    };
    syscall("can't copy an object into a new one", deny, None, &copy, &|r, _| r == 0);
    syscall("control: ordinary context can", ordinary, None, &copy, &|r, _| r != 0);

    // Delete it.
    let delete = |_: &Probe, t: &Object<Word>| {
        let [hi, lo] = t.id().parts();
        let (cmd, opts) = ObjectControlCmd::Delete(DeleteFlags::empty()).into();
        [Syscall::ObjectCtrl as u64, hi, lo, cmd, opts, 0, 0]
    };
    syscall("can't delete an object", deny, None, &delete, &|r, _| r != 0);
    syscall("control: ordinary context can", ordinary, None, &delete, &|r, _| r == 0);

    // Guess at a word: a sleep that returns at once means the guess was wrong.
    let guess = |p: &Probe, t: &Object<Word>| {
        let sleep = ThreadSyncSleep::new(
            ThreadSyncReference::ObjectRef(t.id(), NULLPAGE_SIZE),
            SECRET + 1,
            ThreadSyncOp::Equal,
            ThreadSyncFlags::empty(),
        );
        [Syscall::ThreadSync as u64, p.put(ThreadSync::new_sleep(sleep)), 1, 0, 0, 0, 0]
    };
    syscall("can't test an object's contents by sleeping on it", deny, None, &guess, &|r, _| r != 0);
    syscall("... but can with a read token", deny, Some(R), &guess, &|r, _| r == 0);
    syscall("control: ordinary context can", ordinary, None, &guess, &|r, _| r == 0);

    // Map it. The slot is the one it is already in, so this changes nothing.
    let map = |p: &Probe, t: &Object<Word>| {
        let [hi, lo] = t.id().parts();
        let slot = t.base_ptr::<Word>() as u64 / MAX_SIZE as u64;
        let flags = MapFlags::READ.bits() as u64;
        [Syscall::ObjectMap as u64, hi, lo, slot, R.bits() as u64, flags, p.put(None::<ObjID>)]
    };
    syscall("can't map an object", deny, None, &map, &|r, _| r != 0);
    syscall("... but can with a read token", deny, Some(R), &map, &|r, _| r == 0);

    // Stop another thread.
    let victim = Victim::start();
    let [hi, lo] = victim.id.parts();
    let kill = |_: &Probe, _: &Object<Word>| {
        [ctrl, hi, lo, ThreadControl::ChangeState as u64, ExecutionState::Exited.to_status(), 0, 0]
    };
    syscall("can't stop another thread", deny, None, &kill, &|r, _| r != 0 && victim.is_running());
    syscall("control: ordinary context can", ordinary, None, &kill, &|r, _| r == 0 && !victim.is_running());

    // Shut the machine down (what `sys_debug_shutdown` does). No control for this one.
    let shutdown = |_: &Probe, _: &Object<Word>| [Syscall::Null as u64, 0x12345678, 0, 0, 0, 0, 0];
    syscall("can't shut the machine down", deny, None, &shutdown, &|r, _| r != 0);

    // Resume from an upcall it never got, which sets the context to run in.
    let resume = |p: &Probe, _: &Object<Word>| {
        [ctrl, 0, 0, ThreadControl::ResumeFromUpcall as u64, p.address() + DATA as u64, 0, 0]
    };
    syscall("can't fake a return from an upcall", deny, None, &resume, &|r, _| r != 0);

    // Attaching a context gives what that context allows, so it takes a token for the context.
    for (name, flags, token, expect) in [
        ("attaching a context works with a token for it", deny, Some(R), STEP2),
        ("... but not without one", deny, None, STEP1),
        ("... nor if it is an ordinary context", ordinary, Some(R), STEP1),
    ] {
        let target = lab.object();
        let mut ctx = lab.context(deny);
        let mut other = lab.context(flags);
        lab.grant(&mut other, target.id(), R);
        if let Some(prots) = token {
            lab.grant(&mut ctx, other.id(), prots);
        }
        let [hi, lo] = other.id().parts();
        let call = [Syscall::SctxAttach as u64, hi, lo, 0, 0, 0, 0];
        let probe = lab.probe(&mut ctx, SYSCALL_READ, target.base_ptr::<Word>() as u64, call);
        // The other context has to allow the probe's own code too, to be run in.
        lab.grant(&mut other, probe.object.id(), R | W | X);
        probe.start(ctx.id());
        let stage = probe.wait_for(STEP2);
        let ret = probe.params().ret.load(Ordering::SeqCst);
        results.check(
            name,
            stage == expect && (ret == 0) == (expect == STEP2),
            format!("stage {stage}, expected {expect}; attach returned {ret:#x}"),
        );
    }

    // A thread it starts is confined too.
    {
        let target = lab.object();
        let address = target.base_ptr::<Word>() as u64;
        let mut ctx = lab.context(deny);
        // The child is a second probe, started by the first one's syscall.
        let child = lab.probe(&mut ctx, READ, address, none);
        child.put(ThreadSpawnArgs::new(
            child.address() as usize + CODE,
            child.address() as usize + CHILD_STACK,
            CHILD_STACK_SIZE,
            0,
            child.address() as usize,
            ThreadSpawnFlags::empty(),
            None,
            UpcallTargetSpawnOption::DefaultAbort,
        ));
        let call = [Syscall::Spawn as u64, child.address() + DATA as u64, 0, 0, 0, 0, 0];
        let own = child.address() + PARAMS as u64;
        let parent = lab.probe(&mut ctx, SYSCALL_READ, own, call);
        parent.start(ctx.id());
        let started = parent.wait_for(STEP2);
        let stage = child.wait_for(STEP1);
        results.check(
            "a thread it starts is confined too",
            started == STEP2 && stage == CONFINED,
            format!("parent stage {started}, expected {STEP2}; child stage {stage}, expected {CONFINED}"),
        );
    }

    // The first write to a copy-on-write page gives the object a new page. A context that already
    // had the old one mapped must see the write too, through either kind of mapping (see below).
    for (name, flags) in [
        ("a write reaches a read-write mapping in another context", MapFlags::READ | MapFlags::WRITE),
        ("a write reaches a read-only mapping in another context", MapFlags::READ),
    ] {
        let original = lab.object();
        let spec = ObjectCreate::new(
            Default::default(),
            Default::default(),
            Some(lab.verifying.id()),
            Default::default(),
            R | W,
        );
        let page = NULLPAGE_SIZE as u64;
        let source = ObjectSource::new_copy(original.id(), page, page, NULLPAGE_SIZE);
        let copy = twizzler_abi::syscall::sys_object_create(spec, &[source.into()], &[]).expect("copy object");
        let target = Object::<Word>::map(copy, flags).expect("map copy");
        let mut ctx = lab.context(deny);
        lab.grant(&mut ctx, copy, R);
        let probe = lab.probe(&mut ctx, READ_WAIT_READ, target.base_ptr::<Word>() as u64, none);
        probe.start(ctx.id());
        let stage = probe.wait_for(STEP1);
        let before = probe.params().value.load(Ordering::SeqCst);
        let writer = Object::<Word>::map(copy, MapFlags::READ | MapFlags::WRITE).expect("map copy");
        // SAFETY: a valid mapping, which the probe only reads.
        unsafe { writer.base_ptr::<Word>().cast_mut().cast::<u64>().write_volatile(WRITTEN) };
        probe.params().go.store(1, Ordering::SeqCst);
        let after_stage = probe.wait_for(STEP2);
        let after = probe.params().value.load(Ordering::SeqCst);
        results.check(
            name,
            stage == STEP1 && before == SECRET && after_stage == STEP2 && after == WRITTEN,
            format!("read {before:#x} then {after:#x} (stage {after_stage}), expected {SECRET:#x} then {WRITTEN:#x}"),
        );
        // Keep the page shared until here.
        drop(original);
    }

    // Revoking takes effect on a page already in use, through a read-only
    // mapping (which the kernel maps with a shared page table) and a normal one.
    for (name, flags) in [
        ("revoking cuts off a read-write mapping", MapFlags::READ | MapFlags::WRITE),
        ("revoking cuts off a read-only mapping", MapFlags::READ),
    ] {
        let target = Object::<Word>::map(lab.object().id(), flags).expect("map target");
        let mut ctx = lab.context(deny);
        lab.grant(&mut ctx, target.id(), R);
        let probe = lab.probe(&mut ctx, READ_WAIT_READ, target.base_ptr::<Word>() as u64, none);
        probe.start(ctx.id());
        let before = probe.wait_for(STEP1);
        ctx.revoke().expect("revoke");
        probe.params().go.store(1, Ordering::SeqCst);
        let after = probe.wait_for(STEP2);
        results.check(
            name,
            before == STEP1 && after == STEP1,
            format!("stage {before} before, {after} after, expected {STEP1} and {STEP1}"),
        );
    }

    // Objects the context has a mask for: their own default protections apply, up to the mask.
    // These have no signing key, so no capability could be made for them.
    for (name, default_prots, mask, op, expected) in [
        ("an ordinary object the context allows can be read and written", R | W, R | W, READ_WRITE, STEP2),
        ("but not written if it allows only reading", R | W, R, READ_WRITE, STEP1),
        ("and never beyond the object's default protections", R, R | W, READ_WRITE, STEP1),
        ("so a sealed object stays sealed", Protections::empty(), R | W, READ, CONFINED),
    ] {
        let source = ObjectBuilder::<Word>::default().build(Word(SECRET)).expect("create source");
        let page = NULLPAGE_SIZE as u64;
        let spec = ObjectCreate::new(Default::default(), Default::default(), None, Default::default(), default_prots);
        let copy = ObjectSource::new_copy(source.id(), page, page, NULLPAGE_SIZE);
        let target = twizzler_abi::syscall::sys_object_create(spec, &[copy.into()], &[]).expect("create target");
        let flags = MapFlags::READ | MapFlags::WRITE;
        let target = twizzler_rt_abi::object::twz_rt_map_object(target, flags).expect("map target");
        let mut ctx = lab.context(deny);
        ctx.allow_defaults(target.id(), mask).expect("allow defaults");
        let probe = lab.probe(&mut ctx, op, target.start() as u64 + page, none);
        probe.start(ctx.id());
        let stage = probe.wait_for(expected + 1);
        results.check(name, stage == expected, format!("stage {stage}, expected {expected}"));
    }

    // The kernel used to ask the pager for a missing object forever.
    let missing = Object::<Word>::map(ObjID::from(0x1234_5678_9abc_def0_0fed_cba9_8765_4321u128), MapFlags::READ);
    results.check(
        "mapping an object that doesn't exist fails",
        missing.is_err(),
        format!("mapped: {}", missing.is_ok()),
    );

    println!("confine-test: {} of {} passed", results.total - results.failed, results.total);
    std::process::exit(results.failed.min(1) as i32);
}
