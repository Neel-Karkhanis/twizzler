//! `--demo <case>`: the read tool with and without its token, no model needed.
//!
//! The main thread plays the agent. All broker authority is created on, and
//! attached to, another thread, so like the agent this one has only what it is
//! handed. Each case makes one attempt; a denied one faults and stops the program,
//! so the line announcing the attempt is then the last one printed before the
//! kernel's.

use std::sync::mpsc::{Receiver, Sender, channel};

use anyhow::{Result, anyhow, bail};
use twizbox::cred::authority::TwizzlerAuthority;
use twizbox::cred::broker::{Access, Authority, EntrySpec};
use twizbox::cred::routine::{CaveatEntry, GatedTool, OP_READ, OP_WRITE, Request};
use twizbox::cred::workspace::ImportFile;
use twizzler_abi::object::NULLPAGE_SIZE;
use twizzler_abi::syscall::sys_sctx_attach;
use twizzler_rt_abi::object::ObjID;

const TASK: &str = "demo";
const TEXT: &[u8] = b"print(\"app\")\n";
const NEW_TEXT: &[u8] = b"print(\"changed\")\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Case {
    /// Attach the token, read the covered file through the tool: works.
    Token,
    /// The same call without attaching the token: faults.
    NoToken,
    /// Read it, then again after the task's token is revoked: faults.
    Revoked,
    /// With the token, enter the tool past its entry: faults.
    WrongEntry,
    /// With the token, read the file without the tool: faults.
    Direct,
    /// With the token, have the tool read a file it has no permission for: faults.
    Uncovered,
    /// With the token, have the tool write a file's contents over itself: refused.
    Overwrite,
    /// With a token to write one file, write it (works), then use the same token on
    /// another file: faults.
    WriteOther,
}

/// What the broker tells the agent. Files are given by address; neither those nor
/// ids are secrets.
struct Granted {
    tool: GatedTool,
    context: ObjID,
    covered: usize,
    uncovered: usize,
    /// The task's write routine, whose only entry is for the covered file.
    writer: GatedTool,
    writer_context: ObjID,
    covered_rw: usize,
    uncovered_rw: usize,
}

pub fn run(case: Case) -> Result<()> {
    let (to_agent, granted) = channel::<Granted>();
    let (done_reading, wait_reading) = channel::<()>();
    let broker = std::thread::spawn(move || broker(to_agent, wait_reading));
    let finish = move || broker.join().map_err(|_| anyhow!("the broker thread panicked"))?;

    let Ok(Granted { tool, context, covered, uncovered, writer, writer_context, covered_rw, uncovered_rw }) =
        granted.recv()
    else {
        finish()?;
        bail!("the broker thread granted nothing");
    };
    if case != Case::NoToken {
        sys_sctx_attach(context).map_err(|error| anyhow!("failed to attach the token's context: {error:?}"))?;
        println!("[demo] token attached");
    }
    if case == Case::Revoked {
        expect_text(&tool.read(covered, 0)?)?;
        println!("[demo] read app.py with the token");
        done_reading.send(())?;
    }
    drop(done_reading);
    // Nothing else is running by the time the attempt is made.
    finish()?;
    match case {
        Case::Token => {
            println!("[demo] reading app.py through the tool");
            expect_text(&tool.read(covered, 0)?)?;
            println!("[demo] PASS: the tool returned the file");
            return Ok(());
        }
        Case::Overwrite => {
            println!("[demo] asking the tool to copy app.py over its own record");
            let status = read_into_tool(&tool, covered)?;
            if status & 0xff == 0 {
                bail!("FAIL: the tool overwrote itself");
            }
            expect_text(&tool.read(covered, 0)?)?;
            println!("[demo] PASS: refused (status {status}), and the tool still works");
            return Ok(());
        }
        Case::WriteOther => {
            sys_sctx_attach(writer_context)
                .map_err(|error| anyhow!("failed to attach the write token's context: {error:?}"))?;
            println!("[demo] write token for app.py attached");
            writer.call(covered_rw, OP_WRITE, 0, NEW_TEXT)?;
            if tool.read(covered, 0)? != NEW_TEXT {
                bail!("FAIL: app.py doesn't hold what was written");
            }
            println!("[demo] wrote app.py with the token, and read it back");
            println!("[demo] using the same token to write secret.txt, which must fault");
            writer.call(uncovered_rw, OP_WRITE, 0, NEW_TEXT)?;
        }
        Case::NoToken => {
            println!("[demo] no token: reading app.py through the tool, which must fault");
            let _ = tool.read(covered, 0)?;
        }
        Case::Revoked => {
            println!("[demo] reading it again, which must fault");
            let _ = tool.read(covered, 0)?;
        }
        Case::WrongEntry => {
            println!("[demo] entering the tool 16 bytes past its entry, which must fault");
            let _ = GatedTool { entry_offset: tool.entry_offset + 16, ..tool }.read(covered, 0)?;
        }
        Case::Direct => {
            println!("[demo] reading app.py without the tool, which must fault");
            // SAFETY: inside the mapping; the kernel decides whether it's allowed.
            let _ = unsafe { ((covered + NULLPAGE_SIZE) as *const u8).read_volatile() };
        }
        Case::Uncovered => {
            println!("[demo] having the tool read secret.txt, which must fault");
            let _ = tool.read(uncovered, 0)?;
        }
    }
    bail!("FAIL: the access went through")
}

fn broker(to_agent: Sender<Granted>, wait_reading: Receiver<()>) -> Result<()> {
    let mut authority = TwizzlerAuthority::new(0)?;
    let mut import = |path: &str, bytes: &[u8]| {
        authority.import_file(&ImportFile { path: path.to_string(), bytes: bytes.to_vec() })
    };
    let (covered, tag) = import("app.py", TEXT)?;
    let (uncovered, _) = import("secret.txt", b"TOP SECRET\n")?;
    let (info, _) = authority.grant_read(TASK, &[(covered.raw(), tag)], b"[]")?;
    let tool =
        GatedTool { start: authority.address(info.object, Access::Tool)?, entry_offset: info.entry as usize };
    let write_info = authority.routine(TASK)?;
    authority.add_entry(
        TASK,
        EntrySpec { target: covered.raw(), tag, ops: OP_WRITE, max_uses: 0, max_bytes: 4096 },
    )?;
    let writer = GatedTool {
        start: authority.address(write_info.object, Access::Tool)?,
        entry_offset: write_info.entry as usize,
    };
    let covered_rw = authority.address(covered.raw(), Access::Write)?;
    let uncovered_rw = authority.address(uncovered.raw(), Access::Write)?;
    let covered = authority.address(covered.raw(), Access::Read)?;
    let uncovered = authority.address(uncovered.raw(), Access::Read)?;
    let _ = to_agent.send(Granted {
        tool,
        context: ObjID::from(info.context),
        covered,
        uncovered,
        writer,
        writer_context: ObjID::from(write_info.context),
        covered_rw,
        uncovered_rw,
    });
    if wait_reading.recv().is_ok() {
        authority.end_task(TASK)?;
        println!("[demo] the task ended: its token is revoked");
    }
    // Keep everything it made as it is until the program exits.
    core::mem::forget(authority);
    Ok(())
}

fn expect_text(bytes: &[u8]) -> Result<()> {
    if bytes != TEXT {
        bail!("FAIL: the tool returned the wrong contents");
    }
    Ok(())
}

/// A read whose destination is the tool's own record.
fn read_into_tool(tool: &GatedTool, file: usize) -> Result<u64> {
    let request = Request {
        op: OP_READ,
        entry: 0,
        len: 4096,
        data: (tool.start + 2 * NULLPAGE_SIZE) as *mut u8,
        target: file as *mut u8,
    };
    // SAFETY: the tool's gated entry, as in `GatedTool`; the tool checks the request.
    Ok(unsafe {
        let entry: CaveatEntry = core::mem::transmute((tool.start + tool.entry_offset) as *const u8);
        entry(&request)
    })
}
