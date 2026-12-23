//! The broker <-> agent channel: the Twizzler replacement for the Python
//! draft's socketpair + JSON-lines RPC.
//!
//! Two plain objects, both created by the broker and handed to the agent by
//! ObjID on its command line:
//!
//! - a `twizzler-queue` object carrying one small [`Frame`] per request
//!   (submission) and per reply (completion), which also does the blocking
//!   and wakeups;
//! - a buffer object holding the JSON bodies: the request at
//!   [`REQUEST_OFFSET`], the reply at [`REPLY_OFFSET`].
//!
//! Neither holds anything secret, so both are ordinary read/write objects.
//! The flip side is that the agent can scribble on them at any time: the
//! broker treats every byte it reads from the buffer as hostile (bounded
//! length, strict JSON), exactly as the draft's `rpc.serve` did.
//!
//! One request is outstanding at a time (the agent is synchronous), so one
//! request slot and one reply slot are enough.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use twizzler::object::{ObjID, ObjectBuilder, RawObject};
use twizzler_abi::object::NULLPAGE_SIZE;
use twizzler_abi::syscall::{ThreadSync, sys_thread_sync};
use twizzler_queue::{Queue, QueueError, ReceiveFlags, SubmissionFlags};
use twizzler_rt_abi::object::{MapFlags, ObjectHandle};

/// Largest JSON body either side will read or write.
/// Model conversations are the large ones.
pub const MAX_MESSAGE_BYTES: usize = 8 << 20;
/// Object offsets of the two bodies in the buffer object (past the null page).
pub const REQUEST_OFFSET: usize = NULLPAGE_SIZE;
pub const REPLY_OFFSET: usize = REQUEST_OFFSET + MAX_MESSAGE_BYTES;

const QUEUE_LEN: usize = 4;

/// How often a broker waiting for a request checks that the agent still exists.
const ALIVE_CHECK: Duration = Duration::from_millis(500);

/// Why [`BrokerEnd::serve`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Served {
    /// The handler asked to stop.
    Done,
    /// The agent is gone, so no request will ever come.
    AgentGone,
}

/// What travels through the queue: the length of the JSON body now sitting in
/// the buffer object.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Frame {
    pub len: u32,
    pub _reserved: u32,
}

/// The two objects that make up a channel, as passed on the agent's command
/// line: `<queue hex>:<buffer hex>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelIds {
    pub queue: ObjID,
    pub buffer: ObjID,
}

impl ChannelIds {
    pub fn to_arg(&self) -> String {
        format!("{:032x}:{:032x}", self.queue.raw(), self.buffer.raw())
    }

    pub fn parse(arg: &str) -> Result<Self> {
        let (queue, buffer) = arg
            .split_once(':')
            .ok_or_else(|| anyhow!("expected <queue objid>:<buffer objid>, got {arg:?}"))?;
        let hex = |s: &str| -> Result<ObjID> {
            Ok(ObjID::from(u128::from_str_radix(s.trim(), 16).with_context(|| format!("{s:?} is not a hex ObjID"))?))
        };
        Ok(Self { queue: hex(queue)?, buffer: hex(buffer)? })
    }
}

struct Endpoint {
    queue: Queue<Frame, Frame>,
    buffer: ObjectHandle,
}

impl Endpoint {
    fn write_body(&self, offset: usize, body: &[u8]) -> Result<Frame> {
        if body.len() > MAX_MESSAGE_BYTES {
            bail!("message is {} bytes, limit is {MAX_MESSAGE_BYTES}", body.len());
        }
        // SAFETY: [offset, offset + MAX_MESSAGE_BYTES) lies inside the buffer
        // object (objects are MAX_SIZE long and sparse) and nothing else in
        // this process aliases it.
        unsafe {
            core::ptr::copy_nonoverlapping(body.as_ptr(), self.buffer.start().add(offset), body.len());
        }
        Ok(Frame { len: body.len() as u32, _reserved: 0 })
    }

    /// Copy a body out of the shared buffer before looking at it, so the
    /// other side can't change it while it is being parsed.
    fn read_body(&self, offset: usize, frame: Frame) -> Result<Value> {
        let len = frame.len as usize;
        if len > MAX_MESSAGE_BYTES {
            bail!("message length {len} exceeds the {MAX_MESSAGE_BYTES}-byte limit");
        }
        let mut bytes = vec![0u8; len];
        // SAFETY: as in `write_body`; the copy is bounded by the check above.
        unsafe {
            core::ptr::copy_nonoverlapping(self.buffer.start().add(offset), bytes.as_mut_ptr(), len);
        }
        serde_json::from_slice(&bytes).context("message is not valid JSON")
    }
}

/// The broker's end. Creates the channel objects.
pub struct BrokerEnd {
    endpoint: Endpoint,
    ids: ChannelIds,
}

impl BrokerEnd {
    pub fn create() -> Result<Self> {
        // SAFETY: `init` only writes the queue headers into the fresh object.
        let queue_obj = unsafe {
            ObjectBuilder::<()>::default()
                .build_ctor(|obj| Queue::<Frame, Frame>::init(obj.handle(), QUEUE_LEN, QUEUE_LEN))
                .map_err(|error| anyhow!("failed to create the channel queue: {error:?}"))?
        };
        let buffer_obj = ObjectBuilder::<()>::default()
            .build(())
            .map_err(|error| anyhow!("failed to create the channel buffer: {error:?}"))?;
        let ids = ChannelIds { queue: queue_obj.id(), buffer: buffer_obj.id() };
        Ok(Self {
            endpoint: Endpoint {
                queue: Queue::from(queue_obj.into_handle()),
                buffer: buffer_obj.into_handle(),
            },
            ids,
        })
    }

    pub fn ids(&self) -> ChannelIds {
        self.ids
    }

    /// Answer requests with `handle` until it returns `false` ("stop after this
    /// reply"), `agent_alive` does while waiting for one, or the queue fails. A request that can't be read gets an
    /// error reply rather than ending the loop: the agent can always send
    /// garbage, and that alone must not take the broker down.
    pub fn serve(
        &self,
        mut handle: impl FnMut(Value) -> (Value, bool),
        agent_alive: impl Fn() -> bool,
    ) -> Result<Served> {
        loop {
            let (id, frame) = match self.endpoint.queue.receive(ReceiveFlags::NON_BLOCK) {
                Ok(request) => request,
                Err(QueueError::WouldBlock) => {
                    if !agent_alive() {
                        return Ok(Served::AgentGone);
                    }
                    // Timing out, or a request arriving first, are both fine:
                    // either way the next pass finds out.
                    let sleep = self.endpoint.queue.setup_read_sub_sleep();
                    if !self.endpoint.queue.has_pending_submission() {
                        let _ = sys_thread_sync(&mut [ThreadSync::new_sleep(sleep)], Some(ALIVE_CHECK));
                    }
                    continue;
                }
                Err(error) => bail!("channel receive failed: {error:?}"),
            };
            let (reply, keep_going) = match self.endpoint.read_body(REQUEST_OFFSET, frame) {
                Ok(request) => handle(request),
                Err(error) => (serde_json::json!({"error": format!("{error:#}")}), true),
            };
            let body = serde_json::to_vec(&reply).expect("JSON values always serialise");
            let frame = match self.endpoint.write_body(REPLY_OFFSET, &body) {
                Ok(frame) => frame,
                Err(error) => {
                    let body = serde_json::to_vec(&serde_json::json!({"error": format!("{error:#}")}))
                        .expect("JSON values always serialise");
                    self.endpoint.write_body(REPLY_OFFSET, &body)?
                }
            };
            self.endpoint
                .queue
                .complete(id, frame, SubmissionFlags::empty())
                .map_err(|error| anyhow!("channel reply failed: {error:?}"))?;
            if !keep_going {
                return Ok(Served::Done);
            }
        }
    }
}

/// The agent's end. Opens the objects the broker created.
pub struct AgentEnd {
    endpoint: Endpoint,
    next_id: u32,
}

impl AgentEnd {
    pub fn open(ids: ChannelIds) -> Result<Self> {
        let rw = MapFlags::READ | MapFlags::WRITE;
        let queue = twizzler_rt_abi::object::twz_rt_map_object(ids.queue, rw)
            .map_err(|error| anyhow!("failed to map the channel queue: {error:?}"))?;
        let buffer = twizzler_rt_abi::object::twz_rt_map_object(ids.buffer, rw)
            .map_err(|error| anyhow!("failed to map the channel buffer: {error:?}"))?;
        Ok(Self {
            endpoint: Endpoint { queue: Queue::from(queue), buffer },
            next_id: 1,
        })
    }

    /// An address in each of the channel's objects.
    pub fn addresses(&self) -> [usize; 2] {
        [self.endpoint.queue.handle().start() as usize, self.endpoint.buffer.start() as usize]
    }

    /// Send one request and wait for its reply. A reply with an `error` field
    /// becomes an `Err`.
    pub fn call(&mut self, request: &Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let body = serde_json::to_vec(request).expect("JSON values always serialise");
        let frame = self.endpoint.write_body(REQUEST_OFFSET, &body)?;
        self.endpoint
            .queue
            .submit(id, frame, SubmissionFlags::empty())
            .map_err(|error| anyhow!("channel submit failed: {error:?}"))?;
        let (reply_id, frame) = self
            .endpoint
            .queue
            .get_completion(ReceiveFlags::empty())
            .map_err(|error| anyhow!("channel completion failed: {error:?}"))?;
        if reply_id != id {
            bail!("broker answered request {reply_id}, expected {id}");
        }
        let reply = self.endpoint.read_body(REPLY_OFFSET, frame)?;
        if let Some(error) = reply.get("error").and_then(Value::as_str) {
            bail!("broker error: {error}");
        }
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_ids_round_trip_through_the_command_line() {
        let ids = ChannelIds { queue: ObjID::from(0x1234u128), buffer: ObjID::from(u128::MAX) };
        let arg = ids.to_arg();
        assert_eq!(arg.len(), 32 + 1 + 32);
        assert_eq!(ChannelIds::parse(&arg).unwrap(), ids);
        assert!(ChannelIds::parse("1234").is_err());
        assert!(ChannelIds::parse("zz:12").is_err());
    }
}
