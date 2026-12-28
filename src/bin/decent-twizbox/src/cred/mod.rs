//! Caveated credentials, enforced by the Twizzler kernel.
//!
//! This combines the Python draft's credential system (a classifier proposes
//! narrowly-scoped caveats per task, strict validation, code-only binding
//! rules) with kernel enforcement through security contexts and gates.
//!
//! # Pipeline
//!
//! 1. [`classifier`] sees only the user's prompt and the requested tool
//!    names, and proposes caveats.
//! 2. [`minter`] validates the proposal strictly ([`caveats`]), fails closed,
//!    applies the code-only [`minter::bind`] rules, and audits everything.
//! 3. The broker (trusted program, owns the workspace signing key) turns each
//!    [`minter::Grant`] into enforcement for the current task.
//!
//! 4. Before the agent hears back, the user is shown the token, its limits and
//!    why ([`notice`]). The agent is never told the classifier's reasons for a
//!    grant.
//!
//! # Who enforces each caveat
//!
//! | Caveat | Enforced by |
//! |---|---|
//! | `paths` (which files) | kernel: one `Cap` per file object |
//! | read vs write | kernel: `Cap.protections` |
//! | the task | kernel: `Cap.accessor` is the task's own context |
//! | `deny_names`, `root`/`recursive` | minter: resolved to an exact object set; no cap otherwise |
//! | `allowed_suffixes`, `max_bytes`, `content_hash` | the gated caveat routine |
//! | `max_uses`, `only_created_this_task` | the gated caveat routine (task state) |
//! | make / delete | the gated caveat routine (pre-made slots + manifest) |
//!
//! Everything goes through a gated tool, which the agent can only enter at its
//! entry, and only with the GATED context attached that holds the token for it.
//! Reads use the read tool made for the grant, whose `ReadCtx` holds the READ caps;
//! writes, makes and deletes use the caveat routine, whose `TaskCtx` is the only
//! context holding write caps for workspace objects. Neither set of caps works
//! outside its tool.
//!
//! # Processes
//!
//! ```text
//! user --stdin--> twizbox-broker   (trusted: signing key, classifier, minter)
//!                      |  queue + buffer objects (`channel`)
//!                      v
//!                 twizbox --broker (untrusted LLM loop, a confined child compartment)
//! ```
//!
//! The broker is the program the user runs: it owns the terminal, so the
//! classifier only ever sees prompts the user actually typed. It loads the
//! agent as a child compartment and answers its requests ([`broker`]).
//!
//! # Confinement
//!
//! The above only covers sealed objects. An ordinary program can also open network
//! connections, use anything whose default protections allow it, and switch to the
//! kernel's null context, which is allowed everything. So the agent gives all that
//! up: before asking for its first prompt it enters `AgentCtx`, a
//! `SecCtxFlags::DENY_DEFAULTS` context the broker makes for it, which allows only
//! its own code and memory, the channel, and the tools it holds a token for. It
//! can't leave, and the kernel refuses it every system call that could widen what it
//! can reach (`src/bin/confine-test` checks these rules). The model calls and the
//! terminal are the broker's.
//!
//! What this rests on: the agent's own startup code, which names the objects it is
//! made of and enters the context. The broker gives out no prompt before it has made
//! the context, but can't see whether the agent entered it. That code runs before
//! the agent has received anything untrusted.

pub mod authority;
pub mod broker;
pub mod caveats;
pub mod channel;
pub mod classifier;
pub mod client;
pub mod minter;
pub mod notice;
pub mod routine;
pub mod workspace;
