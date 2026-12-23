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
//!                 twizbox --broker (untrusted LLM loop, a child compartment)
//! ```
//!
//! The broker is the program the user runs: it owns the terminal, so the
//! classifier only ever sees prompts the user actually typed. It loads the
//! agent as a child compartment and answers its requests ([`broker`]).
//!
//! # Known gap: the null context (deferred)
//!
//! Every user thread keeps the kernel's null context (id 0) attached after
//! the runtime switches it into its compartment's context, and the kernel lets
//! any thread switch back into it explicitly. The fault handler gives the null
//! context every permission with no checks. So code that can issue raw
//! syscalls -- not the tools the model drives, but real arbitrary code
//! execution in the agent -- can currently switch off all of the enforcement
//! above. Likewise it can attach any context whose id it learns, as
//! `sys_sctx_attach` only asks for READ on the context object, which default
//! protections give. Nothing here depends on either staying possible.
//!
//! The kernel closes both for a thread in a `SecCtxFlags::DENY_DEFAULTS`
//! context (see `src/bin/confine-test`). The agent doesn't run in one yet.

pub mod authority;
pub mod broker;
pub mod caveats;
pub mod channel;
pub mod classifier;
pub mod client;
pub mod minter;
pub mod routine;
pub mod workspace;
