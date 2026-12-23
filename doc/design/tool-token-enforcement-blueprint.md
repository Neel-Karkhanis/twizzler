# Tool Token Enforcement — Blueprint

*decent-twizbox / twizzler `llm_harness` · agreed 2026-12-22 · status: **steps 1-4 built, and the agent is confined**; step 5 not*

> **As built:** instead of one TaskCtx holding every token, each task gets one small `GATED`
> context per tool, holding that tool's token and the permissions it works with. The kernel only
> accepts a gate from inside the gated context itself, and this way a tool can be revoked alone.
> The tools are the caveat routine (a position-independent blob), not `secgate` compartments:
> `secgate` entry attaches the callee's ordinary context, which a confined thread may not do.
>
> AgentCtx is `DENY_DEFAULTS` but not `UNDETACHABLE`: that flag would keep the agent from entering
> its tools, and a confined thread can't leave anyway. Nobody can sign capabilities for the agent's
> own code, stack and heap, as they don't carry the broker's key, so AgentCtx lists them as masks
> instead: a listed object's own default protections apply, up to the mask. The broker makes the
> model calls and does the printing. See `src/bin/decent-twizbox/src/cred/mod.rs`.

> File:line references below were accurate on 2026-12-22. Re-verify before relying on them.

---

## Goal

The agent runs in a security context with **no authority**. A tool can be called **only** through a kernel-checked capability, signed by the broker with Ed25519, for the current task. Calling a tool without one causes a **kernel execute fault**. The agent itself never does the check.

## Why

Today, tokens gate **resources** (sealed workspace files), not **tools**. Tools are functions inside the untrusted agent process. That process has ambient authority over everything that isn't sealed: network, `/initrd`, services. So a new tool, networking for example, silently bypasses tokens.

**Requirement:** no tool call without a token, enforced by the security context.

---

## Design

### 1. Tools move out of the agent

Each tool becomes a `#[secgate::entry]` in its own compartment. This is the same pattern as `net-srv` / `pager-srv` (see `doc/src/Gates.md`).

| Compartment | Gates |
|---|---|
| `tool-fs-srv` | `read_file`, `list_files`, `search`, `write_file`, `patch_file` |
| `tool-net-srv` | `http_get`, … (the **only** holder of net-srv access) |
| `tool-<new>-srv` | whatever a new tool needs |

The agent keeps only the LLM loop and the parser.

### 2. Security contexts

- **AgentCtx**: `UNDETACHABLE` plus a new `DENY_DEFAULTS` flag. It holds caps only for its own code, stack, heap and channel.
- **ToolCtx**: one per tool, `GATED`.
- **TaskCtx**: one per task. It holds that task's tokens.
- **BrokerCtx**: already exists.

### 3. Token = an existing `Cap`

```rust
Cap {
    target:   <tool gate object>,
    prots:    EXEC,
    gate:     { offset: <that tool's entry>, len: 1 },
    accessor: TaskCtx,
    revoc:    <expiry>,
    sig:      <broker key>,
}
```

Each token covers one tool, for one task, for a bounded time.

### 4. Two-layer caveats

1. **Kernel:** may this task call this tool?
2. **Inside the gate:** the tool checks its arguments against the task's caveat record (`paths`, `max_bytes`, `allowed_hosts`, `max_uses`).

This extends the existing caveat routine to every tool.

### 5. Required kernel changes

| # | Change | Where / why |
|---|---|---|
| a | **`DENY_DEFAULTS` flag** | `SecurityContext::lookup` (`kernel/src/security.rs`) always adds `default_prots`, and `global_mask` only applies when the ctx has an entry, which leaves ambient authority. |
| b | **Close the null-context escape** | `check_security` in `kernel/src/memory/context/virtmem/fault.rs` grants everything when `user_sctx == 0`. |
| c | **Authorize `sys_sctx_attach`** | `kernel/src/syscall/object.rs:250` is a "placeholder" with no authorization check. |
| d | **A denied gate jump should upcall or kill** | It currently hangs. |
| e | **Gated-lookup cache keyed by `(ObjID, gate offset)`** | See the *Token reuse & revocation* amendment below. |

### 6. Network

- Only `tool-net-srv`'s ToolCtx gets caps on the `net-srv` gates.
- The agent's own LLM calls (`model/openrouter.rs`, `ollama.rs`) must be **proxied through the broker channel**.

### 7. Lab onboarding (adding a new tool)

1. Write a `tool-<name>-srv` crate.
2. Declare the token kind in **one place**: the caveat schema, the classifier text and the in-gate checks.
3. Add it to the initrd.

If the declaration is missing, no cap can be minted, so the tool **fails closed**.

### 8. Risks / open questions

- **Bootstrapping a zero-authority agent.** It needs caps minted for its own binary, libs, stack and heap. Prototype this first.
- **64-cap per-context limit** (`SEC_CTX_MAP_LEN`).
- **Gate-crossing cost.**
- **Argument passing** through a shared buffer object, like `cred/channel.rs`.

---

## Amendment: Token reuse & revocation

**Requirement:** once the agent holds a token, it keeps using it for repeated calls **without adding kernel work on each call** (no repeated signature verification or broker round-trips). The TTL value and the exact revocation scheme are still **to be decided**.

**Already in the kernel (`kernel/src/security.rs`):**

- Each cap has a `Revoc` expiry, checked at lookup.
- Whole-context revoke via the `REVOKED` flag and `sys_sctx_revoke`.
- Non-gated lookups are cached per context (`CachedPerms`) until the earliest cap expiry, so the signature is verified once.
- The broker sets expiry via `--cap-ttl` (default 3600s).
- **Missing:** revoking a single token without revoking its whole context.

**Gap:** gated lookups are deliberately **not** cached, because a cache keyed by `ObjID` can't tell gate offsets apart. As designed, every tool call would re-verify Ed25519.

**Fix:**

- Widen the cache key to `(ObjID, gate offset)`.
- A repeat call then costs one exec fault, a cache hit and a context switch. There is no signature check and no broker trip.
- A token lives until its `Revoc` expiry, and the cache invalidates itself automatically at that point.
- Use-count limits (`max_uses`) are checked **inside the gate**, never in the kernel.
- The offset in the cache key keeps **one token = one tool**.

**Suggested for later (not decided):**

- TTL per token kind, set at mint time.
- Early revoke of a single token: give each token kind its own small context and revoke that context.
- End of task: revoke the whole TaskCtx.

---

## Suggested build order

1. `DENY_DEFAULTS` + a zero-authority test program.
2. Null-context fix, attach authorization, fault delivery.
3. Move `read_file` into a gated compartment and demo the fault without a token.
4. The remaining file tools + the model proxy.
5. `tool-net-srv` as the worked example for the lab.

---

## Related open observations (from the current code)

- The `delete` token kind has no agent tool.
- The `delegate` tool isn't routed through the broker. This may be a bypass; not yet verified.
- Broker-routed tool names are hardcoded in `tools.rs:352` and `tools.rs:475`.
