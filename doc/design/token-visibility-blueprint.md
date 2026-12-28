# Showing Tokens to the User — Blueprint

*decent-twizbox / twizzler `llm_harness` · drafted 2026-12-27 · status: **built**, not yet run in QEMU*

> Builds on [tool-token-enforcement-blueprint.md](tool-token-enforcement-blueprint.md).
> File:line references were accurate on 2026-12-27. Paths are relative to `src/bin/`.

> **As built:** the card text lives in `cred/notice.rs`, next to `TokenNotice`, so it can be tested.
> A read token issued again is shown as "issued after", not "replaces", because the earlier one works
> until the request ends. All output is broken at `COLUMNS` (default 80): lines wrapped by the
> terminal would continue at its left edge without a mark. A terminal narrower than that can still do
> so. Refusals made by the broker get a new `refuse` audit event; before, only the classifier's were
> logged.

## Goal

When the agent asks for a tool, the user sees which token the broker issued, with which limits, and
why. This is display only: what gets granted, and how the kernel enforces it, does not change.

## What the user sees

```text
twizbox> make me a hello world script in python

[broker] TOKEN 3f9a1c20  make "hello.py"
  allows:   create this one file, once, up to 20000 bytes
  expires:  when this request ends, or in 60 min
  why:      The user wants one new Python script, so one small .py file is enough.
  adjusted: the agent chose the name (request allows .py files directly in "."); one file per token
  agent | [tool] -> write_file hello.py
  agent | [tool] <- write_file ok
```

A refusal has the same shape:

```text
[broker] NO TOKEN  delete "main.py"
  why:      The user never asked to remove anything.
```

- **why** is the classifier's own sentence. It is a model's stated reason, not proof.
- **adjusted** is written by code. It lists where the final token differs from what the classifier
  proposed, or was decided by someone else. The line is left out if there is nothing to say.

## Flow

```text
user prompt --> agent --"I need make for hello.py"--> broker
                                                        | 1. classifier: limits + reason   (changed)
                                                        | 2. validate, bind, check path
                                                        | 3. mint the token
                                                        | 4. audit, then print the card    (new)
                                                        v
                                    agent <-- token --- 5. reply, without the reason
```

The card is printed after minting succeeds and before the reply, so the user always sees the token
before the agent can use it.

## What exists already

- The broker owns the terminal and prints a terse `MINTED ...` line (`broker.rs:752`, `:926`).
- The classifier returns `reasoning`, which goes only to the audit log (`minter.rs:209`).

Three gaps:

1. **The reasoning is not per token.** One text covers every tool in the classifier call.
2. **The classifier's reason can't explain the final limits.** Code narrows them afterwards (`bind`,
   `minter.rs:108`), and the user can allow a file themselves (`ask_user`, `broker.rs:553`). The
   classifier never sees the file name the agent picked.
3. **The screen can be spoofed.** See "Trust" below.

## Design

### 1. One reason per grant

Each item in the classifier's `grants` gains `reason`: one sentence on why the tool is needed and why
the limits are this tight. It comes from the same model call, so there is no extra call.

- `classifier.rs`: the system prompt, `JSON_INSTRUCTIONS` (`:83`) and `grant_tool()` (`:100`).
- `caveats.rs:437`: `validate_proposal` requires exactly `tool` and `caveats`; allow `reason` too.
  Clip it to 200 characters.
- `minter.rs:57`: `Decision` carries the reason per tool.

A missing `reason` does not refuse the token. The card falls back to the shared `reasoning`, then to
"the classifier gave no reason". A `reason` that is not a string rejects the proposal, like any other
malformed field.

### 2. Adjustments, from code

| What happened | Text on the card |
|---|---|
| `make` limited to a single use | one file per token |
| No files named, agent picked one | the agent chose the name |
| No files named, limited to files made in this request | only files made in this request |
| User answered yes, now or earlier this session | you allowed this file |
| Read token issued again because its files changed | issued after 3f9a1c20, to add "hello.py" |

`bind_change` and `clarify_read` currently drop this information, so they must return it. The rest
comes from comparing the proposed caveats with the final ones.

### 3. `TokenNotice`

A new `cred/notice.rs`, with no kernel dependencies so it can be unit-tested:

```rust
pub enum TokenNotice {
    Issued {
        id: String,
        tool: Tool,
        files: Vec<String>,       // what the token really covers
        caveats: Caveats,         // final, after bind
        expires: Option<Duration>,
        reason: String,           // from the classifier
        adjusted: Vec<Adjustment>, // from code
    },
    Refused { tool: Tool, path: Option<String>, reason: String },
}
```

`Broker` gets `set_notify(Box<dyn Fn(&TokenNotice)>)`, like `set_ask`. The broker program renders the
card. It replaces the `MINTED` and `DECLINED` lines.

The limits shown are the final ones, never the proposal. For a read, the card shows the first 5 files
and "and N more".

### 4. Expiry

Only the authority knows the expiry (`authority.rs:220`), so `RoutineInfo` returns it. It must be the
expiry of the **tool's entry capability**. For writes, that is minted once per task, so it runs out
before a file permission added later. Using the later one would overstate the token's life.

### 5. When a card is printed

| Event | Printed |
|---|---|
| New token | yes |
| Same token used again | no |
| Read token issued again with different files | yes |
| Refusal | once per tool, file and reason in a task |

There is a cap of 20 refusal cards per task, then one line saying the rest are in the audit log. A
looping agent therefore can't flood the screen. Issued tokens are always shown.

### 6. Trust

The card only helps if the user can believe it.

- **The agent could fake a card.** Its output is printed as is, apart from control characters
  (`broker.rs:444`), so it can print `[broker] TOKEN ...`. Every line of agent output gets an
  `agent | ` prefix, tracked across partial writes and wrapped to the terminal's width if known.
- **Agent-chosen paths are logged raw today.** `split_path` (`caveats.rs:216`) allows newlines and
  escape codes, and `broker.rs:884` prints the path. A crafted name can already forge a broker line.
  Every path and reason on a card is escaped, and so are the remaining log lines.
- **Invisible and right-to-left characters** pass the current filter, so the shared escaping function
  removes them as well.
- **The agent never receives the reason for a token.** The rule in `minter.rs` stays, with a test.
  Refusal reasons already go to the agent, and still do.

### 7. Audit log

The `mint` event gains `reason`, `adjusted` and `expires`, so the log and the screen agree.

## Not covered

- Object and context ids, and the signature, are not on the card. The ids stay in the audit log.
- Tokens are not explained when the agent runs without the broker, as there are none.
- Approving each token before it is issued. The card informs; it does not ask.

## Build order

1. Escaping function, used on existing log lines, and the `agent | ` prefix. Useful by itself.
2. `reason` per grant: classifier, validation, minter.
3. `TokenNotice`, adjustments, expiry, `set_notify`.
4. Rendering in `twizbox-broker`, plus "deciding on a token..." while the classifier runs, which is a
   silent pause today.

## Tests

- Each tool yields one card with the final limits, not the proposed ones.
- A repeated read prints nothing; a changed file set prints a new card.
- A file the user allowed says so, and does not credit the classifier.
- A missing reason still grants; a non-string reason rejects.
- The reply to the agent does not contain the reason.
- A path or reason with a newline, escape code or right-to-left character stays on its own line.
- Agent output imitating a card is prefixed on every line, including across partial writes.
- In QEMU: "make me a hello world script" prints the card before the write happens.
