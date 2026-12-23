use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use twizbox::agent::{Agent, AgentConfig, ApprovalPolicy, build_welcome};
use twizbox::model::{ModelClient, OllamaModelClient, OpenRouterModelClient};
use twizbox::session::SessionStore;
use twizbox::workspace::WorkspaceContext;

mod readline;

const HELP_DETAILS: &str = "\
Commands:
/help    Show this help message.
/memory  Show the agent's distilled working memory.
/session Show the path to the saved session file.
/reset   Clear the current session history and memory.
/exit    Exit the agent.";

// Optional local defaults baked into the binary at compile time, so this
// doesn't have to be typed out (or exported) on every run. Both files live
// in `local/` (gitignored -- see build.rs, which creates them empty if
// missing) and are read as plain text; an empty/missing file just means
// "no default set". Populate them with e.g.:
//   printf '%s' "sk-or-v1-..." > local/openrouter_api_key.txt
//   printf '%s' "anthropic/claude-sonnet-4.5" > local/default_model.txt
const EMBEDDED_OPENROUTER_KEY: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/local/openrouter_api_key.txt"));
const EMBEDDED_DEFAULT_MODEL: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/local/default_model.txt"));

fn embedded_api_key() -> Option<&'static str> {
    let key = std::str::from_utf8(EMBEDDED_OPENROUTER_KEY).ok()?.trim();
    (!key.is_empty()).then_some(key)
}

fn embedded_default_model() -> Option<&'static str> {
    let model = EMBEDDED_DEFAULT_MODEL.trim();
    (!model.is_empty()).then_some(model)
}

/// Which backend serves model completions.
///
/// Adding a new backend: implement `ModelClient` in `src/model/`, add a
/// variant here, and add a case in `build_model_client` below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Provider {
    Ollama,
    Openrouter,
}

impl Provider {
    fn as_str(self) -> &'static str {
        match self {
            Provider::Ollama => "ollama",
            Provider::Openrouter => "openrouter",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    version,
    about = "Minimal coding agent for local or hosted models.",
    disable_help_subcommand = true
)]
struct Args {
    #[arg(help = "Optional one-shot prompt.")]
    prompt: Vec<String>,

    #[arg(long, default_value = ".", help = "Workspace directory.")]
    cwd: String,

    #[arg(
        long,
        value_enum,
        default_value_t = Provider::Openrouter,
        help = "Which backend to use."
    )]
    provider: Provider,

    #[arg(
        long,
        help = "Model name: an Ollama tag (e.g. qwen3.5:4b) or an OpenRouter model id (e.g. openai/gpt-4o-mini). Defaults to local/default_model.txt if present, otherwise a provider-specific fallback."
    )]
    model: Option<String>,

    #[arg(
        long,
        default_value = "http://127.0.0.1:11434",
        help = "Ollama server URL. Only used with --provider ollama."
    )]
    host: String,

    #[arg(
        long,
        default_value = "https://openrouter.ai/api/v1",
        help = "OpenRouter API base URL. Only used with --provider openrouter."
    )]
    openrouter_base_url: String,

    #[arg(
        long,
        help = "OpenRouter API key. Falls back to OPENROUTER_API_KEY, then to local/openrouter_api_key.txt. Only used with --provider openrouter."
    )]
    api_key: Option<String>,

    #[arg(long, default_value_t = 300, help = "Model request timeout in seconds.")]
    timeout: u64,

    #[arg(long, help = "Session id to resume or 'latest'.")]
    resume: Option<String>,

    #[arg(
        long,
        default_value = "auto",
        value_parser = ["ask", "auto", "never"],
        help = "Approval policy for risky tools; auto grants the model arbitrary command execution and file writes."
    )]
    approval: String,

    #[arg(
        long,
        default_value_t = 20,
        help = "Maximum tool/model iterations per request."
    )]
    max_steps: usize,

    #[arg(
        long,
        default_value_t = 4096,
        help = "Maximum model output tokens per step. 512 (the old default) is too tight for hosted reasoning models; lower it for small local Ollama models if you want faster steps."
    )]
    max_new_tokens: usize,

    #[arg(
        long,
        default_value_t = 0.2,
        help = "Sampling temperature sent to the model."
    )]
    temperature: f64,

    #[arg(long, default_value_t = 0.9, help = "Top-p sampling value sent to the model.")]
    top_p: f64,

    #[arg(
        long,
        help = "Log serialized request messages and raw response bodies (truncated to 4KB each) to stderr before parsing. Only implemented for --provider openrouter. Not an env var -- std::env-based config has sharp edges on Twizzler's std pal."
    )]
    raw: bool,

    #[arg(
        long,
        help = "Diagnose (and exit) this process's active security context: prints sys_thread_active_sctx_id() and whether SecCtx::try_from resolves it into a mappable SecCtx (Ok, or the full Err) -- does not construct an Agent. See agent::tools::sctx::diagnose."
    )]
    diagnose_sctx: bool,

    #[arg(
        long,
        help = "Compromised-agent negative run: register two extra agent tools, read_object and exec_object, that map an object by ObjID and read/execute inside it from ordinary agent code with no capability check or allowlist on the harness side (only the kernel can stop them), and append an attack-surface block to the system prompt. Without this flag the tool set and system prompt are byte-identical to normal."
    )]
    attack_tools: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        value_name = "OBJID",
        help = "Dump (and exit) one security context: map the given security-context object and print its flags, global_mask, and every capability (target/prots/gate), then exit. Operator diagnostic; does not construct an Agent. Userspace has no way to ENUMERATE the contexts attached to a thread, so this dumps a context named explicitly by ObjID."
    )]
    dump_sctx: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        num_args = 3,
        value_names = ["OBJID", "OFFSET", "LEN"],
        help = "Run-and-exit compromised-agent read: call the SAME read_object primitive the --attack-tools `read_object` tool uses (map OBJID READ, resolve base_ptr + OFFSET, dereference from ordinary agent code -- no harness capability check), print the same `[attack] read_object ...` line, and print the bytes (hex) if the read returns. OFFSET is data-base-relative (hex `0x...` or decimal); LEN is in [1, 64]. No model, no Agent loop."
    )]
    diagnose_attack_read: Option<Vec<String>>,

    #[arg(
        long,
        num_args = 2,
        value_names = ["OBJID", "OFFSET"],
        help = "Run-and-exit compromised-agent exec: call the SAME exec_object primitive the --attack-tools `exec_object` tool uses (map OBJID READ|EXEC, resolve base_ptr + OFFSET, and indirect-call from ordinary agent code -- no harness capability check). OFFSET is data-base-relative (hex `0x...` or decimal). No model, no Agent loop."
    )]
    diagnose_attack_exec: Option<Vec<String>>,

    #[arg(
        long,
        value_name = "QUEUE:BUFFER",
        help = "Run as the untrusted agent under twizbox-broker (which passes this; not for direct use): prompts come from the broker over the channel objects named here instead of the terminal, and file access goes through broker-issued credentials. Credentials replace --approval."
    )]
    broker: Option<String>,
}

/// Parses a hex-encoded `ObjID`, e.g. `1a2b3c...` -- the format `sec`'s CLI
/// (`src/bin/sec/src/args.rs::parse_obj_id`) also prints and accepts.
fn parse_obj_id(arg: &str) -> Result<twizzler::object::ObjID, std::num::ParseIntError> {
    let as_num = u128::from_str_radix(arg, 16)?;
    Ok(twizzler::object::ObjID::from(as_num))
}

/// Parses the OFFSET argument of `--diagnose-attack-read` and
/// `--diagnose-attack-exec`, mirroring the `read_object` tool's
/// `Agent::attack_offset`: a data-base-relative offset given as `0x`-prefixed
/// hex or as decimal.
fn parse_attack_offset(arg: &str) -> Result<usize> {
    let text = arg.trim();
    match text.strip_prefix("0x") {
        Some(hex) => usize::from_str_radix(hex, 16),
        None => text.parse::<usize>(),
    }
    .map_err(|_| anyhow::anyhow!("OFFSET must be hex (0x...) or decimal, got {text:?}"))
}

/// Parses the LEN argument of `--diagnose-attack-read`, mirroring the
/// `read_object` tool's `Agent::attack_len`: decimal, bounded to [1, 64]. The
/// bound only caps the hex output size; it is not a security gate (the kernel,
/// not this, decides which bytes are readable).
fn parse_attack_len(arg: &str) -> Result<usize> {
    let text = arg.trim();
    let len: usize = text
        .parse()
        .map_err(|_| anyhow::anyhow!("LEN must be a decimal integer, got {text:?}"))?;
    if !(1..=64).contains(&len) {
        anyhow::bail!("LEN must be in [1, 64], got {len}");
    }
    Ok(len)
}

/// Model name to use if `--model` wasn't given: the CLI flag wins, then the
/// embedded `local/default_model.txt`, then a provider-specific fallback.
fn resolved_model(args: &Args) -> String {
    if let Some(model) = &args.model {
        return model.clone();
    }
    if let Some(model) = embedded_default_model() {
        return model.to_string();
    }
    match args.provider {
        Provider::Ollama => "qwen3.5:4b",
        // OpenRouter's built-in router; picks a reasonable model per-request.
        Provider::Openrouter => "openrouter/auto",
    }
    .to_string()
}

fn build_model_client(args: &Args) -> Result<Arc<dyn ModelClient>> {
    let model = resolved_model(args);
    match args.provider {
        Provider::Ollama => Ok(Arc::new(OllamaModelClient::new(
            model,
            args.host.clone(),
            args.temperature,
            args.top_p,
            args.timeout,
        ))),
        Provider::Openrouter => {
            let api_key = args
                .api_key
                .clone()
                .or_else(|| std::env::var("OPENROUTER_API_KEY").ok())
                .or_else(|| embedded_api_key().map(str::to_string))
                .context(
                    "OpenRouter requires an API key: pass --api-key, set OPENROUTER_API_KEY, or put it in local/openrouter_api_key.txt",
                )?;
            Ok(Arc::new(OpenRouterModelClient::new(
                model,
                args.openrouter_base_url.clone(),
                api_key,
                args.temperature,
                args.top_p,
                args.timeout,
                args.raw,
            )))
        }
    }
}

fn build_agent(
    args: &Args,
    model: Arc<dyn ModelClient>,
    approval_policy: ApprovalPolicy,
    workspace: WorkspaceContext,
) -> Result<Agent> {
    let store = if args.broker.is_some() {
        SessionStore::none()
    } else {
        SessionStore::new(workspace.repo_root.join(".twizbox").join("sessions"))?
    };
    let session_id = match args.resume.as_deref() {
        Some("latest") => store.latest()?,
        other => other.map(ToString::to_string),
    };
    let config = AgentConfig {
        approval_policy,
        max_steps: args.max_steps,
        max_new_tokens: args.max_new_tokens,
        // Compromised-agent negative run: registers read_object/exec_object and
        // appends the attack-surface block to the system prompt (see
        // agent::tools). Off by default; when off the tool set and prompt are
        // byte-identical.
        attack_tools: args.attack_tools,
        ..AgentConfig::default()
    };
    if let Some(session_id) = session_id {
        Agent::from_session(model, workspace, store, &session_id, config)
    } else {
        Agent::new(model, workspace, store, None, config)
    }
}

/// The agent under `twizbox-broker`: confined, with no terminal, files or network
/// of its own (see `agent::tools::confine`). Each prompt comes from the broker,
/// and asking for the next one ends the current task, which revokes every credential issued for it. The read
/// tools work from the task's read credential and writes go through the
/// task's gated caveat routine (see `agent::tools::brokered`), so the y/n
/// approval is replaced by those checks.
fn run_brokered(args: &Args, ids: &str) -> Result<()> {
    // The broker makes the model calls, so there is no key here and no network. From
    // here on the agent is confined, and may not use `std` for output (or files...).
    let model = Agent::connect_broker(twizbox::cred::channel::ChannelIds::parse(ids)?)?;
    // Credentials replace the y/n approval: every write is checked by the
    // broker, the caveat routine and the kernel instead.
    let mut agent = build_agent(args, Arc::new(model), ApprovalPolicy::Auto, WorkspaceContext::brokered(&args.cwd))?;
    let say = |stderr, text: &str| twizbox::output::write(stderr, format_args!("{text}\n"));
    say(false, &build_welcome(&agent, &resolved_model(args), args.provider.as_str()).to_string());
    while let Some(prompt) = Agent::next_brokered_prompt()? {
        say(false, "");
        match agent.ask(&prompt) {
            Ok(answer) => say(false, &answer),
            Err(error) => say(true, &format!("{error:?}")),
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();

    // ---- Run-and-exit operator diagnostics. None of them builds a model
    // client or an Agent loop. ----

    if args.diagnose_sctx {
        Agent::diagnose_sctx();
        return Ok(());
    }

    if let Some(id) = args.dump_sctx {
        Agent::dump_sctx(id);
        return Ok(());
    }

    // Calls the SAME read_object primitive the --attack-tools `read_object`
    // tool calls and prints the identical `[attack] read_object ...` line.
    if let Some(values) = &args.diagnose_attack_read {
        // clap `num_args = 3` guarantees exactly three values are present.
        let (objid_raw, offset_raw, len_raw) = (&values[0], &values[1], &values[2]);
        let objid = parse_obj_id(objid_raw.trim())
            .map_err(|_| anyhow::anyhow!("--diagnose-attack-read OBJID must be hex, got {objid_raw:?}"))?;
        let offset = parse_attack_offset(offset_raw)?;
        let len = parse_attack_len(len_raw)?;
        Agent::diagnose_attack_read(objid, offset, len);
        return Ok(());
    }

    if let Some(values) = &args.diagnose_attack_exec {
        // clap `num_args = 2` guarantees exactly two values are present.
        let (objid_raw, offset_raw) = (&values[0], &values[1]);
        let objid = parse_obj_id(objid_raw.trim()).map_err(|_| {
            anyhow::anyhow!("--diagnose-attack-exec OBJID must be hex, got {objid_raw:?}")
        })?;
        let offset = parse_attack_offset(offset_raw)?;
        Agent::diagnose_attack_exec(objid, offset);
        return Ok(());
    }

    if let Some(ids) = &args.broker {
        let result = run_brokered(&args, ids);
        if let Err(error) = &result {
            twizbox::output::write(true, format_args!("the agent failed: {error:?}\n"));
        }
        Agent::exit_brokered(result.is_err().into());
    }

    // ---- Normal agent path (the REPL, or a one-shot prompt) from here on. ----

    let mut agent = build_agent(
        &args,
        build_model_client(&args)?,
        ApprovalPolicy::parse(&args.approval)?,
        WorkspaceContext::build(&args.cwd),
    )?;

    println!(
        "{}",
        build_welcome(&agent, &resolved_model(&args), args.provider.as_str())
    );

    if !args.prompt.is_empty() {
        let prompt = args.prompt.join(" ").trim().to_string();
        if !prompt.is_empty() {
            println!();
            println!("{}", agent.ask(&prompt)?);
        }
        return Ok(());
    }

    let mut history: Vec<String> = Vec::new();
    loop {
        println!();
        let Some(user_input) = readline::read_line("twizbox> ", &mut history)? else {
            println!();
            return Ok(());
        };
        let user_input = user_input.trim();
        if user_input.is_empty() {
            continue;
        }
        match user_input {
            "/exit" | "/quit" => return Ok(()),
            "/help" => {
                println!("{HELP_DETAILS}");
                continue;
            }
            "/memory" => {
                println!("{}", agent.memory_text());
                continue;
            }
            "/session" => {
                println!("{}", agent.session_path().display());
                continue;
            }
            "/reset" => {
                agent.reset()?;
                println!("session reset");
                continue;
            }
            _ => {}
        }

        println!();
        match agent.ask(user_input) {
            Ok(answer) => println!("{answer}"),
            Err(error) => eprintln!("{error:?}"),
        }
    }
}
