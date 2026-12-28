//! twizbox-broker: the trusted half of Twizbox.
//!
//! The program the user runs. It owns the terminal, the classifier and the
//! workspace signing key; the agent runs as a child compartment
//! (`twizbox --broker <channel>`) with no terminal input and no keys -- not even
//! the model's: the broker makes its model calls -- and gets
//! every file it may touch as a kernel-checked capability. See `twizbox::cred`.
//!
//! Startup order matters:
//!
//! 1. Create the channel and load the agent compartment. The agent's first
//!    thread is spawned on this thread and the kernel copies this thread's
//!    attached security contexts into it, so this happens before `BrokerCtx`
//!    exists -- otherwise the agent would start out attached to the broker's
//!    own authority.
//! 2. Create the authority (signing key, sealed verifying key, `BrokerCtx`).
//! 3. Import the workspace into sealed objects.
//! 4. Serve the agent's requests until the user exits. The first one confines the
//!    agent; it gets no prompt before that.

mod demo;

use std::cell::RefCell;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use monitor_api::{CompartmentFlags, CompartmentLoader, NewCompartmentFlags};
use twizbox::cred::authority::TwizzlerAuthority;
use twizbox::cred::broker::{Broker, Manifest, Question};
use twizbox::cred::caveats::Tool;
use twizbox::cred::channel::{BrokerEnd, Served};
use twizbox::cred::classifier::Classifier;
use twizbox::cred::minter::{AuditLog, Minter};
use twizbox::cred::notice::{self, DEFAULT_WIDTH, Gutter, TokenNotice};
use twizbox::cred::workspace::collect_files;
use twizbox::model::{
    ChatMessage, ChatReply, ModelClient, OllamaModelClient, OpenRouterModelClient, ToolSpec,
};
use twizzler_abi::object::MAX_SIZE;
use twizzler_abi::syscall::sys_object_read_map;

// Same optional local defaults the agent embeds (`decent-twizbox/local/`,
// gitignored, created empty by that crate's build.rs, which runs first since
// this crate depends on it).
const EMBEDDED_OPENROUTER_KEY: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../decent-twizbox/local/openrouter_api_key.txt"
));
const EMBEDDED_DEFAULT_MODEL: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../decent-twizbox/local/default_model.txt"
));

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
#[command(version, about = "Twizbox credential broker: runs the agent with kernel-enforced, per-task credentials.")]
struct Args {
    #[arg(long, default_value = ".", help = "Directory to import as the agent's workspace (each file becomes a sealed object).")]
    cwd: PathBuf,

    #[arg(long, default_value = "/initrd/twizbox", help = "The agent binary to run as a child compartment.")]
    agent_binary: String,

    #[arg(long, value_enum, default_value_t = Provider::Openrouter, help = "Model backend, for both the agent and the classifier.")]
    provider: Provider,

    #[arg(long, help = "Agent model. Defaults to local/default_model.txt, then a provider fallback.")]
    model: Option<String>,

    #[arg(long, help = "Classifier model. Defaults to the agent model.")]
    classifier_model: Option<String>,

    #[arg(long, default_value = "http://127.0.0.1:11434", help = "Ollama server URL.")]
    host: String,

    #[arg(long, default_value = "https://openrouter.ai/api/v1", help = "OpenRouter API base URL.")]
    openrouter_base_url: String,

    #[arg(long, help = "OpenRouter API key. Falls back to OPENROUTER_API_KEY, then local/openrouter_api_key.txt.")]
    api_key: Option<String>,

    #[arg(long, default_value_t = 300, help = "Model request timeout in seconds.")]
    timeout: u64,

    #[arg(long, default_value_t = 3600, help = "Lifetime of each capability in seconds (0: no expiry). Every capability is revoked when its task ends regardless.")]
    cap_ttl: u64,

    #[arg(long, help = "Audit log (JSON lines). Defaults to <cwd>/.twizbox/audit.jsonl.")]
    audit_log: Option<PathBuf>,

    #[arg(long, default_value_t = 20, help = "Passed to the agent: maximum tool/model iterations per request.")]
    max_steps: usize,

    #[arg(long, help = "Passed to the agent: register the compromised-agent attack tools.")]
    attack_tools: bool,

    #[arg(long, value_enum, help = "Run one demo of the tools' tokens, without an agent or a model, and exit. All but 'token' and 'overwrite' must end in a fault.")]
    demo: Option<demo::Case>,
}

thread_local! {
    /// The terminal, which this program's one thread shares with the agent: where on
    /// the line the agent's output has got to. Anything else printed must go through
    /// [`say`] or call [`end_agent_line`] first.
    static GUTTER: RefCell<Gutter> = RefCell::new(Gutter::new(
        std::env::var("COLUMNS").ok().and_then(|width| width.parse().ok()).unwrap_or(DEFAULT_WIDTH),
    ));
}

/// Start a new line if the agent left one unfinished. Otherwise what comes next would
/// look like the agent's, or the agent could go on without its mark.
fn end_agent_line() {
    print!("{}", GUTTER.with(|gutter| gutter.borrow_mut().end_line()));
    let _ = std::io::stdout().flush();
}

/// Print the broker's own `text`, broken into lines that fit.
fn say(text: &str) {
    end_agent_line();
    print!("{}", notice::wrap(text, GUTTER.with(|gutter| gutter.borrow().width())));
    let _ = std::io::stdout().flush();
}

fn log(message: &str) {
    say(&format!("[broker] {}", notice::one_line(message)));
}

fn show_token(notice: &TokenNotice) {
    say(&notice.to_string());
}

/// Print for the agent, marked as such.
fn agent_output(stderr: bool, text: &str) {
    let text = GUTTER.with(|gutter| gutter.borrow_mut().mark(text));
    if stderr {
        eprint!("{text}");
    } else {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

fn embedded_api_key() -> Option<&'static str> {
    let key = std::str::from_utf8(EMBEDDED_OPENROUTER_KEY).ok()?.trim();
    (!key.is_empty()).then_some(key)
}

fn agent_model(args: &Args) -> String {
    args.model
        .clone()
        .or_else(|| {
            let model = EMBEDDED_DEFAULT_MODEL.trim();
            (!model.is_empty()).then(|| model.to_string())
        })
        .unwrap_or_else(|| match args.provider {
            Provider::Ollama => "qwen3.5:4b".to_string(),
            Provider::Openrouter => "openrouter/auto".to_string(),
        })
}

fn api_key(args: &Args) -> Option<String> {
    args.api_key
        .clone()
        .or_else(|| std::env::var("OPENROUTER_API_KEY").ok())
        .or_else(|| embedded_api_key().map(str::to_string))
}

/// A client for `model`. Both the agent's calls and the classifier's are made
/// here: the API key never leaves this process.
fn model_client(args: &Args, model: String, temperature: f64, top_p: f64) -> Result<Arc<dyn ModelClient>> {
    Ok(match args.provider {
        Provider::Ollama => Arc::new(OllamaModelClient::new(model, args.host.clone(), temperature, top_p, args.timeout)),
        Provider::Openrouter => Arc::new(OpenRouterModelClient::new(
            model,
            args.openrouter_base_url.clone(),
            api_key(args).context("OpenRouter requires an API key: pass --api-key, set OPENROUTER_API_KEY, or fill local/openrouter_api_key.txt")?,
            temperature,
            top_p,
            args.timeout,
            false,
        )),
    })
}

/// Says what it is doing while waiting for the model.
struct Thinking(Arc<dyn ModelClient>, &'static str);

impl Thinking {
    fn during<T>(&self, call: impl FnOnce() -> T) -> T {
        // It writes over the line it is on.
        end_agent_line();
        eprint!("\r{}...", self.1);
        let result = call();
        eprint!("\r{}\r", " ".repeat(self.1.len() + 3));
        result
    }
}

impl ModelClient for Thinking {
    fn complete(&self, prompt: &str, max_new_tokens: usize) -> Result<String> {
        self.during(|| self.0.complete(prompt, max_new_tokens))
    }

    fn supports_chat(&self) -> bool {
        self.0.supports_chat()
    }

    fn chat(&self, messages: &[ChatMessage], tools: &[ToolSpec], max_new_tokens: usize) -> Result<ChatReply> {
        self.during(|| self.0.chat(messages, tools, max_new_tokens))
    }
}

/// The agent's command line. `argv[0]` first, as the loader expects.
fn agent_argv(args: &Args, channel: &str) -> Vec<String> {
    let mut argv = vec![
        "twizbox".to_string(),
        "--broker".to_string(),
        channel.to_string(),
        "--provider".to_string(),
        args.provider.as_str().to_string(),
        "--model".to_string(),
        agent_model(args),
        "--max-steps".to_string(),
        args.max_steps.to_string(),
    ];
    if args.attack_tools {
        argv.push("--attack-tools".to_string());
    }
    argv
}

/// An ordinary object, with nothing protecting it but the agent's confinement: one
/// this program keeps its memory in.
fn own_memory() -> Result<(String, u128, usize, String)> {
    let address = Box::into_raw(Box::new(0u64)) as usize;
    let info = sys_object_read_map(None, address / MAX_SIZE)
        .map_err(|error| anyhow!("failed to find this program's memory: {error:?}"))?;
    Ok((
        "broker memory".to_string(),
        info.id.raw(),
        address / MAX_SIZE * MAX_SIZE,
        "the broker's heap; not sealed, so only the agent's confinement protects it".to_string(),
    ))
}

/// One prompt from the terminal; `None` on EOF or `exit`/`quit`.
fn read_prompt() -> Option<String> {
    let stdin = std::io::stdin();
    loop {
        end_agent_line();
        print!("\ntwizbox> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {}
        }
        let line = line.trim();
        if matches!(line, "exit" | "quit" | "/exit" | "/quit") {
            return None;
        }
        if !line.is_empty() {
            return Some(line.to_string());
        }
    }
}

/// Faster than this, a line was typed before the question was shown.
const TYPED_AHEAD: Duration = Duration::from_millis(300);

/// Ask the user about a file their request didn't clearly name. Anything but a yes is
/// a no, and a deletion needs the whole word.
fn ask_user(question: &Question) -> bool {
    // The agent may have picked the file's name, so nothing in it reaches the terminal raw.
    let origin = if question.made_by_agent { "made by the agent this session" } else { "imported" };
    let request: String = question.request.chars().filter(|c| !c.is_control()).take(200).collect();
    say(&format!(
        "\n[broker] PERMISSION NEEDED: your request doesn't say exactly which file it means\n\
         \x20 your request:        {}\n\
         \x20 the agent wants to:  {} {} ({origin})",
        notice::one_line(&request),
        question.tool,
        notice::quote(question.path)
    ));
    let delete = question.tool == Tool::Delete;
    let stdin = std::io::stdin();
    loop {
        print!("  Allow this until you exit the broker? {} ", if delete { "[YES/N]" } else { "[Y/N]" });
        let _ = std::io::stdout().flush();
        let shown = Instant::now();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => return false,
            Ok(_) if shown.elapsed() < TYPED_AHEAD => println!("  (ignored what was typed before the question)"),
            Ok(_) => {
                let answer = line.trim().to_lowercase();
                return answer == "yes" || (answer == "y" && !delete);
            }
        }
    }
}

fn import_workspace(authority: &mut TwizzlerAuthority, root: &Path) -> Result<Manifest> {
    let (files, skipped) = collect_files(root).with_context(|| format!("failed to read {}", root.display()))?;
    let mut manifest = Manifest::default();
    for file in &files {
        let (id, tag) = authority
            .import_file(file)
            .with_context(|| format!("failed to import {}", file.path))?;
        manifest.files.insert(file.path.clone(), id.raw());
        manifest.tags.insert(id.raw(), tag);
    }
    log(&format!("imported {} file(s) from {} into sealed objects", files.len(), root.display()));
    for path in skipped {
        log(&format!("skipped {path}: larger than the per-file limit"));
    }
    Ok(manifest)
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(case) = args.demo {
        return demo::run(case);
    }

    // Deterministic sampling for the classifier: its output is a security
    // decision, not prose.
    let classifier_model = args.classifier_model.clone().unwrap_or_else(|| agent_model(&args));
    let classifier = model_client(&args, classifier_model, 0.0, 1.0)?;
    let model = model_client(&args, agent_model(&args), 0.2, 0.9)?;

    // 1. Channel and agent, before any broker authority exists (see the
    //    module docs).
    let channel = BrokerEnd::create()?;
    let agent_id = twizzler_rt_abi::fd::twz_rt_resolve_name(Default::default(), &args.agent_binary)
        .map_err(|error| anyhow!("failed to find the agent binary {}: {error:?}", args.agent_binary))?;
    let mut loader = CompartmentLoader::new("twizbox-agent", "twizbox", agent_id, NewCompartmentFlags::empty());
    loader.args(agent_argv(&args, &channel.ids().to_arg()));
    // It would otherwise inherit all of ours, the API key included. Making a
    // backtrace takes more than it is allowed.
    let kept = |name: &str| name != "OPENROUTER_API_KEY" && !name.ends_with("_BACKTRACE");
    loader.env(std::env::vars().filter(|(name, _)| kept(name)).map(|(name, value)| format!("{name}={value}")));
    let agent = loader
        .load()
        .map_err(|error| anyhow!("failed to start the agent compartment: {error:?}"))?;

    // 2-3. Authority and workspace.
    let mut authority = TwizzlerAuthority::new(args.cap_ttl)?;
    log(&format!("verifying key {:032x}", authority.verifying_key().raw()));
    let manifest = import_workspace(&mut authority, &args.cwd)?;

    let audit_path = args.audit_log.clone().unwrap_or_else(|| args.cwd.join(".twizbox").join("audit.jsonl"));
    if let Some(parent) = audit_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let minter = Minter::new(
        Box::new(Classifier::new(Arc::new(Thinking(classifier, "deciding on a token")))),
        AuditLog::new(Some(audit_path.clone())),
        Box::new(|message: &str| log(&format!("WARNING  {message}"))),
    );
    log(&format!("audit log {}", audit_path.display()));
    if twizbox::cred::routine::blob().is_none() {
        log("caveat routine blob not built: every read and write will be declined (see src/bin/decent-twizbox/caveat-routine/README.md)");
    }
    if args.provider == Provider::Openrouter
        && args.api_key.is_none()
        && std::env::var("OPENROUTER_API_KEY").is_err()
    {
        log("WARNING  using the API key from local/openrouter_api_key.txt, which is also built into the agent's binary; pass --api-key to keep it from the agent");
    }
    log("type a request; 'exit' to quit");

    // 4. Serve until the user exits; every task is revoked as it ends.
    let mut broker = Broker::new(minter, authority, manifest, Box::new(read_prompt), Box::new(log));
    // Room for every step's retries and for delegated agents.
    broker.set_model(Arc::new(Thinking(model, "thinking")), (args.max_steps * 10).max(200));
    broker.set_ask(Box::new(ask_user));
    broker.set_output(Box::new(agent_output));
    broker.set_notify(Box::new(show_token));
    if args.attack_tools {
        broker.set_attack_mode(true);
        broker.add_attack_target(own_memory()?);
        log("NEGATIVE-TEST MODE: the agent can ask for every object id in play (see NEGATIVE_TESTS.md)");
    }
    let served = channel.serve(
        |request| broker.handle(request),
        || !agent.info().flags.contains(CompartmentFlags::EXITED),
    );
    broker.end_task();
    if served? == Served::AgentGone {
        log("the agent stopped (a denied access does this); its task's credentials are revoked");
        return Ok(());
    }

    let mut flags = agent.info().flags;
    while !flags.contains(CompartmentFlags::EXITED) {
        flags = agent.wait(flags);
    }
    Ok(())
}
