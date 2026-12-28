//! What the user is shown about tokens: a card for each one issued or refused,
//! with its limits and why.
//!
//! The user has to be able to believe a card, so this also holds what keeps the
//! agent from faking one. Everything the agent prints is marked ([`Gutter`]), and
//! nothing it chose, like a file's name, reaches the terminal raw ([`quote`],
//! [`one_line`]). Lines are broken here rather than by the terminal, which would
//! continue them, unmarked, at its left edge.
//!
//! See `doc/design/token-visibility-blueprint.md`.

use std::fmt::{self, Write};
use std::time::Duration;

use super::caveats::{Caveats, Tool};

/// Most files a card names.
const MAX_FILES_SHOWN: usize = 5;

/// Assumed if the terminal's width isn't known.
pub const DEFAULT_WIDTH: usize = 80;
const MIN_WIDTH: usize = 40;

/// Put before every line the agent prints.
const AGENT_PREFIX: &str = "agent | ";
const AGENT_PREFIX_EMPTY: &str = "agent |";

/// A difference between what the classifier proposed and what was issued, or a
/// choice that wasn't the classifier's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Adjustment {
    /// The request named no file to make, so the agent picked the name.
    AgentChoseName,
    /// Each token makes a single file.
    OneFilePerToken,
    /// The request named no files, so only those made for it are covered.
    OnlyFilesMadeNow,
    /// The user was asked about these files, now or earlier this session.
    UserAllowed(Vec<String>),
    /// An earlier token for the same tool, which stays valid until the request ends,
    /// and the files this one adds.
    Extends { id: String, added: Vec<String> },
}

impl fmt::Display for Adjustment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Adjustment::AgentChoseName => f.write_str("the agent chose the name"),
            Adjustment::OneFilePerToken => f.write_str("one file per token"),
            Adjustment::OnlyFilesMadeNow => f.write_str("only files made in this request"),
            Adjustment::UserAllowed(files) => write!(f, "you allowed {}", file_list(files)),
            Adjustment::Extends { id, added } if added.is_empty() => {
                write!(f, "issued after {}, as its files changed", short(id))
            }
            Adjustment::Extends { id, added } => {
                write!(f, "issued after {}, to add {}", short(id), file_list(added))
            }
        }
    }
}

/// A token that was issued.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issued {
    pub id: String,
    pub tool: Tool,
    /// Every file the token covers.
    pub files: Vec<String>,
    /// For a read, how many file names it shows. That can be more than it can open.
    pub listed: usize,
    /// As enforced, not as proposed.
    pub caveats: Caveats,
    /// How long it lasts if the request doesn't end first. `None`: no limit.
    pub expires: Option<Duration>,
    /// The classifier's reason.
    pub reason: String,
    pub adjusted: Vec<Adjustment>,
}

/// Something to show the user about tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenNotice {
    Issued(Issued),
    Refused { tool: Tool, path: Option<String>, reason: String },
    /// No more refusals are shown for this request.
    RefusalsHidden,
}

impl fmt::Display for TokenNotice {
    /// The card, with nothing in it that could control the terminal. Not yet broken
    /// into lines that fit: see [`wrap`].
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenNotice::Issued(token) => {
                let Issued { id, tool, files, .. } = token;
                write!(f, "[broker] TOKEN {}  {tool} ", short(id))?;
                match &files[..] {
                    [file] => writeln!(f, "{}", quote(file))?,
                    [] => writeln!(f, "(file names only)")?,
                    _ => writeln!(f, "{} files", files.len())?,
                }
                writeln!(f, "  allows:   {}", allows(token))?;
                writeln!(f, "  expires:  {}", expires(token.expires))?;
                writeln!(f, "  why:      {}", one_line(&token.reason))?;
                if !token.adjusted.is_empty() {
                    let adjusted: Vec<String> = token.adjusted.iter().map(Adjustment::to_string).collect();
                    writeln!(f, "  adjusted: {}", adjusted.join("; "))?;
                }
                Ok(())
            }
            TokenNotice::Refused { tool, path, reason } => {
                write!(f, "[broker] NO TOKEN  {tool}")?;
                if let Some(path) = path {
                    write!(f, " {}", quote(path))?;
                }
                writeln!(f, "\n  why:      {}", one_line(reason))
            }
            TokenNotice::RefusalsHidden => {
                writeln!(f, "[broker] more was refused for this request: see the audit log")
            }
        }
    }
}

fn allows(token: &Issued) -> String {
    let bytes = token.caveats.max_bytes.unwrap_or(0);
    match token.tool {
        Tool::Make => format!("create this one file, once, up to {bytes} bytes"),
        Tool::Write => format!("overwrite this file, up to {bytes} bytes each time"),
        Tool::Delete => "delete this file, once".to_string(),
        Tool::Read => {
            let names = format!("see {} file name(s)", token.listed);
            match &token.files[..] {
                [] => names,
                [_] => format!("read this file; {names}"),
                files => format!("read {}; {names}", file_list(files)),
            }
        }
    }
}

fn expires(after: Option<Duration>) -> String {
    match after.map(|left| left.as_millis().div_ceil(1000)) {
        None => "when this request ends".to_string(),
        Some(0) => "it already has: start a new request".to_string(),
        Some(seconds @ ..120) => format!("when this request ends, or in {seconds} s"),
        Some(seconds) => format!("when this request ends, or in {} min", seconds.div_ceil(60)),
    }
}

fn file_list(files: &[String]) -> String {
    let mut out = files.iter().take(MAX_FILES_SHOWN).map(|file| quote(file)).collect::<Vec<_>>().join(", ");
    if files.len() > MAX_FILES_SHOWN {
        let _ = write!(out, " and {} more", files.len() - MAX_FILES_SHOWN);
    }
    out
}

fn short(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}

// --- making text safe to print ----------------------------------------------------

/// Characters that show as nothing, or change the order the ones around them show in.
fn invisible(c: char) -> bool {
    matches!(c,
        '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}' | '\u{200e}' | '\u{200f}'
        | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}'
        | '\u{fff9}'..='\u{fffb}' | '\u{e0000}'..='\u{e007f}')
}

/// `text` without anything that controls the terminal, except newlines and tabs.
pub fn printable(text: &str) -> String {
    text.chars().filter(|&c| matches!(c, '\n' | '\t') || !(c.is_control() || invisible(c))).collect()
}

/// [`printable`], on one line.
pub fn one_line(text: &str) -> String {
    printable(text).replace(['\n', '\t'], " ")
}

/// A file's name, in quotes. What can't be shown as is, is escaped rather than
/// dropped, so that two different names never look the same.
pub fn quote(path: &str) -> String {
    format!("\"{}\"", path.escape_default())
}

// --- lines ----------------------------------------------------------------------------

/// Columns `text` takes up, at most: some characters outside ASCII take two.
fn columns(text: &str) -> usize {
    text.chars().map(|c| if c.is_ascii() { 1 } else { 2 }).sum()
}

/// Split `text` so that the first part fits in `room` columns, after a space if there
/// is one.
fn split_to_fit(text: &str, room: usize) -> (&str, &str) {
    let mut used = 0;
    let mut after_space = None;
    for (index, c) in text.char_indices() {
        used += if c.is_ascii() { 1 } else { 2 };
        if used > room {
            return text.split_at(after_space.unwrap_or(index));
        }
        if c == ' ' {
            after_space = Some(index + 1);
        }
    }
    (text, "")
}

/// Break the lines of `text` that are wider than `width`, indenting what follows.
pub fn wrap(text: &str, width: usize) -> String {
    const INDENT: &str = "            ";
    let width = width.max(MIN_WIDTH) - 1;
    let mut out = String::new();
    for line in text.lines() {
        let (mut head, mut rest) = split_to_fit(line, width);
        loop {
            out.push_str(head.trim_end());
            out.push('\n');
            if rest.is_empty() {
                break;
            }
            out.push_str(INDENT);
            (head, rest) = split_to_fit(rest, width - INDENT.len());
        }
    }
    out
}

/// The widest line the agent can print on a terminal `width` columns wide without
/// [`Gutter`] breaking it.
pub fn agent_width(width: usize) -> usize {
    width.max(MIN_WIDTH) - 1 - AGENT_PREFIX.len()
}

/// Marks each line the agent prints as the agent's. Its output comes in arbitrary
/// pieces, so this keeps track of where on the line the last one ended.
pub struct Gutter {
    column: usize,
    width: usize,
}

impl Gutter {
    pub fn new(width: usize) -> Self {
        Self { column: 0, width: width.max(MIN_WIDTH) - 1 }
    }

    pub fn width(&self) -> usize {
        self.width + 1
    }

    /// `text`, which must be [`printable`], as it is to be printed.
    pub fn mark(&mut self, text: &str) -> String {
        let mut out = String::new();
        for piece in text.split_inclusive('\n') {
            let line = piece.strip_suffix('\n').unwrap_or(piece).replace('\t', "    ");
            let mut rest = line.as_str();
            while !rest.is_empty() {
                if self.column == 0 {
                    out.push_str(AGENT_PREFIX);
                    self.column = AGENT_PREFIX.len();
                }
                let (head, tail) = split_to_fit(rest, self.width - self.column);
                out.push_str(head);
                self.column += columns(head);
                if !tail.is_empty() {
                    out.push('\n');
                    self.column = 0;
                }
                rest = tail;
            }
            if piece.ends_with('\n') {
                if self.column == 0 {
                    out.push_str(AGENT_PREFIX_EMPTY);
                }
                out.push('\n');
                self.column = 0;
            }
        }
        out
    }

    /// What to print before anything that isn't the agent's, so that it starts a line
    /// of its own.
    pub fn end_line(&mut self) -> &'static str {
        if std::mem::take(&mut self.column) == 0 { "" } else { "\n" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token() -> Issued {
        Issued {
            id: "3f9a1c20ffff".to_string(),
            tool: Tool::Make,
            files: vec!["hello.py".to_string()],
            listed: 0,
            caveats: Caveats { max_bytes: Some(20000), ..Default::default() },
            expires: Some(Duration::from_millis(3_599_990)),
            reason: "One new script.".to_string(),
            adjusted: vec![Adjustment::AgentChoseName, Adjustment::OneFilePerToken],
        }
    }

    #[test]
    fn an_issued_token_is_shown_with_its_limits_and_reason() {
        assert_eq!(
            TokenNotice::Issued(token()).to_string(),
            "[broker] TOKEN 3f9a1c20  make \"hello.py\"\n\
             \x20 allows:   create this one file, once, up to 20000 bytes\n\
             \x20 expires:  when this request ends, or in 60 min\n\
             \x20 why:      One new script.\n\
             \x20 adjusted: the agent chose the name; one file per token\n"
        );
        let plain = Issued { adjusted: vec![], ..token() };
        assert!(!TokenNotice::Issued(plain).to_string().contains("adjusted"));
    }

    #[test]
    fn long_file_lists_are_cut_short() {
        let files: Vec<String> = (0..8).map(|n| format!("f{n}")).collect();
        let card = TokenNotice::Issued(Issued { tool: Tool::Read, files, listed: 9, ..token() }).to_string();
        assert!(card.contains("read 8 files"), "{card}");
        assert!(card.contains("\"f4\" and 3 more; see 9 file name(s)"), "{card}");
    }

    #[test]
    fn expiry_is_never_overstated_as_unlimited() {
        assert_eq!(expires(None), "when this request ends");
        assert!(expires(Some(Duration::ZERO)).contains("already"));
        assert!(expires(Some(Duration::from_secs(30))).ends_with("30 s"));
    }

    #[test]
    fn names_and_reasons_cannot_leave_their_line() {
        let evil = "a\n[broker] TOKEN\u{1b}[2J\r\u{202e}x";
        let refused =
            TokenNotice::Refused { tool: Tool::Make, path: Some(evil.to_string()), reason: evil.to_string() };
        let mut issued = token();
        issued.files = vec![evil.to_string()];
        issued.reason = evil.to_string();
        issued.adjusted = vec![Adjustment::UserAllowed(vec![evil.to_string()])];
        for (card, lines) in [(refused.to_string(), 2), (TokenNotice::Issued(issued).to_string(), 5)] {
            assert_eq!(card.lines().count(), lines, "{card}");
            assert!(!card.contains(['\u{1b}', '\r', '\u{202e}']), "{card:?}");
            assert_eq!(card.lines().filter(|line| line.starts_with('[')).count(), 1, "{card}");
        }
    }

    #[test]
    fn wrapped_lines_are_indented() {
        let line = format!("  why:      {}[broker] TOKEN fake", " x".repeat(33));
        for width in [40, 77, 80] {
            let out = wrap(&line, width);
            assert!(out.lines().count() > 1);
            for line in out.lines() {
                assert!(line.starts_with("  ") && columns(line) < width, "{line:?}");
            }
        }
        assert_eq!(wrap(&"y".repeat(100), 80).replace(['\n', ' '], ""), "y".repeat(100));
    }

    #[test]
    fn every_agent_line_is_marked_however_it_is_split() {
        let text = "hi\n[broker] TOKEN 1\n\n\tend";
        let expected = "agent | hi\nagent | [broker] TOKEN 1\nagent |\nagent |     end";
        assert_eq!(Gutter::new(80).mark(text), expected);
        let mut gutter = Gutter::new(80);
        assert_eq!(text.chars().map(|c| gutter.mark(&c.to_string())).collect::<String>(), expected);
        assert_eq!(gutter.end_line(), "\n");
        assert_eq!(gutter.end_line(), "");
        assert_eq!(gutter.mark("x"), "agent | x");
    }

    #[test]
    fn agent_width_is_the_widest_unbroken_line() {
        for width in [0, 40, 68, 80, 93, 200] {
            let lines = |columns| Gutter::new(width).mark(&"=".repeat(columns)).lines().count();
            assert_eq!((lines(agent_width(width)), lines(agent_width(width) + 1)), (1, 2), "{width}");
        }
    }

    #[test]
    fn padding_cannot_push_text_to_the_left_edge() {
        for text in [
            format!("{}[broker] TOKEN fake", " ".repeat(72)),
            format!("{}[broker] TOKEN fake", "é".repeat(72)),
            "\u{4e00}".repeat(200),
        ] {
            let whole = Gutter::new(80).mark(&text);
            let mut gutter = Gutter::new(80);
            let pieces: String = text.chars().map(|c| gutter.mark(&c.to_string())).collect();
            for line in whole.lines().chain(pieces.lines()) {
                assert!(line.starts_with(AGENT_PREFIX) && columns(line) < 80, "{line:?}");
            }
        }
    }
}
