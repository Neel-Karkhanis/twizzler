//! Renders the startup banner printed once at launch.

use super::{Agent, tools};
use crate::cred::notice::{DEFAULT_WIDTH, agent_width};
use crate::helpers::middle;

const CUBE: [&str; 5] = [
    "    ______",
    "   /\\     \\",
    "  /  \\_____\\",
    "  \\  /     /",
    "   \\/_____/",
];

pub fn build_welcome(agent: &Agent, model: &str, provider: &str) -> String {
    let columns = std::env::var("COLUMNS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_WIDTH);
    // The broker marks every line, which leaves less room, and breaks those that don't
    // fit.
    let width = if tools::under_broker() { agent_width(columns).min(84) } else { columns.clamp(68, 84) };
    let inner = width - 4;
    let gap = 3;
    let left_width = (inner - gap) / 2;
    let right_width = inner - gap - left_width;
    let row = |text: &str| {
        let body = middle(text, width - 4);
        format!("| {:<width$} |", body, width = width - 4)
    };
    let divider = |ch: char| format!("+{}+", ch.to_string().repeat(width - 2));
    let center = |text: &str| {
        let body = middle(text, inner);
        format!("| {:^inner$} |", body, inner = inner)
    };
    // Pad the cube as one block so every line shifts by the same amount.
    // Centering each line independently shears the art, since the lines
    // differ in length and `{:^}` floors the left pad per line.
    let art_width = CUBE.iter().map(|line| line.chars().count()).max().unwrap_or(0);
    let art_pad = inner.saturating_sub(art_width) / 2;
    let art = |text: &str| {
        let body = format!("{}{}", " ".repeat(art_pad), text);
        format!("| {body:<inner$} |")
    };
    let cell = |label: &str, value: &str, size: usize| {
        let body = middle(format!("{label:<9} {value}"), size);
        format!("{body:<size$}")
    };
    let pair = |left_label: &str, left_value: &str, right_label: &str, right_value: &str| {
        let left = cell(left_label, left_value, left_width);
        let right = cell(right_label, right_value, right_width);
        format!("| {left}{}{right} |", " ".repeat(gap))
    };
    let mut rows = vec![
        divider('='),
        art(CUBE[0]),
        art(CUBE[1]),
        art(CUBE[2]),
        art(CUBE[3]),
        art(CUBE[4]),
        center("TWIZBOX"),
        divider('-'),
        row(""),
        row(&format!(
            "WORKSPACE  {}",
            middle(agent.workspace().cwd.display(), inner - 11)
        )),
        pair("MODEL", model, "PROVIDER", provider),
        pair(
            "APPROVAL",
            agent.approval_policy().as_str(),
            "SESSION",
            agent.session_id(),
        ),
        row(""),
    ];
    rows.push(divider('='));
    rows.join("\n")
}