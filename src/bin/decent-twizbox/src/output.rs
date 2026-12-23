//! `println!` and friends for this crate. Under the broker the agent is confined
//! and has no terminal, so what it prints goes to the broker, which prints it.
//!
//! These shadow the standard macros in every module after this one in `lib.rs`.

use std::fmt::Arguments;

macro_rules! print {
    ($($arg:tt)*) => { $crate::output::write(false, format_args!($($arg)*)) };
}

macro_rules! eprint {
    ($($arg:tt)*) => { $crate::output::write(true, format_args!($($arg)*)) };
}

macro_rules! println {
    () => { $crate::output::write(false, format_args!("\n")) };
    ($($arg:tt)*) => { $crate::output::write(false, format_args!("{}\n", format_args!($($arg)*))) };
}

macro_rules! eprintln {
    ($($arg:tt)*) => { $crate::output::write(true, format_args!("{}\n", format_args!($($arg)*))) };
}

pub fn write(stderr: bool, text: Arguments) {
    if crate::agent::Agent::print_through_broker(stderr, text) {
        return;
    }
    if stderr {
        std::eprint!("{text}");
    } else {
        std::print!("{text}");
    }
}
