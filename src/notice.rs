//! What the layers below the program have to say about a run, for its log: `[INFO]` for a choice
//! that was made, `[WARN]` for what a person must look at. A program that keeps a log takes them
//! (`app::log::Log`); without one they go to stderr. Each thread has its own, as each process of
//! `LocalComm` is a thread.

use std::cell::RefCell;

#[derive(Default)]
struct Notices {
    waiting: Vec<String>,
    warnings: usize,
}

enum Reader {
    /// No log: stderr.
    Nobody,
    Log(Notices),
    /// A process whose log another one writes.
    Other,
}

thread_local! {
    static READER: RefCell<Reader> = const { RefCell::new(Reader::Nobody) };
}

/// Notices wait for the log of this process from now on; with `writes` false, process 0 writes it.
pub(crate) fn open(writes: bool) {
    let reader = match writes {
        true => Reader::Log(Notices::default()),
        false => Reader::Other,
    };
    READER.with(|r| r.replace(reader));
}

/// The log is over.
pub(crate) fn close() {
    READER.with(|r| r.replace(Reader::Nobody));
}

/// The lines since the last call.
pub(crate) fn take() -> Vec<String> {
    READER.with(|r| match &mut *r.borrow_mut() {
        Reader::Log(n) => std::mem::take(&mut n.waiting),
        _ => Vec::new(),
    })
}

/// The warnings since `open`.
pub(crate) fn warnings() -> usize {
    READER.with(|r| match &*r.borrow() {
        Reader::Log(n) => n.warnings,
        _ => 0,
    })
}

fn say(line: String, warning: bool, only_here: bool) {
    READER.with(|r| match &mut *r.borrow_mut() {
        Reader::Log(n) => {
            n.warnings += usize::from(warning);
            n.waiting.push(line);
        }
        Reader::Other if !only_here => {}
        _ => eprintln!("{line}"),
    });
}

/// A choice every process made.
pub(crate) fn info(text: impl std::fmt::Display) {
    say(format!("[INFO] {text}"), false, false);
}

/// Something to look at, the same on every process.
pub(crate) fn warn(text: impl std::fmt::Display) {
    say(format!("[WARN] {text}"), true, false);
}

/// Something to look at on this process, which the others may not know.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn warn_here(text: impl std::fmt::Display) {
    say(format!("[WARN] {text}"), true, true);
}
