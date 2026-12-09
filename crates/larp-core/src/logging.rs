//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Writing
//!
//! The thread that logs does not write: each line, once formatted, goes
//! into a queue of [`QUEUE_LINES`] lines, and one thread, `larp-log`,
//! writes them to stderr in order. A write to stderr can stall for tens of
//! milliseconds (a console being scrolled, a pipe or file whose reader is
//! slow), and the thread that logs is often the one presenting frames.
//! `LARP_LOG_SYNC=1` writes every line from the thread that logs it,
//! as before, with nothing dropped.

use std::cell::Cell;
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

/// Lines the writer can be behind by before a line has to wait for room.
pub const QUEUE_LINES: usize = 8192;

/// How long a line waits for room in a full queue before it is dropped.
const FULL_WAIT: Duration = Duration::from_millis(2);

/// The longest [`flush`] waits, whatever it is asked.
pub const FLUSH_LIMIT: Duration = Duration::from_millis(200);

/// How long the writer waits for a line before it reports dropped lines anyway.
const IDLE_REPORT: Duration = Duration::from_millis(250);

static QUEUE: OnceLock<SyncSender<Vec<u8>>> = OnceLock::new();
static QUEUED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static DROPPING: AtomicBool = AtomicBool::new(false);
static WRITER_ID: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static ON_WRITER: Cell<bool> = const { Cell::new(false) };
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(Writer),
        )
        .try_init();
    if !crate::switch::on("LARP_LOG_SYNC") {
        start_writer();
    }
    if QUEUE.get().is_some() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            flush(FLUSH_LIMIT);
            print(info);
        }));
    }
    tracing::info!(
        "log: lines written by {}",
        if QUEUE.get().is_some() {
            "the larp-log thread"
        } else {
            "the thread that logs them (LARP_LOG_SYNC=1)"
        }
    );
}

fn start_writer() {
    if QUEUE.get().is_some() {
        return;
    }
    let (send, receive) = std::sync::mpsc::sync_channel(QUEUE_LINES);
    let started = std::thread::Builder::new()
        .name("larp-log".into())
        .spawn(move || write_lines(receive));
    if started.is_ok() {
        let _ = QUEUE.set(send);
    }
}

fn write_lines(lines: Receiver<Vec<u8>>) {
    ON_WRITER.with(|w| w.set(true));
    WRITER_ID.store(os_thread_id(), Ordering::SeqCst);
    let mut stderr = std::io::stderr();
    loop {
        match lines.recv_timeout(IDLE_REPORT) {
            Ok(line) => {
                let _ = stderr.write_all(&line);
                WRITTEN.fetch_add(1, Ordering::SeqCst);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        let behind = QUEUED
            .load(Ordering::SeqCst)
            .saturating_sub(WRITTEN.load(Ordering::SeqCst));
        if behind <= QUEUE_LINES as u64 / 2 {
            DROPPING.store(false, Ordering::SeqCst);
        }
        report_dropped();
    }
}

fn report_dropped() {
    let dropped = DROPPED.swap(0, Ordering::SeqCst);
    if dropped > 0 {
        tracing::warn!(
            "log: {dropped} lines dropped, the queue of {QUEUE_LINES} lines was full \
             (expected 0; LARP_LOG_SYNC=1 writes every line)"
        );
    }
}

pub fn flush(limit: Duration) -> bool {
    if QUEUE.get().is_none() || ON_WRITER.with(Cell::get) {
        return true;
    }
    report_dropped();
    let target = QUEUED.load(Ordering::SeqCst);
    let limit = limit.min(FLUSH_LIMIT);
    let began = Instant::now();
    while WRITTEN.load(Ordering::SeqCst) < target {
        if began.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

pub fn writer_thread_id() -> Option<u32> {
    match WRITER_ID.load(Ordering::SeqCst) {
        0 => None,
        id => Some(id),
    }
}

#[cfg(windows)]
fn os_thread_id() -> u32 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    // SAFETY: a plain query of the calling thread.
    unsafe { GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn os_thread_id() -> u32 {
    0
}

fn send(line: Vec<u8>) {
    let Some(queue) = QUEUE.get() else {
        let _ = std::io::stderr().write_all(&line);
        return;
    };
    QUEUED.fetch_add(1, Ordering::SeqCst);
    let mut line = line;
    let mut full_since = None;
    loop {
        match queue.try_send(line) {
            Ok(()) => return,
            Err(TrySendError::Full(back)) => {
                if ON_WRITER.with(Cell::get) {
                    QUEUED.fetch_sub(1, Ordering::SeqCst);
                    let _ = std::io::stderr().write_all(&back);
                    return;
                }
                let since = *full_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= FULL_WAIT || DROPPING.load(Ordering::SeqCst) {
                    QUEUED.fetch_sub(1, Ordering::SeqCst);
                    DROPPED.fetch_add(1, Ordering::SeqCst);
                    DROPPING.store(true, Ordering::SeqCst);
                    return;
                }
                line = back;
                std::thread::yield_now();
            }
            Err(TrySendError::Disconnected(back)) => {
                QUEUED.fetch_sub(1, Ordering::SeqCst);
                let _ = std::io::stderr().write_all(&back);
                return;
            }
        }
    }
}

struct Writer;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Writer {
    type Writer = Line;

    fn make_writer(&'a self) -> Line {
        if QUEUE.get().is_some() {
            Line::Queued(Vec::new())
        } else {
            Line::Direct(std::io::stderr())
        }
    }
}

enum Line {
    Queued(Vec<u8>),
    Direct(std::io::Stderr),
}

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Line::Queued(line) => {
                line.extend_from_slice(buf);
                Ok(buf.len())
            }
            Line::Direct(stderr) => stderr.write(buf),
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            Line::Queued(line) => {
                line.extend_from_slice(buf);
                Ok(())
            }
            Line::Direct(stderr) => stderr.write_all(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Line::Queued(_) => Ok(()),
            Line::Direct(stderr) => stderr.flush(),
        }
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if let Line::Queued(line) = self
            && !line.is_empty()
        {
            send(std::mem::take(line));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_lines_are_written_by_the_flush() {
        start_writer();
        assert!(QUEUE.get().is_some());
        let before = WRITTEN.load(Ordering::SeqCst);
        for i in 0..3 {
            let mut line = Writer.make_writer_line();
            writeln!(line, "logging test line {i}").unwrap();
        }
        assert!(flush(FLUSH_LIMIT));
        assert!(WRITTEN.load(Ordering::SeqCst) >= before + 3);
        assert!(writer_thread_id().is_some() || cfg!(not(windows)));
    }

    #[test]
    fn flush_waits_no_longer_than_the_limit() {
        let began = Instant::now();
        flush(Duration::from_secs(60));
        assert!(began.elapsed() < Duration::from_secs(2));
    }

    impl Writer {
        fn make_writer_line(&self) -> Line {
            tracing_subscriber::fmt::MakeWriter::make_writer(self)
        }
    }
}
