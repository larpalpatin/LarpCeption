//! `LARP_WIDE_SMALL` (on by default, `0` turns it off): a call of
//! [`super::wide`] priced by its work.
//!
//! Each caller gives an estimate of its work ([`Work`]: its items and its
//! bytes, each kind with its weight), and:
//! - under the fan-out's price ([`THRESHOLD_NS`]) the call runs on the
//!   calling thread, as a call of one job always did;
//! - above it, one helper is woken for each [`SHARE_NS`] of work, one at
//!   least, at most the threads kept and one fewer than the jobs.
//!
//! Off, every call is as before: every helper woken (`notify_all`).
//!
//! Why it is safe: either way the call returns only when every job is done
//! (the calling thread takes from the queue whatever no helper took, then
//! waits for those taken), so fewer helpers woken only moves jobs to the
//! calling thread. Why it pays: a submission's flush of four small copies
//! woke every kept thread (2 to 6 of them), and the wakes and the join cost
//! the submitting thread more than the refreshes themselves.

/// The fan-out's price: under this much work (nanoseconds, all threads'
/// sum) a call runs here. The submitting thread pays some microseconds a
/// helper woken, and a woken helper starts 4-21 us later.
pub(crate) const THRESHOLD_NS: u64 = 60_000;

/// Above [`THRESHOLD_NS`], a helper is woken for each this much work.
pub(crate) const SHARE_NS: u64 = 60_000;

// The weights, in nanoseconds of work an item and picoseconds a byte. They
// lean long: work wrongly run here costs the submitting thread its whole
// length, work wrongly spread only the fan-out's price.

/// A copy's refresh (the write watch asked, the guards' books and lock, the
/// pages written read in): about 1 us idle, about 15 while the title runs.
const SPAN_NS: u64 = 10_000;
/// A byte of a copy's refreshed range.
const SPAN_PS: u64 = 100;
/// A piece of memory copied or compared, beyond its bytes: as a refresh.
const PIECE_NS: u64 = SPAN_NS;
/// A byte copied or compared in memory (10 GB/s).
const COPY_PS: u64 = 100;

/// A call's work, estimated by its caller: nanoseconds, all threads' sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work(pub(crate) u64);

/// `count` items of `ns` each and `bytes` of `ps` picoseconds each.
fn weigh(count: usize, ns: u64, bytes: usize, ps: u64) -> u64 {
    (count as u64)
        .saturating_mul(ns)
        .saturating_add((bytes as u64).saturating_mul(ps) / 1000)
}

impl Work {
    /// `count` copies' refreshes of `bytes` in all.
    pub(crate) fn refreshes(count: usize, bytes: usize) -> Work {
        Work(weigh(count, SPAN_NS, bytes, SPAN_PS))
    }

    /// `count` pieces of memory copied or compared, `bytes` in all.
    pub(crate) fn bytes(count: usize, bytes: usize) -> Work {
        Work(weigh(count, PIECE_NS, bytes, COPY_PS))
    }
}

/// Where a call's jobs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// All on the calling thread.
    Here,
    /// This many helpers woken; the calling thread takes what they do not.
    Wake(usize),
}

/// Where a call of `jobs` jobs of `work` runs, `threads` kept, the switch
/// `small`. Off: as before (one job here, else every helper, as many as
/// can find a job).
pub(crate) fn plan(small: bool, work: Work, jobs: usize, threads: usize) -> Plan {
    if jobs < 2 {
        return Plan::Here;
    }
    let most = (jobs - 1).min(threads);
    if !small {
        return Plan::Wake(most);
    }
    if work.0 < THRESHOLD_NS {
        Plan::Here
    } else {
        Plan::Wake(((work.0 / SHARE_NS) as usize).clamp(1, most.max(1)))
    }
}

/// Whether the switch is on (`LARP_WIDE_SMALL`, default ON; `0` turns it off): read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_WIDE_SMALL")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        tracing::info!(
            on,
            threshold_us = THRESHOLD_NS / 1000,
            share_us = SHARE_NS / 1000,
            helpers = super::wide_threads(),
            "work spread over threads priced by its estimate: small work runs on the calling thread, a helper is woken \
             for each share (LARP_WIDE_SMALL=0 wakes every helper for every call)"
        );
        on
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Job, wide_with};
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::ThreadId;
    use std::time::{Duration, Instant};

    /// Work of `n` fan-out prices.
    fn priced(n: u64) -> Work {
        Work(n * THRESHOLD_NS)
    }

    /// Work under the price.
    fn small() -> Work {
        Work(THRESHOLD_NS / 4)
    }

    /// The estimates: items count as well as bytes, and a call above the
    /// price wakes in proportion to its work, one at least, at most the
    /// threads and one fewer than its jobs. Off: every helper, as before.
    #[test]
    fn the_estimate_counts_items_and_bytes() {
        let threads = 3;
        let plan = |work: Work, jobs: usize| plan(true, work, jobs, threads);
        // A flush of four small copies runs here; of sixty, on every helper.
        assert_eq!(
            plan(Work::refreshes(4, 4 * 4096), 4),
            Plan::Here,
            "4 small refreshes"
        );
        assert_eq!(
            plan(Work::refreshes(5, 5 * 256), 5),
            Plan::Here,
            "5 small refreshes"
        );
        assert_eq!(
            plan(Work::refreshes(60, 60 << 12), 60),
            Plan::Wake(threads),
            "60 refreshes"
        );
        assert_ne!(
            plan(Work::refreshes(4, 8 << 20), 4),
            Plan::Here,
            "4 refreshes of 2 MiB"
        );
        // Snapshots and compares come in jobs of about 1 MiB: two are never
        // run here.
        assert_ne!(
            plan(Work::bytes(2, 1 << 20), 2),
            Plan::Here,
            "1 MiB copied in 2 jobs"
        );
        assert_eq!(
            plan(Work::bytes(2, 256 << 10), 2),
            Plan::Here,
            "256 KiB copied"
        );
        // In proportion.
        assert_eq!(plan(priced(1), 100), Plan::Wake(1), "at the price: one");
        assert_eq!(plan(Work(THRESHOLD_NS + 1), 100), Plan::Wake(1));
        assert_eq!(plan(priced(2), 100), Plan::Wake(2));
        assert_eq!(
            plan(priced(1000), 100),
            Plan::Wake(threads),
            "at most the threads"
        );
        assert_eq!(
            plan(priced(1000), 2),
            Plan::Wake(1),
            "one fewer than the jobs"
        );
        assert_eq!(
            plan(priced(1000), 1),
            Plan::Here,
            "one job: here, as before"
        );
        assert_eq!(plan(priced(1000), 0), Plan::Here, "none: here");
        // Off: as before.
        assert_eq!(
            super::plan(false, small(), 9, threads),
            Plan::Wake(threads),
            "off: every helper"
        );
        assert_eq!(super::plan(false, small(), 2, threads), Plan::Wake(1));
        assert_eq!(super::plan(false, priced(1000), 1, threads), Plan::Here);
        // No overflow at the ends.
        assert_eq!(
            plan(Work::bytes(usize::MAX, usize::MAX), 100),
            Plan::Wake(threads)
        );
    }

    /// `n` jobs, each noting the thread it ran on.
    fn noting(n: usize) -> (Vec<Job>, Arc<Mutex<Vec<ThreadId>>>) {
        let ran: Arc<Mutex<Vec<ThreadId>>> = Arc::default();
        let jobs = (0..n)
            .map(|_| {
                let ran = ran.clone();
                Box::new(move || ran.lock().unwrap().push(std::thread::current().id())) as Job
            })
            .collect();
        (jobs, ran)
    }

    /// Work under the price runs on the calling thread, every job of it.
    #[test]
    fn small_work_runs_here() {
        let me = std::thread::current().id();
        let (jobs, ran) = noting(5);
        wide_with(true, small(), jobs);
        let ran = ran.lock().unwrap();
        assert_eq!(ran.len(), 5);
        assert_eq!(ran.iter().collect::<HashSet<_>>(), HashSet::from([&me]));
    }

    /// Every job runs once, for none, one and many, on both sides of the
    /// price and with the switch off.
    #[test]
    fn every_job_runs_once() {
        for (on, work) in [
            (false, small()),
            (true, small()),
            (true, priced(1)),
            (true, priced(2)),
            (true, priced(100)),
        ] {
            for n in [0usize, 1, 2, 3, 4, 9, 370] {
                let runs: Arc<Vec<AtomicUsize>> =
                    Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                let jobs: Vec<Job> = (0..n)
                    .map(|i| {
                        let r = runs.clone();
                        Box::new(move || {
                            r[i].fetch_add(1, Ordering::Relaxed);
                        }) as Job
                    })
                    .collect();
                wide_with(on, work, jobs);
                assert!(
                    runs.iter().all(|r| r.load(Ordering::Relaxed) == 1),
                    "{n} jobs, on {on}, {work:?}"
                );
            }
        }
    }

    /// The join waits for a job a helper holds: a call that wakes one helper
    /// for two jobs whose first waits until the second has run returns only
    /// once both are done.
    #[test]
    fn the_join_waits_for_every_job() {
        for _ in 0..50 {
            let second_done = Arc::new(AtomicBool::new(false));
            let all = Arc::new(AtomicUsize::new(0));
            let (s1, s2, a1, a2) = (
                second_done.clone(),
                second_done.clone(),
                all.clone(),
                all.clone(),
            );
            let jobs: Vec<Job> = vec![
                Box::new(move || {
                    let began = Instant::now();
                    while !s1.load(Ordering::Acquire)
                        && began.elapsed() < Duration::from_millis(200)
                    {
                        std::hint::spin_loop();
                    }
                    std::thread::sleep(Duration::from_micros(200));
                    a1.fetch_add(1, Ordering::AcqRel);
                }),
                Box::new(move || {
                    s2.store(true, Ordering::Release);
                    a2.fetch_add(1, Ordering::AcqRel);
                }),
            ];
            wide_with(true, priced(1), jobs);
            assert_eq!(
                all.load(Ordering::Acquire),
                2,
                "returned before every job had run"
            );
        }
    }

    /// No wake is lost: calls here and fanned out in turn, some nested in
    /// the jobs of others and some from a second thread at once, the
    /// helpers let fall asleep now and then; all of them return.
    #[test]
    fn no_wake_is_lost() {
        let done = Arc::new(AtomicBool::new(false));
        let d = done.clone();
        let runner = std::thread::spawn(move || {
            let caller = |calls: u64| {
                for call in 0..calls {
                    if call % 100 == 0 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    let work = if call % 2 == 0 {
                        small()
                    } else {
                        priced(1 + call % 9)
                    };
                    let total = Arc::new(AtomicUsize::new(0));
                    let nested = call % 7 == 0;
                    let jobs: Vec<Job> = (0..12)
                        .map(|i| {
                            let t = total.clone();
                            Box::new(move || {
                                if nested && i % 4 == 0 {
                                    let inner = if i % 8 == 0 { small() } else { priced(4) };
                                    let jobs: Vec<Job> = (0..6)
                                        .map(|_| {
                                            let t = t.clone();
                                            Box::new(move || {
                                                t.fetch_add(1, Ordering::Relaxed);
                                            }) as Job
                                        })
                                        .collect();
                                    wide_with(true, inner, jobs);
                                }
                                t.fetch_add(1, Ordering::Relaxed);
                            }) as Job
                        })
                        .collect();
                    wide_with(true, work, jobs);
                    let want = if nested { 12 + 3 * 6 } else { 12 };
                    assert_eq!(total.load(Ordering::Relaxed), want, "call {call}");
                }
            };
            let other = std::thread::spawn(move || caller(2_000));
            caller(5_000);
            other.join().unwrap();
            d.store(true, Ordering::Release);
        });
        let began = Instant::now();
        while !done.load(Ordering::Acquire) {
            assert!(
                began.elapsed() < Duration::from_secs(120),
                "not done in 120 s: a wake lost"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        runner.join().unwrap();
    }
}
