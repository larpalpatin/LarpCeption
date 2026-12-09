//! Pool for large (>4 MiB) fed-heap upload buffers (`LARP_OPT_FEED_KEEP_UPLOAD`,
//! on by default; `0` disables).
//!
//! Pieces larger than `ARENA_PIECE_MOST` (4 MiB, such as the ~12 MiB per-frame
//! heap flip on non-ReBAR GPUs) bypass the 16 MiB staging arenas and get a
//! dedicated upload buffer. Keeping up to 4 buffers (64 MiB max) and reusing
//! the smallest finished buffer avoids allocating, mapping, and retiring a
//! ~12 MiB upload buffer every frame. No-op on ReBAR GPUs (`MAPPED_BASE != 0`).

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RANGE, ID3D12Resource};

use crate::staging::{Made, Want};

/// Largest dedicated upload buffer kept in the pool.
const ONE_MOST: u64 = 32 << 20;
/// Maximum total bytes and buffer count retained.
const MOST_BYTES: u64 = 64 << 20;
const MOST_COUNT: usize = 4;
/// Allocation rounding granularity.
const STEP: u64 = 1 << 20;
/// Idle sweeps before retiring an unused pooled buffer.
const IDLE_SWEEPS: u8 = 3;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_OPT_FEED_KEEP_UPLOAD")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

struct Entry<B> {
    buffer: B,
    data: *mut u8,
    len: u64,
    sent_in: u64,
    idle_sweeps: u8,
}

struct Pool<B> {
    kept: Vec<Entry<B>>,
    reused: u64,
}

// SAFETY: `data` points into a persistently mapped upload buffer owned by `Entry::buffer`;
// all access is serialized by `POOL`; D3D12 resources are free-threaded.
unsafe impl<B> Send for Pool<B> {}

impl<B> Pool<B> {
    const fn new() -> Pool<B> {
        Pool { kept: Vec::new(), reused: 0 }
    }

    fn bytes(&self) -> u64 {
        self.kept.iter().map(|e| e.len).sum()
    }

    fn take(&mut self, len: u64, finished: u64) -> Option<Entry<B>> {
        let i = self
            .kept
            .iter()
            .enumerate()
            .filter(|(_, e)| e.len >= len && e.sent_in <= finished)
            .min_by_key(|(_, e)| e.len)
            .map(|(i, _)| i)?;
        self.reused += 1;
        Some(self.kept.swap_remove(i))
    }

    fn put(&mut self, e: Entry<B>, finished: u64) -> (Vec<Entry<B>>, Option<Entry<B>>) {
        if e.len > ONE_MOST {
            return (Vec::new(), Some(e));
        }
        let mut gone = Vec::new();
        while self.kept.len() >= MOST_COUNT || self.bytes() + e.len > MOST_BYTES {
            let idle = self
                .kept
                .iter()
                .enumerate()
                .filter(|(_, k)| k.sent_in <= finished)
                .min_by_key(|(_, k)| k.len)
                .map(|(i, _)| i);
            match idle {
                Some(i) => gone.push(self.kept.swap_remove(i)),
                None => return (gone, Some(e)),
            }
        }
        self.kept.push(e);
        (gone, None)
    }

    fn sweep(&mut self, finished: u64) -> Vec<Entry<B>> {
        let mut gone = Vec::new();
        let mut i = 0;
        while i < self.kept.len() {
            let e = &mut self.kept[i];
            if e.sent_in <= finished {
                e.idle_sweeps += 1;
                if e.idle_sweeps >= IDLE_SWEEPS {
                    gone.push(self.kept.swap_remove(i));
                    continue;
                }
            }
            i += 1;
        }
        gone
    }
}

static POOL: Mutex<Pool<ID3D12Resource>> = Mutex::new(Pool::new());

pub(super) fn make(want: Want) -> Option<Made> {
    if !on() {
        return want.make();
    }
    let Some(len) = want.own_len() else {
        return want.make();
    };
    let hit = POOL.lock().unwrap_or_else(|e| e.into_inner()).take(len, crate::host::finished());
    if let Some(e) = hit {
        return Some(Made::own_buffer(e.buffer, e.data, e.len));
    }
    want.with_len(grown(len)).make()
}

fn grown(len: u64) -> u64 {
    if len > ONE_MOST {
        return len;
    }
    (len + len / 8).next_multiple_of(STEP).min(ONE_MOST).max(len)
}

pub(crate) fn keep(buffer: ID3D12Resource, number: u64) -> Option<ID3D12Resource> {
    if !on() {
        return Some(buffer);
    }
    // SAFETY: live D3D12 buffer.
    let len = unsafe { buffer.GetDesc() }.Width;
    if len > ONE_MOST {
        return Some(buffer);
    }
    let nothing = D3D12_RANGE { Begin: 0, End: 0 };
    let mut data = std::ptr::null_mut();
    // SAFETY: upload buffer mapped persistently when created; nested Map/Unmap with empty read/written ranges
    // returns the same mapped pointer without altering mapping lifetime.
    let mapped = unsafe { buffer.Map(0, Some(&raw const nothing), Some(&mut data)) }.is_ok();
    if !mapped || data.is_null() {
        return Some(buffer);
    }
    // SAFETY: pairs with the nested Map above.
    unsafe { buffer.Unmap(0, Some(&raw const nothing)) };
    let entry = Entry { buffer, data: data.cast(), len, sent_in: number, idle_sweeps: 0 };
    let (gone, back) = POOL.lock().unwrap_or_else(|e| e.into_inner()).put(entry, crate::host::finished());
    for e in gone {
        crate::host::retire(e.buffer);
    }
    back.map(|e| e.buffer)
}

pub(super) fn sweep() {
    if !on() {
        return;
    }
    let gone = POOL.lock().unwrap_or_else(|e| e.into_inner()).sweep(crate::host::finished());
    for e in gone {
        crate::host::retire(e.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(id: u32, len: u64, sent_in: u64) -> Entry<u32> {
        Entry { buffer: id, data: std::ptr::null_mut(), len, sent_in, idle_sweeps: 0 }
    }

    const MB: u64 = 1 << 20;

    #[test]
    fn in_use_buffer_is_never_reused() {
        let mut pool = Pool::new();
        assert!(pool.put(e(1, 13 * MB, 10), 9).1.is_none());
        assert!(pool.take(12 * MB, 9).is_none());
        assert_eq!(pool.take(12 * MB, 10).map(|e| e.buffer), Some(1));
        assert!(pool.kept.is_empty());
    }

    #[test]
    fn smallest_fitting_finished_buffer_is_reused() {
        let mut pool = Pool::new();
        for (id, len) in [(1, 20 * MB), (2, 13 * MB), (3, 11 * MB)] {
            assert!(pool.put(e(id, len, 1), 0).1.is_none());
        }
        assert_eq!(pool.take(12 * MB, 5).map(|e| e.buffer), Some(2));
        assert_eq!(pool.take(12 * MB, 5).map(|e| e.buffer), Some(1));
        assert!(pool.take(12 * MB, 5).is_none());
        assert_eq!(pool.reused, 2);
    }

    #[test]
    fn idle_buffers_evict_after_three_sweeps() {
        let mut pool = Pool::new();
        assert!(pool.put(e(1, 12 * MB, 5), 4).1.is_none());
        assert!(pool.put(e(2, 12 * MB, 50), 4).1.is_none());
        assert!(pool.sweep(10).is_empty());
        assert!(pool.sweep(10).is_empty());
        let gone = pool.sweep(10);
        assert_eq!(gone.iter().map(|g| g.buffer).collect::<Vec<_>>(), vec![1]);
        assert_eq!(pool.kept.len(), 1);
    }

    #[test]
    fn grown_rounds_up_with_headroom_up_to_cap() {
        assert_eq!(grown(12 * MB), 14 * MB);
        assert_eq!(grown(31 * MB), 32 * MB);
        assert_eq!(grown(40 * MB), 40 * MB);
    }
}
