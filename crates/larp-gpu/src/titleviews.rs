//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], for the write
//! guards).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::pagetable::AtomicPageBits;

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section bytes, one 64 KiB block at a time (section, offset): the
    /// addresses of the views' blocks that show them. The title maps the
    /// same physical pages at more than one address (Bink's video planes:
    /// once for the GPU, once 0x600000000 lower for its decoder), and the
    /// write guards must guard every address a block shows at
    /// ([`aliases_of_block`]).
    by_bytes: BTreeMap<(usize, u64), BTreeSet<usize>>,
}

static VIEWS: Mutex<Views> = Mutex::new(Views { views: BTreeMap::new(), by_bytes: BTreeMap::new() });

/// Lock-free 64 KiB page bitmap mirroring every mapped view when all active
/// views are 64 KiB-aligned (`UNALIGNED_VIEWS == 0`), so [`shown`] answers
/// without acquiring `VIEWS`.
static SHOWN_PAGES: AtomicPageBits = AtomicPageBits::new();
static UNALIGNED_VIEWS: AtomicUsize = AtomicUsize::new(0);

/// The unit of [`Views::by_bytes`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

fn mark_shown(at: usize, len: usize, add: bool) {
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    if at.is_multiple_of(ALIAS_BLOCK)
        && len.is_multiple_of(ALIAS_BLOCK)
        && end == at + len
        && AtomicPageBits::covers(at / ALIAS_BLOCK, end / ALIAS_BLOCK)
    {
        let (first, last) = (at / ALIAS_BLOCK, end / ALIAS_BLOCK);
        if add {
            SHOWN_PAGES.set_range(first, last);
        } else {
            SHOWN_PAGES.clear_range(first, last);
        }
    } else if add {
        UNALIGNED_VIEWS.fetch_add(1, Ordering::Release);
    } else {
        UNALIGNED_VIEWS.fetch_sub(1, Ordering::Release);
    }
}

impl Views {
    /// Adds (or, with `add` false, removes) the blocks of the view at `at`
    /// to [`Views::by_bytes`]. Views not aligned to blocks are left out.
    fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
        if at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 {
            return;
        }
        for i in 0..len / ALIAS_BLOCK {
            let key = (section, offset + (i * ALIAS_BLOCK) as u64);
            let address = at + i * ALIAS_BLOCK;
            if add {
                self.by_bytes.entry(key).or_default().insert(address);
            } else if let Some(set) = self.by_bytes.get_mut(&key) {
                set.remove(&address);
                if set.is_empty() {
                    self.by_bytes.remove(&key);
                }
            }
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(_, section, offset))) = v.views.range(..=block).next_back().filter(|(b, w)| **b + w.0 > block)
    else {
        return Vec::new();
    };
    let key = (section, offset + (block - base) as u64);
    v.by_bytes
        .get(&key)
        .map(|set| set.iter().copied().filter(|&a| a != block).collect())
        .unwrap_or_default()
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range: a view's blocks
/// follow one another, so the view a block lies in is looked up again only
/// past the end of the last one.
pub(crate) fn aliases_of_range(
    at: usize,
    len: usize,
    fewer_than: usize,
    mut each: impl FnMut(usize),
) {
    let v = views();
    let first = at / ALIAS_BLOCK;
    let end = at.saturating_add(len).div_ceil(ALIAS_BLOCK);
    // The view the last block lay in: its base and (bytes, section, offset).
    let mut view: Option<(usize, (usize, usize, u64))> = None;
    for block in (first..end).map(|b| b * ALIAS_BLOCK) {
        if !view.is_some_and(|(base, w)| base <= block && base + w.0 > block) {
            view = v
                .views
                .range(..=block)
                .next_back()
                .filter(|(b, w)| **b + w.0 > block)
                .map(|(&b, &w)| (b, w));
        }
        let Some((base, (_, section, offset))) = view else {
            continue;
        };
        let Some(set) = v.by_bytes.get(&(section, offset + (block - base) as u64)) else {
            continue;
        };
        if set.len() - usize::from(set.contains(&block)) < fewer_than {
            set.iter()
                .copied()
                .filter(|&a| a != block)
                .for_each(&mut each);
        }
    }
}

fn views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views();
        if let Some(old) = v.views.insert(at, (len, section, offset)) {
            v.index(at, old, false);
            mark_shown(at, old.0, false);
        }
        v.index(at, (len, section, offset), true);
        mark_shown(at, len, true);
    }
    // Writable from now on: guarded blocks at other addresses of these
    // bytes are noted written (`crate::watch`; not under our lock, which
    // the guards take after their own).
    crate::watch::views_mapped(at, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        if let Some(view) = v.views.remove(&base) {
            v.index(base, view, false);
            mark_shown(base, view.0, false);
        }
    }
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    let first = at / ALIAS_BLOCK;
    let last = end.div_ceil(ALIAS_BLOCK);
    if UNALIGNED_VIEWS.load(Ordering::Acquire) == 0 && AtomicPageBits::covers(first, last) {
        return SHOWN_PAGES.all_set(first, last);
    }
    let v = views();
    let Some((&base, &(bytes, ..))) = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return false;
    };
    let mut reached = base + bytes;
    while reached < end {
        let Some(&(bytes, ..)) = v.views.get(&reached) else {
            return false;
        };
        reached += bytes;
    }
    true
}

/// Views covering `[at, at + len)` in address order as `(section_handle,
/// section_offset, title_addr, bytes)`, merging adjacent runs of the same
/// section. Returns `false` if any byte is uncovered.
pub(crate) fn runs(at: usize, len: usize, out: &mut Vec<(usize, u64, usize, usize)>) -> bool {
    out.clear();
    let v = views();
    let end = at.saturating_add(len);
    let mut a = at;
    while a < end {
        let Some((&base, &(bytes, section, offset))) =
            v.views.range(..=a).next_back().filter(|(base, view)| *base + view.0 > a)
        else {
            return false;
        };
        let b = end.min(base + bytes);
        let off = offset + (a - base) as u64;
        match out.last_mut() {
            Some(last) if last.0 == section && last.1 + last.3 as u64 == off => last.3 += b - a,
            _ => out.push((section, off, a, b - a)),
        }
        a = b;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(at: usize, len: usize, section: usize, offset: u64) {
        let mut v = views();
        if let Some(old) = v.views.insert(at, (len, section, offset)) {
            v.index(at, old, false);
            mark_shown(at, old.0, false);
        }
        v.index(at, (len, section, offset), true);
        mark_shown(at, len, true);
    }

    fn by_block(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        (at / ALIAS_BLOCK..(at + len).div_ceil(ALIAS_BLOCK))
            .flat_map(|b| {
                let aliases = aliases_of_block(b * ALIAS_BLOCK);
                if aliases.len() < fewer_than {
                    aliases
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    fn by_range(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        let mut out = Vec::new();
        aliases_of_range(at, len, fewer_than, |a| out.push(a));
        out
    }

    #[test]
    fn a_range_gives_what_its_blocks_give() {
        let (section, base) = (0x5ec7_1001, 0x7400_0000_0000);
        let b = ALIAS_BLOCK;
        map(base, 8 * b, section, 0);
        map(base + 16 * b, 8 * b, section, 4 * b as u64);
        map(base + 30 * b + 0x1000, 2 * b, section, 0);
        for i in 0..5 {
            map(base + (40 + i) * b, b, section, 2 * b as u64);
        }
        for (at, len) in [
            (base, 8 * b),
            (base + 16 * b, 8 * b),
            (base + 4 * b + 0x10, 20 * b),
            (base, 46 * b),
            (base + 29 * b, 3 * b),
        ] {
            for fewer_than in [5, 6, 64] {
                assert_eq!(
                    by_range(at, len, fewer_than),
                    by_block(at, len, fewer_than),
                    "at {at:#x} len {len:#x} under {fewer_than}"
                );
            }
        }
        assert_eq!(
            by_range(base + 16 * b, 4 * b, 64),
            (4..8).map(|i| base + i * b).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_range_no_view_holds_has_no_aliases() {
        assert!(by_range(0x7500_0000_0000, 8 * ALIAS_BLOCK, 64).is_empty());
    }

    #[test]
    fn shown_matches_aligned_contiguous_views_and_views_gone() {
        let (section, base) = (0x5ec7_1003, 0x7300_0000_0000);
        let b = ALIAS_BLOCK;
        map(base, 4 * b, section, 0);
        map(base + 4 * b, 4 * b, section, 4 * b as u64);
        assert!(shown(base, 8 * b));
        assert!(shown(base + 123, 8 * b - 200));
        assert!(!shown(base, 8 * b + 1));
        assert!(!shown(base - 1, b));
        views_gone(base + 4 * b, 4 * b);
        assert!(shown(base, 4 * b));
        assert!(!shown(base, 4 * b + 1));
        views_gone(base, 4 * b);
        assert!(!shown(base, b));
    }
}
