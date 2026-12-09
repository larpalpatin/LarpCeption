//! 3-level 64 KiB page-indexed radix tables covering the full 47-bit Windows
//! x86-64 user virtual address space (`0..128 TiB`, page indices `0..2^31`).
//!
//! Geometry (`PAGE = 64 KiB`):
//! - L0 (root): 10 bits -> 1,024 slots (each covers 128 GiB = 2^21 pages)
//! - L1 (dir) : 10 bits -> 1,024 slots (each covers 128 MiB = 2^11 pages)
//! - L2 (leaf): 11 bits -> 2,048 pages (128 MiB per active slab)
//!
//! Provides:
//! - [`PageBits`]: single-writer bitset (`[u64; 32]` = 256 B per 128 MiB leaf)
//!   replacing `BTreeSet<usize>` in `watch::Guards` (`protected`, `clean`,
//!   `absent`, `views`) with 64-block-per-instruction range ops.
//! - [`AtomicPageBits`]: lock-free atomic bitset powering `titleviews::shown`
//!   in `safecopy::read` without taking the `VIEWS` mutex.
//! - [`PageU64`]: single-writer page-to-`u64` map with a `[u64; 32]` presence
//!   bitmask per leaf, replacing `BTreeMap<usize, u64>` in `watch::Journal`.
//!
//! Any synthetic page index `>= 2^31` falls back transparently to a sparse
//! `BTreeSet`/`BTreeMap` overflow so all `usize` indices remain valid.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

const L0_BITS: usize = 10;
const L1_BITS: usize = 10;
const L2_BITS: usize = 11;

const L0_LEN: usize = 1 << L0_BITS; // 1024
const L1_LEN: usize = 1 << L1_BITS; // 1024
const L2_LEN: usize = 1 << L2_BITS; // 2048
const L2_WORDS: usize = L2_LEN / 64; // 32

const L1_SHIFT: usize = L2_BITS; // 11
const L0_SHIFT: usize = L1_BITS + L2_BITS; // 21
const MAX_PAGE: usize = 1usize << (L0_BITS + L1_BITS + L2_BITS); // 2^31 (128 TiB @ 64 KiB)

#[inline]
fn split(page: usize) -> (usize, usize, usize, usize) {
    let i0 = page >> L0_SHIFT;
    let i1 = (page >> L1_SHIFT) & (L1_LEN - 1);
    let i2 = page & (L2_LEN - 1);
    (i0, i1, i2 >> 6, i2 & 63)
}

/// Bitmask covering bits `[lo..hi)` inside a 64-bit word (`0 <= lo < hi <= 64`).
#[inline]
fn word_mask(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    if width >= 64 {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << lo
    }
}

// ---------------------------------------------------------------------------
// PageBits (single-writer 64 KiB page bitset)
// ---------------------------------------------------------------------------

type BitLeaf = [u64; L2_WORDS];
type BitL1 = [Option<Box<BitLeaf>>; L1_LEN];
type BitL0 = [Option<Box<BitL1>>; L0_LEN];

pub(crate) struct PageBits {
    root: Option<Box<BitL0>>,
    overflow: BTreeSet<usize>,
    count: usize,
}

impl PageBits {
    pub(crate) const fn new() -> Self {
        Self {
            root: None,
            overflow: BTreeSet::new(),
            count: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(crate) fn contains(&self, page: usize) -> bool {
        if page >= MAX_PAGE {
            return self.overflow.contains(&page);
        }
        let Some(root) = self.root.as_deref() else {
            return false;
        };
        let (i0, i1, w, b) = split(page);
        let Some(l1) = root[i0].as_deref() else {
            return false;
        };
        let Some(leaf) = l1[i1].as_deref() else {
            return false;
        };
        (leaf[w] & (1u64 << b)) != 0
    }

    #[inline]
    fn leaf_mut(&mut self, i0: usize, i1: usize) -> &mut BitLeaf {
        let root = self.root.get_or_insert_with(|| Box::new([const { None }; L0_LEN]));
        let l1 = root[i0].get_or_insert_with(|| Box::new([const { None }; L1_LEN]));
        l1[i1].get_or_insert_with(|| Box::new([0u64; L2_WORDS]))
    }

    #[inline]
    pub(crate) fn insert(&mut self, page: usize) -> bool {
        if page >= MAX_PAGE {
            let added = self.overflow.insert(page);
            self.count += usize::from(added);
            return added;
        }
        let (i0, i1, w, b) = split(page);
        let leaf = self.leaf_mut(i0, i1);
        let mask = 1u64 << b;
        if (leaf[w] & mask) != 0 {
            return false;
        }
        leaf[w] |= mask;
        self.count += 1;
        true
    }

    #[inline]
    pub(crate) fn remove(&mut self, page: usize) -> bool {
        if page >= MAX_PAGE {
            let gone = self.overflow.remove(&page);
            self.count -= usize::from(gone);
            return gone;
        }
        let Some(root) = self.root.as_deref_mut() else {
            return false;
        };
        let (i0, i1, w, b) = split(page);
        let Some(l1) = root[i0].as_deref_mut() else {
            return false;
        };
        let Some(leaf) = l1[i1].as_deref_mut() else {
            return false;
        };
        let mask = 1u64 << b;
        if (leaf[w] & mask) == 0 {
            return false;
        }
        leaf[w] &= !mask;
        self.count -= 1;
        true
    }

    /// Inserts all pages in `[first, last)`.
    pub(crate) fn insert_range(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        while p < fast_end {
            let i0 = p >> L0_SHIFT;
            let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
            let leaf_end = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
            let leaf = self.leaf_mut(i0, i1);
            let mut added = 0usize;
            while p < leaf_end {
                let w = (p & (L2_LEN - 1)) >> 6;
                let lo = p & 63;
                let hi = (lo + (leaf_end - p)).min(64);
                let mask = word_mask(lo, hi);
                let before = leaf[w];
                let after = before | mask;
                if after != before {
                    leaf[w] = after;
                    added += (after ^ before).count_ones() as usize;
                }
                p += hi - lo;
            }
            self.count += added;
        }
        while p < last {
            self.insert(p);
            p += 1;
        }
    }

    /// Removes all pages in `[first, last)`.
    pub(crate) fn remove_range(&mut self, first: usize, last: usize) {
        if first >= last || self.count == 0 {
            return;
        }
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        if let Some(root) = self.root.as_deref_mut() {
            let mut removed = 0usize;
            while p < fast_end {
                let i0 = p >> L0_SHIFT;
                let Some(l1) = root[i0].as_deref_mut() else {
                    p = ((i0 + 1) << L0_SHIFT).min(fast_end);
                    continue;
                };
                let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
                let Some(leaf) = l1[i1].as_deref_mut() else {
                    p = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
                    continue;
                };
                let leaf_end = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
                while p < leaf_end {
                    let w = (p & (L2_LEN - 1)) >> 6;
                    let lo = p & 63;
                    let hi = (lo + (leaf_end - p)).min(64);
                    let mask = word_mask(lo, hi);
                    let before = leaf[w];
                    let after = before & !mask;
                    if after != before {
                        leaf[w] = after;
                        removed += (before ^ after).count_ones() as usize;
                    }
                    p += hi - lo;
                }
            }
            self.count -= removed;
        } else {
            p = fast_end;
        }
        if p < last && !self.overflow.is_empty() {
            let gone: Vec<usize> = self.overflow.range(p..last).copied().collect();
            for page in gone {
                self.overflow.remove(&page);
                self.count -= 1;
            }
        }
    }

    /// Calls `f(page)` for every set page in `[first, last)` in ascending order.
    pub(crate) fn for_each_in_range(&self, first: usize, last: usize, mut f: impl FnMut(usize)) {
        if first >= last || self.count == 0 {
            return;
        }
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        if let Some(root) = self.root.as_deref() {
            while p < fast_end {
                let i0 = p >> L0_SHIFT;
                let Some(l1) = root[i0].as_deref() else {
                    p = ((i0 + 1) << L0_SHIFT).min(fast_end);
                    continue;
                };
                let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
                let Some(leaf) = l1[i1].as_deref() else {
                    p = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
                    continue;
                };
                let leaf_base = (p >> L1_SHIFT) << L1_SHIFT;
                let leaf_end = (leaf_base + L2_LEN).min(fast_end);
                while p < leaf_end {
                    let w = (p & (L2_LEN - 1)) >> 6;
                    let lo = p & 63;
                    let hi = (lo + (leaf_end - p)).min(64);
                    let mut bits = leaf[w] & word_mask(lo, hi);
                    let word_base = leaf_base + (w << 6);
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        f(word_base + bit);
                        bits &= bits - 1;
                    }
                    p += hi - lo;
                }
            }
        } else {
            p = fast_end;
        }
        if p < last && !self.overflow.is_empty() {
            for &page in self.overflow.range(p..last) {
                f(page);
            }
        }
    }

    /// The first page in `[first, last)` NOT present in `self`, or `last` if all are present.
    pub(crate) fn first_missing(&self, first: usize, last: usize) -> usize {
        if first >= last {
            return last;
        }
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        if p < fast_end {
            let Some(root) = self.root.as_deref() else {
                return p;
            };
            while p < fast_end {
                let i0 = p >> L0_SHIFT;
                let Some(l1) = root[i0].as_deref() else {
                    return p;
                };
                let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
                let Some(leaf) = l1[i1].as_deref() else {
                    return p;
                };
                let leaf_base = (p >> L1_SHIFT) << L1_SHIFT;
                let leaf_end = (leaf_base + L2_LEN).min(fast_end);
                while p < leaf_end {
                    let w = (p & (L2_LEN - 1)) >> 6;
                    let lo = p & 63;
                    let hi = (lo + (leaf_end - p)).min(64);
                    let mask = word_mask(lo, hi);
                    let missing = (!leaf[w]) & mask;
                    if missing != 0 {
                        return leaf_base + (w << 6) + missing.trailing_zeros() as usize;
                    }
                    p += hi - lo;
                }
            }
        }
        if p < last {
            for &present in self.overflow.range(p..last) {
                if present > p {
                    return p;
                }
                p = present + 1;
            }
            if p < last {
                return p;
            }
        }
        last
    }

    /// Maximal contiguous sub-ranges `[start, end)` of `[first, last)` whose
    /// pages are NOT present in `self`. Zero allocation when all pages are present.
    pub(crate) fn missing_runs(&self, first: usize, last: usize) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        if first >= last {
            return runs;
        }
        let mut push_missing = |from: usize, to: usize| {
            if from >= to {
                return;
            }
            match runs.last_mut() {
                Some(last_run) if last_run.1 == from => last_run.1 = to,
                _ => runs.push((from, to)),
            }
        };
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        if p < fast_end {
            match self.root.as_deref() {
                None => {
                    push_missing(p, fast_end);
                    p = fast_end;
                }
                Some(root) => {
                    while p < fast_end {
                        let i0 = p >> L0_SHIFT;
                        let Some(l1) = root[i0].as_deref() else {
                            let next = ((i0 + 1) << L0_SHIFT).min(fast_end);
                            push_missing(p, next);
                            p = next;
                            continue;
                        };
                        let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
                        let Some(leaf) = l1[i1].as_deref() else {
                            let next = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
                            push_missing(p, next);
                            p = next;
                            continue;
                        };
                        let leaf_base = (p >> L1_SHIFT) << L1_SHIFT;
                        let leaf_end = (leaf_base + L2_LEN).min(fast_end);
                        while p < leaf_end {
                            let w = (p & (L2_LEN - 1)) >> 6;
                            let lo = p & 63;
                            let hi = (lo + (leaf_end - p)).min(64);
                            let mask = word_mask(lo, hi);
                            let missing = (!leaf[w]) & mask;
                            if missing == 0 {
                                p += hi - lo;
                                continue;
                            }
                            if missing == mask {
                                push_missing(p, p + (hi - lo));
                                p += hi - lo;
                                continue;
                            }
                            // Split word into contiguous runs of 1-bits in `missing`.
                            let word_base = leaf_base + (w << 6);
                            let mut rem = missing;
                            while rem != 0 {
                                let start_bit = rem.trailing_zeros() as usize;
                                let shifted = rem >> start_bit;
                                let len = shifted.trailing_ones() as usize;
                                push_missing(word_base + start_bit, word_base + start_bit + len);
                                rem &= !word_mask(start_bit, start_bit + len);
                            }
                            p += hi - lo;
                        }
                    }
                }
            }
        }
        if p < last {
            let mut cur = p;
            for &present in self.overflow.range(p..last) {
                if present > cur {
                    push_missing(cur, present);
                }
                cur = present + 1;
            }
            if cur < last {
                push_missing(cur, last);
            }
        }
        runs
    }
}

// ---------------------------------------------------------------------------
// AtomicPageBits (lock-free 64 KiB bitset for `titleviews::shown`)
// ---------------------------------------------------------------------------

struct AtomicBitLeaf {
    words: [AtomicU64; L2_WORDS],
}

impl AtomicBitLeaf {
    fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            words: [const { AtomicU64::new(0) }; L2_WORDS],
        }))
    }
}

struct AtomicBitL1 {
    leaves: [AtomicPtr<AtomicBitLeaf>; L1_LEN],
}

impl AtomicBitL1 {
    fn new_boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            leaves: [const { AtomicPtr::new(std::ptr::null_mut()) }; L1_LEN],
        }))
    }
}

/// Lock-free 3-level 64 KiB atomic bitset covering `[0, 2^31)` pages (`0..128 TiB`).
/// L1/L2 slabs are allocated lazily via CAS and live for the process lifetime.
pub(crate) struct AtomicPageBits {
    root: [AtomicPtr<AtomicBitL1>; L0_LEN],
}

impl AtomicPageBits {
    pub(crate) const fn new() -> Self {
        Self {
            root: [const { AtomicPtr::new(std::ptr::null_mut()) }; L0_LEN],
        }
    }

    #[inline]
    pub(crate) fn covers(first: usize, last: usize) -> bool {
        first <= last && last <= MAX_PAGE
    }

    fn get_or_alloc_leaf(&self, i0: usize, i1: usize) -> &AtomicBitLeaf {
        let mut l1_ptr = self.root[i0].load(Ordering::Acquire);
        if l1_ptr.is_null() {
            let fresh = AtomicBitL1::new_boxed();
            match self.root[i0].compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => l1_ptr = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                    l1_ptr = existing;
                }
            }
        }
        // SAFETY: `l1_ptr` is a valid leaked `Box<AtomicBitL1>`.
        let l1 = unsafe { &*l1_ptr };
        let mut leaf_ptr = l1.leaves[i1].load(Ordering::Acquire);
        if leaf_ptr.is_null() {
            let fresh = AtomicBitLeaf::new_boxed();
            match l1.leaves[i1].compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => leaf_ptr = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                    leaf_ptr = existing;
                }
            }
        }
        // SAFETY: `leaf_ptr` is a valid leaked `Box<AtomicBitLeaf>`.
        unsafe { &*leaf_ptr }
    }

    /// Sets all bits in `[first, last)` (caller must ensure `last <= MAX_PAGE`).
    pub(crate) fn set_range(&self, first: usize, last: usize) {
        let mut p = first;
        let end = last.min(MAX_PAGE);
        while p < end {
            let i0 = p >> L0_SHIFT;
            let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
            let leaf_end = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(end);
            let leaf = self.get_or_alloc_leaf(i0, i1);
            while p < leaf_end {
                let w = (p & (L2_LEN - 1)) >> 6;
                let lo = p & 63;
                let hi = (lo + (leaf_end - p)).min(64);
                leaf.words[w].fetch_or(word_mask(lo, hi), Ordering::Release);
                p += hi - lo;
            }
        }
    }

    /// Clears all bits in `[first, last)` (never allocates).
    pub(crate) fn clear_range(&self, first: usize, last: usize) {
        let mut p = first;
        let end = last.min(MAX_PAGE);
        while p < end {
            let i0 = p >> L0_SHIFT;
            let l1_ptr = self.root[i0].load(Ordering::Acquire);
            if l1_ptr.is_null() {
                p = ((i0 + 1) << L0_SHIFT).min(end);
                continue;
            }
            // SAFETY: valid leaked `Box<AtomicBitL1>`.
            let l1 = unsafe { &*l1_ptr };
            let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
            let leaf_ptr = l1.leaves[i1].load(Ordering::Acquire);
            if leaf_ptr.is_null() {
                p = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(end);
                continue;
            }
            // SAFETY: valid leaked `Box<AtomicBitLeaf>`.
            let leaf = unsafe { &*leaf_ptr };
            let leaf_end = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(end);
            while p < leaf_end {
                let w = (p & (L2_LEN - 1)) >> 6;
                let lo = p & 63;
                let hi = (lo + (leaf_end - p)).min(64);
                leaf.words[w].fetch_and(!word_mask(lo, hi), Ordering::Release);
                p += hi - lo;
            }
        }
    }

    /// Returns true iff every bit in `[first, last)` is set (100% lock-free).
    pub(crate) fn all_set(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        if last > MAX_PAGE {
            return false;
        }
        let mut p = first;
        while p < last {
            let i0 = p >> L0_SHIFT;
            let l1_ptr = self.root[i0].load(Ordering::Acquire);
            if l1_ptr.is_null() {
                return false;
            }
            // SAFETY: valid leaked `Box<AtomicBitL1>`.
            let l1 = unsafe { &*l1_ptr };
            let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
            let leaf_ptr = l1.leaves[i1].load(Ordering::Acquire);
            if leaf_ptr.is_null() {
                return false;
            }
            // SAFETY: valid leaked `Box<AtomicBitLeaf>`.
            let leaf = unsafe { &*leaf_ptr };
            let leaf_end = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(last);
            while p < leaf_end {
                let w = (p & (L2_LEN - 1)) >> 6;
                let lo = p & 63;
                let hi = (lo + (leaf_end - p)).min(64);
                let mask = word_mask(lo, hi);
                if (leaf.words[w].load(Ordering::Acquire) & mask) != mask {
                    return false;
                }
                p += hi - lo;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// PageU64 (single-writer 64 KiB page -> u64 map for `watch::Journal::written`)
// ---------------------------------------------------------------------------

struct U64Leaf {
    present: [u64; L2_WORDS],
    values: [u64; L2_LEN],
}

type U64L1 = [Option<Box<U64Leaf>>; L1_LEN];
type U64L0 = [Option<Box<U64L1>>; L0_LEN];

pub(crate) struct PageU64 {
    root: Option<Box<U64L0>>,
    overflow: BTreeMap<usize, u64>,
}

impl PageU64 {
    pub(crate) const fn new() -> Self {
        Self {
            root: None,
            overflow: BTreeMap::new(),
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, page: usize, value: u64) {
        if page >= MAX_PAGE {
            self.overflow.insert(page, value);
            return;
        }
        let (i0, i1, w, b) = split(page);
        let root = self.root.get_or_insert_with(|| Box::new([const { None }; L0_LEN]));
        let l1 = root[i0].get_or_insert_with(|| Box::new([const { None }; L1_LEN]));
        let leaf = l1[i1].get_or_insert_with(|| {
            Box::new(U64Leaf {
                present: [0u64; L2_WORDS],
                values: [0u64; L2_LEN],
            })
        });
        leaf.present[w] |= 1u64 << b;
        leaf.values[page & (L2_LEN - 1)] = value;
    }

    /// Collects all `(page, value)` pairs in `[first, last)` in ascending page order.
    pub(crate) fn collect_range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        self.for_each_in_range(first, last, |p, v| out.push((p, v)));
        out
    }

    /// Calls `f(page, value)` for every stored entry in `[first, last)` in ascending order.
    pub(crate) fn for_each_in_range(&self, first: usize, last: usize, mut f: impl FnMut(usize, u64)) {
        if first >= last {
            return;
        }
        let mut p = first;
        let fast_end = last.min(MAX_PAGE);
        if let Some(root) = self.root.as_deref() {
            while p < fast_end {
                let i0 = p >> L0_SHIFT;
                let Some(l1) = root[i0].as_deref() else {
                    p = ((i0 + 1) << L0_SHIFT).min(fast_end);
                    continue;
                };
                let i1 = (p >> L1_SHIFT) & (L1_LEN - 1);
                let Some(leaf) = l1[i1].as_deref() else {
                    p = (((p >> L1_SHIFT) + 1) << L1_SHIFT).min(fast_end);
                    continue;
                };
                let leaf_base = (p >> L1_SHIFT) << L1_SHIFT;
                let leaf_end = (leaf_base + L2_LEN).min(fast_end);
                while p < leaf_end {
                    let w = (p & (L2_LEN - 1)) >> 6;
                    let lo = p & 63;
                    let hi = (lo + (leaf_end - p)).min(64);
                    let mut bits = leaf.present[w] & word_mask(lo, hi);
                    let word_off = w << 6;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let idx = word_off + bit;
                        f(leaf_base + idx, leaf.values[idx]);
                        bits &= bits - 1;
                    }
                    p += hi - lo;
                }
            }
        } else {
            p = fast_end;
        }
        if p < last && !self.overflow.is_empty() {
            for (&page, &val) in self.overflow.range(p..last) {
                f(page, val);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::sync::Mutex;
    use std::time::Instant;

    fn ref_first_missing(set: &BTreeSet<usize>, first: usize, last: usize) -> usize {
        let mut expected = first;
        for &b in set.range(first..last) {
            if b != expected {
                return expected;
            }
            expected += 1;
        }
        expected
    }

    fn ref_missing_runs(set: &BTreeSet<usize>, first: usize, last: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut expected = first;
        for &b in set.range(first..last) {
            if b > expected {
                runs.push((expected, b));
            }
            expected = b + 1;
        }
        if expected < last {
            runs.push((expected, last));
        }
        runs
    }

    #[test]
    fn page_bits_matches_btreeset_across_47bit_and_overflow() {
        let mut pb = PageBits::new();
        let mut ref_set = BTreeSet::new();

        // Test low pages, 47-bit pages (0x7400_0000_0000 >> 16), leaf boundaries (2048), and overflow
        let bases = [0usize, 2040, 100_000, 0x7400_0000_0000 >> 16, MAX_PAGE - 8];
        for base in bases {
            pb.insert_range(base + 2, base + 135);
            ref_set.extend(base + 2..base + 135);

            pb.remove_range(base + 60, base + 70);
            for x in base + 60..base + 70 {
                ref_set.remove(&x);
            }

            assert!(pb.remove(base + 2));
            assert!(!pb.remove(base + 2));
            ref_set.remove(&(base + 2));

            assert!(pb.insert(base + 64));
            assert!(!pb.insert(base + 64));
            ref_set.insert(base + 64);

            for &(lo, hi) in &[
                (base, base + 150),
                (base + 3, base + 60),
                (base + 59, base + 72),
                (base + 70, base + 135),
                (base + 64, base + 65),
            ] {
                assert_eq!(pb.first_missing(lo, hi), ref_first_missing(&ref_set, lo, hi));
                assert_eq!(pb.missing_runs(lo, hi), ref_missing_runs(&ref_set, lo, hi));
                let mut got = Vec::new();
                pb.for_each_in_range(lo, hi, |p| got.push(p));
                let want: Vec<usize> = ref_set.range(lo..hi).copied().collect();
                assert_eq!(got, want);
            }
        }
        assert_eq!(pb.is_empty(), ref_set.is_empty());
    }

    #[test]
    fn atomic_page_bits_set_clear_and_all_set() {
        let bits = AtomicPageBits::new();
        let base = 0x7400_0000_0000usize >> 16;
        assert!(!bits.all_set(base, base + 10));
        bits.set_range(base, base + 2100);
        assert!(bits.all_set(base, base + 2100));
        assert!(bits.all_set(base + 63, base + 2049));
        assert!(!bits.all_set(base - 1, base + 10));
        assert!(!bits.all_set(base, base + 2101));
        bits.clear_range(base + 1000, base + 1001);
        assert!(!bits.all_set(base, base + 2100));
        assert!(bits.all_set(base, base + 1000));
        assert!(bits.all_set(base + 1001, base + 2100));
    }

    #[test]
    fn page_u64_matches_btreemap() {
        let mut pt = PageU64::new();
        let mut bm = BTreeMap::new();
        let base = 0x7400_0000_0000usize >> 16;
        for i in [0usize, 1, 63, 64, 2047, 2048, 4099] {
            pt.insert(base + i, (i as u64) * 7 + 1);
            bm.insert(base + i, (i as u64) * 7 + 1);
        }
        pt.insert(MAX_PAGE + 5, 999);
        bm.insert(MAX_PAGE + 5, 999);

        assert_eq!(
            pt.collect_range(base, base + 5000),
            bm.range(base..base + 5000).map(|(&k, &v)| (k, v)).collect::<Vec<_>>()
        );
        assert_eq!(
            pt.collect_range(base + 64, base + 2049),
            bm.range(base + 64..base + 2049).map(|(&k, &v)| (k, v)).collect::<Vec<_>>()
        );
        assert_eq!(
            pt.collect_range(MAX_PAGE, MAX_PAGE + 10),
            bm.range(MAX_PAGE..MAX_PAGE + 10).map(|(&k, &v)| (k, v)).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore]
    fn benchmark_pagetable_vs_btrees() {
        let base = 0x1000_0000_0000usize >> 16;

        // 1. watch::Guards::missing_runs (150,000 blocks/frame, mostly clean)
        {
            const BLOCKS: usize = 150_000;
            const FRAMES: usize = 200;
            let mut bset = BTreeSet::new();
            let mut pbits = PageBits::new();
            bset.extend(base..base + BLOCKS);
            pbits.insert_range(base, base + BLOCKS);
            // Make 0.2% dirty (300 blocks)
            for i in (0..BLOCKS).step_by(500) {
                bset.remove(&(base + i));
                pbits.remove(base + i);
            }
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..FRAMES {
                acc += ref_missing_runs(&bset, base, base + BLOCKS).len();
            }
            let dt_bt = t0.elapsed();
            black_box(acc);

            let t0 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..FRAMES {
                acc2 += pbits.missing_runs(base, base + BLOCKS).len();
            }
            let dt_pt = t0.elapsed();
            assert_eq!(acc, acc2);
            println!(
                "\n=== 1. Guards::missing_runs (150k blocks x {FRAMES} frames, 99.8% clean) ===\n  BTreeSet : {:7.2} ms ({:.2} us/frame)\n  PageBits : {:7.2} ms ({:.2} us/frame)  [{:.1}x]",
                dt_bt.as_secs_f64() * 1000.0,
                dt_bt.as_secs_f64() * 1e6 / FRAMES as f64,
                dt_pt.as_secs_f64() * 1000.0,
                dt_pt.as_secs_f64() * 1e6 / FRAMES as f64,
                dt_bt.as_secs_f64() / dt_pt.as_secs_f64()
            );
        }

        // 2. titleviews::shown (20,000 queries/frame x 4 threads = 80k queries/iter x 10 iters)
        {
            const VIEWS: usize = 28_000;
            const VIEW_BLOCKS: usize = 16;
            const QUERIES: usize = 200_000;
            let mut bm: BTreeMap<usize, usize> = BTreeMap::new();
            let apb = AtomicPageBits::new();
            let mut addrs = Vec::with_capacity(VIEWS);
            for i in 0..VIEWS {
                let first = base + i * (VIEW_BLOCKS + 1);
                bm.insert(first << 16, VIEW_BLOCKS << 16);
                apb.set_range(first, first + VIEW_BLOCKS);
                addrs.push(first << 16);
            }
            let bm_lock = Mutex::new(bm);

            let t0 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4usize {
                    let bm_lock = &bm_lock;
                    let addrs = &addrs;
                    s.spawn(move || {
                        let mut hits = 0usize;
                        for q in 0..QUERIES {
                            let at = addrs[(q * 31 + tid * 97) % VIEWS];
                            let len = 64 << 10;
                            let end = at + len;
                            let v = bm_lock.lock().unwrap();
                            let ok = v
                                .range(..=at)
                                .next_back()
                                .is_some_and(|(&b, &bytes)| b + bytes >= end);
                            hits += usize::from(ok);
                        }
                        black_box(hits);
                    });
                }
            });
            let dt_bt = t0.elapsed();

            let t0 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4usize {
                    let apb = &apb;
                    let addrs = &addrs;
                    s.spawn(move || {
                        let mut hits = 0usize;
                        for q in 0..QUERIES {
                            let at = addrs[(q * 31 + tid * 97) % VIEWS];
                            let first = at >> 16;
                            let last = (at + (64 << 10)).div_ceil(64 << 10);
                            hits += usize::from(apb.all_set(first, last));
                        }
                        black_box(hits);
                    });
                }
            });
            let dt_pt = t0.elapsed();
            println!(
                "\n=== 2. titleviews::shown (4 threads x 200k queries over 28k views) ===\n  Mutex<BTreeMap> : {:7.2} ms ({:.1} ns/query)\n  AtomicPageBits  : {:7.2} ms ({:.1} ns/query)  [{:.1}x]",
                dt_bt.as_secs_f64() * 1000.0,
                dt_bt.as_nanos() as f64 / (4 * QUERIES) as f64,
                dt_pt.as_secs_f64() * 1000.0,
                dt_pt.as_nanos() as f64 / (4 * QUERIES) as f64,
                dt_bt.as_secs_f64() / dt_pt.as_secs_f64()
            );
        }

        // 3. watch::Journal::written (65,536 written pages, 50,000 range scans of 32 pages + inserts)
        {
            const WRITTEN: usize = 65_536;
            const SCANS: usize = 50_000;
            let mut bm = BTreeMap::new();
            let mut pt = PageU64::new();
            for i in (0..WRITTEN).step_by(4) {
                bm.insert(base + i, (i as u64) + 1);
                pt.insert(base + i, (i as u64) + 1);
            }

            let t0 = Instant::now();
            let mut sum = 0u64;
            for s in 0..SCANS {
                let lo = base + ((s * 97) % (WRITTEN - 64));
                for (&p, &w) in bm.range(lo..lo + 32) {
                    sum = sum.wrapping_add(p as u64 ^ w);
                }
            }
            let dt_bt = t0.elapsed();

            let t0 = Instant::now();
            let mut sum2 = 0u64;
            for s in 0..SCANS {
                let lo = base + ((s * 97) % (WRITTEN - 64));
                pt.for_each_in_range(lo, lo + 32, |p, w| {
                    sum2 = sum2.wrapping_add(p as u64 ^ w);
                });
            }
            let dt_pt = t0.elapsed();
            assert_eq!(sum, sum2);
            println!(
                "\n=== 3. Journal::written range scan (50k x 32-page scans over 64k pages) ===\n  BTreeMap : {:7.2} ms ({:.1} ns/scan)\n  PageU64  : {:7.2} ms ({:.1} ns/scan)  [{:.1}x]",
                dt_bt.as_secs_f64() * 1000.0,
                dt_bt.as_nanos() as f64 / SCANS as f64,
                dt_pt.as_secs_f64() * 1000.0,
                dt_pt.as_nanos() as f64 / SCANS as f64,
                dt_bt.as_secs_f64() / dt_pt.as_secs_f64()
            );
        }

        // 4. watch::unguarded (1,000 x 16-block range clears)
        {
            const BLOCKS: usize = 65_536;
            const REMAPS: usize = 5_000;
            let mut bset: BTreeSet<usize> = (base..base + BLOCKS).collect();
            let t0 = Instant::now();
            for r in 0..REMAPS {
                let lo = base + ((r * 13) % (BLOCKS - 16));
                let gone: Vec<usize> = bset.range(lo..lo + 16).copied().collect();
                for b in gone {
                    bset.remove(&b);
                }
                bset.extend(lo..lo + 16);
            }
            let dt_bt = t0.elapsed();

            let mut pbits = PageBits::new();
            pbits.insert_range(base, base + BLOCKS);
            let t0 = Instant::now();
            for r in 0..REMAPS {
                let lo = base + ((r * 13) % (BLOCKS - 16));
                pbits.remove_range(lo, lo + 16);
                pbits.insert_range(lo, lo + 16);
            }
            let dt_pt = t0.elapsed();
            println!(
                "\n=== 4. Guards::unguarded + re-insert (5k x 16-block remaps) ===\n  BTreeSet : {:7.2} ms ({:.1} ns/remap)\n  PageBits : {:7.2} ms ({:.1} ns/remap)  [{:.1}x]",
                dt_bt.as_secs_f64() * 1000.0,
                dt_bt.as_nanos() as f64 / REMAPS as f64,
                dt_pt.as_secs_f64() * 1000.0,
                dt_pt.as_nanos() as f64 / REMAPS as f64,
                dt_bt.as_secs_f64() / dt_pt.as_secs_f64()
            );
        }
    }
}
