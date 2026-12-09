//! Small device-local overwrite-before-read buffers placed together in 4 MiB
//! heaps (`LARP_CARD_POOL`, on by default; `0` disables).
//!
//! Every committed resource in device-local memory costs 256 KiB of VRAM on
//! AMD (and a kernel paging call on all GPUs) even for a 256-byte indirect
//! budget or a few-dozen-byte piece-hash buffer. Packing buffers <= 256 KiB
//! that are always written before read into 4 MiB heaps (64 KiB slots) with
//! refcount-gated reclamation avoids both VRAM bloat and kernel alloc churn.
//!
//! Buffers that rely on OS zero-initialization (title buffer copies that may
//! be read unwritten) do NOT use this pool.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// Bytes of one heap.
const BLOCK: u64 = 4 << 20;
/// Bytes of one slot: a buffer's placement alignment.
const SLOT: u64 = 64 << 10;
/// Slots in a block: one bit each in [`Block::used`].
const SLOTS: u32 = (BLOCK / SLOT) as u32;
/// Largest buffer placed here (four slots = 256 KiB).
pub(crate) const MOST: u64 = 256 << 10;
/// Free slots are reclaimed at most this often unless room is needed.
const RECLAIM_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

struct Block {
    heap: ID3D12Heap,
    used: u64,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Block {}

#[derive(Default)]
struct Pool {
    blocks: Vec<Block>,
    /// Each buffer placed (by raw pointer), the pool's own reference to it,
    /// its block, first slot and slot count.
    live: HashMap<usize, (ID3D12Resource, usize, u32, u32)>,
    reclaimed: Option<std::time::Instant>,
}
// SAFETY: D3D12 resources and heaps are free-threaded.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Whether small overwrite-before-read device-local buffers use the pool
/// (`LARP_CARD_POOL=0` disables).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_CARD_POOL").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// The bits of `n` slots from `first`.
fn mask(first: u32, n: u32) -> u64 {
    (if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }) << first
}

impl Pool {
    /// Reclaims slots whose buffer only the pool still references.
    fn reclaim(&mut self) {
        self.reclaimed = Some(std::time::Instant::now());
        let blocks = &mut self.blocks;
        self.live.retain(|_, (buffer, block, first, n)| {
            if crate::host::references(buffer) <= 1 {
                blocks[*block].used &= !mask(*first, *n);
                false
            } else {
                true
            }
        });
    }

    /// Fullest fitting block so sparse blocks drain and can be freed.
    fn room(&self, n: u32) -> Option<(usize, u32)> {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(b, block)| {
                let first = (0..=SLOTS - n).find(|&first| block.used & mask(first, n) == 0)?;
                Some((block.used.count_ones(), b, first))
            })
            .max_by_key(|&(used, _, _)| used)
            .map(|(_, b, first)| (b, first))
    }

    /// Drops empty blocks beyond `keep_empty` and remaps `live` block indices.
    fn trim_empty(&mut self, keep_empty: usize) -> Vec<ID3D12Heap> {
        self.reclaim();
        let mut kept_empty = 0usize;
        let mut remap = vec![usize::MAX; self.blocks.len()];
        let mut new_blocks = Vec::with_capacity(self.blocks.len());
        let mut dropped = Vec::new();
        for (old_idx, block) in self.blocks.drain(..).enumerate() {
            if block.used == 0 {
                if kept_empty < keep_empty {
                    kept_empty += 1;
                    remap[old_idx] = new_blocks.len();
                    new_blocks.push(block);
                } else {
                    dropped.push(block.heap);
                }
            } else {
                remap[old_idx] = new_blocks.len();
                new_blocks.push(block);
            }
        }
        self.blocks = new_blocks;
        if !dropped.is_empty() {
            for (_, block_idx, _, _) in self.live.values_mut() {
                *block_idx = remap[*block_idx];
            }
        }
        dropped
    }

    fn place(&mut self, device: &ID3D12Device, n: u32) -> Option<(usize, u32)> {
        if self.reclaimed.is_none_or(|t| t.elapsed() >= RECLAIM_EVERY) {
            self.reclaim();
        }
        if let Some(at) = self.room(n) {
            return Some(at);
        }
        self.reclaim();
        if let Some(at) = self.room(n) {
            return Some(at);
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation of a device-local heap.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            tracing::warn!(error = %e, "card_pool: no heap for small buffers; falling back to committed");
            return None;
        }
        let heap = heap?;
        crate::hostmem::heap_of_pieces(crate::hostmem::Place::Card, BLOCK);
        crate::host::name(&heap, || "small device-local buffer pool".into());
        self.blocks.push(Block { heap, used: 0 });
        if self.blocks.len() % 16 == 1 {
            let used: u64 = self
                .blocks
                .iter()
                .map(|b| u64::from(b.used.count_ones()) * SLOT)
                .sum();
            tracing::debug!(
                blocks = self.blocks.len(),
                mb = (self.blocks.len() as u64 * BLOCK) >> 20,
                used_mb = used >> 20,
                buffers = self.live.len(),
                "small device-local buffers: added pool heap (LARP_CARD_POOL)"
            );
        }
        Some((self.blocks.len() - 1, 0))
    }
}

/// Reclaims dropped buffers and retires empty 4 MiB heaps beyond `keep_empty`.
pub(crate) fn trim(keep_empty: usize) {
    let (dropped, remaining) = {
        let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return;
        };
        let dropped = pool.trim_empty(keep_empty);
        (dropped, pool.blocks.len())
    };
    if !dropped.is_empty() {
        let freed_mb = (dropped.len() as u64 * BLOCK) >> 20;
        tracing::debug!(
            freed_blocks = dropped.len(),
            freed_mb,
            remaining_blocks = remaining,
            remaining_mb = (remaining as u64 * BLOCK) >> 20,
            "small device-local buffers: empty heaps returned (LARP_CARD_POOL)"
        );
        for heap in dropped {
            crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Card, BLOCK);
            crate::host::retire(heap);
        }
    }
}

/// A device-local UAV buffer of `size` bytes placed in a shared 4 MiB heap,
/// starting in `D3D12_RESOURCE_STATE_COMMON` (contents undefined/recycled);
/// returns `None` if disabled, > `MOST`, or creation fails.
pub(crate) fn buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    if !on() || size == 0 || size > MOST {
        return None;
    }
    let n = size.div_ceil(SLOT) as u32;
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = guard.get_or_insert_with(Pool::default);
    let (block, first) = pool.place(device, n)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer at a 64 KiB multiple of a buffer heap, inside it, over
    // slots no live buffer has.
    let made = unsafe {
        device.CreatePlacedResource(
            &pool.blocks[block].heap,
            u64::from(first) * SLOT,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, size, "card_pool: CreatePlacedResource failed; falling back to committed");
        return None;
    }
    let buffer = buffer?;
    pool.blocks[block].used |= mask(first, n);
    pool.live
        .insert(buffer.as_raw() as usize, (buffer.clone(), block, first, n));
    Some(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_cover_the_slots_asked() {
        assert_eq!(mask(0, 1), 1);
        assert_eq!(mask(3, 2), 0b11000);
        assert_eq!(mask(0, 64), u64::MAX);
        assert_eq!(mask(60, 4), 0xf << 60);
    }

    #[test]
    fn room_finds_runs_of_free_slots() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut pool = Pool::default();
        assert_eq!(pool.room(1), None, "no blocks");
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        pool.blocks.push(Block {
            heap: heap.unwrap(),
            used: 0b1011,
        });
        assert_eq!(pool.room(1), Some((0, 2)));
        assert_eq!(pool.room(2), Some((0, 4)));
        pool.blocks[0].used = u64::MAX >> 1;
        assert_eq!(pool.room(1), Some((0, 63)));
        assert_eq!(pool.room(2), None);
    }

    #[test]
    fn a_slot_is_taken_again_only_when_nothing_holds_its_buffer() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let at = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
        let held = buffer(&host.device, 64 << 10).expect("placed");
        let place = at(&held);
        let others: Vec<_> = (0..200)
            .map(|_| buffer(&host.device, 256).expect("placed"))
            .collect();
        assert!(others.iter().all(|o| at(o) != place));
        drop(others);
        drop(held);
        let mut guard = POOL.lock().unwrap();
        guard.as_mut().unwrap().reclaim();
        let used_bytes: u64 = guard
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .map(|b| u64::from(b.used.count_ones()) * SLOT)
            .sum();
        drop(guard);
        assert!(used_bytes < 200 * SLOT);
    }
}
