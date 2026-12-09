//! Standing PC-memory slabs for small (< 1 MiB) mirrored title buffer copies
//! (`LARP_COPY_SLABS`, on by default) and single-maker deduplication
//! (`LARP_ONE_MAKER`, on by default) in `crate::shadow::lookup`.
//!
//! - **Standing slabs:** Pre-places and maps 64 KiB..960 KiB buffers in 4 MiB
//!   Write-Back L0 custom heaps on a background worker (`larp-copy-slabs`),
//!   avoiding 100-420 ms frame-thread kernel `CreateCommittedResource` stalls.
//!   Returned pieces wait until every external COM reference is gone and every
//!   in-flight GPU submission finishes (`crate::host::retire`), and are then
//!   zeroed before reuse so unwritten reads see zeros just like committed
//!   buffers.
//! - **One maker:** Prevents 2-8 recording threads from racing to allocate
//!   identical host copies for the same newly touched title buffer
//!   simultaneously, with a TLS re-entrancy guard and 200 ms timeout.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

const STEP: u64 = 64 << 10;
/// Size classes 1..=15 (64 KiB to 960 KiB), index = class - 1.
const CLASSES: usize = 15;
/// Target bytes per standing PC slab heap.
const HEAP_TARGET: u64 = 4 << 20;

fn class_of(size: u64) -> Option<usize> {
    if size == 0 || !size.is_multiple_of(STEP) {
        return None;
    }
    let c = (size / STEP) as usize;
    (1..=CLASSES).contains(&c).then_some(c - 1)
}

fn class_bytes(i: usize) -> u64 {
    (i as u64 + 1) * STEP
}

fn pieces_per_heap(i: usize) -> u64 {
    (HEAP_TARGET / class_bytes(i)).max(4)
}

// ------------------------------------------------------------ switches

/// `LARP_COPY_SLABS` (on by default; `0`/`off`/`false`/`no` disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_COPY_SLABS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            bound_mb = bound() >> 20,
            "copy slabs: standing PC heaps for small (<1 MiB) mirrored buffer copies (LARP_COPY_SLABS)"
        );
        on
    })
}

fn bound() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("LARP_COPY_SLABS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            .clamp(16, 4096)
            << 20
    })
}

/// `LARP_ONE_MAKER` (on by default; `0`/`off`/`false`/`no` disables).
pub(crate) fn one_maker_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ONE_MAKER").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "one maker: deduplicate concurrent host copy creation in shadow::lookup (LARP_ONE_MAKER)"
        );
        on
    })
}

// ------------------------------------------------------------ standing PC slabs

struct Piece {
    resource: ID3D12Resource,
    data: *mut u8,
}
// SAFETY: D3D12 resources are free-threaded; `data` is a persistent CPU mapping
// of `resource` that remains valid for its lifetime.
unsafe impl Send for Piece {}

struct Class {
    free: Vec<Piece>,
    dirty: Vec<Piece>,
    parked: Vec<Piece>,
}

struct Slabs {
    classes: Vec<Mutex<Class>>,
    bytes: AtomicU64,
    heaps: Mutex<Vec<ID3D12Heap>>,
    wake: Condvar,
    wake_lock: Mutex<bool>,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Slabs {}
// SAFETY: as above.
unsafe impl Sync for Slabs {}

fn slabs() -> Option<&'static Slabs> {
    if !on() {
        return None;
    }
    static S: OnceLock<Option<Slabs>> = OnceLock::new();
    S.get_or_init(|| {
        // Require a live D3D12 host before spawning the background worker.
        let _host = crate::host::host()?;
        let s = Slabs {
            classes: (0..CLASSES)
                .map(|_| Mutex::new(Class { free: Vec::new(), dirty: Vec::new(), parked: Vec::new() }))
                .collect(),
            bytes: AtomicU64::new(0),
            heaps: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            wake_lock: Mutex::new(false),
        };
        let spawned = std::thread::Builder::new().name("larp-copy-slabs".into()).spawn(worker);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "LARP_COPY_SLABS: failed to spawn worker; staying off");
            return None;
        }
        Some(s)
    })
    .as_ref()
}

fn nudge(s: &Slabs) {
    *s.wake_lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    s.wake.notify_one();
}

fn make_heap(s: &Slabs, i: usize) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let piece = class_bytes(i);
    let n = pieces_per_heap(i);
    let size = piece * n;
    if s.bytes.load(Relaxed) + size > bound() {
        return false;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), size, "LARP_COPY_SLABS: standing heap creation failed (said once)");
        });
        return false;
    };
    crate::host::name(&heap, || format!("copy slabs, class {} KiB", piece >> 10));
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    let mut pieces = Vec::with_capacity(n as usize);
    for k in 0..n {
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: piece,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: placed in a disjoint 64 KiB-aligned slice of our standing heap.
        let placed = unsafe {
            host.device
                .CreatePlacedResource(&heap, k * piece, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
        };
        let Some(r) = placed.ok().and(r) else { break };
        let mut data = std::ptr::null_mut();
        // SAFETY: live write-back buffer mapped persistently for the run.
        if unsafe { r.Map(0, None, Some(&mut data)) }.is_err() {
            break;
        }
        pieces.push(Piece { resource: r, data: data.cast() });
    }
    if pieces.is_empty() {
        return false;
    }
    s.heaps.lock().unwrap_or_else(|e| e.into_inner()).push(heap);
    s.bytes.fetch_add(size, Relaxed);
    s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).free.extend(pieces);
    true
}

fn zero(p: &Piece, bytes: u64) {
    // SAFETY: `p.data` is valid for `bytes` and no copy or GPU submission holds `p`.
    unsafe { std::ptr::write_bytes(p.data, 0, bytes as usize) };
}

fn worker() {
    // Below frame threads.
    // SAFETY: plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let s = loop {
        if let Some(s) = slabs() {
            break s;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    for i in 0..CLASSES {
        make_heap(s, i);
    }
    tracing::debug!(
        mb = s.bytes.load(Relaxed) >> 20,
        heaps = s.heaps.lock().unwrap_or_else(|e| e.into_inner()).len(),
        "LARP_COPY_SLABS: initial standing PC heaps ready"
    );
    loop {
        {
            let mut woken = s.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            if !*woken {
                woken = s
                    .wake
                    .wait_timeout(woken, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            *woken = false;
        }
        for i in 0..CLASSES {
            let dirty = std::mem::take(&mut s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).dirty);
            if !dirty.is_empty() {
                for p in &dirty {
                    zero(p, class_bytes(i));
                }
                s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).free.extend(dirty);
            }
            let free_again: Vec<Piece> = {
                let mut c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
                let (go, stay): (Vec<Piece>, Vec<Piece>) = std::mem::take(&mut c.parked)
                    .into_iter()
                    .partition(|p| crate::host::references(&p.resource) == 1);
                c.parked = stay;
                go
            };
            for p in free_again {
                crate::host::retire(Back { piece: Some(p), class: i });
            }
            let stock = {
                let c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
                (c.free.len() + c.dirty.len()) as u64
            };
            if stock < pieces_per_heap(i) / 4 + 1 {
                make_heap(s, i);
            }
        }
    }
}

struct Back {
    piece: Option<Piece>,
    class: usize,
}

impl Drop for Back {
    fn drop(&mut self) {
        let Some(p) = self.piece.take() else { return };
        let Some(s) = slabs() else { return };
        let mut c = s.classes[self.class].lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::references(&p.resource) != 1 {
            c.parked.push(p);
            return;
        }
        c.dirty.push(p);
    }
}

/// A standing slab piece owned by a `Shadow` copy.
pub(crate) struct Slab {
    piece: Option<Piece>,
    class: usize,
}

impl Slab {
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.piece.as_ref().expect("slab holds piece until give_back").resource
    }

    pub(crate) fn data(&self) -> *mut u8 {
        self.piece.as_ref().map_or(std::ptr::null_mut(), |p| p.data)
    }
}

/// Starts the standing slab worker proactively before gameplay begins.
pub(crate) fn warm() {
    let _ = slabs();
}

/// Hands out a zeroed, mapped PC slab of `size` bytes (a 64 KiB multiple under
/// 1 MiB) if one is available; `None` falls back to `Host::shared_buffer`.
pub(crate) fn take(size: u64) -> Option<Slab> {
    let i = class_of(size)?;
    let s = slabs()?;
    let bytes = class_bytes(i);
    let piece = loop {
        let (p, here) = {
            let mut c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
            match c.free.pop() {
                Some(p) => (Some(p), false),
                None => (c.dirty.pop(), true),
            }
        };
        let Some(p) = p else { break None };
        if here {
            zero(&p, bytes);
        }
        if crate::host::references(&p.resource) != 1 {
            tracing::error!("LARP_COPY_SLABS: piece still referenced at hand-out; retiring from stock");
            std::mem::forget(p);
            continue;
        }
        break Some(p);
    };
    let Some(piece) = piece else {
        nudge(s);
        return None;
    };
    if s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).free.len() as u64 <= pieces_per_heap(i) / 4 {
        nudge(s);
    }
    Some(Slab { piece: Some(piece), class: i })
}

/// Parks a dropped `Shadow`'s slab piece so the worker retires, zeroes, and
/// recycles it once all COM references and in-flight GPU submissions finish.
pub(crate) fn give_back(mut slab: Slab) {
    let Some(piece) = slab.piece.take() else { return };
    let Some(s) = slabs() else { return };
    s.classes[slab.class].lock().unwrap_or_else(|e| e.into_inner()).parked.push(piece);
    nudge(s);
}

// ------------------------------------------------------------ one maker

type MakeKey = (u64, u64, usize, bool);

struct Making {
    keys: Mutex<HashMap<MakeKey, u32>>,
    done: Condvar,
}

fn making() -> &'static Making {
    static M: OnceLock<Making> = OnceLock::new();
    M.get_or_init(|| Making { keys: Mutex::new(HashMap::new()), done: Condvar::new() })
}

thread_local! {
    /// Keys this thread is already making (prevents nested self-deadlock).
    static MINE: RefCell<Vec<MakeKey>> = const { RefCell::new(Vec::new()) };
}

pub(crate) struct MakerGuard {
    key: MakeKey,
}

impl Drop for MakerGuard {
    fn drop(&mut self) {
        let m = making();
        {
            let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(n) = keys.get_mut(&self.key) {
                *n -= 1;
                if *n == 0 {
                    keys.remove(&self.key);
                }
            }
        }
        MINE.with(|v| {
            let mut v = v.borrow_mut();
            if let Some(at) = v.iter().rposition(|k| *k == self.key) {
                v.remove(at);
            }
        });
        m.done.notify_all();
    }
}

pub(crate) enum Turn {
    Make(Option<MakerGuard>),
    Waited,
}

/// Deduplicates concurrent `shadow::lookup` copy creation for `(start, end, object, in_class)`.
pub(crate) fn turn(start: u64, end: u64, object: usize, in_class: bool) -> Turn {
    if !one_maker_on() {
        return Turn::Make(None);
    }
    let key = (start, end, object, in_class);
    if MINE.with(|v| v.borrow().contains(&key)) {
        return Turn::Make(None);
    }
    let m = making();
    let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
    if keys.contains_key(&key) {
        let began = Instant::now();
        let most = Duration::from_millis(200);
        while keys.contains_key(&key) {
            let left = most.saturating_sub(began.elapsed());
            if left.is_zero() {
                break;
            }
            keys = m.done.wait_timeout(keys, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        if !keys.contains_key(&key) {
            return Turn::Waited;
        }
    }
    *keys.entry(key).or_insert(0) += 1;
    drop(keys);
    MINE.with(|v| v.borrow_mut().push(key));
    Turn::Make(Some(MakerGuard { key }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_cover_64k_to_960k_only() {
        assert_eq!(class_of(0), None);
        assert_eq!(class_of(4096), None);
        assert_eq!(class_of(64 << 10), Some(0));
        assert_eq!(class_of(960 << 10), Some(14));
        assert_eq!(class_of(1 << 20), None);
        assert_eq!(class_bytes(0), 64 << 10);
        assert_eq!(class_bytes(14), 960 << 10);
        assert!(pieces_per_heap(0) >= 64);
        assert!(pieces_per_heap(14) >= 4);
    }

    #[test]
    fn one_maker_deduplicates_and_avoids_self_deadlock() {
        let Turn::Make(guard) = turn(0x1000, 0x2000, 0, false) else {
            panic!("first caller should make");
        };
        assert!(guard.is_some());
        // Nested call on the same thread proceeds immediately without deadlocking.
        let Turn::Make(nested) = turn(0x1000, 0x2000, 0, false) else {
            panic!("nested same-thread call must not wait");
        };
        assert!(nested.is_none());
        // Another thread waits until `guard` drops, then gets `Turn::Waited`.
        let handle = std::thread::spawn(|| matches!(turn(0x1000, 0x2000, 0, false), Turn::Waited));
        std::thread::sleep(Duration::from_millis(15));
        drop(guard);
        assert!(handle.join().unwrap(), "second thread should observe Turn::Waited");
    }
}
