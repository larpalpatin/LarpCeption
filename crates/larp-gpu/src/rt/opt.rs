//! Ray-tracing CPU and VRAM optimizations (on by default; each individually
//! disableable via `LARP_OPT_RT_*=0`):
//!
//! - `LARP_OPT_RT_PREBUILD_MEMO`: caches `GetRaytracingAccelerationStructurePrebuildInfo`
//!   by input geometry shape (capped at 32,768 entries; retires cleanly if exceeded).
//! - `LARP_OPT_RT_KEPT_PLACE`: reuses a standing acceleration structure's buffer/span
//!   when rebuilding or updating at the same address and size, avoiding the title's
//!   arena lock and duplicate span reservation.
//! - `LARP_OPT_RT_LIVE_LEAN`: builds `rt::Live` in one pass, deduplicating host
//!   buffers before cloning COM pointers (eliminating redundant `AddRef`/`Release` ops).
//! - `LARP_OPT_RT_NO_POSITIONS`: when `LARP_SHADER_REPLACE=0` (and no shader binds
//!   the positions pool), skips copying BLAS triangle positions into the pool.
//! - `LARP_OPT_RT_ONE_READ`: reads the 24-byte RT header and 56-byte geometry desc
//!   from title memory in a single contiguous read instead of per-field reads.
//! - `LARP_OPT_RT_SAID_LOCAL`: per-thread cache ahead of `walks_bound` / `walks_unbuilt`
//!   so repeated binds skip even the shared `RwLock`.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

struct Switches {
    memo: bool,
    kept: bool,
    lean: bool,
    no_positions: bool,
    one_read: bool,
    said_local: bool,
    replace_off: bool,
}

static SWITCHES: OnceLock<Switches> = OnceLock::new();

fn enabled(name: &str) -> bool {
    !std::env::var(name)
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn switches() -> &'static Switches {
    SWITCHES.get_or_init(|| {
        let s = Switches {
            memo: enabled("LARP_OPT_RT_PREBUILD_MEMO"),
            kept: enabled("LARP_OPT_RT_KEPT_PLACE"),
            lean: enabled("LARP_OPT_RT_LIVE_LEAN"),
            no_positions: enabled("LARP_OPT_RT_NO_POSITIONS"),
            one_read: enabled("LARP_OPT_RT_ONE_READ"),
            said_local: enabled("LARP_OPT_RT_SAID_LOCAL"),
            replace_off: crate::shader_replace::switched_off(),
        };
        tracing::info!(
            prebuild_memo = s.memo,
            kept_place = s.kept,
            live_lean = s.lean,
            no_positions = s.no_positions && s.replace_off,
            one_read = s.one_read,
            said_local = s.said_local,
            "ray tracing CPU optimizations (LARP_OPT_RT_*)"
        );
        s
    })
}

// ---- PREBUILD_MEMO ----

fn key_into(
    k: &mut Vec<u64>,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
) -> bool {
    k.clear();
    if inputs.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY {
        return false;
    }
    let present = |a: u64| u64::from(a != 0);
    let head = (u64::from(inputs.Type.0 as u32) << 32) | u64::from(inputs.Flags.0 as u32);
    if inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        // SAFETY: top-level inputs use `InstanceDescs`.
        let instances = unsafe { inputs.Anonymous.InstanceDescs };
        k.extend([head, (u64::from(inputs.NumDescs) << 1) | present(instances)]);
        return true;
    }
    if geometries.len() != inputs.NumDescs as usize {
        return false;
    }
    k.reserve(2 + 4 * geometries.len());
    k.push(head);
    k.push(u64::from(inputs.NumDescs) << 1);
    for g in geometries {
        if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            k.clear();
            return false;
        }
        // SAFETY: checked `Type == TRIANGLES`.
        let t = unsafe { g.Anonymous.Triangles };
        k.push(
            (u64::from(g.Flags.0 as u32) << 32)
                | (present(t.Transform3x4) << 2)
                | (present(t.IndexBuffer) << 1)
                | present(t.VertexBuffer.StartAddress),
        );
        k.push((u64::from(t.IndexFormat.0 as u32) << 32) | u64::from(t.VertexFormat.0 as u32));
        k.push((u64::from(t.IndexCount) << 32) | u64::from(t.VertexCount));
        k.push(t.VertexBuffer.StrideInBytes);
    }
    true
}

#[derive(Default)]
struct Words(u64);

impl Hasher for Words {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

struct Memo {
    answers: HashMap<Vec<u64>, [u64; 3], BuildHasherDefault<Words>>,
}

const MEMO_MOST: usize = 1 << 15;

impl Memo {
    fn get(&self, key: &[u64]) -> Option<[u64; 3]> {
        self.answers.get(key).copied()
    }

    fn put(&mut self, key: &[u64], answer: [u64; 3]) -> bool {
        if self.answers.len() >= MEMO_MOST {
            return false;
        }
        self.answers.insert(key.to_vec(), answer);
        true
    }
}

static MEMO: Mutex<Option<Memo>> = Mutex::new(None);
static MEMO_FULL: AtomicBool = AtomicBool::new(false);
static MEMO_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy)]
enum Pending {
    Nothing,
    Keep,
}

thread_local! {
    static KEY: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    static PENDING: std::cell::Cell<Pending> = const { std::cell::Cell::new(Pending::Nothing) };
}

fn info_words(info: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) -> [u64; 3] {
    [
        info.ResultDataMaxSizeInBytes,
        info.ScratchDataSizeInBytes,
        info.UpdateScratchDataSizeInBytes,
    ]
}

fn words_info(w: [u64; 3]) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        ResultDataMaxSizeInBytes: w[0],
        ScratchDataSizeInBytes: w[1],
        UpdateScratchDataSizeInBytes: w[2],
    }
}

pub(super) fn prebuild_known(
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    info: &mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) -> bool {
    if !switches().memo || MEMO_FULL.load(Ordering::Relaxed) {
        return false;
    }
    let (known, pending) = KEY.with(|k| {
        let mut k = k.borrow_mut();
        if !key_into(&mut k, inputs, geometries) {
            return (None, Pending::Nothing);
        }
        match MEMO.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&k)) {
            Some(known) => (Some(known), Pending::Nothing),
            None => (None, Pending::Keep),
        }
    });
    PENDING.with(|p| p.set(pending));
    let Some(known) = known else {
        return false;
    };
    MEMO_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    *info = words_info(known);
    true
}

pub(super) fn prebuild_asked(info: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) {
    if !switches().memo {
        return;
    }
    if !matches!(PENDING.with(|p| p.replace(Pending::Nothing)), Pending::Keep) {
        return;
    }
    let misses = MEMO_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
    let kept = KEY.with(|k| {
        let mut m = MEMO.lock().unwrap_or_else(|e| e.into_inner());
        if MEMO_FULL.load(Ordering::Relaxed) {
            return true;
        }
        let kept = m
            .get_or_insert_with(|| Memo { answers: HashMap::default() })
            .put(&k.borrow(), info_words(info));
        if !kept {
            MEMO_FULL.store(true, Ordering::Relaxed);
            *m = None;
        }
        kept
    });
    if !kept {
        tracing::warn!(
            shapes = MEMO_MOST,
            answered = MEMO_COUNTS[0].load(Ordering::Relaxed),
            asked = misses,
            "RT prebuild memo full; releasing memo and querying driver directly"
        );
    }
}

// ---- KEPT_PLACE ----

pub(super) fn kept_place(dest: u64, need: u64) -> Option<(ID3D12Resource, Option<Arc<super::Span>>)> {
    if !switches().kept {
        return None;
    }
    super::map_read()
        .as_ref()
        .and_then(|m| m.get(&dest))
        .filter(|r| r.lease.is_none() && r.size == need)
        .map(|r| (r.resource.clone(), r.span.clone()))
}

// ---- LIVE_LEAN ----

pub(super) fn live_lean() -> Option<Arc<super::Live>> {
    if !switches().lean {
        return None;
    }
    let mut kept = super::LIVE.write().unwrap_or_else(|e| e.into_inner());
    let m = super::map_read();
    let at = super::BOTTOMS.load(Ordering::Acquire);
    if let Some((made_at, live)) = kept.as_ref()
        && *made_at == at
    {
        return Some(live.clone());
    }
    let n = kept.as_ref().map_or(0, |k| k.1.entries as usize + 64);
    let mut table = Vec::with_capacity(2 * n);
    let mut offsets = Vec::with_capacity(n);
    let mut ranges = Vec::with_capacity(n);
    let mut leases = Vec::new();
    let mut spans = Vec::with_capacity(n);
    let mut buffers: Vec<ID3D12Resource> = Vec::new();
    let mut seen = HashSet::new();
    let mut last = 0usize;
    for (&name, r) in m.iter().flat_map(|m| m.iter()).filter(|(_, r)| !r.top) {
        table.push(name);
        table.push(r.gpu);
        offsets.push(r.range.as_ref().map_or(super::NONE, |x| x.at as u32));
        if let Some(x) = &r.range {
            ranges.push(x.arc());
        }
        if let Some(x) = &r.lease {
            leases.push(x.clone());
        }
        if let Some(x) = &r.span {
            spans.push(x.clone());
        }
        let raw = r.resource.as_raw() as usize;
        if raw != last && seen.insert(raw) {
            buffers.push(r.resource.clone());
        }
        last = raw;
    }
    drop(m);
    buffers.sort_unstable_by_key(|r| r.as_raw() as usize);
    let entries = (table.len() / 2) as u32;
    let upload = super::upload_live(&table, &offsets);
    let live = Arc::new(super::Live {
        table,
        offsets,
        entries,
        upload,
        holds: Arc::new(super::Holds { buffers, leases, spans, chunk_holds: Vec::new() }),
        ranges: Arc::new(super::LiveRanges::Flat(ranges)),
    });
    super::TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    drop(old);
    Some(live)
}

// ---- NO_POSITIONS ----

static POOL_WANTED: AtomicBool = AtomicBool::new(false);

pub(super) fn copied_triangles(triangles: u64) -> u64 {
    let s = switches();
    if s.no_positions && s.replace_off && !POOL_WANTED.load(Ordering::Relaxed) {
        0
    } else {
        triangles
    }
}

pub(super) fn pool_asked() {
    let s = switches();
    if !(s.no_positions && s.replace_off) || POOL_WANTED.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::warn!("RT positions pool requested while LARP_SHADER_REPLACE=0; re-enabling BLAS position copies");
}

// ---- ONE_READ ----

const WINDOW_MOST: usize = 64;

#[derive(Clone, Copy)]
struct Window {
    at: u64,
    len: usize,
    bytes: [u8; WINDOW_MOST],
}

thread_local! {
    static WINDOW: std::cell::Cell<Option<Window>> = const { std::cell::Cell::new(None) };
}

pub(super) struct Opened {
    restore: Option<Option<Window>>,
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(before) = self.restore {
            WINDOW.with(|w| w.set(before));
        }
    }
}

pub(super) fn window(at: u64, len: usize) -> Opened {
    if !switches().one_read || at < 0x1_0000 || len > WINDOW_MOST {
        return Opened { restore: None };
    }
    let before = WINDOW.with(|w| w.get());
    let mut bytes = [0u8; WINDOW_MOST];
    let ok = crate::safecopy::copy_known(at as *const u8, bytes.as_mut_ptr(), len)
        || crate::host::read_into(at as *const u8, &mut bytes[..len]);
    let now = ok.then_some(Window { at, len, bytes });
    WINDOW.with(|w| w.set(now));
    Opened { restore: Some(before) }
}

#[inline]
pub(super) fn windowed<T: Copy + Default>(at: u64) -> Option<T> {
    if !switches().one_read {
        return None;
    }
    let w = WINDOW.with(|w| w.get())?;
    from_window(&w, at)
}

fn from_window<T: Copy + Default>(w: &Window, at: u64) -> Option<T> {
    let off = usize::try_from(at.checked_sub(w.at)?).ok()?;
    let n = size_of::<T>();
    if off.checked_add(n)? > w.len {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is `Copy` plain data of `n` bytes, and `off + n <= w.len <= WINDOW_MOST`.
    unsafe { std::ptr::copy_nonoverlapping(w.bytes.as_ptr().add(off), (&raw mut v).cast::<u8>(), n) };
    Some(v)
}

// ---- SAID_LOCAL ----

pub(super) const SAID_BOUND: usize = 0;
pub(super) const SAID_UNBUILT: usize = 1;

thread_local! {
    static SAID_HERE: std::cell::RefCell<[HashSet<String>; 2]> =
        std::cell::RefCell::new([HashSet::new(), HashSet::new()]);
}

pub(super) fn said_here(which: usize, hash: &str) -> bool {
    if !switches().said_local {
        return false;
    }
    SAID_HERE.with(|s| {
        let mut sets = s.borrow_mut();
        let seen = &mut sets[which];
        if seen.contains(hash) {
            return true;
        }
        seen.insert(hash.to_owned());
        false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangles(vb: u64, ib: u64, tf: u64, vertices: u32, indices: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: tf,
                    IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
                    VertexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: indices,
                    VertexCount: vertices,
                    IndexBuffer: ib,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 },
                },
            },
        }
    }

    fn bottom(g: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: i32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
            NumDescs: g.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: g.as_ptr() },
        }
    }

    #[test]
    fn prebuild_memo_key_ignores_nonzero_addresses_and_respects_shape() {
        let mut ka = Vec::new();
        let mut kb = Vec::new();
        let mut kc = Vec::new();
        let a = [triangles(0x1000, 0x2000, 0, 30, 90)];
        let b = [triangles(0x9000_0000, 0x7000, 0, 30, 90)];
        let c = [triangles(0x1000, 0, 0, 30, 90)];
        assert!(key_into(&mut ka, &bottom(&a, 2), &a));
        assert!(key_into(&mut kb, &bottom(&b, 2), &b));
        assert!(key_into(&mut kc, &bottom(&c, 2), &c));
        assert_eq!(ka, kb);
        assert_ne!(ka, kc);
    }

    #[test]
    fn window_reads_exact_slices_and_rejects_out_of_bounds() {
        let mut bytes = [0u8; WINDOW_MOST];
        bytes[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        bytes[16..24].copy_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());
        let w = Window { at: 0x10_0000, len: 24, bytes };
        assert_eq!(from_window::<u32>(&w, 0x10_0000), Some(0x1234_5678));
        assert_eq!(from_window::<u64>(&w, 0x10_0010), Some(0xdead_beef_cafe_babe));
        assert_eq!(from_window::<u32>(&w, 0x10_0016), None);
        assert_eq!(from_window::<u32>(&w, 0x0f_fffc), None);
    }
}
