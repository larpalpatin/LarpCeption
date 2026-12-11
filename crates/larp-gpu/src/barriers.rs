//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_SPLIT: u32 = 0x8000_0000;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
const SYNC_CLEAR_UAV: u32 = 0x8000;
const SYNC_BUILD_RTAS: u32 = 0x0080_0000;
const SYNC_COPY_RTAS: u32 = 0x0100_0000;
const SYNC_SHADING_STAGES: u32 = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
const SYNC_SHADING: u32 = SYNC_SHADING_STAGES | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
const SYNC_HAS_COMPUTE: u32 = SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_ALL;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_RTAS_READ: u32 = 0x4000;
const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_COMPUTE: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
pub(crate) const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<BufferRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever records
/// the barrier holds it), offset 0, and size `u64::MAX` (whole resource, as
/// D3D12 Enhanced Barriers requires for buffer barriers).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

impl Buffer {
    pub(crate) fn whole(sync: [u32; 2], access: [u32; 2], resource: &ID3D12Resource) -> Self {
        Self { sync, access, resource: resource.as_raw(), offset: 0, size: u64::MAX }
    }
}
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, ACCESS_NO_ACCESS, sync)
            } else {
                let sync = if sync == SYNC_SPLIT { SYNC_SPLIT } else { SYNC_ALL };
                (LAYOUT_COMMON, ACCESS_COMMON, sync)
            }
        }
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync == SYNC_NONE && access != ACCESS_NO_ACCESS {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// Whether `D3D12_BARRIER_SUBRESOURCE_RANGE` `sub` covers flattened
/// `subresource` on a texture of `shape = [mips, slices, planes]`.
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return false;
    };
    if subresource >= total {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let mip = subresource % mips;
    let slice = (subresource / mips) % slices;
    let plane = subresource / (mips * slices);
    mip >= sub[0]
        && mip < sub[0].saturating_add(sub[1])
        && slice >= sub[2]
        && slice < sub[2].saturating_add(sub[3])
        && plane >= sub[4]
        && plane < sub[4].saturating_add(sub[5])
}

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    let mut layout = initial;
    for (sub, stated) in entries {
        if subresource_in_range(shape, sub, subresource) {
            layout = stated;
        }
    }
    Some(layout)
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// Narrow `(sync, access)` pair matching what a texture in `layout` can hold,
/// avoiding full-pipe `SYNC_ALL / ACCESS_COMMON` flushes for specific layouts.
fn layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS => (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_COPY_SOURCE => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_COPY_DEST => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // (UNDEFINED holds no access, and is left and entered with no sync;
    // specific layouts use their exact stage/access instead of SYNC_ALL/COMMON.)
    let (sync, held) = layout_sync_access(layout);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// Like [`record_textures`], using an already-held `ID3D12GraphicsCommandList7`
/// to avoid a COM `QueryInterface` per call.
pub(crate) fn record_textures7(list7: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list7, &[], barriers);
    }
}

/// Records buffer and texture barriers together in a single `ID3D12GraphicsCommandList7::Barrier`
/// call (skipping when both slices are empty).
pub(crate) fn record_buffers_and_textures(
    list7: &ID3D12GraphicsCommandList7,
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if buffers.is_empty() && textures.is_empty() {
        return;
    }
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout and
    // `Texture` has `D3D12_TEXTURE_BARRIER`'s layout; resources live while held by caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.refused = 0;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

const BARRIER_FLAG_DISCARD: u32 = 1;

/// Queue-specific UAV / COMMON enhanced-barrier layout values that may touch a
/// depth texture's colour twin alongside generic `UNORDERED_ACCESS` / `COMMON`.
fn layout_touches_twin(layout: u32) -> bool {
    matches!(layout, LAYOUT_COMMON | LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26)
}

/// True when an enhanced texture barrier is a pure read-after-read no-op on the
/// same read-only layout without discard flags or a depth-twin transfer.
#[inline]
fn is_noop_rar_texture(before_layout: u32, after_layout: u32, flags: u32, has_transfer: bool) -> bool {
    flags == 0
        && !has_transfer
        && before_layout == after_layout
        && matches!(
            before_layout,
            LAYOUT_GENERIC_READ
                | LAYOUT_DIRECT_GENERIC_READ
                | LAYOUT_SHADER_RESOURCE
                | LAYOUT_DIRECT_SHADER_RESOURCE
                | LAYOUT_DEPTH_STENCIL_READ
                | LAYOUT_COPY_SOURCE
                | LAYOUT_DIRECT_COPY_SOURCE
                | LAYOUT_RESOLVE_SOURCE
                | LAYOUT_SHADING_RATE_SOURCE
        )
}

/// Whether `r`'s side `i` is a `LAYOUT_COMMON` transition with shader/all visibility
/// that could synchronize a depth texture's colour twin.
#[inline]
fn common_shading_side(layout: u32, access: u32, sync: u32) -> bool {
    layout == LAYOUT_COMMON
        && access == ACCESS_COMMON
        && (sync & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING) != 0)
}

/// Pure decision helper for a depth-twin texture barrier: returns
/// `(emit_global, twin_copy)` where `twin_copy` is `Some(true)` for `twin_in`
/// (`depth -> twin`), `Some(false)` for `twin_out` (`twin -> depth`), or `None`.
fn twin_barrier_actions(from: u32, to: u32, flags: u32) -> (bool, Option<bool>) {
    let emit_global = layout_touches_twin(from) || layout_touches_twin(to);
    let discarded = (flags & BARRIER_FLAG_DISCARD) != 0;
    let copy = if to == LAYOUT_UNORDERED_ACCESS
        && !discarded
        && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED)
    {
        Some(true)
    } else if from == LAYOUT_UNORDERED_ACCESS
        && !discarded
        && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED)
    {
        Some(false)
    } else {
        None
    };
    (emit_global, copy)
}

/// Tighter global-barrier check for a depth-twin texture barrier: avoids emitting
/// a global barrier on non-shader `LAYOUT_COMMON` transitions (such as
/// `COMMON / NO_ACCESS -> DEPTH_STENCIL_WRITE`) while keeping every UAV and
/// shader-visible `COMMON` synchronization covered.
fn twin_needs_global(r: &TextureRecord) -> bool {
    let uav_or_queue_twin = |l: u32| matches!(l, LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26);
    uav_or_queue_twin(r.layout[0])
        || uav_or_queue_twin(r.layout[1])
        || common_shading_side(r.layout[0], r.access[0], r.sync[0])
        || common_shading_side(r.layout[1], r.access[1], r.sync[1])
        || (r.access[0] | r.access[1]) & ACCESS_UNORDERED_ACCESS != 0
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Whether sync mask `sup` covers every stage in `sub`.
    #[inline]
    fn sync_covers(sup: u32, sub: u32) -> bool {
        if sup & SYNC_ALL != 0 {
            return true;
        }
        let expanded = if sup & SYNC_ALL_SHADING != 0 { sup | SYNC_SHADING_STAGES } else { sup };
        let sub_expanded = if sub & SYNC_ALL_SHADING != 0 { sub | SYNC_SHADING_STAGES } else { sub };
        sub_expanded & !expanded == 0
    }

    /// Whether access mask `sup` covers every cache access in `sub`,
    /// preserving `ACCESS_NO_ACCESS` (`0x8000_0000`) semantics.
    #[inline]
    fn access_covers(sup: u32, sub: u32) -> bool {
        sub == ACCESS_NO_ACCESS
            || sup == ACCESS_COMMON
            || (sup != ACCESS_NO_ACCESS && sub != ACCESS_COMMON && (sub & !sup) == 0)
    }

    /// Whether global barrier `sup` strictly subsumes `sub` (synchronizing all
    /// stages and flushing/invalidating all caches that `sub` does).
    #[inline]
    fn subsumes(sup: Global, sub: Global) -> bool {
        Self::sync_covers(sup.sync[0], sub.sync[0])
            && Self::sync_covers(sup.sync[1], sub.sync[1])
            && Self::access_covers(sup.access[0], sub.access[0])
            && Self::access_covers(sup.access[1], sub.access[1])
    }

    /// Deduplicates identical `(sync, access)` global barriers, merges
    /// compatible barriers with identical `sync` pairs, and drops any barrier
    /// strictly subsumed by a broader barrier in the same `Barrier` call.
    fn dedup_global(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        // Pass 1: exact dedup + same-sync compatible access union.
        let mut write = 0usize;
        for read in 0..self.kept.len() {
            let g = self.kept[read];
            let mut merged = false;
            for prev in &mut self.kept[..write] {
                if *prev == g {
                    merged = true;
                    break;
                }
                if prev.sync == g.sync
                    && prev.access[0] != ACCESS_NO_ACCESS
                    && prev.access[1] != ACCESS_NO_ACCESS
                    && g.access[0] != ACCESS_NO_ACCESS
                    && g.access[1] != ACCESS_NO_ACCESS
                {
                    let a0 = if prev.access[0] == ACCESS_COMMON || g.access[0] == ACCESS_COMMON {
                        ACCESS_COMMON
                    } else {
                        prev.access[0] | g.access[0]
                    };
                    let a1 = if prev.access[1] == ACCESS_COMMON || g.access[1] == ACCESS_COMMON {
                        ACCESS_COMMON
                    } else {
                        prev.access[1] | g.access[1]
                    };
                    let candidate = Global { sync: prev.sync, access: [a0, a1] };
                    if candidate.global_takes() {
                        *prev = candidate;
                        merged = true;
                        break;
                    }
                }
            }
            if !merged {
                self.kept[write] = g;
                write += 1;
            }
        }
        self.kept.truncate(write);
        if self.kept.len() <= 1 {
            return;
        }
        // Pass 2: drop barriers strictly subsumed by another kept barrier.
        let mut out = 0usize;
        let len = self.kept.len();
        for i in 0..len {
            let g = self.kept[i];
            let covered = (0..len).any(|j| j != i && Self::subsumes(self.kept[j], g) && (self.kept[j] != g || j < i));
            if !covered {
                self.kept[out] = g;
                out += 1;
            }
        }
        self.kept.truncate(out);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side(resource)).flatten() else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        let twin_copy = twin.as_ref().and_then(|_| twin_barrier_actions(r.layout[0], r.layout[1], r.flags).1);
        if is_noop_rar_texture(before.0, after.0, r.flags, twin_copy.is_some()) {
            return;
        }
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        if let Some(twin) = twin {
            if twin_needs_global(r) {
                // The shaders' unordered access is the twin's, a texture the
                // entry does not name: its sync and access also as a global
                // barrier when touching UAV or shader-visible COMMON.
                self.take(Global { sync: r.sync, access: r.access });
            }
            if let Some(into_twin) = twin_copy {
                self.twins.push((into_twin, at, twin, r.sub));
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags: r.flags,
        });
        self.says.push((at, written_layout(r.layout[1])));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a copy on the card (texture or general copy).
    CopyBefore,
    /// Before a buffer-only copy on the card (`copy_owned`, buffer readbacks).
    BufferCopyBefore,
    /// Between two copies on the card (`CopyAfter + CopyBefore` collapsed or
    /// through-buffer self-copy).
    CopyBetween,
    /// After a copy on the card (texture or general copy).
    CopyAfter,
    /// After a buffer-only copy on the card.
    BufferCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        let scoped = crate::perf_flags::deep_barriers();
        let buffer_sync = SYNC_INDEX_INPUT
            | SYNC_ALL_SHADING
            | SYNC_COPY
            | SYNC_EXECUTE_INDIRECT
            | SYNC_CLEAR_UAV
            | SYNC_BUILD_RTAS
            | SYNC_COPY_RTAS;
        let buffer_access = ACCESS_VERTEX_BUFFER
            | ACCESS_CONSTANT_BUFFER
            | ACCESS_INDEX_BUFFER
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_SHADER_RESOURCE
            | ACCESS_INDIRECT_ARGUMENT
            | ACCESS_COPY_DEST
            | ACCESS_COPY_SOURCE
            | ACCESS_RTAS_READ
            | ACCESS_RTAS_WRITE;
        match self {
            Wait::BufferCopyBefore if scoped => Global {
                sync: [buffer_sync, SYNC_COPY],
                access: [buffer_access, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::CopyBefore | Wait::BufferCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global {
                sync: [SYNC_COPY, SYNC_COPY],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, buffer_sync],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, buffer_access],
            },
            Wait::CopyAfter | Wait::BufferCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::CopyBefore => "before a copy on the card",
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::CopyBefore | Wait::BufferCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter | Wait::BufferCopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Texture layouts that compute dispatches can use without graphics-only writes
/// (never RT/DSV/copy-dest).
fn compute_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON
            | LAYOUT_GENERIC_READ
            | LAYOUT_UNORDERED_ACCESS
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_GENERIC_READ
    )
}

/// (Loom C51A/C67B) Narrows pure-compute-writer shading (and `SHADING | COPY` read)
/// `SyncAfter` on global and UAV-to-read texture barriers before a compute `Dispatch`
/// to `SYNC_COMPUTE_SHADING` (preserving `SYNC_COPY` where present), returning
/// `(narrowed_count, deferred_gfx_access_mask)`.
///
/// Only barriers whose `SyncBefore`/`AccessBefore` are purely compute UAV writes are
/// narrowed: `flush_slow()` replays deferred graphics visibility with
/// `SYNC_COMPUTE_SHADING / ACCESS_UNORDERED_ACCESS -> SYNC_ALL_SHADING`, so narrowing
/// `RENDER_TARGET`, `DEPTH_STENCIL`, or `COPY` barriers would drop their write-scope
/// synchronization for later graphics shaders.
fn narrow_sync_after_for_dispatch(globals: &mut [Global], textures: &mut [Texture]) -> (u32, u32) {
    let mut n = 0u32;
    let mut deferred = 0u32;
    for g in globals.iter_mut() {
        let before_compute_uav = g.sync[0] == SYNC_COMPUTE_SHADING
            && (g.access[0] == ACCESS_UNORDERED_ACCESS || g.access[0] == ACCESS_COMMON);
        if !before_compute_uav {
            continue;
        }
        let after = g.sync[1];
        let wider = after & !SYNC_COMPUTE_SHADING != 0 && after & SYNC_HAS_COMPUTE != 0;
        let shading_only = after & !SYNC_SHADING == 0;
        let access_ok = g.access[1] == ACCESS_COMMON || g.access[1] & !ACCESS_COMPUTE == 0;
        if wider && shading_only && access_ok {
            g.sync[1] = SYNC_COMPUTE_SHADING;
            deferred |= g.access[1];
            n += 1;
        } else if (after & SYNC_HAS_COMPUTE != 0)
            && (after & !(SYNC_SHADING | SYNC_COPY) == 0)
            && (after & SYNC_SHADING & !SYNC_COMPUTE_SHADING != 0)
            && (g.access[1] != ACCESS_COMMON && (g.access[1] & !(ACCESS_COMPUTE | ACCESS_COPY_SOURCE) == 0))
        {
            // (Loom C67B) Mirror C51A for global barriers carrying `SYNC_ALL_SHADING | SYNC_COPY`.
            g.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
            deferred |= g.access[1] & !ACCESS_COPY_SOURCE;
            n += 1;
        }
    }
    for t in textures.iter_mut() {
        let before_compute_uav = t.sync[0] == SYNC_COMPUTE_SHADING
            && t.access[0] == ACCESS_UNORDERED_ACCESS
            && t.layout[0] == LAYOUT_UNORDERED_ACCESS;
        if !before_compute_uav {
            continue;
        }
        let after = t.sync[1];
        let wider = after & !SYNC_COMPUTE_SHADING != 0 && after & SYNC_HAS_COMPUTE != 0;
        let shading_only = after & !SYNC_SHADING == 0;
        let access_ok = t.access[1] == ACCESS_COMMON || t.access[1] & !ACCESS_COMPUTE == 0;
        if wider && shading_only && access_ok && compute_layout(t.layout[1]) {
            t.sync[1] = SYNC_COMPUTE_SHADING;
            deferred |= t.access[1];
            n += 1;
        } else if t.layout[1] == LAYOUT_GENERIC_READ
            && (after & SYNC_HAS_COMPUTE != 0)
            && (after & !(SYNC_SHADING | SYNC_COPY) == 0)
            && (after & SYNC_SHADING & !SYNC_COMPUTE_SHADING != 0)
            && (t.access[1] & !(ACCESS_COMPUTE | ACCESS_COPY_SOURCE) == 0)
        {
            // (Loom C51A) `side()` adds SYNC_COPY|ACCESS_COPY_SOURCE to GENERIC_READ
            // transitions; preserve SYNC_COPY while narrowing graphics shading to
            // COMPUTE_SHADING and deferring graphics shader-resource sync.
            t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
            deferred |= t.access[1] & !ACCESS_COPY_SOURCE;
            n += 1;
        }
    }
    (n, deferred)
}

/// (Loom C51B) Refines texture barriers before emission:
/// 1. Drops pure read-to-read same-layout no-op barriers (no writes, no discard).
/// 2. Narrows `SyncBefore` on pure `RENDER_TARGET` writes to `SYNC_RENDER_TARGET`.
/// 3. Narrows `SyncBefore` on pure `DEPTH_STENCIL_WRITE` writes to `SYNC_DEPTH_STENCIL`.
fn refine_textures(textures: &mut Vec<Texture>) -> u32 {
    const READ_ONLY_TEX: u32 =
        ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;
    let mut changed = 0u32;
    textures.retain_mut(|t| {
        if t.layout[0] == t.layout[1]
            && t.layout[0] != LAYOUT_UNDEFINED
            && t.flags == 0
            && t.access[0] != ACCESS_COMMON
            && t.access[1] != ACCESS_COMMON
            && (t.access[0] & !READ_ONLY_TEX == 0)
            && (t.access[1] & !READ_ONLY_TEX == 0)
        {
            changed += 1;
            return false;
        }
        if t.layout[0] == LAYOUT_RENDER_TARGET
            && t.access[0] == ACCESS_RENDER_TARGET
            && t.sync[0] != SYNC_RENDER_TARGET
            && (t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_RENDER_TARGET) != 0)
        {
            t.sync[0] = SYNC_RENDER_TARGET;
            changed += 1;
        } else if t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.access[0] == ACCESS_DEPTH_STENCIL_WRITE
            && t.sync[0] != SYNC_DEPTH_STENCIL
            && (t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL) != 0)
        {
            t.sync[0] = SYNC_DEPTH_STENCIL;
            changed += 1;
        }
        true
    });
    changed
}

/// Expands D3D12 compound barrier sync masks into their constituent stage bits
/// so wider scopes accurately subsume narrower ones.
fn sync_expand(sync: u32) -> u32 {
    let mut s = sync;
    if s & SYNC_ALL != 0 {
        return u32::MAX & !SYNC_SPLIT;
    }
    if s & SYNC_DRAW != 0 {
        s |= SYNC_INDEX_INPUT
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_DEPTH_STENCIL
            | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_NON_PIXEL_SHADING;
    }
    if s & SYNC_NON_PIXEL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    s
}

fn sync_covers(big: u32, small: u32) -> bool {
    if (big | small) & SYNC_SPLIT != 0 {
        return big == small;
    }
    if big & SYNC_ALL != 0 {
        return true;
    }
    let big_e = sync_expand(big);
    let small_e = sync_expand(small);
    (big_e & small_e) == small_e
}

fn access_covers(big: u32, small: u32) -> bool {
    if big == ACCESS_NO_ACCESS || small == ACCESS_NO_ACCESS {
        return big == small;
    }
    big == ACCESS_COMMON || (small != ACCESS_COMMON && (big & small) == small)
}

/// Whether global barrier `big` strictly covers every stage and access of `small`.
fn global_subsumes(big: Global, small: Global) -> bool {
    sync_covers(big.sync[0], small.sync[0])
        && sync_covers(big.sync[1], small.sync[1])
        && access_covers(big.access[0], small.access[0])
        && access_covers(big.access[1], small.access[1])
}

/// Drops any global barrier already subsumed by a wider global in `globals`.
fn subsume_globals(globals: &mut Vec<Global>) {
    if globals.len() <= 1 {
        return;
    }
    let mut kept: Vec<Global> = Vec::with_capacity(globals.len());
    for g in globals.drain(..) {
        if kept.iter().any(|&prev| global_subsumes(prev, g)) {
            continue;
        }
        kept.retain(|&prev| !global_subsumes(g, prev));
        kept.push(g);
    }
    *globals = kept;
}

/// (Loom C50A/C51/C56/C67A/C67B) Back-to-back title, RT, and copy barrier entries
/// buffered on a [`HostList`] until the next GPU command.
#[derive(Default)]
pub(crate) struct PendingBarriers {
    globals: Vec<Global>,
    textures: Vec<Texture>,
    calls: u32,
    /// Access mask for deferred `SYNC_COMPUTE_SHADING -> SYNC_ALL_SHADING` sync.
    deferred_gfx_access: u32,
    /// Deferred post-build/post-copy RT barrier for disjoint pure-BLAS or pure-TLAS batches.
    deferred_rt: bool,
    /// True when the in-flight deferred RT batch is top-level (TLAS); never overlap BLAS with TLAS.
    deferred_rt_is_top: bool,
    /// Scratch + destination GPU VA ranges `[start, end)` of the in-flight RT batch.
    rt_ranges: Vec<(u64, u64)>,
    /// Deferred post-copy barrier (`BufferCopyAfter` / `CopyAfter`) for collapsing
    /// back-to-back copies into `CopyBetween` and subsuming into title barriers.
    deferred_copy_after: Option<Wait>,
}

/// Count of `CopyAfter + CopyBefore` pairs collapsed into `CopyBetween` or subsumed (Loom C56).
static COPY_BATCH_COLLAPSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn take_copy_batch_collapsed() -> u64 {
    COPY_BATCH_COLLAPSED.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Scoped post-build/post-copy Enhanced Barrier for deferred RT batches (Loom C50A/C67A).
#[inline]
fn rt_post_global(is_compute_list: bool) -> Global {
    let shading = if is_compute_list { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    Global {
        sync: [
            SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING,
            shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY,
        ],
        access: [
            ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS,
            ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE,
        ],
    }
}

/// True if any half-open range `[s, e)` in `a` overlaps any range in `b`.
fn ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1 < e2 && s2 < e1))
}

/// True if any half-open range `[s, e)` in `incoming` overlaps any range in
/// `sorted` (which must be sorted ascending by start and coalesced).
fn ranges_overlap_sorted(sorted: &[(u64, u64)], incoming: &[(u64, u64)]) -> bool {
    if sorted.is_empty() || incoming.is_empty() {
        return false;
    }
    let min_s = sorted[0].0;
    let max_e = sorted[sorted.len() - 1].1;
    for &(s, e) in incoming {
        if e <= s || e <= min_s || s >= max_e {
            continue;
        }
        let idx = sorted.partition_point(|&(es, _)| es < e);
        if idx > 0 && sorted[idx - 1].1 > s {
            return true;
        }
    }
    false
}

/// Inserts `incoming` into `dst` and keeps `dst` sorted ascending and coalesced
/// (merging overlapping or touching half-open intervals `[s1, e1)` and `[s2, e2)`).
fn merge_sorted_ranges(dst: &mut Vec<(u64, u64)>, incoming: &[(u64, u64)]) {
    if incoming.is_empty() {
        return;
    }
    dst.extend(incoming.iter().copied().filter(|&(s, e)| s < e));
    if dst.len() <= 1 {
        return;
    }
    dst.sort_unstable_by_key(|&(s, _)| s);
    let mut write = 0usize;
    for read in 1..dst.len() {
        let (s, e) = dst[read];
        if s <= dst[write].1 {
            if e > dst[write].1 {
                dst[write].1 = e;
            }
        } else {
            write += 1;
            dst[write] = (s, e);
        }
    }
    dst.truncate(write + 1);
}

// SAFETY: `Texture.resource` points to a live `HostTexture` retained by `HostList::stated` until reset.
unsafe impl Send for PendingBarriers {}

impl PendingBarriers {
    pub(crate) fn clear(&mut self) {
        self.clear_pending();
        self.deferred_gfx_access = 0;
        self.deferred_rt = false;
        self.deferred_rt_is_top = false;
        self.rt_ranges.clear();
        self.deferred_copy_after = None;
    }

    fn clear_pending(&mut self) {
        self.globals.clear();
        self.textures.clear();
        self.calls = 0;
    }

    /// Whether any texture in `incoming` names a resource already buffered in `self.textures`.
    fn conflicts_texture(&self, incoming: &[Texture]) -> bool {
        !self.textures.is_empty()
            && incoming.iter().any(|t| self.textures.iter().any(|p| p.resource == t.resource))
    }

    /// Appends `globals` (deduplicating and dropping subsumed entries) and `textures`.
    fn push(&mut self, globals: &[Global], textures: &[Texture]) {
        for &g in globals {
            if self.globals.iter().any(|&prev| global_subsumes(prev, g)) {
                continue;
            }
            self.globals.retain(|&prev| !global_subsumes(g, prev));
            self.globals.push(g);
        }
        self.textures.extend_from_slice(textures);
        self.calls += 1;
    }
}

/// Outcome of [`prepare_blas_batch`] for telemetry and barrier elision (Loom C50A/C67A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlasBatchPrep {
    /// Disjoint consecutive same-level RT batch: prior deferred RT barrier kept, pre-build barrier skipped.
    Overlap,
    /// First RT batch (no prior deferred RT barrier of the same level on this list).
    First,
    /// Prior deferred RT barrier existed, but pending title barriers or deferred gfx work forced a flush.
    PendingBarrier,
    /// Prior deferred RT barrier existed, but scratch/dest VA ranges overlapped (forced flush).
    ScratchOverlap,
}

impl BlasBatchPrep {
    #[inline]
    pub(crate) fn is_overlap(self) -> bool {
        matches!(self, Self::Overlap)
    }
}

/// Prepares a pure-BLAS (`is_top = false`) or pure-TLAS (`is_top = true`) batch
/// whose scratch/dest VA ranges are `ranges`. Never overlaps BLAS with TLAS.
pub(crate) fn prepare_blas_batch(list: &HostList, ranges: &[(u64, u64)], is_top: bool) -> BlasBatchPrep {
    let mut reason = BlasBatchPrep::First;
    if list.has_deferred_gfx.load(std::sync::atomic::Ordering::Relaxed) {
        let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        if p.deferred_rt && p.deferred_rt_is_top == is_top {
            if !p.globals.is_empty()
                || !p.textures.is_empty()
                || p.deferred_gfx_access != 0
                || p.deferred_copy_after.is_some()
            {
                reason = BlasBatchPrep::PendingBarrier;
            } else if crate::perf_flags::barriers_sorted_rt() {
                if ranges_overlap_sorted(&p.rt_ranges, ranges) {
                    reason = BlasBatchPrep::ScratchOverlap;
                } else {
                    merge_sorted_ranges(&mut p.rt_ranges, ranges);
                    return BlasBatchPrep::Overlap;
                }
            } else if ranges_overlap(&p.rt_ranges, ranges) {
                reason = BlasBatchPrep::ScratchOverlap;
            } else {
                p.rt_ranges.extend_from_slice(ranges);
                return BlasBatchPrep::Overlap;
            }
        }
    }
    flush(list);
    reason
}

/// Defers the post-build/post-copy RT barrier after a pure-BLAS or pure-TLAS batch
/// until the next opposite-level RT batch, compute dispatch, draw, copy, conflicting
/// RT batch, or `Close()`.
pub(crate) fn defer_rt_post_barrier(list: &HostList, ranges: &[(u64, u64)], is_top: bool) {
    let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
    if !p.deferred_rt {
        p.rt_ranges.clear();
        if crate::perf_flags::barriers_sorted_rt() {
            merge_sorted_ranges(&mut p.rt_ranges, ranges);
        } else {
            p.rt_ranges.extend_from_slice(ranges);
        }
        p.deferred_rt = true;
        p.deferred_rt_is_top = is_top;
    }
    list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
    list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Flushes any buffered title barriers, deferred RT/copy barriers, and any deferred
/// compute->graphics sync on `list` before a non-compute command (draw, copy, clear,
/// resolve, indirect, close). Lock-free when nothing is buffered or deferred.
#[inline]
pub(crate) fn flush(list: &HostList) {
    if !list.has_pending_barriers.load(std::sync::atomic::Ordering::Relaxed)
        && !list.has_deferred_gfx.load(std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    flush_slow(list);
}

/// Flushes buffered title barriers right before a compute `Dispatch`, narrowing
/// pure-shading (and `SHADING | COPY`) `SyncAfter` to `SYNC_COMPUTE_SHADING`
/// when `LARP_DEEP_BARRIERS` is ON. Lock-free when nothing is buffered.
#[inline]
pub(crate) fn flush_for_dispatch(list: &HostList) {
    if !list.has_pending_barriers.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    flush_dispatch_slow(list);
}

#[cold]
fn flush_slow(list: &HostList) {
    let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
    list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
    list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
    if p.deferred_rt {
        let is_compute_list = unsafe { list.list.GetType() }
            == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
        p.globals.push(rt_post_global(is_compute_list));
        p.deferred_rt = false;
        p.deferred_rt_is_top = false;
        p.rt_ranges.clear();
    }
    if let Some(cw) = p.deferred_copy_after.take() {
        let g = cw.global();
        if p.globals.iter().any(|e| global_subsumes(*e, g)) {
            COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            p.globals.push(g);
        }
    }
    if p.deferred_gfx_access != 0 {
        let access = if p.deferred_gfx_access == ACCESS_COMMON {
            [ACCESS_COMMON, ACCESS_COMMON]
        } else {
            [ACCESS_UNORDERED_ACCESS, p.deferred_gfx_access]
        };
        let g = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], access };
        if !p.globals.iter().any(|e| {
            e.sync[0] & SYNC_HAS_COMPUTE != 0
                && (e.access[0] == ACCESS_COMMON
                    || (access[0] != ACCESS_COMMON && e.access[0] & access[0] == access[0]))
                && e.sync[1] & (SYNC_ALL | SYNC_ALL_SHADING) != 0
                && (e.access[1] == ACCESS_COMMON || e.access[1] & p.deferred_gfx_access == p.deferred_gfx_access)
        }) {
            p.globals.push(g);
        }
        p.deferred_gfx_access = 0;
    }
    if !p.globals.is_empty() || !p.textures.is_empty() {
        subsume_globals(&mut p.globals);
        list.mark_work();
        record(&list.list7, &p.globals, &p.textures);
    }
    p.clear_pending();
}

#[cold]
fn flush_dispatch_slow(list: &HostList) {
    let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
    list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut had_deferred_rt = false;
    if p.deferred_rt {
        had_deferred_rt = true;
        p.deferred_rt = false;
        p.deferred_rt_is_top = false;
        p.rt_ranges.clear();
        if p.deferred_gfx_access == 0 && p.deferred_copy_after.is_none() {
            list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let deferred_copy = p.deferred_copy_after.take();
    if deferred_copy.is_some() && p.deferred_gfx_access == 0 {
        list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if !p.globals.is_empty() || !p.textures.is_empty() || had_deferred_rt || deferred_copy.is_some() {
        if let Some(cw) = deferred_copy {
            let g = cw.global();
            if p.globals.iter().any(|e| global_subsumes(*e, g)) {
                COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                p.globals.push(g);
            }
        }
        if crate::perf_flags::deep_barriers() && (!p.globals.is_empty() || !p.textures.is_empty()) {
            let pb = &mut *p;
            let (n, deferred) = narrow_sync_after_for_dispatch(&mut pb.globals, &mut pb.textures);
            if n > 0 {
                subsume_globals(&mut p.globals);
                // Guard against D3D12 validation fault on compute-only lists: compute lists
                // have no graphics stages, so emitting SYNC_ALL_SHADING on Close() is invalid.
                let is_compute_list = unsafe { list.list.GetType() }
                    == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
                if !is_compute_list {
                    p.deferred_gfx_access |= deferred;
                    list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        if had_deferred_rt {
            let is_compute_list = unsafe { list.list.GetType() }
                == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
            p.globals.push(rt_post_global(is_compute_list));
            subsume_globals(&mut p.globals);
        }
        list.mark_work();
        record(&list.list7, &p.globals, &p.textures);
    }
    p.clear_pending();
}

/// Records the wait after an indirect-argument clamp on `list`'s scratch
/// buffer `dst`, scoped strictly to `dst` instead of a global pipeline barrier
/// so unrelated GPU work can overlap.
pub(crate) fn clamp_after(list: &HostList, dst: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| {
            format!(
                "wait (ours, after a clamp): buffer ({:#x}) compute:uav -> execute-indirect:indirect-argument",
                dst.as_raw() as usize,
            )
        });
        recorded(list, stats::SITE_CLAMP_AFTER);
        crate::passes::by(stats::SITE_CLAMP_AFTER);
    }
    list.mark_work();
    let barrier = Buffer {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: (&barrier as *const Buffer).cast() },
    };
    // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout,
    // `barrier` outlives the call, and `dst` is borrowed from the caller.
    unsafe { list.list7.Barrier(&[group]) };
}

/// Records a compute-to-compute UAV global barrier on `list`.
/// Used before `214cae4f6e1ef745` (exposure histogram sums) which the title
/// dispatches right after clearing the histograms without a barrier.
pub(crate) fn compute_uav(list: &HostList) {
    flush_for_dispatch(list);
    list.mark_work();
    record(
        &list.list7,
        &[Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        }],
        &[],
    );
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    // Loom C56 (`LARP_COPY_BATCH_BARRIERS=1`): defer `BufferCopyAfter` / `CopyAfter`
    // so consecutive copies collapse `CopyAfter + CopyBefore` into one lightweight
    // `CopyBetween` (`SYNC_COPY -> SYNC_COPY`), and copies followed by a wider title
    // barrier subsume cleanly on flush.
    if crate::perf_flags::copy_batch_barriers() {
        match wait {
            Wait::BufferCopyAfter | Wait::CopyAfter => {
                let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                p.deferred_copy_after = match (p.deferred_copy_after, wait) {
                    (Some(Wait::CopyAfter), _) | (_, Wait::CopyAfter) => Some(Wait::CopyAfter),
                    _ => Some(Wait::BufferCopyAfter),
                };
                list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
                list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Wait::BufferCopyBefore | Wait::CopyBefore => {
                let collapsed = {
                    let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                    if p.deferred_copy_after.is_some()
                        && p.globals.is_empty()
                        && p.textures.is_empty()
                        && !p.deferred_rt
                    {
                        p.deferred_copy_after = None;
                        list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
                        if p.deferred_gfx_access == 0 {
                            list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                        true
                    } else {
                        false
                    }
                };
                if collapsed {
                    COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    list.mark_work();
                    record(&list.list7, &[Wait::CopyBetween.global()], &[]);
                    return;
                }
            }
            _ => {}
        }
    }
    flush(list);
    list.mark_work();
    record(&list.list7, &[wait.global()], &[]);
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        read.dedup_global();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        for (texture, &(at, says)) in read.textures.iter().zip(&read.says) {
            list.stated(&read.copies[at], texture.sub, texture.layout[1], says);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if crate::perf_flags::deep_barriers() && !read.textures.is_empty() {
            refine_textures(&mut read.textures);
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            list.mark_work();
            if crate::perf_flags::deep_barriers() && read.twins.is_empty() {
                let mut p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                if p.conflicts_texture(&read.textures) {
                    if p.deferred_rt || p.deferred_copy_after.is_some() {
                        drop(p);
                        flush(list);
                        p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                    } else {
                        record(&list.list7, &p.globals, &p.textures);
                        p.clear_pending();
                    }
                }
                p.push(&read.kept, &read.textures);
                list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                flush(list);
                record(&list.list7, &read.kept, &read.textures);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.orders_indirect
    })
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    flush(list);
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.mark_work();
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn dedup_global_merges_subsumes_and_guards_no_access() {
        let a = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let mut r = Read { kept: vec![a, b, a, a, b], ..Default::default() };
        r.dedup_global();
        assert_eq!(r.kept, vec![a, b]);

        r.kept = vec![a, FULL, b];
        r.dedup_global();
        assert_eq!(r.kept, vec![FULL]);

        // Same-sync barriers merge compatible accesses into one barrier.
        let c = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        r.kept = vec![a, c];
        r.dedup_global();
        assert_eq!(
            r.kept,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT],
            }]
        );

        // Narrower shading barrier is subsumed by SYNC_ALL_SHADING.
        let broader = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        r.kept = vec![a, broader];
        r.dedup_global();
        assert_eq!(r.kept, vec![broader]);

        // ACCESS_NO_ACCESS is covered by any access, covers only itself, and never bitwise-OR merges.
        assert!(Read::access_covers(ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS));
        assert!(!Read::access_covers(ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE));
        assert!(Read::access_covers(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS));
        let no_acc = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        r.kept = vec![no_acc, c];
        r.dedup_global();
        assert_eq!(r.kept, vec![no_acc, c]);
    }

    #[test]
    fn around_uses_narrow_layout_sync_and_access() {
        assert_eq!(layout_sync_access(LAYOUT_UNDEFINED), (SYNC_NONE, ACCESS_NO_ACCESS));
        assert_eq!(layout_sync_access(LAYOUT_RENDER_TARGET), (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET));
        assert_eq!(
            layout_sync_access(LAYOUT_UNORDERED_ACCESS),
            (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            layout_sync_access(LAYOUT_DEPTH_STENCIL_WRITE),
            (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)
        );
        assert_eq!(layout_sync_access(LAYOUT_COMMON), (SYNC_ALL, ACCESS_COMMON));
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn multi_subresource_nonzero_mip_and_slice_layouts_require_copy_source_bracket() {
        let shape = [4, 3, 1];
        let mip2_slice0 = 2;
        let mip1_slice2 = 1 + 2 * 4;

        let entries = [
            (WHOLE, LAYOUT_SHADER_RESOURCE),
            ([mip2_slice0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            ([1, 2, 1, 2, 0, 1], LAYOUT_UNORDERED_ACCESS),
            ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
        ];

        let rt_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip2_slice0).unwrap();
        assert_eq!(rt_layout, LAYOUT_RENDER_TARGET);
        assert!(!holds(rt_layout, ACCESS_COPY_SOURCE));

        let uav_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip1_slice2).unwrap();
        assert_eq!(uav_layout, LAYOUT_UNORDERED_ACCESS);
        assert!(!holds(uav_layout, ACCESS_COPY_SOURCE));

        let copy_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 0).unwrap();
        assert_eq!(copy_layout, LAYOUT_COPY_SOURCE);
        assert!(holds(copy_layout, ACCESS_COPY_SOURCE));

        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 12), None);
    }

    #[test]
    fn twin_barrier_actions_gates_global_and_discard() {
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, 0), (false, None));

        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, 0), (true, Some(true)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 0), (true, None));

        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, 0), (true, Some(false)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNDEFINED, 0), (true, None));

        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0), (true, None));
        assert_eq!(twin_barrier_actions(20, LAYOUT_SHADER_RESOURCE, 0), (true, None));
    }

    #[test]
    fn rar_same_layout_elision_and_common_twin_scoping_preserve_hazards() {
        assert!(is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_COPY_SOURCE, LAYOUT_COPY_SOURCE, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_COMMON, LAYOUT_COMMON, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 1, false));
        assert!(!is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 0, true));

        let common_dsv = TextureRecord {
            sync: [SYNC_NONE, SYNC_DEPTH_STENCIL],
            access: [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE],
            resource: 0x5000,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        };
        assert!(!twin_needs_global(&common_dsv));

        let common_cs = TextureRecord {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
            resource: 0x5000,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        };
        assert!(twin_needs_global(&common_cs));
    }

    #[test]
    fn loom_deep_barriers_narrow_refine_and_rt_ranges() {
        // C51A/C67B: narrow SYNC_ALL_SHADING | SYNC_COPY before compute dispatch only for
        // compute-UAV writes (never drop SYNC_RENDER_TARGET/DEPTH_STENCIL graphics sync).
        let mut globals = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
        }];
        let mut textures = vec![
            Texture {
                sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
        ];
        let (n, deferred) = narrow_sync_after_for_dispatch(&mut globals, &mut textures);
        assert_eq!(n, 2);
        assert_eq!(globals[0].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(textures[0].sync[1], SYNC_ALL_SHADING | SYNC_COPY);
        assert_eq!(textures[1].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(deferred, ACCESS_SHADER_RESOURCE);

        // C51B: refine_textures drops pure read-to-read and narrows RT/DSV SyncBefore.
        let mut tex = vec![
            Texture {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_ALL, SYNC_ALL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_ALL, SYNC_ALL_SHADING],
                access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
        ];
        assert_eq!(refine_textures(&mut tex), 3);
        assert_eq!(tex.len(), 2);
        assert_eq!(tex[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(tex[1].sync[0], SYNC_DEPTH_STENCIL);

        // C50A/C67A: RT VA-range overlap and rt_post_global scopes.
        assert!(!ranges_overlap(&[(0x1000, 0x2000)], &[(0x2000, 0x3000)]));
        assert!(ranges_overlap(&[(0x1000, 0x2000), (0x5000, 0x6000)], &[(0x5800, 0x5900)]));
        assert!(!ranges_overlap(&[], &[(0x1000, 0x2000)]));
        let g_direct = rt_post_global(false);
        assert_eq!(g_direct.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_ne!(g_direct.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(g_direct.sync[1] & SYNC_BUILD_RTAS, 0);
        assert_ne!(g_direct.sync[1] & SYNC_COPY_RTAS, 0);
        assert_ne!(g_direct.sync[1] & SYNC_COPY, 0);
        assert_ne!(g_direct.access[0] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(g_direct.access[1] & ACCESS_RTAS_READ, 0);
        let g_compute = rt_post_global(true);
        assert_eq!(g_compute.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(g_compute.sync[1] & SYNC_COMPUTE_SHADING, 0);

        // Sorted/coalesced RT range tracking matches brute-force overlap exactly.
        let mut merged = Vec::new();
        merge_sorted_ranges(&mut merged, &[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800)]);
        assert_eq!(merged, vec![(0x1000, 0x2800), (0x3000, 0x4000)]);
        assert!(!ranges_overlap_sorted(&merged, &[(0x2800, 0x3000), (0x4000, 0x5000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x27ff, 0x3000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x0, 0x1001)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x3500, 0x3600)]));
        merge_sorted_ranges(&mut merged, &[(0x2800, 0x3000)]);
        assert_eq!(merged, vec![(0x1000, 0x4000)]);
    }
}
