//! Buffer shader resource views by byte offset.
//!
//! `ID3D12Device::CreateShaderResourceView` places a buffer view by element
//! and, on Microsoft's runtime, takes none that ends past the buffer's
//! first 4 GiB: it removes the device (DXGI_ERROR_INVALID_CALL), with or
//! without the debug layer, for raw, typed and structured views alike
//! (measured on D3D12Core 10.0.26100.9278 and on the Agility SDK's
//! 1.620.2; a raw view ending at byte
//! 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; unordered access
//! views are not held to it; vkd3d-proton takes any). A view inside a
//! host copy longer than 4 GiB needs a byte offset; the buffers of pieces
//! (`crate::pieces`) are far shorter.
//!
//! `ID3D12Device15::TryCreateShaderResourceView` with
//! `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` places the view by a 64-bit
//! byte offset and size (Microsoft's `D3D12RevisedCreateViews.md`), is
//! taken anywhere in the buffer, and answers a view it refuses with an
//! error in place of the removal. It needs the Agility SDK's runtime
//! (`apps/larp` names it to the loader) and a driver that reports
//! `D3D12_OPTIONS22.CreateByteOffsetViewsSupported`. Where the device has
//! it every buffer view is made that way; where it has not (vkd3d-proton),
//! by element as before.
//!
//! `LARP_BYTE_VIEWS=0` makes every buffer view by element, as on a device
//! without them, so a device removal that goes with this path can be told
//! from one that does not (a view ending past 4 GiB is then refused again).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// `ID3D12Device15`.
const DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);
/// `D3D12_FEATURE_D3D12_OPTIONS22`.
const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`.
const BYTE_OFFSET: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION(12);
/// Maximum byte end offset accepted for element-based SRVs by the runtime
/// (0xFFFF_FFC0 works, 0xFFFF_FFF0 fails and removes the device without byte-offset views).
const LIMIT: u64 = 0xFFFF_FFC0;

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` with its `D3D12_BUFFER_SRV_BYTE_OFFSET`.
#[repr(C)]
struct Desc {
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    offset: u64,
    size: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
}
const _: () = assert!(size_of::<Desc>() == size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>());

type TryCreate =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *const Desc, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT;

/// The device as `ID3D12Device15`, with its `TryCreateShaderResourceView`.
struct ByOffset {
    device: IUnknown,
    create: TryCreate,
}
// SAFETY: a D3D12 device is free-threaded.
unsafe impl Send for ByOffset {}
// SAFETY: as above.
unsafe impl Sync for ByOffset {}

/// Asked of the host device once, and said.
fn by_offset(device: &ID3D12Device) -> Option<&'static ByOffset> {
    static BY_OFFSET: OnceLock<Option<ByOffset>> = OnceLock::new();
    BY_OFFSET
        .get_or_init(|| {
            if std::env::var("LARP_BYTE_VIEWS").is_ok_and(|v| matches!(v.trim(), "0" | "off")) {
                tracing::info!(
                    "buffer views by byte offset: off (LARP_BYTE_VIEWS=0), every buffer view is made by element"
                );
                return None;
            }
            // `D3D12_FEATURE_DATA_D3D12_OPTIONS22`: BOOL ShaderExecutionReorderingActuallyReorders,
            // BOOL CreateByteOffsetViewsSupported, UINT Max1DDispatchSize, UINT Max1DDispatchMeshSize.
            let mut options = [0i32; 4];
            // SAFETY: writes `options` of the given size.
            let asked =
                unsafe { device.CheckFeatureSupport(OPTIONS22, options.as_mut_ptr().cast(), size_of_val(&options) as u32) };
            let supported = asked.is_ok() && options[1] != 0;
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: a live device; `raw` takes a reference of its own.
            let device15 = unsafe { device.query(&DEVICE15, &mut raw) }
                .ok()
                .ok()
                .filter(|()| !raw.is_null())
                // SAFETY: the reference `query` gave.
                .map(|()| unsafe { IUnknown::from_raw(raw) });
            tracing::info!(
                device15 = device15.is_some(),
                asked = ?asked.as_ref().err(),
                supported,
                "buffer views by byte offset (ID3D12Device15, D3D12_OPTIONS22): without them a view ending past a \
                 buffer's first 4 GiB is refused by Microsoft's runtime, which removes the device"
            );
            let device = device15.filter(|_| supported)?;
            // `ID3D12Device15` adds RegisterTrimNotificationCallback,
            // UnregisterTrimNotificationCallback and then
            // TryCreateShaderResourceView to `ID3D12Device14`'s methods.
            let index = size_of::<ID3D12Device14_Vtbl>() / size_of::<usize>() + 2;
            // SAFETY: a COM object's first word is its table of methods,
            // which for this interface has more than `index` entries.
            let create = unsafe { *(*device.as_raw().cast::<*const TryCreate>()).add(index) };
            Some(ByOffset { device, create })
        })
        .as_ref()
}

impl ByOffset {
    fn create_view(
        &self,
        buffer: &ID3D12Resource,
        desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
        offset: u64,
        size: u64,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> HRESULT {
        // SAFETY: both callers pass buffer views.
        let view = unsafe { desc.Anonymous.Buffer };
        let by_bytes = Desc {
            format: desc.Format,
            dimension: BYTE_OFFSET,
            mapping: desc.Shader4ComponentMapping,
            offset,
            size,
            stride: view.StructureByteStride,
            flags: view.Flags,
        };
        // SAFETY: the device's own method, a live buffer, and a slot of ours.
        let result = unsafe { (self.create)(self.device.as_raw(), buffer.as_raw(), &by_bytes, at) };
        if result.is_ok() {
            crate::shows::wrote(at, Some(buffer), "as a buffer view");
        }
        result
    }
}

/// Use the title view's exact starting byte in a host buffer whose element
/// grid does not match. Keep the view within the resource and let the
/// runtime check the format's byte alignment.
pub(crate) fn try_srv_at(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    base: u64,
    width: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    let Some(device) = by_offset(device).filter(|_| element != 0) else { return false };
    // SAFETY: the caller passes a buffer view.
    let view = unsafe { desc.Anonymous.Buffer };
    let Some(offset) = view.FirstElement.checked_mul(element).and_then(|start| base.checked_add(start)) else {
        return false;
    };
    let count = u64::from(view.NumElements).min(width.saturating_sub(offset) / element);
    count > 0 && device.create_view(buffer, desc, offset, count * element, at).is_ok()
}

/// Returns `Some(end)` when an element-based buffer view exceeds the 4 GiB runtime limit ([`LIMIT`]).
fn element_view_end(first_element: u64, num_elements: u32, element: u64) -> Option<u64> {
    if element == 0 {
        return None;
    }
    let end = first_element
        .saturating_add(u64::from(num_elements))
        .saturating_mul(element);
    (end > LIMIT).then_some(end)
}

/// Builds a safe null-resource buffer SRV descriptor preserving `Format`,
/// `StructureByteStride`, and `Flags` while resetting `FirstElement = 0` and `NumElements = 1`.
fn safe_null_buffer_desc(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let mut safe_desc = *desc;
    safe_desc.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
        Buffer: D3D12_BUFFER_SRV {
            FirstElement: 0,
            NumElements: 1,
            StructureByteStride: view.StructureByteStride,
            Flags: view.Flags,
        },
    };
    safe_desc
}

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`:
/// by byte offset where the device has it, else by element. `element` is the
/// bytes of one of its elements (4 for a raw view, the stride of a
/// structured one, the format's size of a typed one). A view the runtime
/// refuses writes a null buffer view, says so once, and returns.
pub(crate) fn srv(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(by_offset) = by_offset(device).filter(|_| element > 0) else {
        // Without byte-offset views (e.g. RDNA 2 or LARP_BYTE_VIEWS=0), views ending past the
        // buffer's first 4 GiB are rejected by Microsoft's runtime and remove the device.
        // SAFETY: the caller's view is a buffer's.
        let view = unsafe { desc.Anonymous.Buffer };
        if let Some(end) = element_view_end(view.FirstElement, view.NumElements, element) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    end = format_args!("{end:#x}"),
                    first = view.FirstElement,
                    count = view.NumElements,
                    element,
                    "buffer view by element ending past 4 GiB (no byte offset views on this device): made null (said once)"
                );
            });
            let safe_desc = safe_null_buffer_desc(desc);
            // SAFETY: a null view of the same kind into a slot of a heap of ours.
            unsafe { device.CreateShaderResourceView(None, Some(&safe_desc), at) };
            crate::shows::wrote(at, None, "as a null buffer view");
            return;
        }
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return;
    };
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let offset = view.FirstElement * element;
    let size = u64::from(view.NumElements) * element;
    let made = by_offset.create_view(buffer, desc, offset, size, at);
    if made.is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = %windows::core::Error::from(made),
                format = desc.Format.0,
                offset = format_args!("{offset:#x}"),
                size = format_args!("{size:#x}"),
                stride = view.StructureByteStride,
                flags = view.Flags.0,
                "buffer view by byte offset: refused, writing null view"
            );
        });
        let safe_desc = safe_null_buffer_desc(desc);
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&safe_desc), at) };
        crate::shows::wrote(at, None, "null after refused byteview");
    }
}
