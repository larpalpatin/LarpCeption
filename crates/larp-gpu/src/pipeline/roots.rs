//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run.
//!
//! What the driver's shader cache has of a pipeline depends on the root
//! signatures alive when the pipeline is made and on the order they were
//! made in, not on the pipeline alone. A serialized root signature has one
//! object, kept for the run ([`get`]), and the list of them is kept on disk
//! in the order they were first made ([`FILE`] beside the pipelines' blobs:
//! a tag, then each behind its length). A run makes the listed ones first,
//! in that order, before the first of the title's pipelines, and appends
//! what it meets new.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

const FILE: &str = "root-signatures.bin";
const TAG: &[u8; 8] = b"VICROOT1";

struct Roots {
    /// By serialized description.
    made: HashMap<Vec<u8>, ID3D12RootSignature>,
    /// The list's file, open at its end for what this run adds; `None`
    /// without a cache folder, and once it could not be written.
    file: Option<std::fs::File>,
}

static ROOTS: Mutex<Option<Roots>> = Mutex::new(None);

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call makes the listed ones, in their order;
/// one not listed is made here and appended to the list.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    let roots = roots.get_or_insert_with(|| listed(device));
    if let Some(root) = roots.made.get(bytes) {
        return Ok(root.clone());
    }
    // SAFETY: a serialized root signature, whole.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes) }?;
    roots.made.insert(bytes.to_vec(), root.clone());
    if let Some(file) = roots.file.as_mut() {
        let mut record = (bytes.len() as u32).to_le_bytes().to_vec();
        record.extend_from_slice(bytes);
        if let Err(e) = file.write_all(&record) {
            tracing::warn!(
                error = %e,
                "host root signatures: the list is not written, the next run makes those of this one in another order"
            );
            roots.file = None;
        }
    }
    Ok(root)
}

/// The listed root signatures, made in the list's order, and the list's
/// file cut back to its last whole one (a kill can leave half of one) and
/// open at its end.
fn listed(device: &ID3D12Device) -> Roots {
    let mut made = HashMap::new();
    let Some(path) = super::blobs::dir().map(|dir| dir.join(FILE)) else {
        return Roots { made, file: None };
    };
    let bytes = std::fs::read(&path).unwrap_or_default();
    let (mut whole, mut refused) = (0usize, 0u32);
    if let Some(mut rest) = bytes.strip_prefix(TAG) {
        whole = TAG.len();
        while let Some((len, after)) = rest.split_first_chunk::<4>() {
            let len = u32::from_le_bytes(*len) as usize;
            let Some((root, after)) = after.split_at_checked(len) else { break };
            whole += 4 + len;
            rest = after;
            // SAFETY: a serialized root signature a run wrote whole.
            let again: windows::core::Result<ID3D12RootSignature> = unsafe { device.CreateRootSignature(0, root) };
            match again {
                Ok(again) => {
                    made.insert(root.to_vec(), again);
                }
                Err(_) => refused += 1,
            }
        }
    }
    let file = (|| -> std::io::Result<std::fs::File> {
        let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path)?;
        file.set_len(whole as u64)?;
        file.seek(SeekFrom::End(0))?;
        if whole == 0 {
            file.write_all(TAG)?;
        }
        Ok(file)
    })();
    if let Err(e) = &file {
        tracing::warn!(
            error = %e,
            path = %path.display(),
            "host root signatures: the list cannot be written, the next run makes those of this one in another order"
        );
    }
    tracing::info!(
        listed = made.len(),
        refused,
        "host root signatures: those of earlier runs are made again, in the order they were first made (the driver's \
         shader cache has a pipeline by them); the run keeps each and lists what it meets new"
    );
    Roots { made, file: file.ok() }
}
