//! Shared dispatch and mailbox encoding for the two range devices.

use super::mailbox::{self, GpuError, OP_ALLOC};

pub(super) const WG: u32 = 256;
/// Per-thread work saturates the GPU at 2^18 units per dispatch.
const UNITS_PER_THREAD_TARGET: u32 = WG * 1024;

pub(super) fn units_per_thread(units: u32) -> u32 {
    let mut ppt = 8;
    while ppt > 1 && units < UNITS_PER_THREAD_TARGET * ppt {
        ppt /= 2;
    }
    ppt
}

pub(super) fn alloc(old: &[u32], sizes: &[u32]) -> Result<[u32; 8], GpuError> {
    let mut args = Vec::with_capacity(2 + old.len() + sizes.len());
    args.push(old.len() as u32);
    args.extend_from_slice(old);
    args.push(sizes.len() as u32);
    args.extend_from_slice(sizes);
    mailbox::call(OP_ALLOC, &args, &[])
}

/// Best effort: nothing is left to recover when the destroy itself fails.
pub(super) fn destroy(handles: &[u32]) {
    let _ = alloc(handles, &[]);
}

pub(super) struct Pass<'a> {
    pub shader: u32,
    pub wgs: u32,
    pub binds: &'a [(u32, u32)],
    pub params: [u32; 16],
}

pub(super) fn push_u32s(out: &mut Vec<u8>, words: &[u32]) {
    for word in words {
        out.extend_from_slice(&word.to_le_bytes());
    }
}

pub(super) fn encode_passes(passes: &[Pass<'_>]) -> (Vec<u32>, Vec<u8>) {
    let mut param_bytes = Vec::with_capacity(passes.len() * 64);
    let mut args = vec![passes.len() as u32];
    for pass in passes {
        push_u32s(&mut param_bytes, &pass.params);
        args.extend_from_slice(&[pass.shader, pass.wgs, pass.binds.len() as u32]);
        for &(binding, region) in pass.binds {
            args.extend_from_slice(&[binding, region]);
        }
    }
    (args, param_bytes)
}
