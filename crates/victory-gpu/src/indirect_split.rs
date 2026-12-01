//! Indirect dispatches wider than the host runs, run in parts. A console
//! dispatch may ask for more than 65,535 groups in x; a host dispatch runs at
//! most that many per dimension, and the argument clamp (`indirect`) cut the
//! rest: the title's indirect lighting (`CS_FinalGather`, a few groups per
//! screen tile, about 77,500 in all) left the bottom of the screen unlit,
//! in blocks.
//!
//! A translated compute program adds a user-data dword the host sets to its
//! group id x (`victory_shader::emit::group_base`). For such a program the
//! clamp writes each record as [`PARTS`] records of (first group in x, groups
//! in x, y, z), up to [`MOST`] groups each, and they run under a command
//! signature that sets that dword before each dispatch. A direct dispatch
//! sets it to 0 with the rest of the user data. `VICTORY_INDIRECT_SPLIT=0`:
//! not translated so, nothing split (the groups past 65,535 do not run).
//!
//! Each program's indirect dispatches note the widest x they asked for
//! ([`note`]), split or not; [`report`] logs a program that asked for more
//! than one dispatch runs, once.
//!
//! shortcut: x is split up to [`PARTS`] × [`MOST`] groups (262,140); y and z
//! are still cut to 65,535, and records over that run cut as before.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::pipeline::host::HostPipeline;

/// Records a split record becomes.
pub(crate) const PARTS: u32 = 4;
/// Groups one host dispatch runs per dimension.
pub(crate) const MOST: u32 = 65_535;
/// Bytes of one part: first group in x, then the dispatch's x, y, z.
pub(crate) const PART_STRIDE: u32 = 16;

/// The parts `x` groups run as: (first group, groups) for each of
/// [`PARTS`], empty past `x` (what the clamp shader writes; `x` past
/// `PARTS * MOST` is cut to that).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parts(x: u32) -> [(u32, u32); PARTS as usize] {
    let x = x.min(PARTS * MOST);
    std::array::from_fn(|k| {
        let first = k as u32 * MOST;
        (first, x.saturating_sub(first).min(MOST))
    })
}

/// Whether dispatches are split (`VICTORY_INDIRECT_SPLIT`, on unless `0`).
pub(crate) fn on() -> bool {
    victory_shader::emit::group_base::on()
}

/// Where the compute pipeline `p` takes its first group in x: its user-data
/// root parameter and the dword in it. `None`: its program does not read its
/// group id x (or splitting is off).
pub(crate) fn first_group(p: &HostPipeline) -> Option<(u32, u32)> {
    if !p.compute || !on() {
        return None;
    }
    let stage = p.stages.first()?;
    let (param, _) = stage.user_data?;
    let base = victory_shader::RootType::Other(victory_shader::emit::USER_GROUP_BASE);
    let u = stage
        .translated()
        .host
        .user_data
        .iter()
        .find(|u| u.root == base)?;
    Some((param, u.index))
}

/// Command signatures by root signature and dword; the root signatures are
/// kept so their addresses are not another's.
struct Signatures(Mutex<Vec<(ID3D12RootSignature, (u32, u32), ID3D12CommandSignature)>>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Signatures {}
// SAFETY: as above.
unsafe impl Sync for Signatures {}

/// The command signature of split records for root signature `root`: one
/// constant into `(param, dword)`, then a dispatch, [`PART_STRIDE`] bytes a
/// record. Made once per root signature.
pub(crate) fn signature(
    root: &ID3D12RootSignature,
    (param, dword): (u32, u32),
) -> Option<ID3D12CommandSignature> {
    static MADE: Signatures = Signatures(Mutex::new(Vec::new()));
    let mut made = MADE.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, s)) = made
        .iter()
        .find(|(r, at, _)| r.as_raw() == root.as_raw() && *at == (param, dword))
    {
        return Some(s.clone());
    }
    let signature = match make_signature(&crate::host::host()?.device, root, (param, dword)) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "split dispatch command signature refused");
            return None;
        }
    };
    made.push((root.clone(), (param, dword), signature.clone()));
    Some(signature)
}

/// [`signature`] on `device`, not cached.
pub(crate) fn make_signature(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    (param, dword): (u32, u32),
) -> windows::core::Result<ID3D12CommandSignature> {
    let arguments = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: param,
                    DestOffsetIn32BitValues: dword,
                    Num32BitValuesToSet: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: PART_STRIDE,
        NumArgumentDescs: arguments.len() as u32,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description that outlives the call; a live root signature.
    unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
    signature.ok_or_else(windows::core::Error::empty)
}

/// Programs [`note`] keeps a slot for; later ones are not noted.
const SLOTS: u32 = 1024;

/// Per program slot, two words the clamp shader writes: the widest x asked
/// for, and the records that asked for more than [`MOST`].
struct Notes {
    buffer: ID3D12Resource,
    words: usize,
    /// The program of each slot, and whether it was logged.
    programs: Mutex<Vec<(String, bool)>>,
}
// SAFETY: a D3D12 buffer (free-threaded) and its mapping, which lives as
// long as the process.
unsafe impl Send for Notes {}
// SAFETY: as above.
unsafe impl Sync for Notes {}

fn notes() -> Option<&'static Notes> {
    static NOTES: OnceLock<Option<Notes>> = OnceLock::new();
    NOTES
        .get_or_init(|| {
            let (buffer, data) = crate::host::host()?.shared_buffer(u64::from(SLOTS) * 8)?;
            // SAFETY: the buffer's own mapping, before any shader writes it.
            unsafe { std::ptr::write_bytes(data, 0, SLOTS as usize * 8) };
            Some(Notes {
                buffer,
                words: data as usize,
                programs: Mutex::new(Vec::new()),
            })
        })
        .as_ref()
}

/// The notes' address and the slot of the program `hash`, for the clamp
/// ([`crate::indirect::bound_dispatch`]).
pub(crate) fn note(hash: &str) -> Option<(u64, u32)> {
    // `VICTORY_DRAW_QUICK`: a program's slot never changes once given, so
    // each thread keeps what it was told. Without it every indirect
    // dispatch took the lock below and searched the programs' names in
    // order (run 961: 2.7 thread-ms a frame of the pool).
    if crate::draw_quick::on() {
        thread_local! {
            static TOLD: std::cell::RefCell<std::collections::HashMap<String, (u64, u32)>> =
                std::cell::RefCell::new(std::collections::HashMap::new());
        }
        if let Some(told) = TOLD.with_borrow(|t| t.get(hash).copied()) {
            return Some(told);
        }
        let told = note_locked(hash)?;
        TOLD.with_borrow_mut(|t| t.insert(hash.to_owned(), told));
        return Some(told);
    }
    note_locked(hash)
}

fn note_locked(hash: &str) -> Option<(u64, u32)> {
    let n = notes()?;
    let mut programs = n.programs.lock().unwrap_or_else(|e| e.into_inner());
    let slot = match programs.iter().position(|(h, _)| h == hash) {
        Some(slot) => slot,
        None if programs.len() < SLOTS as usize => {
            programs.push((hash.to_owned(), false));
            programs.len() - 1
        }
        None => return None,
    };
    // SAFETY: a live buffer.
    Some((unsafe { n.buffer.GetGPUVirtualAddress() }, slot as u32))
}

/// Logs, once per program, those whose indirect dispatches asked for more
/// groups in x than one dispatch runs; and returns the widest x asked for
/// and the records over [`MOST`] in all so far.
pub(crate) fn report() -> (u32, u64) {
    let Some(n) = notes() else {
        return (0, 0);
    };
    let mut programs = n.programs.lock().unwrap_or_else(|e| e.into_inner());
    let (mut widest, mut over) = (0, 0);
    for (slot, (hash, logged)) in programs.iter_mut().enumerate() {
        // SAFETY: inside the mapping; words the GPU only raises (a torn
        // read is a value a little old).
        let (x, records) = unsafe {
            let words = (n.words as *const u32).add(slot * 2);
            (words.read_volatile(), words.add(1).read_volatile())
        };
        widest = widest.max(x);
        over += u64::from(records);
        if x > MOST && !*logged {
            *logged = true;
            tracing::warn!(
                program = %hash,
                widest_x = x,
                records_over = records,
                split = on(),
                "an indirect dispatch asks for more groups in x than one dispatch runs (65535); split: run in parts, else the rest is cut (logged once per program)"
            );
        }
    }
    (widest, over)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_the_groups_once() {
        assert_eq!(parts(0), [(0, 0), (65_535, 0), (131_070, 0), (196_605, 0)]);
        assert_eq!(
            parts(65_535),
            [(0, 65_535), (65_535, 0), (131_070, 0), (196_605, 0)]
        );
        assert_eq!(
            parts(65_536),
            [(0, 65_535), (65_535, 1), (131_070, 0), (196_605, 0)]
        );
        assert_eq!(
            parts(200_000),
            [
                (0, 65_535),
                (65_535, 65_535),
                (131_070, 65_535),
                (196_605, 3_395)
            ]
        );
        // Past what four parts run: cut to that.
        assert_eq!(parts(u32::MAX).map(|p| p.1), [MOST; 4]);
    }
}
