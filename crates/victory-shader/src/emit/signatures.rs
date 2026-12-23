//! What the container says of a program's inputs and outputs: its signature parts, and the
//! interpolation modes of its `PSV0`.

use super::*;

/// One element's interpolation mode as the console's `PSV0` declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ConsoleMode {
    /// PSV semantic kind (the DXIL one: 0 arbitrary, 3 position...).
    kind: u8,
    name: String,
    index: u32,
    mode: u8,
}

/// The interpolation modes the console's `PSV0` (runtime info version 1 on)
/// declares for its inputs, outputs and per-primitive outputs, one entry
/// per semantic index (an element of several rows gives each its own).
pub(super) fn console_modes(psv: &[u8]) -> Option<[Vec<ConsoleMode>; 3]> {
    use crate::dxbc::u32_at;
    let size = u32_at(psv, 0).ok()? as usize;
    let info = psv.get(4..4 + size)?;
    if size < 36 {
        return None;
    }
    let counts = [info[28], info[29], info[30]];
    let mut at = 4 + size;
    let resources = u32_at(psv, at).ok()? as usize;
    at += 4;
    if resources > 0 {
        at += 4 + resources * u32_at(psv, at).ok()? as usize;
    }
    let len = u32_at(psv, at).ok()? as usize;
    let strings = psv.get(at + 4..at + 4 + len)?;
    at += 4 + len;
    let len = u32_at(psv, at).ok()? as usize;
    let indices = (0..len)
        .map(|k| u32_at(psv, at + 4 + 4 * k).ok())
        .collect::<Option<Vec<u32>>>()?;
    at += 4 + 4 * len;
    let mut out: [Vec<ConsoleMode>; 3] = Default::default();
    if counts.iter().all(|&n| n == 0) {
        return Some(out);
    }
    let stride = u32_at(psv, at).ok()? as usize;
    at += 4;
    if stride < 14 {
        return None;
    }
    for (list, &count) in out.iter_mut().zip(&counts) {
        for _ in 0..count {
            let e = psv.get(at..at + stride)?;
            at += stride;
            let name_at = u32_at(e, 0).ok()? as usize;
            let index_at = u32_at(e, 4).ok()? as usize;
            let (rows, kind, mode) = (e[8], e[11], e[13]);
            let name = strings.get(name_at..)?.split(|&b| b == 0).next()?;
            for r in 0..usize::from(rows) {
                list.push(ConsoleMode {
                    kind,
                    name: String::from_utf8_lossy(name).into_owned(),
                    index: *indices.get(index_at + r)?,
                    mode,
                });
            }
        }
    }
    Some(out)
}

/// The console's mode for `e`, if it declares one: arbitrary semantics by
/// name and index, system values by kind and index.
pub(super) fn console_mode(list: &[ConsoleMode], e: &container::SigElement) -> Option<u8> {
    list.iter()
        .find(|m| {
            m.index == e.index
                && m.kind == e.kind
                && (m.kind != 0 || m.name.eq_ignore_ascii_case(&e.name))
        })
        .map(|m| m.mode)
        .filter(|&m| m != 0)
}

/// The rows of an `ISG1`/`OSG1` part.
pub(super) fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}
