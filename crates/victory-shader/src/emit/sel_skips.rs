//! Selective skips (`VICTORY_WAVE_SELECTIVE_SKIPS`, on by default; `=0` off, part of the
//! translation through `TRANSLATION_SWITCHES`): a console wave64 compute program on a host of
//! 32-lane waves whose cross-lane code sits where not every lane runs, with only the skips
//! (`s_cbranch_execz`) around that code left out, rather than every skip
//! ([`ir::without_skips`], `deep`).
//!
//! The deep form makes nearly the whole body code every lane runs. On the large shadow and
//! lighting programs that predicates every texture fetch the console's waves branch around
//! when no lane wants them (`CS_ShadowRenderTiledCascades`: 161 skips down to 34 branches,
//! all 137 fetches run by every wave). Here the lowering names the blocks where the two host
//! waves must meet (`lower::take_needs`), the skips whose regions hold them are left out (an
//! outer one with an inner one), and so on until it translates, as `super::program::widen` does
//! with wave-wide branches. The other skips stay. If that does not translate, the caller
//! takes the deep form as before.

use super::{HostShader, emit_program, lower};
use crate::dxbc::Container;
use crate::native::NativeProgram;
use crate::{ShaderError, io, ir, resource, structure};

/// Whether the selective form is tried (`VICTORY_WAVE_SELECTIVE_SKIPS`, default on).
pub(super) fn on() -> bool {
    std::env::var_os("VICTORY_WAVE_SELECTIVE_SKIPS").is_none_or(|v| v != "0")
}

/// The skips to leave out of `p` for blocks `needs`: of `regions` ([`ir::skip_regions`]),
/// those not yet in `out` whose regions hold one of them.
pub(super) fn around(regions: &[(usize, Vec<bool>)], out: &[usize], needs: &[usize]) -> Vec<usize> {
    regions
        .iter()
        .filter(|(b, inside)| {
            !out.contains(b)
                && needs
                    .iter()
                    .any(|&x| inside.get(x).copied().unwrap_or(false))
        })
        .map(|(b, _)| *b)
        .collect()
}

/// `p` translated with only the skips around its cross-lane code left out, and those skips.
/// `None` if it does not come to a translation for host waves (the deep form is next), or if it
/// sends lanes into more loops they may never leave than `p` has (`traps`,
/// [`structure::Structured::traps`]).
pub(super) fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    traps: usize,
    why: bool,
) -> Option<(HostShader, Option<u32>, Vec<usize>)> {
    let (r, out) = select(p, why, |q| {
        let st = structure::structure_stripped(q).ok()?;
        if st.traps() > traps {
            return None;
        }
        let io = io::raise(q, native).ok()?;
        let res = resource::track(q, &native.layout, native.stage, Some(&st)).ok()?;
        Some(emit_program(c, native, q, &st, &io, &res))
    })?;
    Some((r.0, r.1, out))
}

/// The loop of [`emit`], with `attempt` the translation of one form (`None`: no translation
/// of it at all). Gives the translation and the skips left out.
pub(super) fn select<T>(
    p: &ir::Program,
    why: bool,
    mut attempt: impl FnMut(&ir::Program) -> Option<Result<(T, Option<u32>), ShaderError>>,
) -> Option<((T, Option<u32>), Vec<usize>)> {
    let regions = ir::skip_regions(p, true);
    if regions.is_empty() {
        return None;
    }
    let mut out: Vec<usize> = Vec::new();
    // (each round leaves out at least one more skip)
    for round in 1..=regions.len() + 1 {
        let q = if out.is_empty() {
            p.clone()
        } else {
            ir::without_skips_at(p, &out)?
        };
        lower::take_needs();
        let r = attempt(&q);
        let needs = lower::take_needs();
        match r? {
            Ok((shader, wave)) if wave != Some(64) => {
                if why {
                    eprintln!(
                        "WAVE64-SELECTIVE {} of {} skips left out ({round} translations)",
                        out.len(),
                        regions.len()
                    );
                }
                return Some(((shader, wave), out));
            }
            Ok(_) => {}
            Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || what == lower::LANE_MASK => {}
            Err(e) => {
                if why {
                    eprintln!("WAVE64-SELECTIVE stopped: {e}");
                }
                return None;
            }
        }
        let more = around(&regions, &out, &needs);
        if more.is_empty() {
            if why {
                eprintln!(
                    "WAVE64-SELECTIVE stopped with {} skips left out: no skip around {needs:?}",
                    out.len()
                );
            }
            return None;
        }
        out.extend(more);
    }
    None
}
