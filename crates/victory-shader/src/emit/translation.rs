//! A container translated: the console program read, in the form this host translates.

use super::*;

/// Translates the vertex, geometry, pixel, compute or mesh program of a
/// console shader container.
///
/// A program refused because the first half of an interpolation is read as
/// data is translated once more with first halves evaluated as the pair
/// they start (`lower::with_first_half_pairs`), and only such a program:
/// with that on for every program, 8,551 pixel programs of the title that
/// already translated came out changed (an extra evaluation in each), for
/// the sake of 9 that did not translate.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _span = crate::phase::enter(crate::phase::Phase::Parse);
    if spirv_host() {
        kept::forget();
    }
    // T3.4 P4: the program's own overrides, if the file names it.
    let out = overrides::with_program(container, || translate_here(container));
    if spirv_host() {
        match out {
            Ok(_) => kept::finish(container),
            Err(_) => kept::forget(),
        }
    }
    out
}

static SPIRV_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The host makes its programs from SPIR-V (`emit_spirv`), never from the
/// DXIL [`translate`] gives: that names the program in caches and carries its
/// signatures, nothing more. The module lowered is then kept for
/// [`crate::emit_spirv::translate_spirv`] ([`kept`]). Set before the first
/// translation.
pub fn set_spirv_host(on: bool) {
    SPIRV_HOST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_spirv_host`].
pub fn spirv_host() -> bool {
    SPIRV_HOST.load(std::sync::atomic::Ordering::Relaxed)
}

fn translate_here(container: &[u8]) -> Result<HostShader, ShaderError> {
    if !hw_rt() {
        return translate_or_first_halves(container);
    }
    // With hardware ray tracing: what became of the program's ray queries,
    // for [`ray_queries`] (the last program lowered is the one returned).
    LAST_RAY_QUERIES.take();
    let out = translate_or_first_halves(container);
    let rq = LAST_RAY_QUERIES.take();
    if out.is_ok() {
        ray_query_book()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(container::hash(container), rq);
    }
    out
}

fn translate_or_first_halves(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        other => other,
    }
}

/// Brings a console program into the form this host translates, where one differs from the
/// program as the title has it: on a host of 32-lane waves the water light's tile lists take
/// a slot a lane ([`water_tile_slots`]), and on any host the atmosphere's tile lists hold only
/// tiles of the picture ([`ray_tile_rows`]). [`translate`] does this itself; a caller that parses
/// the container and calls [`emit`] calls this first. Returns whether the program changed.
pub fn host_form(c: &Container, native: &mut NativeProgram) -> bool {
    match c.digest {
        water_tile_slots::CONTAINER => {
            lower::host_max_wave() == 32
                && water_tile_slots::on()
                && water_tile_slots::rewrite(native)
        }
        ray_tile_rows::CONTAINER => ray_tile_rows::on() && ray_tile_rows::rewrite(native),
        _ => false,
    }
}

fn translate_plain(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    // A vertex shader compiled for a geometry shader's pipelines is an
    // export program; where its container has the plain vertex program
    // too, that one feeds the host's geometry stage just as well.
    let mut programs = crate::native_programs(dxil.data)?;
    let mut native = programs
        .iter()
        .position(translated_first)
        .or_else(|| programs.iter().position(|p| p.stage == HwStage::Es))
        .map(|i| programs.swap_remove(i))
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, geometry, pixel, compute or mesh program",
        })?;
    // The water light's tile lists on a host of 32-lane waves: a slot a lane
    // ([`water_tile_slots`]), so no tile is lost between the two host waves of a group.
    host_form(&c, &mut native);
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// The programs [`translate`] takes before an export program.
pub fn translated_first(p: &NativeProgram) -> bool {
    matches!(
        p.stage,
        HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs
    )
}
