//! A container translated: the root signature's budget, the console program read, `dxc`'s clean-up
//! passes where they are asked for, and bitcode taken out of a container and put back.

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
/// signatures, nothing more. DXC's passes and its validator are then left out
/// ([`opt_key`] says so in the key), and the module lowered is kept for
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
        return translate_budgeted(container);
    }
    // With hardware ray tracing: what became of the program's ray queries,
    // for [`ray_queries`] (the last program lowered is the one returned).
    LAST_RAY_QUERIES.take();
    let out = translate_budgeted(container);
    let rq = LAST_RAY_QUERIES.take();
    if out.is_ok() {
        ray_query_book()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(container::hash(container), rq);
    }
    out
}

fn translate_budgeted(container: &[u8]) -> Result<HostShader, ShaderError> {
    within_root_budget(translate_unbudgeted(container)?, || {
        translate_unbudgeted(container)
    })
}

/// `VICTORY_RECORD_ROOTS`: a translation whose root dwords pass its stage's
/// budget ([`STAGE_ROOT_DWORDS`] for a graphics stage, all of
/// [`ROOT_SIGNATURE_DWORDS`] for compute) is made again with fewer root views
/// of tables: P's last first, then K's (`lower::raw_cbv::with_view_limits`;
/// a view left out is read from its table as without the switch). The same
/// program always comes out the same.
fn within_root_budget(
    mut sh: HostShader,
    again: impl Fn() -> Result<HostShader, ShaderError>,
) -> Result<HostShader, ShaderError> {
    if !record_roots_on() {
        return Ok(sh);
    }
    let budget = if sh.stage == HwStage::Cs {
        ROOT_SIGNATURE_DWORDS
    } else {
        STAGE_ROOT_DWORDS
    };
    let places = |slots: &[u8], first: u8| -> Vec<u32> {
        let mut v: Vec<u32> = slots
            .iter()
            .filter(|&&s| (first..first + 16).contains(&s))
            .map(|&s| u32::from(s - first))
            .collect();
        v.sort_unstable();
        v
    };
    while sh.root_dwords(true) > budget {
        let mut k = places(&sh.root_cbvs, ROOT_CBV0);
        let mut p = places(&sh.root_srvs, ROOT_SRV0);
        if k.is_empty() && p.is_empty() {
            break;
        }
        // Each view left out saves its 2 dwords (the last one the
        // parameters' 2 too; a constant buffer back in its table may need
        // the rows' 2, which the next turn sees).
        let over = sh.root_dwords(true) - budget;
        for _ in 0..over.div_ceil(2) {
            if p.pop().is_none() {
                k.pop();
            }
        }
        let limit = |v: &[u32]| v.last().map_or(0, |&last| last + 1);
        sh = lower::raw_cbv::with_view_limits((limit(&k), limit(&p)), &again)?;
    }
    Ok(sh)
}

fn translate_unbudgeted(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        other => other,
    }
}

/// Brings a console program into the form this host translates, where one differs from the
/// program as the title has it: on a host of 32-lane waves the water light's tile lists take
/// a slot a lane ([`water_tile_slots`]). [`translate`] does this itself; a caller that parses
/// the container and calls [`emit`] calls this first. Returns whether the program changed.
pub fn host_form(c: &Container, native: &mut NativeProgram) -> bool {
    lower::host_max_wave() == 32
        && c.digest == water_tile_slots::CONTAINER
        && water_tile_slots::on()
        && water_tile_slots::rewrite(native)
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

/// The optimiser's passes (`dxopt` options), when there are any.
///
/// The translator writes one module per program straight from the console
/// code: every register a value, every access its own handle, its own
/// bounds and its own constant-buffer row. LLVM's passes (DXC's, in
/// `dxcompiler.dll`) fold that before the driver sees it; the driver's
/// compile time follows the module's size. `VICTORY_DXIL_OPT`:
/// - unset or `1`: [`DEFAULT_PASSES`] for compute, mesh and vertex
///   programs. Pixel programs keep their module: the passes may move an
///   implicit-derivative sample into a branch (instcombine sinks single
///   uses), and their modules are small.
/// - `all`: the same for pixel programs too.
/// - `0`: no passes, the module as written.
/// - `-pass -pass ...`: these passes instead, for every stage but pixel.
///
/// A module the passes fail on, or whose result `dxil.dll`'s validator
/// refuses, stays as written; so does every module when `dxcompiler.dll`
/// or `dxil.dll` is missing ([`Dxc::default_path`]). Part of the
/// translation: a shader cache must key on [`opt_key`].
#[cfg(windows)]
fn opt_passes() -> Option<&'static (Vec<String>, bool)> {
    static PASSES: std::sync::OnceLock<Option<(Vec<String>, bool)>> = std::sync::OnceLock::new();
    PASSES
        .get_or_init(|| {
            let v = std::env::var("VICTORY_DXIL_OPT").ok();
            let list = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
            match v.as_deref().map(str::trim) {
                Some("0") => None,
                Some("all") => Some((list(DEFAULT_PASSES), true)),
                Some(custom) if custom.starts_with('-') => Some((list(custom), false)),
                _ => Some((list(DEFAULT_PASSES), false)),
            }
        })
        .as_ref()
}

#[cfg(not(windows))]
fn opt_passes() -> Option<&'static (Vec<String>, bool)> {
    None
}

/// The passes [`optimized`] runs by default. No pass here duplicates or
/// moves calls with effects (every wave operation is declared so) into
/// other control flow: no jump threading, no loop unswitching.
pub const DEFAULT_PASSES: &str = "-simplifycfg -early-cse -instcombine -gvn -licm -sccp -instcombine -simplifycfg -adce -globaldce";

/// What the optimiser setting adds to a translation's identity: the passes,
/// whether pixel programs take them, and the `dxcompiler.dll` that runs them
/// (its size: another DXC may optimise differently); `off`; or `spirv` on a
/// host that runs none of the DXIL ([`set_spirv_host`]).
pub fn opt_key() -> String {
    if spirv_host() {
        return "spirv".into();
    }
    match opt_passes() {
        Some((p, all)) => {
            #[cfg(windows)]
            let dll = dxc::Dxc::default_path()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |m| m.len());
            #[cfg(not(windows))]
            let dll = 0;
            format!("[{}] pixel={all} dxc={dll}", p.join(" "))
        }
        None => "off".into(),
    }
}

/// Modules the optimiser made smaller, and those it left as written after
/// a failure (pass or validation).
pub static OPT_COUNTS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `shader` after [`opt_passes`], validated and signed; as it was when
/// there are none, when its stage keeps its module, or on any failure.
#[cfg(windows)]
pub(super) fn optimized(mut shader: HostShader) -> HostShader {
    use std::cell::RefCell;
    let _span = crate::phase::enter(crate::phase::Phase::DxilOpt);
    // (a program lowered for its SPIR-V has no DXIL to optimise)
    if spirv_host() || shader.dxil.is_empty() {
        return shader;
    }
    let Some((passes, all)) = opt_passes() else {
        return shader;
    };
    if shader.stage == HwStage::Ps && !all {
        return shader;
    }
    thread_local! {
        static TOOLS: RefCell<Option<Option<(dxc::Dxc, validator::Validator)>>> = const { RefCell::new(None) };
    }
    TOOLS.with(|t| {
        let mut t = t.borrow_mut();
        let tools = t.get_or_insert_with(|| {
            let dxc = dxc::Dxc::load(dxc::Dxc::default_path().as_deref()).ok()?;
            let v =
                validator::Validator::load(validator::Validator::default_path().as_deref()).ok()?;
            Some((dxc, v))
        });
        let Some((dxc, v)) = tools.as_mut() else {
            return;
        };
        let passes: Vec<&str> = passes.iter().map(String::as_str).collect();
        let done = dxc
            .optimize(&shader.dxil, &passes)
            .ok()
            .and_then(|code| with_bitcode(&shader.dxil, &code))
            .and_then(|mut c| v.validate(&mut c).ok().map(|()| c));
        match done {
            Some(c) => {
                shader.dxil = c;
                OPT_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            None => {
                OPT_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    shader
}

#[cfg(not(windows))]
pub(super) fn optimized(shader: HostShader) -> HostShader {
    shader
}

thread_local! {
    static SALT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Makes this thread's translations carry `salt` in their module (an
/// `llvm.ident` string; `None`: nothing). Only for timing pipeline
/// compiles: a driver's shader cache keys on the module, and salted bytes
/// are new to it.
pub fn set_salt(salt: Option<u32>) {
    SALT.with(|s| s.set(salt));
}

pub(super) fn salt() -> Option<u32> {
    SALT.with(std::cell::Cell::get)
}

/// `container` (one of ours) with the parts rebuilt by `f` (fourcc and
/// data in, data out) and hashed again.
fn rebuild(container: &[u8], mut f: impl FnMut(&[u8; 4], &[u8]) -> Vec<u8>) -> Option<Vec<u8>> {
    let c = Container::parse(container).ok()?;
    let data: Vec<([u8; 4], Vec<u8>)> = c
        .parts
        .iter()
        .map(|p| (p.fourcc.0, f(&p.fourcc.0, p.data)))
        .collect();
    let parts: Vec<(&[u8; 4], &[u8])> = data.iter().map(|(k, d)| (k, &d[..])).collect();
    Some(container::build(&parts))
}

/// The LLVM bitcode of a translated container's `DXIL` part.
pub fn bitcode(container: &[u8]) -> Option<Vec<u8>> {
    let c = Container::parse(container).ok()?;
    let d = c.part(FourCC::DXIL)?.data;
    let offset = u32::from_le_bytes(d.get(16..20)?.try_into().ok()?) as usize;
    let size = u32::from_le_bytes(d.get(20..24)?.try_into().ok()?) as usize;
    d.get(8 + offset..8 + offset + size).map(<[u8]>::to_vec)
}

/// A translated container with `code` (LLVM bitcode) in place of its
/// module, hashed again (not signed: a validator signs it).
pub fn with_bitcode(container: &[u8], code: &[u8]) -> Option<Vec<u8>> {
    rebuild(container, |k, d| {
        if k != b"DXIL" || d.len() < 24 {
            return d.to_vec();
        }
        let mut out = Vec::with_capacity(24 + code.len());
        out.extend(&d[0..4]);
        out.extend((((24 + code.len()) / 4) as u32).to_le_bytes());
        out.extend(&d[8..20]);
        out.extend((code.len() as u32).to_le_bytes());
        out.extend(code);
        out
    })
}
