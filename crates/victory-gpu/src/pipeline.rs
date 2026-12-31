//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! The Vulkan pipelines are made from them (`crate::vkpipe`). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! The 32-byte packet after the header stays zero: titles only copy it
//! inline, which our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    pub(crate) code: *const u8,
    pub(crate) size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    pub(crate) root: This,
    /// Vertex, pixel, domain, hull, geometry.
    pub(crate) stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    pub(crate) root: This,
    pub(crate) stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Wave H8e: precomputed `BAKE_PIXEL_SHADERS` prefix match (checked once
    /// at shader creation instead of string-prefix scanning on every draw).
    pub(crate) is_bake: bool,
    pub(crate) container: Vec<u8>,
    /// [`Shader::program_name`], once asked.
    #[cfg(windows)]
    name: OnceLock<Option<Box<str>>>,
    /// It is a program of the structure builder ([`of_builder`]), once asked.
    #[cfg(windows)]
    spilled: OnceLock<bool>,
    /// Shared with the host pipelines made from it, which keep the one
    /// they were made with (a diagnostics build can translate again,
    /// `crate::reload`).
    #[cfg(windows)]
    translated: slot::Slot<Option<Arc<Translated>>>,
    /// It resolves the probes' indirect light ([`crate::ambient`]); looked
    /// for on first asking.
    #[cfg(windows)]
    resolves_light: OnceLock<bool>,
    /// Wave 38: an `ST_DS_…` program, whose indirect mesh records are X
    /// only ([`Shader::is_st_ds`]); looked for on first asking.
    #[cfg(windows)]
    is_st_ds: OnceLock<bool>,
    /// Lifted hardware ray-query TLAS root SRVs `(tlas_root_slot, table_root_slot, table_dword)`.
    #[cfg(windows)]
    tlas_srvs: OnceLock<Vec<(u8, u8, u32)>>,
    /// Wave 12B (`VICTORY_VK_RECORD_OPT`): what the vk recorder reads of
    /// the translation at every bind, found once ([`Shader::vk_facts`]),
    /// with the translation it was found for (a diagnostics build can
    /// translate again).
    #[cfg(windows)]
    vk_facts: OnceLock<(usize, crate::vklist::StageFacts)>,
    /// `VICTORY_VK_DXIL_DROP`: what is kept of the translation's DXIL when
    /// its bytes were let go ([`Shader::dxil_kept`]).
    #[cfg(windows)]
    dxil_kept: OnceLock<DxilKept>,
}

/// What the vk side needs of a translation's host DXIL
/// (`VICTORY_VK_DXIL_DROP`, on by default; `=0` keeps the bytes).
///
/// Nothing compiles the DXIL container the translation carries: its bytes only
/// key the SPIR-V translation cache, give a vertex stage its input registers,
/// and are the input of the rare rectangle-list geometry stage. A heap profile
/// of a 4K city drive (12-19) had 655 MB of translations live, a container
/// each. So the bytes are let go once these are taken from them, and the
/// rectangle stage reads the translation from the shader cache again
/// ([`Shader::dxil_bytes`]).
#[cfg(windows)]
pub(crate) struct DxilKept {
    /// The translation-cache key's program part: keys made from it are the
    /// keys the bytes gave (`victory_vk::shader::cache::Key::of_program`).
    pub(crate) program: victory_vk::shader::cache::KeyProgram,
    /// `(semantic name, index, register)` of the input signature
    /// (`vkpipe::signature_inputs`).
    pub(crate) inputs: Vec<(String, u32, u32)>,
    /// The container's length, for the logs.
    pub(crate) len: usize,
}

/// `VICTORY_VK_DXIL_DROP`. Not in a diagnostics build (it can translate a
/// shader again, `crate::reload`, and the kept part would be the old one's)
/// and not in tests (their SPIR-V fixtures are found by the DXIL bytes).
#[cfg(windows)]
fn dxil_drop() -> bool {
    cfg!(not(any(test, feature = "diagnostics"))) && crate::toggled!("VICTORY_VK_DXIL_DROP", on)
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            let hash = full.to_hex()[..16].to_owned();
            let is_bake = crate::draw::BAKE_PIXEL_SHADERS
                .iter()
                .any(|b| hash.as_str().starts_with(b));
            Arc::new(Shader {
                stage,
                hash,
                is_bake,
                container: bytes.to_vec(),
                #[cfg(windows)]
                name: OnceLock::new(),
                #[cfg(windows)]
                spilled: OnceLock::new(),
                #[cfg(windows)]
                translated: slot::Slot::new(),
                #[cfg(windows)]
                resolves_light: OnceLock::new(),
                #[cfg(windows)]
                is_st_ds: OnceLock::new(),
                #[cfg(windows)]
                dxil_kept: OnceLock::new(),
                #[cfg(windows)]
                tlas_srvs: OnceLock::new(),
                #[cfg(windows)]
                vk_facts: OnceLock::new(),
            })
        })
        .clone()
}

/// Calls `f` with every shader seen (tests).
#[cfg(all(test, windows))]
pub(crate) fn each_shader(f: &mut dyn FnMut(&Arc<Shader>)) {
    let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders.iter().flat_map(HashMap::values).for_each(f);
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
}

#[cfg(windows)]
impl Shader {
    /// Lifted hardware ray-query TLAS bindings `(tlas_root_slot, table_root_slot, table_dword)`.
    pub(crate) fn tlas_srvs(&self) -> &[(u8, u8, u32)] {
        self.tlas_srvs
            .get_or_init(|| victory_shader::emit::ray_queries(&self.container).tlas_srvs)
    }

    /// Whether its program is the one that resolves the probes' indirect
    /// light (its name is in the container).
    /// The program's name, if its container holds one (`CS_…`, `PS_…`,
    /// `VS_…`: the first such run of identifier bytes; diagnostics).
    pub(crate) fn program_name(&self) -> Option<String> {
        self.name
            .get_or_init(|| self.find_name())
            .as_deref()
            .map(str::to_owned)
    }

    fn find_name(&self) -> Option<Box<str>> {
        let c = &self.container;
        let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        (0..c.len().saturating_sub(4)).find_map(|i| {
            let p = &c[i..i + 3];
            if !(p == b"CS_" || p == b"PS_" || p == b"VS_") || (i > 0 && ident(c[i - 1])) {
                return None;
            }
            let end = c[i..]
                .iter()
                .position(|&b| !ident(b))
                .map_or(c.len(), |n| i + n);
            (end - i >= 8).then(|| String::from_utf8_lossy(&c[i..end]).into())
        })
    }

    pub(crate) fn resolves_light(&self) -> bool {
        *self.resolves_light.get_or_init(|| {
            self.container
                .windows(crate::ambient::PROGRAM.len())
                .any(|w| w == crate::ambient::PROGRAM)
        })
    }

    /// Wave 38 (`VICTORY_VK_MESH_DIRECT`): whether it is one of the
    /// console's `ST_DS_…` programs (`ST_DS_TerrainTransform_…`,
    /// `ST_DS_CascadeShadows_PNTriTexture_…`, ...), whose indirect mesh
    /// records are one-dimensional: terrain's `CS_CalcChunkOffsets` writes
    /// them as `(X, 0, 0, 0)`, so they need the clamp's Y = Z = 1. Its name
    /// in the container, or the hash of one of the six
    /// `ST_DS_TerrainTransform` shaders of Objective 2 (runs 2323/2326).
    pub(crate) fn is_st_ds(&self) -> bool {
        *self
            .is_st_ds
            .get_or_init(|| is_st_ds_of(&self.hash, &self.container))
    }
}

/// The 16-digit hash prefixes ([`Shader::hash`]) of the six
/// `ST_DS_TerrainTransform` shaders (Objective 2, `VICTORY_VK_SKIP_PROGRAMS`
/// in run 2323).
#[cfg(windows)]
const ST_DS_TERRAIN_HASHES: [&str; 6] = [
    "b9ed861b", "1fa95eef", "56a84ca7", "795eb95b", "4e373e75", "08455ef9",
];

/// [`Shader::is_st_ds`] of a shader with `hash` and `container`.
#[cfg(windows)]
fn is_st_ds_of(hash: &str, container: &[u8]) -> bool {
    container.windows(6).any(|w| w == b"ST_DS_")
        || ST_DS_TERRAIN_HASHES.iter().any(|h| hash.starts_with(h))
        || (mirror_yz_on() && is_mirror_ms_of(container))
}

/// The mirror's mesh program (`MS_VS_MirrorReflection…`): its culling pass
/// writes the indirect mesh records as `(X, 0, 0)` too, so without the
/// clamp's Y = Z = 1 the mirror draws nothing (black mirrors).
#[cfg(windows)]
const MIRROR_MS: &[u8] = b"MS_VS_MirrorReflection";

/// Whether `container` names the mirror's mesh program ([`MIRROR_MS`]).
#[cfg(windows)]
fn is_mirror_ms_of(container: &[u8]) -> bool {
    container.windows(MIRROR_MS.len()).any(|w| w == MIRROR_MS)
}

/// `VICTORY_VK_MESH_YZ_MIRROR` (default on; `=0`: only `ST_DS_…` programs
/// get the clamp, as before): `MS_VS_MirrorReflection` pipelines' indirect
/// mesh calls go through the Y = Z = 1 clamp. Read at each pipeline's first
/// asking.
#[cfg(windows)]
fn mirror_yz_on() -> bool {
    crate::toggled!("VICTORY_VK_MESH_YZ_MIRROR", on)
}

/// Wave 38: whether title pipeline `this` has an `ST_DS_…` stage
/// ([`Shader::is_st_ds`]): its indirect mesh calls go through the clamp
/// (Y = Z = 1). Found once per pipeline.
#[cfg(windows)]
pub(crate) fn mesh_yz_fix(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    *p.yz_fix
        .get_or_init(|| p.shaders.iter().any(|s| s.is_st_ds()))
}

#[cfg(windows)]
impl Shader {
    /// Wave 12B: the vk recorder's facts of the translation
    /// ([`crate::vklist::StageFacts`]), found at first asking. `None`
    /// without a translation, or when the translation is no longer the one
    /// they were found for (diagnostics' translate-again): the caller then
    /// reads the translation as before.
    #[cfg(windows)]
    pub(crate) fn vk_facts(&self) -> Option<&crate::vklist::StageFacts> {
        let t = self.translated()?;
        let key = Arc::as_ptr(t) as usize;
        let (k, f) = self
            .vk_facts
            .get_or_init(|| (key, crate::vklist::StageFacts::of(t)));
        (*k == key).then_some(f)
    }

    /// What is kept of the translation's DXIL when its bytes were let go
    /// (`VICTORY_VK_DXIL_DROP`); `None` while `translated().host.dxil` has
    /// them.
    pub(crate) fn dxil_kept(&self) -> Option<&DxilKept> {
        self.dxil_kept.get()
    }

    /// The translation's DXIL container: the translation's own bytes, or
    /// (`VICTORY_VK_DXIL_DROP`) read from the shader cache again.
    pub(crate) fn dxil_bytes(&self) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        let t = self.translated().ok_or("the shader does not translate")?;
        if self.dxil_kept().is_none() {
            return Ok(std::borrow::Cow::Borrowed(&t.host.dxil));
        }
        crate::shader_cache::host_shader(&self.container).map(|h| h.dxil.into())
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once (per translator, in diagnostics builds).
    pub(crate) fn translated(&self) -> Option<&Arc<Translated>> {
        self.translated
            .get_or_init(|| {
                let (t, _) = (
                    victory_vk::shader::times::Began::now(),
                    victory_shader::phase::take(),
                );
                #[allow(unused_mut)]
                let mut done = translate(&self.container);
                victory_vk::shader::times::note(
                    victory_vk::shader::times::Work::Translate,
                    t,
                    &self.hash,
                    self.container.len(),
                    || format!("{} {}", self.stage, crate::vkpipe::phases_said()),
                );
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                match &done {
                    #[cfg(feature = "diagnostics")]
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        halves = t.host.half_views.len(),
                        // The names an Aftermath crash dump gives it (`aftermath_hash.rs`).
                        digest = %crate::aftermath_hash::digest(&t.host.dxil),
                        aftermath = %crate::aftermath_hash::aftermath(&t.host.dxil),
                        "shader translated"
                    ),
                    #[cfg(not(feature = "diagnostics"))]
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                // `VICTORY_VK_DXIL_DROP`: the container's bytes go, what the
                // vk side reads of them stays ([`DxilKept`]).

                if let Ok(t) = &mut done
                    && dxil_drop()
                    && !t.host.dxil.is_empty()
                {
                    let kept = DxilKept {
                        program: victory_vk::shader::cache::KeyProgram::new(&t.host.dxil),
                        inputs: crate::vkpipe::signature_inputs(&t.host.dxil),
                        len: t.host.dxil.len(),
                    };
                    if self.dxil_kept.set(kept).is_ok() {
                        t.host.dxil = Vec::new();
                    }
                }

                done.ok().map(Arc::new)
            })
            .as_ref()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    // The program that was translated: the first of its stage (an export
    // program only where the container has no vertex program).
    let used = programs
        .into_iter()
        .find(|p| p.stage == host.stage)
        .map(|p| p.used)
        .unwrap_or_default();
    Ok(Translated { host, used, stores })
}

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    *shader.spilled.get_or_init(|| {
        let Ok(c) = Container::parse(&shader.container) else {
            return false;
        };
        c.part(FourCC::DXIL)
            .and_then(|part| victory_shader::native_programs(part.data).ok())
            .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
    })
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// One of the ray-tracing structure builder's (its stages run all or
    /// none: they store through root views with no size).
    #[cfg(windows)]
    builder: bool,
    /// Wave 38: it has an `ST_DS_…` stage ([`mesh_yz_fix`]); found on
    /// first asking.
    #[cfg(windows)]
    yz_fix: OnceLock<bool>,
    /// What a draw asks of it, for every recording ([`draw_facts`]). (Apart:
    /// two lines that most pipelines, never drawn, do without.)
    #[cfg(windows)]
    draw_facts: OnceLock<Option<Box<crate::vklist::KeptFacts>>>,
    /// Its translated stages and compile-pool tickets (`vkpipe`).
    vk: Option<crate::vkpipe::VkPso>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Monotonic generation bumped whenever any title [`Pipeline`] COM object is
/// dropped. Cross-list recording caches key on this so a freed PSO pointer
/// reused by a new allocation can never alias a stale entry.
#[cfg(windows)]
static PSO_DESTROY_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
#[inline]
pub(crate) fn destroy_gen() -> u64 {
    PSO_DESTROY_GEN.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(windows)]
impl Drop for Pipeline {
    fn drop(&mut self) {
        PSO_DESTROY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// The vk side of the title's pipeline `this` (`None`: not made under vk).
#[cfg_attr(not(test), allow(dead_code))] // P5's recorder is its caller
pub(crate) fn vk_of<'a>(this: This) -> Option<&'a crate::vkpipe::VkPso> {
    if this.is_null() {
        return None;
    }
    pipeline(this).vk.as_ref()
}

/// P5, vk-lead 12-02: the shaders of title pipeline `this`, one per stage it
/// has (vertex, pixel, geometry, or the one compute shader). Their
/// translations carry each stage's user-data map, which the vk recorder
/// (`vklist`) fills per draw and dispatch; `VkPso` holds only the layouts.
pub(crate) fn shaders_of<'a>(this: This) -> &'a [Arc<Shader>] {
    if this.is_null() {
        return &[];
    }
    &pipeline(this).shaders
}

/// What `make` finds of pipeline `this`, found once and kept as long as it. (All
/// that it is found from is made with the pipeline or once: its state, its
/// shaders and their translations.)
#[cfg(windows)]
pub(crate) fn draw_facts<'a>(
    this: This,
    make: impl FnOnce() -> Option<crate::vklist::KeptFacts>,
) -> Option<&'a crate::vklist::KeptFacts> {
    if this.is_null() {
        return None;
    }
    pipeline(this)
        .draw_facts
        .get_or_init(|| make().map(Box::new))
        .as_deref()
}

/// Tests: the translation of a shader the title would pass as `bytes` of
/// `stage`, as if it had been made (a pipeline created from the same bytes
/// takes it, without a console container to translate).
#[cfg(all(test, windows))]
pub(crate) fn prime_translation(stage: &'static str, bytes: &[u8], t: Translated) {
    let _ = shader(stage, bytes)
        .translated
        .get_or_init(|| Some(Arc::new(t)));
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // Read first: every bind of every list comes here, and only the first one
    // of a pipeline has anything to write.
    if p.bound.load(Relaxed) || p.bound.swap(true, Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
        #[cfg(feature = "diagnostics")]
        crate::capture::first_bound(&shader.hash);
    }
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    vk_state: Option<victory_decode::pso::PsoState>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    // Under vk: translated at create, compute pipelines asked for at once.
    let vk = crate::vkpipe::make(&shaders, vk_state);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        yz_fix: OnceLock::new(),
        #[cfg(windows)]
        draw_facts: OnceLock::new(),
        vk,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders, // The plain description carries no state.
        None, iid, out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    pub(crate) size: usize,
    pub(crate) stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
pub(crate) fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state is read for the Vulkan pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        at += size;
    }
    // The stream's state, read by victory-decode.
    // SAFETY: the stream the title passes, `size` bytes of subobjects.
    let vk_state = crate::vkpipe::wanted()
        .then(|| unsafe { crate::vkpipe::read_stream(desc.stream, desc.size) });
    hand_out(shaders, vk_state, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
pub(crate) extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
pub(crate) static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub mod cache_dir;
#[cfg(windows)]
pub use cache_dir::use_pipeline_cache;

#[cfg(windows)]
mod slot;
#[cfg(windows)]
pub mod vk_cover;
#[cfg(windows)]
pub mod vk_list;
#[cfg(windows)]
pub mod vk_warm;
// The pipelines that crash the driver: a warm finds them, a run leaves them out.
#[cfg(windows)]
pub mod warm_bad;
// What the pipeline blob was warmed for (`victory warm --status`).
#[cfg(windows)]
pub mod warm_stamp;

/// `victory warm --vk`: compiles the vk pipelines of a list ([`vk_list`]:
/// the last vk runs' record or a preset) into the driver's blob
/// ([`vk_warm::run`]), and says what it did. `ctl` can stop it early (what
/// is made is kept) and hears of the list's core records. Needs
/// `VICTORY_BACKEND=vk` set before anything asks for the backend, and the
/// shader and pipeline folders set. A build without `vk` refuses.
#[cfg(windows)]
pub fn warm_vk(
    text: &str,
    progress: &dyn Fn(usize, usize, usize),
    ctl: &WarmControl,
) -> std::io::Result<String> {
    let r = vk_warm::run(text, progress, ctl)?;
    let stopped = if r.stopped {
        format!(
            "; stopped early at {}/{} (what was made is kept)",
            r.made, r.records
        )
    } else {
        String::new()
    };
    // (what this warm translated; a shader the cache had says nothing)
    let (through, left) = victory_shader::ssa::counts();
    Ok(format!(
        "records {} (broken {}), asked: compute {} graphics {} created {}, refused {}, failed {}; {} already cached; shader libraries primed {} ({} already cached), {} shared, {} failed; {} threads; {} MB on disk; {:.1} s{stopped}\nvk ssa       {through} shaders translated through the SSA passes, {left} left without them\nvk time      {}",
        r.records,
        r.broken,
        r.compute,
        r.graphics,
        r.created,
        r.refused,
        r.failed,
        r.cached,
        r.primed,
        r.prime_hits,
        r.prime_seen,
        r.prime_failed,
        r.threads,
        r.blob_bytes >> 20,
        r.elapsed.as_secs_f64(),
        r.times
    ))
}

/// Makes the vk backend now (a command that translates shaders offline
/// calls it, so the translator's host settings, the card's wave size, are
/// what a run's are and its translations are keyed the same). Needs
/// the pipeline folder set first.
#[cfg(windows)]
pub fn init_vk_host() -> Result<(), String> {
    crate::backend::vk()
        .map(|_| ())
        .ok_or_else(|| "no Vulkan backend: no card here makes it".into())
}

/// What a caller can say to a warm ([`warm_vk`]) and hear from it.
#[cfg(windows)]
pub use vk_warm::{Control as WarmControl, Journal as WarmJournal, Made as WarmMade};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    // Wave 38: `ST_DS_…` programs by name in the container (terrain, cascade shadows, any other),
    // or by the six terrain hashes; nothing else.
    #[cfg(windows)]
    #[test]
    fn vk_cpu_st_ds_programs_are_found_by_name_or_terrain_hash() {
        let other = "0123456789abcdef";
        let named = |n: &[u8]| [&b"\0\0MS_"[..], n, b"\0more"].concat();
        assert!(is_st_ds_of(other, &named(b"ST_DS_TerrainTransform_1a2b")));
        assert!(is_st_ds_of(
            other,
            &named(b"ST_DS_CascadeShadows_PNTriTexture_99")
        ));
        assert!(is_st_ds_of(other, &named(b"ST_DS_Unseen")));
        assert!(!is_st_ds_of(other, &named(b"MS_Grass_ST_D")));
        assert!(!is_st_ds_of(other, &named(b"PS_TexturedDeferred_11edf958")));
        assert!(!is_st_ds_of(other, b""));
        for h in ST_DS_TERRAIN_HASHES {
            assert!(is_st_ds_of(&format!("{h}00112233"), b"no name"), "{h}");
        }
        assert!(!is_st_ds_of("b9ed861c00112233", b"no name"));
        // The mirror's mesh program gets the clamp too (black mirrors).
        assert!(is_mirror_ms_of(&named(b"VS_MirrorReflection_77f4")));
        assert!(is_st_ds_of(other, &named(b"VS_MirrorReflection_77f4")));
        assert!(!is_mirror_ms_of(&named(b"PS_MirrorReflection_77f4")));
        // Memoized on the shader.
        let s = shader("mesh", &named(b"ST_DS_TerrainTransform_w38test"));
        assert!(s.is_st_ds() && s.is_st_ds());
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
    }
}
