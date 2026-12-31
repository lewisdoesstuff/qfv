//! A stage's SPIR-V: from the cache or the emitter, for its place in the push
//! block.

use super::*;

#[path = "bda_group/mod.rs"]
mod bda_group;

pub(crate) use bda_group::bda_group_stamp;

/// Stage 4A: how many programs the direct emitter has made (the progress line).
static DIRECT_SPIRV_OK: AtomicU64 = AtomicU64::new(0);

/// Wave 30: the push block's bytes (`victory_vk`'s `MAX_PUSH`, the layouts'
/// limit): a stage part with its room words must end inside it.
const PUSH_BLOCK_BYTES: u32 = 256;
/// Wave 30: stages translated with room-checked root views, and stages that
/// kept their bounded views (D3) because their part would not fit or the
/// emitter could not make them so (the `vk w30 rec (10 s)` line).
pub(crate) static W30_STAGES: AtomicU64 = AtomicU64::new(0);
pub(crate) static W30_FALLBACKS: AtomicU64 = AtomicU64::new(0);

fn root_to_spirv_layout(root: &RootLayout) -> victory_shader::emit_spirv::SpirvLayout {
    use victory_shader::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    use victory_vk::shader::layout::RootViewKind;
    SpirvLayout {
        user_data_words: root.user_data_words,
        root_views: root
            .root_views
            .iter()
            .map(|&(reg, kind)| {
                let k = match kind {
                    RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                    RootViewKind::Srv => SpirvRootViewKind::Srv,
                    RootViewKind::Uav => SpirvRootViewKind::Uav,
                };
                (reg, k)
            })
            .collect(),
        push_base: root.push_base,
        static_samplers: root.static_samplers.clone(),
        bounded: root.bounded,
        bda_rooms: root.room_views(),
        image_binding: if victory_vk::desc::image_array() {
            victory_vk::desc::IMAGE_BINDING
        } else {
            0
        },
        texel_binding: if victory_vk::desc::texel_array() {
            victory_vk::desc::TEXEL_BINDING
        } else {
            0
        },
        cbv_ssbo: victory_vk::desc::cbv_ssbo(),
        root_cbv_a16: victory_vk::desc::root_cbv_a16(),
        cbv_vec4: victory_vk::desc::heap_cbv_vec4(),
        view_heap_limit: victory_vk::desc::NULL_VIEW_SLOT,
    }
}

/// What a stage's SPIR-V is made from.
#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    /// A title program: its console container, which the direct emitter reads,
    /// and its host DXIL, which only keys the translation cache (the key is
    /// the one the dxil-spirv route used, so the warm cache stays valid).
    /// `program`: the key's program part when the DXIL's bytes were let go
    /// (`VICTORY_VK_DXIL_DROP`; `dxil` is empty then).
    Title {
        container: &'a [u8],
        dxil: &'a [u8],
        program: Option<&'a victory_vk::shader::cache::KeyProgram>,
    },
    /// The rectangle stage of the vertex shader's and, if there is one, the
    /// pixel shader's host DXIL (`victory_shader::emit::rect_list_gs_spirv`).
    Rect { vs: &'a [u8], ps: Option<&'a [u8]> },
}

/// This thread's time in the translator's parts since it was last asked
/// (`victory_shader::phase`), in words for the time lines.
pub(crate) fn phases_said() -> String {
    let (ns, lowered) = victory_shader::phase::take();
    let mut out = format!("lowered={lowered}");
    for (name, ns) in victory_shader::phase::NAMES.iter().zip(ns) {
        if ns > 0 {
            out.push_str(&format!(" {name}={:.2}", ns as f64 / 1e6));
        }
    }
    out
}

/// SPIR-V for one stage from the direct emitter (`victory-shader`'s
/// `emit_spirv`; the only route since stage 1 of the 12-11 cleanup removed
/// dxil-spirv): deduplicated in memory by `Key` (Wave 47: reclaims ~3+ GiB of
/// duplicate `Spirv` bytecode across pipelines sharing the same shader
/// stage), else from the translation cache, else made and stored. The `Key`
/// is the program's hash. A program the emitter cannot make is refused, with
/// the reason in words.
pub(super) fn convert(
    b: &Backend,
    source: Source<'_>,
    stage: Stage,
    root: &RootLayout,
) -> Result<(Arc<Spirv>, [u8; 32]), Why> {
    use std::sync::{LazyLock, Weak};
    static TARGET: OnceLock<Target> = OnceLock::new();
    // The device facts of M0 (the target's defaults); vk-lead owns the
    // device-derived target (none in the backend yet).
    let target = TARGET.get_or_init(Target::default);
    // `VICTORY_SHADER_MESH_HOIST` (on by default): mesh stages get their
    // output stores placed early (`victory_vk::shader::mesh_hoist`), keyed
    // apart; every other stage keeps its key and its SPIR-V.
    let hoist = stage == Stage::Mesh && victory_vk::shader::mesh_hoist::enabled();
    let rev = if hoist { mesh_revision() } else { revision() };
    // `VICTORY_SHADER_GUARD_SIMPLIFY` (on by default): a stage with bloated
    // guard trees is rewritten after the cache (`guard_simplify`); only a
    // stage it changes goes by another key, and the cache keeps the
    // emitter's SPIR-V under this one.
    let simplify = victory_vk::shader::guard_simplify::enabled();
    let ov = match source {
        Source::Title { container, .. } => {
            victory_shader::emit::overrides::container_key(container)
        }
        Source::Rect { .. } => String::new(),
    };
    let key_of = |rev: &str| {
        let rev = if ov.is_empty() {
            std::borrow::Cow::Borrowed(rev)
        } else {
            std::borrow::Cow::Owned(format!("{rev}{ov}"))
        };
        match source {
            Source::Title {
                program: Some(program),
                ..
            } => Key::of_program(program, stage, root, target, &rev),
            Source::Title { dxil, .. } => Key::new(dxil, stage, root, target, &rev),
            Source::Rect { vs, ps } => {
                Key::new(&rect_key_program(vs, ps), stage, root, target, &rev)
            }
        }
    };
    // The emitter's key to the stage and the key it goes by.
    type Interned = HashMap<[u8; 32], (Weak<Spirv>, [u8; 32])>;
    static INTERN: LazyLock<Mutex<Interned>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let key = key_of(rev);
    if let Some((hit, k)) = INTERN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key.0)
        .and_then(|(w, k)| Some((w.upgrade()?, *k)))
    {
        return Ok((hit, k));
    }
    let s = if let Some(s) = b.cache.get(&key) {
        s
    } else {
        static FAILED: AtomicU64 = AtomicU64::new(0);
        let layout = root_to_spirv_layout(root);
        // Tests only: a fixture program (dxc DXIL under a stand-in container).
        #[cfg(test)]
        let fixture = match &source {
            Source::Title { dxil, .. } => test_spirv::get(dxil, stage, root, target),
            Source::Rect { .. } => None,
        };
        #[cfg(not(test))]
        let fixture: Option<(Vec<u32>, Option<u32>)> = None;
        let (t, _) = (times::Began::now(), victory_shader::phase::take());
        let made = match (fixture, source) {
            (Some(f), _) => Ok(f),
            (None, Source::Title { container, .. }) => {
                victory_shader::emit_spirv::translate_spirv(container, &layout)
                    .map(|(words, wave)| (if hoist { mesh_hoist(words) } else { words }, wave))
            }
            (None, Source::Rect { vs, ps }) => {
                victory_shader::emit::rect_list_gs_spirv(vs, ps, &layout)
            }
        };
        times::note(
            Work::Spirv,
            t,
            &format_args!("{stage:?}"),
            made.as_ref().map_or(0, |m| m.0.len()),
            phases_said,
        );
        let (words, wave_size) = match made {
            Ok(m) => m,
            Err(e) => {
                let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 25 {
                    tracing::warn!(?stage, failed = n, err = %e, "vk: direct SPIR-V failed: pipeline refused");
                }
                return Err(format!("{stage:?} does not convert: {e}"));
            }
        };
        if let Some(why) = victory_shader::ssa::take_refusal() {
            let left = victory_shader::ssa::counts().1;
            if left <= 25 {
                let program = blake3::Hash::from_bytes(key.0).to_hex();
                tracing::warn!(?stage, left, entry = %&program[..16], %why, "vk: a shader goes without the SSA passes");
            }
        }
        let ok = DIRECT_SPIRV_OK.fetch_add(1, Ordering::Relaxed) + 1;
        if ok == 1 || ok.is_multiple_of(200) {
            tracing::info!(direct_ok = ok, "vk: direct SPIR-V progress");
        }
        let s = Spirv {
            words,
            wave_size: wave_size.unwrap_or(0),
        };
        let t = times::Began::now();
        if let Err(e) = b.cache.put(&key, &s) {
            tracing::debug!(error = %e, "vk: translation not cached");
        }
        times::note(Work::Cache, t, &"put", s.words.len(), String::new);
        s
    };
    let (s, simplified) = if simplify {
        guard_simplify(b, s, || key_of(guard_revision(hoist)))
    } else {
        (s, None)
    };
    // `VICTORY_VK_W30_BDA_GROUP` (on by default): the same for a stage that
    // reads several words of a room-checked root view at once.
    let (s, final_key) = bda_group::group(b, s, simplified.unwrap_or(key.0));
    let arc = Arc::new(s);
    // `VICTORY_VK_SPIRV_DROP`: these words are the cache's entry
    // `final_key` (a hit, or stored just now): a holder may let them go and
    // read them again. Not when the entry is not there (a failed write).
    //
    // Before `INTERN` shows them to other threads: two that make pipelines of
    // one stage at once both come here, and one that found the other's words
    // there before their origin was said held them for good.
    let entry = Key(final_key);
    if victory_vk::shader::keep::on() && b.cache.has(&entry) {
        victory_vk::shader::keep::set_origin(&arc, &b.cache, entry);
    }
    let mut map = INTERN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((hit, k)) = map.get(&key.0).and_then(|(w, k)| Some((w.upgrade()?, *k))) {
        return Ok((hit, k));
    }
    map.insert(key.0, (Arc::downgrade(&arc), final_key));
    Ok((arc, final_key))
}

/// Shader lab diagnostics (measurement only, both unset in normal runs):
/// - `VICTORY_VK_SPV_DUMP=<dir>` writes each stage's SPIR-V as the pipeline
///   gets it to `<dir>/<hash>.<stage>.spv` (once), with the program's name in
///   `<hash>.<stage>.txt`;
/// - `VICTORY_VK_SPV_REPLACE=<dir>` uses `<dir>/<hash>.<stage>.spv` in the
///   stage's place when that file exists (same interface, other code), under
///   a key of its own, so card time can be compared in the real frame.
fn spv_lab(
    shader: &Shader,
    stage: Stage,
    spirv: Arc<Spirv>,
    hash: [u8; 32],
) -> (Arc<Spirv>, [u8; 32]) {
    static DIRS: OnceLock<(Option<std::path::PathBuf>, Option<std::path::PathBuf>)> =
        OnceLock::new();
    let (dump, replace) = DIRS.get_or_init(|| {
        let dir = |name: &str| std::env::var_os(name).map(std::path::PathBuf::from);
        (dir("VICTORY_VK_SPV_DUMP"), dir("VICTORY_VK_SPV_REPLACE"))
    });
    if dump.is_none() && replace.is_none() {
        return (spirv, hash);
    }
    let name = format!("{}.{}", shader.hash, format!("{stage:?}").to_lowercase());
    if let Some(dir) = dump {
        let path = dir.join(format!("{name}.spv"));
        if !path.exists() {
            let _ = std::fs::create_dir_all(dir);
            let bytes: Vec<u8> = spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(&path, bytes);
            let _ = std::fs::write(
                dir.join(format!("{name}.txt")),
                format!(
                    "{}\nwave_size={}\n",
                    shader.program_name().unwrap_or_default(),
                    spirv.wave_size
                ),
            );
        }
    }
    let Some(dir) = replace else {
        return (spirv, hash);
    };
    let Ok(bytes) = std::fs::read(dir.join(format!("{name}.spv"))) else {
        return (spirv, hash);
    };
    if bytes.len() < 20 || bytes.len() % 4 != 0 || bytes[..4] != 0x0723_0203u32.to_le_bytes() {
        tracing::warn!(program = %name, "vk spv lab: a replacement is not SPIR-V, the stage's own is kept");
        return (spirv, hash);
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The key of the replaced stage: the stage's own, mixed with the
    // replacement's words (FNV-1a, four lanes).
    let mut key = hash;
    for lane in 0..4usize {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &b in &bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        for (k, b) in key[lane * 8..lane * 8 + 8].iter_mut().zip(h.to_le_bytes()) {
            *k ^= b;
        }
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        tracing::info!(program = %name, words = words.len(), was = spirv.words.len(), "vk spv lab: a stage's SPIR-V replaced (VICTORY_VK_SPV_REPLACE)");
    }
    let made = Spirv {
        words,
        wave_size: spirv.wave_size,
    };
    (Arc::new(made), key)
}

/// One shader's stage, translated with its part of the push block at `base`.
pub(super) fn prepare(
    b: &Backend,
    shader: &Shader,
    stage: Stage,
    base: u32,
) -> Result<(Prepared, Arc<Translated>), Why> {
    let Some(t) = shader.translated() else {
        return Err(format!(
            "{} {} does not translate",
            shader.stage, shader.hash
        ));
    };
    let host = &t.host;
    let mut root = RootLayout::for_title(
        &host.root_cbvs,
        &host.root_srvs,
        &host.root_uavs,
        host.user_data_dwords(),
        true,
    );
    root.push_base = base;
    root.static_samplers = static_samplers(b, host)?;
    let kept = shader.dxil_kept();
    let source = || Source::Title {
        container: &shader.container,
        dxil: &host.dxil,
        program: kept.map(|k| &k.program),
    };
    // Wave 30 (`VICTORY_VK_W30_BDA_ROOTS`, startup): the title's root
    // SRV/UAVs read through their push-block addresses with a room check
    // instead of set-2 descriptors (D3). A stage whose part would pass the
    // push block with the room words, or that the emitter cannot make so,
    // keeps its bounded views (D3, as before).
    let w30 = if b.heap.root_views.layout.sink != 0 {
        victory_vk::shader::layout::w30_bda_roots()
    } else {
        0
    };
    let mut rooms = root.clone();
    rooms.use_bda_rooms(w30);
    let (root, (spirv, hash)) = if rooms.room_views() == 0 {
        let made = convert(b, source(), stage, &root)?;
        (root, made)
    } else if rooms.push_base + rooms.push_bytes() > PUSH_BLOCK_BYTES {
        W30_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        let made = convert(b, source(), stage, &root)?;
        (root, made)
    } else {
        match convert(b, source(), stage, &rooms) {
            Ok(made) => {
                W30_STAGES.fetch_add(1, Ordering::Relaxed);
                (rooms, made)
            }
            Err(e) => {
                let n = W30_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(shader = %shader.hash, error = %e, count = n, "vk W30: a stage keeps its bounded root views");
                }
                let made = convert(b, source(), stage, &root)?;
                (root, made)
            }
        }
    };
    let (spirv, hash) = spv_lab(shader, stage, spirv, hash);
    if times::logged() {
        times::line(format_args!(
            "program,{},{},{stage:?},{},{}",
            victory_vk::shader::pipeline::spirv_short(&spirv),
            shader.hash,
            spirv.words.len(),
            shader.program_name().unwrap_or_default()
        ));
    }
    // T3.4: names the program for `VICTORY_VK_PIPE_STATS_FILTER`.
    if victory_vk::shader::pipeline::stats::on() {
        let name = shader.program_name();
        victory_vk::shader::pipeline::stats::note_program(&spirv, name.as_deref(), &shader.hash);
    }
    // Main 12-03 (run 1186): compute SPIR-V of 175k-225k words took 1-5 s
    // each in the driver. Big ones are said (DXIL bytes beside SPIR-V
    // words) and, with `VICTORY_VK_DUMP_BIG=<dir>`, their DXIL and SPIR-V
    // written there (on this PC only).
    if spirv.words.len() >= 100_000 {
        tracing::info!(shader = %shader.hash, stage = shader.stage, dxil_bytes = kept.map_or(host.dxil.len(), |k| k.len), spirv_words = spirv.words.len(), "vk: a big shader");
        if let Some(dir) = std::env::var_os("VICTORY_VK_DUMP_BIG") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            if let Ok(dxil) = shader.dxil_bytes() {
                let _ = std::fs::write(dir.join(format!("{}.dxil", shader.hash)), &dxil);
            }
            let bytes: Vec<u8> = spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{}.spv", shader.hash)), bytes);
        }
    }
    Ok((
        Prepared {
            stage,
            spirv: Kept::new(spirv),
            root,
            hash,
        },
        t.clone(),
    ))
}
