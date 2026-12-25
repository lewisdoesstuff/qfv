//! Pipelines made, warmed and asked for.

use super::*;

/// The vk side of a new title pipeline of `shaders` (vertex or mesh, pixel,
/// geometry; or one compute shader) and, for a graphics pipeline made from a
/// stream, its `state`: `None` when this process is not on vk or the backend
/// was not made.
pub(crate) fn make(shaders: &[Arc<Shader>], state: Option<PsoState>) -> Option<VkPso> {
    let b = active()?;
    let kind = match shaders {
        [] => refuse("no shaders".into(), shaders),
        [cs] if cs.stage == "compute" => match prepare(b, cs, Stage::Compute, 0) {
            Ok((p, _)) => match p.spirv.get() {
                Ok(spirv) => {
                    #[cfg(windows)]
                    crate::pipeline::vk_warm::note_compute(shaders);
                    Kind::Compute(b.compile.compute(spirv, p.root.clone()), p.root)
                }
                Err(e) => refuse(e.to_string(), shaders),
            },
            Err(why) => refuse(why, shaders),
        },
        _ => match graphics_stages(b, shaders, state) {
            Ok(g) => {
                // The PSO book (`vk/vk-created.txt`): every graphics PSO
                // created, for `victory warm --all-graphics`. Formatted,
                // deduplicated and written on the recorder's thread.
                #[cfg(windows)]
                if let Some(state) = &g.state {
                    crate::pipeline::vk_warm::note_created(shaders, state);
                }
                Kind::Graphics(Box::new(g))
            }
            Err(why) => refuse(why, shaders),
        },
    };
    Some(VkPso {
        b,
        kind,
        dispatched: Default::default(),
    })
}

fn graphics_stages(
    b: &Backend,
    shaders: &[Arc<Shader>],
    state: Option<PsoState>,
) -> Result<GraphicsPso, Why> {
    let find = |name: &str| shaders.iter().find(|s| s.stage == name);
    if let Some(other) = shaders
        .iter()
        .find(|s| !matches!(s.stage, "vertex" | "pixel" | "geometry" | "mesh"))
    {
        return Err(format!(
            "only vertex, geometry, mesh and pixel stages are translated, not {}",
            other.stage
        ));
    }
    let (vertex, mesh, geometry) = (find("vertex"), find("mesh"), find("geometry"));
    if mesh.is_some() && geometry.is_some() {
        return Err("a geometry shader in a mesh pipeline".into());
    }
    if mesh.is_some() && vertex.is_some() {
        return Err("a mesh shader beside a vertex shader".into());
    }
    let Some(first) = mesh.or(vertex) else {
        return Err("no vertex or mesh shader".into());
    };
    if geometry.is_some() && state.as_ref().is_some_and(|s| s.topology == RECTANGLES) {
        return Err(WHY_RECT_TITLE_GS.into());
    }
    let order = [Some(first), find("pixel"), geometry];
    let mut stages = Vec::new();
    let mut translated = Vec::new();
    let mut base = 0;
    for shader in order.into_iter().flatten() {
        let stage = stage_of(shader.stage).ok_or("a stage that is not translated")?;
        let (p, t) = prepare(b, shader, stage, base)?;
        base = (base + p.root.push_bytes()).next_multiple_of(8);
        stages.push(p);
        translated.push(t);
    }
    let roots: Vec<_> = stages.iter().map(|p| (p.stage, &p.root)).collect();
    Layouts::plan(&roots).map_err(|e| e.to_string())?;
    let locations = match (&state, vertex) {
        (Some(s), Some(v)) => match v.dxil_kept() {
            Some(kept) => locations_of(&kept.inputs, &s.inputs),
            None => locations(Some(&translated[0].host.dxil), &s.inputs),
        },
        (Some(s), None) => locations(None, &s.inputs),
        _ => Vec::new(),
    };
    Ok(GraphicsPso {
        state,
        stages,
        translated,
        locations,
        rect_gs: OnceLock::new(),
        tickets: Mutex::new(HashMap::new()),
        recent: RecentTicket::default(),
        faded: Mutex::new(HashMap::new()),
        writes: OnceLock::new(),
        asks: AtomicU64::new(0),
        shaders: shaders.to_vec(),
    })
}

impl GraphicsPso {
    /// The rectangle list's geometry stage (victory-shader's `rect_list_gs`
    /// of the vertex and pixel programs), after the other stages' parts of the
    /// push block.
    fn rect_stage(&self, b: &Backend) -> &Result<Prepared, Why> {
        self.rect_gs.get_or_init(|| {
            // The stages' DXIL (`VICTORY_VK_DXIL_DROP`: read from the shader
            // cache again; the stages are in `graphics_stages`' order).
            let stage_dxil = |want: &[&str]| {
                self.shaders
                    .iter()
                    .find(|s| want.contains(&s.stage))
                    .map(|s| s.dxil_bytes())
                    .transpose()
            };
            let vs = stage_dxil(&["mesh", "vertex"])?.ok_or("no vertex shader")?;
            let ps = stage_dxil(&["pixel"])?;
            let ps = ps.as_deref();
            let base = self
                .stages
                .iter()
                .map(|p| p.root.push_base + p.root.push_bytes())
                .max()
                .unwrap_or(0)
                .next_multiple_of(8);
            let mut root = RootLayout::for_title(&[], &[], &[], 0, true);
            root.push_base = base;
            // Built straight to SPIR-V; a stage that cannot be made says why.
            let source = Source::Rect { vs: &vs, ps };
            let (spirv, hash) = convert(b, source, Stage::Geometry, &root)
                .map_err(|e| format!("{WHY_RECT_NO_STAGE}: {e}"))?;
            Ok(Prepared {
                stage: Stage::Geometry,
                spirv: Kept::new(spirv),
                root,
                hash,
            })
        })
    }

    /// The programs (with their root layouts) and the stages' keys of a
    /// pipeline of this PSO, with the rectangle stage when `rects`.
    #[allow(clippy::type_complexity)]
    pub(super) fn programs(
        &self,
        b: &Backend,
        rects: bool,
    ) -> Result<(Vec<(Stage, Arc<Spirv>, RootLayout)>, Vec<(Stage, [u8; 32])>), Why> {
        let all = self.all_stages(b, rects)?;
        let programs: Vec<(Stage, Arc<Spirv>, RootLayout)> = all
            .iter()
            .map(|p| {
                let words = p.spirv.get().map_err(|e| e.to_string())?;
                Ok((p.stage, words, p.root.clone()))
            })
            .collect::<Result<_, Why>>()?;
        let stages = all.iter().map(|p| (p.stage, p.hash)).collect();
        Ok((programs, stages))
    }

    /// The stages of a pipeline of this PSO in link order, with the rectangle stage when `rects`.
    pub(super) fn all_stages(&self, b: &Backend, rects: bool) -> Result<Vec<Prepared>, Why> {
        let mut all = self.stages.clone();
        if rects {
            // A title geometry shader and a rectangle draw into a pipeline of
            // another topology type (a type-19 one is refused when it is made).
            if self.stages.iter().any(|p| p.stage == Stage::Geometry) {
                return Err(WHY_RECT_TITLE_GS.into());
            }
            all.push(self.rect_stage(b).clone()?);
        }
        Ok(all)
    }
}

/// Why a warm did not make a pipeline.
#[derive(Debug)]
pub(crate) enum NotWarmed {
    /// The PSO has none (a program that does not translate, state Vulkan
    /// has no word for).
    Refused(Why),
    /// The driver (or the card) would not make it.
    Failed(String),
}

/// `victory warm`: the compute pipeline of `shaders` ([`make()`]'s for the same
/// program) made into the driver's cache on this thread, and let go.
pub(crate) fn warm_compute(shaders: &[Arc<Shader>]) -> Result<Warmed, NotWarmed> {
    let (Some(b), [cs]) = (active(), shaders) else {
        return Err(NotWarmed::Refused("no backend, or not one shader".into()));
    };
    let (p, _) = prepare(b, cs, Stage::Compute, 0).map_err(NotWarmed::Refused)?;
    let failed = |e: victory_vk::error::Error| NotWarmed::Failed(e.to_string());
    let spirv = p.spirv.get().map_err(failed)?;
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_compute(shaders);
    b.compile.warm_compute(&spirv, &p.root).map_err(failed)
}

/// `victory warm`: the whole pipeline of graphics PSO `pso` as a [`graphics`]
/// call with the same arguments asks for it, made into the driver's cache on
/// this thread, and let go.
pub(crate) fn warm_graphics(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<Warmed, NotWarmed> {
    let (g, state) = pso.drawable().map_err(NotWarmed::Refused)?;
    let (key, programs) = key_and_programs(pso.b, g, state, colors, depth, samples, ia_rects)
        .map_err(NotWarmed::Refused)?;
    let made = pso
        .b
        .compile
        .warm_graphics(&key, &programs)
        .map_err(|e| NotWarmed::Failed(e.to_string()))?;
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_graphics(&g.shaders, state, colors, depth, samples, ia_rects);
    Ok(made)
}

/// Full precompile (`victory warm`): primes the format-free shader libraries
/// (`CompilePool::prime_graphics_libs`) of graphics PSO `pso`, a PSO-book
/// record (`p`: no draw seen): with the depth format and sample count the PSO
/// declares, no colour targets (they key nothing the shader libraries hold,
/// and an unknown one would refuse the record), and the rectangle list only
/// for a type-19 PSO. `Err` says why the PSO has no pipeline.
pub(crate) fn prime_declared(pso: &VkPso) -> Result<PrimeReport, Why> {
    let (g, state) = pso.drawable()?;
    let (depth, samples) = (state.depth_format, state.sample_count);
    let (key, programs) = key_and_programs(pso.b, g, state, &[], depth, samples, false)?;
    pso.b
        .compile
        .prime_graphics_libs(&key, &programs)
        .map_err(|e| e.to_string())
}

/// The key and the programs of graphics PSO `g` (its `state`) drawn as a
/// [`graphics`] call with the same arguments draws it.
#[allow(clippy::type_complexity)]
fn key_and_programs(
    b: &Backend,
    g: &GraphicsPso,
    state: &PsoState,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<(GraphicsKey, Vec<(Stage, Arc<Spirv>, RootLayout)>), Why> {
    let rects = state.topology == RECTANGLES || ia_rects;
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let (programs, stages) = g.programs(b, rects)?;
    let key = key_of(state, &bound, stages, &g.locations)?;
    Ok((key, programs))
}

/// The compile pool's ticket for graphics PSO `pso` drawn into `colors` (the
/// bound format of each render target slot, 0 for none), `depth` (0 for none)
/// with `samples`: made once per distinct set, then the cached ticket (the
/// P5 recorder asks at the draw). `Err` says why this PSO has no pipeline.
///
/// `ia_rects`: the draw's input assembler topology is the console's rectangle
/// list (r1z4). The pipeline then has the rectangle geometry stage whatever
/// topology type it declares; a set with and a set without are two pipelines.
pub(crate) fn graphics(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<Ticket, Why> {
    let (g, state) = pso.drawable()?;
    let rects = state.topology == RECTANGLES || ia_rects;
    // H23: the PSO's last pair, read with no lock (`RecentTicket`).
    let opt = rec_opt_on();
    let words = Bound::key_words(colors, depth, samples, rects);
    if opt && let Some(t) = g.recent.get(&words) {
        return Ok(t);
    }
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let mut tickets = lock(&g.tickets);
    if let Some(&t) = tickets.get(&bound) {
        if opt {
            g.recent.put(&words, t);
        }
        return Ok(t);
    }
    let (programs, stages) = g.programs(pso.b, rects)?;
    let key = key_of(state, &bound, stages, &g.locations)?;
    let t = pso.b.compile.graphics(&key, programs);
    g.asks.fetch_add(1, Ordering::Relaxed);
    tickets.insert(bound, t);
    if opt {
        g.recent.put(&words, t);
    }
    #[cfg(windows)]
    crate::pipeline::vk_warm::note_graphics(&g.shaders, state, colors, depth, samples, ia_rects);
    Ok(t)
}
