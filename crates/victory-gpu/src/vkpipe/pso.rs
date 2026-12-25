//! The Vulkan side of a title pipeline.

use super::*;

// --- the PSO -----------------------------------------------------------------------------------

/// One stage, translated for its place in the push block.
#[derive(Clone)]
pub(crate) struct Prepared {
    pub(crate) stage: Stage,
    /// Its words, held only while in use (`VICTORY_VK_SPIRV_DROP`).
    pub(crate) spirv: Kept,
    pub(crate) root: RootLayout,
    /// The translation cache's key of the program: the stage's entry in a
    /// `GraphicsKey`.
    pub(crate) hash: [u8; 32],
}

/// What a vk PSO is.
pub(crate) enum Kind {
    /// A compute pipeline, asked of the compile pool at create (its ticket
    /// and the root layout it was translated with).
    Compute(Ticket, RootLayout),
    /// A graphics PSO: pipelines are made at first use ([`graphics`]).
    Graphics(Box<GraphicsPso>),
    /// No vk pipeline can be made, and why.
    Refused(Why),
}

/// A graphics PSO's programs and state.
pub(crate) struct GraphicsPso {
    /// The stream's state; `None` for a plain description, which carries none.
    pub(super) state: Option<PsoState>,
    /// The vertex (or mesh) stage, then pixel, then geometry.
    pub(super) stages: Vec<Prepared>,
    /// Their translations, for the rectangle geometry stage.
    #[allow(dead_code)]
    pub(super) translated: Vec<Arc<Translated>>,
    /// The vertex shader's location of each input element.
    pub(super) locations: Vec<u32>,
    /// The rectangle list's geometry stage, made on the first draw that needs it.
    pub(super) rect_gs: OnceLock<Result<Prepared, Why>>,
    /// The ticket of each distinct set of bound formats.
    pub(super) tickets: Mutex<HashMap<Bound, Ticket>>,
    /// H23: the last pair of `tickets` handed out, read with no lock.
    pub(super) recent: RecentTicket,
    /// The form of each set that leaves pixels of a quad out ([`faded`]).
    pub(super) faded: Mutex<HashMap<Bound, Asked>>,
    /// Whether a stage before the pixels writes memory, once asked
    /// ([`VkPso::writes_before_pixels`]).
    pub(super) writes: OnceLock<Arc<OnceLock<bool>>>,
    /// Requests made of the compile pool (tickets are cached, not asked twice).
    pub(super) asks: AtomicU64,
    /// The title's shaders, for `victory warm --vk`'s records.
    pub(super) shaders: Vec<Arc<Shader>>,
}

/// A title pipeline's vk side.
pub(crate) struct VkPso {
    pub(super) b: &'static Backend,
    pub(crate) kind: Kind,
    /// A dispatch with it was noted ([`VkPso::note_dispatch`]).
    pub(super) dispatched: std::sync::atomic::AtomicBool,
}

impl VkPso {
    /// Its graphics half and the state it was made with; `Err` says why it
    /// has no graphics pipeline.
    pub(super) fn drawable(&self) -> Result<(&GraphicsPso, &PsoState), Why> {
        let g = match &self.kind {
            Kind::Graphics(g) => g,
            Kind::Refused(why) => return Err(why.clone()),
            Kind::Compute(..) => return Err("a compute pipeline".into()),
        };
        match &g.state {
            Some(state) => Ok((g, state)),
            None => Err("graphics state not kept (plain description)".into()),
        }
    }

    /// The compile pool's ticket of a compute PSO.
    pub(crate) fn compute_ticket(&self) -> Option<Ticket> {
        match self.kind {
            Kind::Compute(t, _) => Some(t),
            _ => None,
        }
    }

    /// A dispatch with this compute PSO is recorded: its shader `cs` goes on
    /// the list of those the title uses, once.
    pub(crate) fn note_dispatch(&self, cs: &Shader) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.dispatched.load(Relaxed) && !self.dispatched.swap(true, Relaxed) {
            #[cfg(windows)]
            crate::pipeline::vk_warm::note_dispatched(cs);
        }
    }

    /// The root layout a compute PSO was translated with.
    pub(crate) fn compute_root(&self) -> Option<&RootLayout> {
        match &self.kind {
            Kind::Compute(_, root) => Some(root),
            _ => None,
        }
    }

    /// Why no pipeline can be made of it.
    pub(crate) fn refused(&self) -> Option<&str> {
        match &self.kind {
            Kind::Refused(why) => Some(why),
            _ => None,
        }
    }

    /// The translated stages of a graphics PSO.
    pub(crate) fn stages(&self) -> &[Prepared] {
        match &self.kind {
            Kind::Graphics(g) => &g.stages,
            _ => &[],
        }
    }

    /// The state of a graphics PSO.
    pub(crate) fn state(&self) -> Option<&PsoState> {
        match &self.kind {
            Kind::Graphics(g) => g.state.as_ref(),
            _ => None,
        }
    }

    /// How many times the compile pool was asked for a graphics pipeline.
    #[cfg(test)]
    pub(crate) fn pool_asks(&self) -> u64 {
        match &self.kind {
            Kind::Graphics(g) => g.asks.load(Ordering::Relaxed),
            _ => 0,
        }
    }

    /// The backend's compile pool (to wait for a ticket on).
    #[cfg(test)]
    pub(crate) fn backend(&self) -> &'static Backend {
        self.b
    }
}

/// Logs a refusal, the first few times.
pub(super) fn refuse(why: Why, shaders: &[Arc<Shader>]) -> Kind {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(?shaders, %why, "vk: no pipeline for this PSO (logged for the first 16)");
    }
    Kind::Refused(why)
}

pub(super) fn stage_of(name: &str) -> Option<Stage> {
    Some(match name {
        "vertex" => Stage::Vertex,
        "pixel" => Stage::Pixel,
        "geometry" => Stage::Geometry,
        "mesh" => Stage::Mesh,
        "compute" => Stage::Compute,
        _ => return None,
    })
}

/// The sampler-heap slot of each of a shader's immediate samplers
/// (`(register s<n>, slot)`).
pub(super) fn static_samplers(
    b: &Backend,
    host: &victory_shader::emit::HostShader,
) -> Result<Vec<(u32, u32)>, Why> {
    host.static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| {
            let desc = sampler_desc(s)?;
            let slot = b
                .samplers
                .static_slot(&b.dev, &b.views, &desc)
                .map_err(|e| format!("static sampler s{n}: {e}"))?;
            Ok((n as u32, slot))
        })
        .collect()
}
