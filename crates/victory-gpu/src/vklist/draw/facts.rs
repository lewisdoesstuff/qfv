//! What a draw asks of its pipeline, found once a recording for each
//! (`VICTORY_VK_DRAW_FACTS`, on; `=0`: at every change of pipeline, as before).
//!
//! In a dense scene two draws of three have another pipeline than the one
//! before, but one that the recording drew with already. Each change read the
//! pipeline's state, its stages, each stage's shader, that shader's translation,
//! facts and hash: a dozen lines that the processor no longer had. All that a
//! draw needs of them is here, with the pipeline that was resolved, in three.
//!
//! The facts and the plans of a pipeline are kept with it, for the recordings after
//! (`VICTORY_VK_DRAW_FACTS_KEPT`, on; `=0`: each recording finds them itself).
//! A compute pipeline keeps what a dispatch asks in the same place
//! ([`DispatchFacts`]).
//!
//! Invariant: a pipeline that a recording drew with is alive until the list has
//! run (as for [`PipeCache`]), so an entry holds for the recording it is of.

use super::*;

/// The switch, read at a recording's begin.
pub(in crate::vklist) fn draw_facts_on() -> bool {
    crate::toggled!("VICTORY_VK_DRAW_FACTS", on)
}

/// What a draw asks of a graphics pipeline whose stages all have a shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vklist) struct DrawFacts {
    /// The vertex slots that the input layout reads.
    pub(super) used: u32,
    /// Stages.
    pub(super) stages: u8,
    /// It has a mesh stage.
    pub(super) mesh: bool,
    /// Wave 38: indirect mesh calls of an `ST_DS_…` pipeline need clamping.
    pub(super) mesh_yz_fix: bool,
    /// It declares rectangles.
    pub(super) rect: bool,
    /// A decoration-bake shader is among its own.
    pub(super) bake: bool,
    /// It is the mirrors' TAA ([`mirror_cbv`]).
    pub(super) mirror: bool,
    /// Some shader reaches a UAV through a table.
    pub(super) table_uavs: bool,
    /// Every shader has a translation.
    pub(super) translated: bool,
    /// [`facts_uav_roots`].
    pub(super) uav_roots: Option<u64>,
    /// Per stage, the index of its shader.
    pub(super) shader: [u8; MEMO_STAGES],
}

impl DrawFacts {
    fn of(this: This) -> Option<DrawFacts> {
        let vk = crate::pipeline::vk_of(this)?;
        let shaders = crate::pipeline::shaders_of(this);
        let stages = vk.stages();
        if stages.is_empty() || stages.len() > MEMO_STAGES || shaders.len() > usize::from(u8::MAX) {
            return None;
        }
        let mut shader = [0; MEMO_STAGES];
        for (to, p) in shader.iter_mut().zip(stages) {
            // (No two stages' names begin alike: one byte, not a string.)
            let first = |name: &str| name.as_bytes().first().copied();
            let name = first(stage_name(p.stage));
            *to = shaders.iter().position(|s| first(s.stage) == name)? as u8;
        }
        let state = vk.state();
        Some(DrawFacts {
            used: state
                .map_or(&[][..], |s| &s.inputs[..])
                .iter()
                .filter(|e| e.slot < 32)
                .fold(0, |m, e| m | 1 << e.slot),
            stages: stages.len() as u8,
            mesh: stages.iter().any(|s| s.stage == Stage::Mesh),
            mesh_yz_fix: crate::pipeline::mesh_yz_fix(this),
            rect: state.is_some_and(|s| crate::vkpipe::is_rect_type(s.topology)),
            bake: shaders.iter().any(|s| s.is_bake),
            mirror: mirror_cbv::is_mirror_taa(shaders),
            table_uavs: shaders
                .iter()
                .any(|s| s.vk_facts().is_none_or(|f| !f.table_uavs.is_empty())),
            translated: shaders.iter().all(|s| s.translated().is_some()),
            uav_roots: facts_uav_roots(shaders),
            shader,
        })
    }
}

/// The switch of the facts kept with the pipeline.
fn kept_on() -> bool {
    #[cfg(test)]
    match KEPT.load(Relaxed) {
        0 => {}
        s => return s == 2,
    }
    crate::toggled!("VICTORY_VK_DRAW_FACTS_KEPT", on)
}

/// A test's A/B of it, 0: the environment decides; 1: off; 2: on.
#[cfg(test)]
pub(in crate::vklist) static KEPT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// What a pipeline keeps of itself for the calls of every recording: two lines
/// beside each other.
#[repr(align(64))]
pub(crate) struct KeptFacts(Kept);

enum Kept {
    Draw(DrawKept),
    Dispatch(DispatchFacts),
}

/// What a [`FactsCache`] has of each pipeline.
pub(in crate::vklist) trait Facts: Copy {
    /// Found from the pipeline.
    fn find(this: This) -> Option<Self>;
    fn keep(self) -> KeptFacts;
    /// What the pipeline kept, if it is of this kind.
    fn kept(k: &KeptFacts) -> Option<Self>;
    /// As a recording takes it, by what is switched on.
    fn taken(self) -> Self {
        self
    }
}

/// The facts of `this`, as an entry holds them.
fn facts_of<F: Facts>(this: This) -> Option<F> {
    let found = if kept_on() {
        F::kept(crate::pipeline::draw_facts(this, || {
            F::find(this).map(F::keep)
        })?)
    } else {
        F::find(this)
    };
    found.map(F::taken)
}

/// The facts of a pipeline to draw with and its stages' plans.
#[derive(Clone, Copy)]
#[repr(C)]
pub(in crate::vklist) struct DrawKept {
    facts: DrawFacts,
    /// By the shaders, whatever [`stage_plan_on`] says.
    plans: Plans,
}

impl DrawKept {
    #[inline]
    pub(in crate::vklist) fn facts(&self) -> DrawFacts {
        self.facts
    }

    #[cfg(test)]
    pub(in crate::vklist) fn test_stub(used: u32) -> Self {
        Self {
            facts: DrawFacts {
                used,
                stages: 2,
                mesh: false,
                mesh_yz_fix: false,
                rect: false,
                bake: false,
                mirror: false,
                table_uavs: false,
                translated: true,
                uav_roots: Some(0),
                shader: [0; MEMO_STAGES],
            },
            plans: [None; PLANNED],
        }
    }
}

impl Facts for DrawKept {
    fn find(this: This) -> Option<DrawKept> {
        let facts = DrawFacts::of(this)?;
        let plans = plans_of(this, &facts.shader);
        Some(DrawKept { facts, plans })
    }

    fn keep(self) -> KeptFacts {
        KeptFacts(Kept::Draw(self))
    }

    fn kept(k: &KeptFacts) -> Option<DrawKept> {
        match k.0 {
            Kept::Draw(k) => Some(k),
            Kept::Dispatch(_) => None,
        }
    }

    fn taken(mut self) -> DrawKept {
        // (The late tables' log reads the translation at every bind.)
        if !stage_plan_on() || late_tables_on() {
            self.plans = [None; PLANNED];
        }
        self
    }
}

impl Facts for DispatchFacts {
    fn find(this: This) -> Option<DispatchFacts> {
        DispatchFacts::of(this)
    }

    fn keep(self) -> KeptFacts {
        KeptFacts(Kept::Dispatch(self))
    }

    fn kept(k: &KeptFacts) -> Option<DispatchFacts> {
        match k.0 {
            Kept::Dispatch(f) => Some(f),
            Kept::Draw(_) => None,
        }
    }
}

/// Whether what `this` keeps is what a recording would find now.
#[cfg(test)]
pub(in crate::vklist) fn kept_is_found(this: This) -> bool {
    let of = |p: Plans| p.map(|p| p.map(|(s, p)| (s, std::ptr::from_ref(p))));
    crate::pipeline::draw_facts(this, || None).is_some_and(|k| match &k.0 {
        Kept::Draw(k) => {
            DrawKept::find(this).is_some_and(|f| f.facts == k.facts && of(f.plans) == of(k.plans))
        }
        Kept::Dispatch(k) => DispatchFacts::of(this).is_some_and(|f| f == *k),
    })
}

/// The pipeline last drawn with in one set of targets: their number
/// ([`Side::targets_gen`]), whether as rectangles, and it. (A dispatch has none:
/// 0 and false.)
type Drawn = (u64, bool, Pipeline);

/// The stages whose plan an entry holds: as many as a drawn pipeline has here
/// (vertex, geometry and pixel, or amplification, mesh and pixel).
const PLANNED: usize = 3;

/// Per stage of a pipeline, in its order, the Vulkan stage and its plan.
type Plans = [Option<(Stage, &'static StagePlan)>; PLANNED];

/// (What each draw reads lies together, ahead of the pipeline.)
#[repr(C)]
struct Entry<F> {
    pipeline: usize,
    facts: F,
    drawn: Option<Drawn>,
    /// Index in `FactsCache::places` holding this entry (for O(entries) clear).
    place: u16,
}

/// The plans of `this`'s stages, whose shaders are at `shader`.
fn plans_of(this: This, shader: &[u8; MEMO_STAGES]) -> Plans {
    let mut plans = [None; PLANNED];
    let Some(vk) = crate::pipeline::vk_of(this) else {
        return plans;
    };
    let shaders = crate::pipeline::shaders_of(this);
    for ((to, p), &at) in plans.iter_mut().zip(vk.stages()).zip(shader) {
        let facts = shaders.get(usize::from(at)).and_then(|s| s.vk_facts());
        *to = facts.and_then(|f| f.plan).map(|plan| (p.stage, plan));
        if cfg!(any(test, debug_assertions)) {
            assert!(to.is_none_or(|(_, plan)| plan.is_of(&p.root)));
        }
    }
    plans
}

/// A recording's [`Facts`] by pipeline: the entries in the order they came,
/// and a table of hashes that says where each is. (Two places a pipeline, of 64
/// in all, were too few: with 48 pipelines in turn some met in one pair and were
/// found and resolved again at every draw.)
///
/// The room of both is kept from recording to recording.
pub(in crate::vklist) struct FactsCache<F = DrawKept> {
    entries: Vec<Entry<F>>,
    /// Per place: 0, or an index into `entries` and one. Made with the first
    /// entry.
    places: Vec<u16>,
    /// The entry that [`FactsCache::look`] found or made last.
    at: usize,
}

const PLACES: usize = 2048;
/// Entries of a recording; a pipeline more, and it starts over.
const MOST: usize = PLACES / 2;

/// A pipeline's first place: from the high bits of the product, as pipelines
/// lie at multiples of their size. The others are behind it.
fn place(pipeline: usize) -> usize {
    ((pipeline as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize % PLACES
}

impl<F: Facts> FactsCache<F> {
    pub(in crate::vklist) fn new() -> Self {
        FactsCache {
            entries: Vec::new(),
            places: Vec::new(),
            at: 0,
        }
    }

    pub(in crate::vklist) fn clear(&mut self) {
        if !self.entries.is_empty() {
            if self.entries.len() <= 128 {
                for e in self.entries.drain(..) {
                    self.places[usize::from(e.place)] = 0;
                }
            } else {
                self.entries.clear();
                self.places.fill(0);
            }
        }
    }

    /// Looks up `pipeline` ONLY in this recording's cache (never chases cold
    /// PSO objects on miss).
    #[inline]
    pub(in crate::vklist) fn look_cached(&mut self, pipeline: usize) -> bool {
        if let Some(e) = self.entries.get(self.at)
            && e.pipeline == pipeline
        {
            return true;
        }
        let mut p = place(pipeline);
        while let Some(&n) = self.places.get(p)
            && n != 0
        {
            let at = usize::from(n) - 1;
            if self.entries[at].pipeline == pipeline {
                self.at = at;
                return true;
            }
            p = (p + 1) % PLACES;
        }
        false
    }

    /// Whether `pipeline` has facts, found now if this recording has not.
    #[inline]
    pub(in crate::vklist) fn look(&mut self, pipeline: usize) -> bool {
        if self.look_cached(pipeline) {
            return true;
        }
        let Some(facts) = facts_of(pipeline as This) else {
            return false;
        };
        self.keep(pipeline, facts);
        true
    }

    /// Inserts `facts` and its already-resolved `p` directly (from the
    /// cross-list TLS pipeline cache).
    #[inline]
    pub(in crate::vklist) fn insert_drawn(
        &mut self,
        pipeline: usize,
        facts: F,
        targets: u64,
        rects: bool,
        p: Pipeline,
    ) {
        if !self.look_cached(pipeline) {
            self.keep(pipeline, facts);
        }
        if let Some(e) = self.entries.get_mut(self.at)
            && e.pipeline == pipeline
        {
            e.drawn = Some((targets, rects, p));
        }
    }

    /// Copies the cached `F` of `pipeline` if it is the entry just looked up.
    #[inline]
    pub(in crate::vklist) fn entry_copy(&self, pipeline: usize) -> Option<F> {
        let e = self.entries.get(self.at)?;
        (e.pipeline == pipeline).then_some(e.facts)
    }

    /// The facts of the pipeline that [`Self::look`] was just asked for.
    #[inline]
    pub(in crate::vklist) fn last(&self) -> Option<&F> {
        self.entries.get(self.at).map(|e| &e.facts)
    }

    #[inline(never)]
    fn keep(&mut self, pipeline: usize, facts: F) {
        if self.entries.len() == MOST {
            self.clear();
        }
        self.places.resize(PLACES, 0);
        let mut p = place(pipeline);
        while self.places[p] != 0 {
            p = (p + 1) % PLACES;
        }
        self.at = self.entries.len();
        self.places[p] = self.at as u16 + 1;
        self.entries.push(Entry {
            pipeline,
            facts,
            drawn: None,
            place: p as u16,
        });
    }

    /// The pipeline resolved for `pipeline`, which [`FactsCache::look`] was just
    /// asked for, in the targets of number `targets`.
    #[inline]
    pub(in crate::vklist) fn drawn(
        &self,
        pipeline: usize,
        targets: u64,
        rects: bool,
    ) -> Option<&Pipeline> {
        let e = self.entries.get(self.at)?;
        let (t, r, p) = e.drawn.as_ref()?;
        (e.pipeline == pipeline && (*t, *r) == (targets, rects)).then_some(p)
    }

    /// Whether this recording drew with `pipeline`, which [`FactsCache::look`] was
    /// just asked for, in any targets.
    #[inline]
    pub(super) fn drew_any(&self, pipeline: usize) -> bool {
        self.entries
            .get(self.at)
            .is_some_and(|e| e.pipeline == pipeline && e.drawn.is_some())
    }

    /// `p` is what [`FactsCache::drawn`] was asked for. What was there before.
    pub(in crate::vklist) fn drew(
        &mut self,
        pipeline: usize,
        targets: u64,
        rects: bool,
        p: Pipeline,
    ) -> Option<Drawn> {
        if let Some(e) = self.entries.get_mut(self.at)
            && e.pipeline == pipeline
        {
            return e.drawn.replace((targets, rects, p));
        }
        None
    }
}

impl FactsCache {
    /// The facts of `pipeline`, found now if this recording has not (`None`: it
    /// is none that they are kept of).
    #[inline]
    pub(super) fn get(&mut self, pipeline: usize) -> Option<DrawFacts> {
        self.look(pipeline).then(|| self.last().map(|k| k.facts))?
    }

    /// The plan of stage `i` of `pipeline`, which [`FactsCache::get`] was just
    /// asked for.
    #[inline]
    pub(in crate::vklist) fn plan(
        &self,
        pipeline: usize,
        i: usize,
    ) -> Option<(Stage, &'static StagePlan)> {
        let e = self.entries.get(self.at)?;
        debug_assert_eq!(e.pipeline, pipeline);
        *e.facts.plans.get(i).filter(|_| e.pipeline == pipeline)?
    }
}

/// Whether none of the diagnostics that look at every draw is on: the watched
/// textures and shaders, the readers of a texture, the UAV targets' log, the
/// recorder's chain trace. (Each is of the environment.)
pub(in crate::vklist) fn quiet() -> bool {
    static QUIET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *QUIET.get_or_init(|| {
        !crate::vk_tex::alias_watch::on()
            && watch().is_empty()
            && readers_of().is_empty()
            && !flip::uav_targets_on()
            && !victory_vk::list::chain_trace::on()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(n: usize) -> DrawKept {
        DrawKept {
            facts: facts(n),
            plans: [None; PLANNED],
        }
    }

    fn facts(n: usize) -> DrawFacts {
        DrawFacts {
            used: n as u32,
            stages: 2,
            mesh: false,
            mesh_yz_fix: false,
            rect: false,
            bake: false,
            mirror: false,
            table_uavs: false,
            translated: true,
            uav_roots: Some(0),
            shader: [0; MEMO_STAGES],
        }
    }

    /// Each pipeline has its own facts, whatever came between, until the
    /// recording ends; and one too many starts over.
    #[test]
    fn a_pipelines_facts_are_its_own_until_the_recording_ends() {
        let mut c = FactsCache::new();
        let at = |n: usize| 0x7ff0_0000 + n * 0x180;
        for round in 0..3 {
            for n in 0..MOST {
                c.keep(at(n), kept(n + round));
            }
            for n in (0..MOST).rev().chain(0..MOST) {
                assert_eq!(c.get(at(n)), Some(facts(n + round)));
                assert!(c.drawn(at(n), 1, false).is_none());
                assert!(c.drawn(at(n) + 1, 1, false).is_none());
            }
            if round == 1 {
                c.keep(at(MOST), kept(7));
                assert_eq!(c.entries.len(), 1);
                assert_eq!(c.get(at(MOST)), Some(facts(7)));
            }
            c.clear();
            assert!(c.entries.is_empty() && c.places.iter().all(|&p| p == 0));
        }
    }

    #[test]
    fn vk_cpu_facts_cache_selective_clear_and_insert_drawn() {
        use ash::vk::Handle;
        let mut c = FactsCache::new();
        let at = |n: usize| 0x7ff0_0000 + n * 0x180;
        let pipe = |n: u64| Pipeline {
            pipeline: vk::Pipeline::from_raw(n),
            layout: vk::PipelineLayout::from_raw(1),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            optimised: true,
            push: Default::default(),
            push_bytes: 64,
            robust: false,
            strip_cut: false,
            uav_writes: false,
            has_dynamic_stride: false,
            uses_ray_query: false,
        };
        // Small count (<= 128) uses O(entries.len()) selective clear.
        for n in 0..16 {
            assert!(!c.look_cached(at(n)));
            c.insert_drawn(at(n), kept(n), 3, false, pipe(n as u64 + 1));
            assert!(c.look_cached(at(n)));
            assert_eq!(c.drawn(at(n), 3, false), Some(&pipe(n as u64 + 1)));
            assert!(c.drawn(at(n), 4, false).is_none());
            assert!(c.drawn(at(n), 3, true).is_none());
        }
        c.clear();
        assert!(c.entries.is_empty() && c.places.iter().all(|&p| p == 0));
        assert!(!c.look_cached(at(0)));

        // Large count (> 128) uses full places fill.
        for n in 0..200 {
            c.insert_drawn(at(n), kept(n), 1, false, pipe(n as u64 + 1));
        }
        c.clear();
        assert!(c.entries.is_empty() && c.places.iter().all(|&p| p == 0));
    }
}
