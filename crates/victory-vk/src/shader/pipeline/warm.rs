//! What a pipeline warm (`victory warm`) asks of the pool: each pipeline is
//! made into the driver's `VkPipelineCache` on the asking thread and let go
//! at once, so a warm of a whole game holds no pipeline, no program and no
//! queue, and as many compiles run as the warm has threads.
//!
//! A pipeline a run would share with another (the same key) is compiled
//! once a process, whichever thread asks first: the others hear it was seen.
//!
//! **What NVIDIA's driver shares** (621.40; 170 of the title's PSOs made one
//! by one, each step timed):
//! - It compiles each program by itself and keeps it by its content. In a
//!   whole pipeline the fragment program's compile also depends on the targets
//!   (how many, write masks, blending on or off) and the depth state, and the
//!   vertex or mesh program's on what the fragment program reads of it. Culling,
//!   depth bias, the depth format and (mostly) the colour formats: ~0.2 ms, a
//!   hit.
//! - A library shares nothing with a whole pipeline of the same programs, in
//!   either order, nor with the optimised link of itself: each is a compile of
//!   its own.
//! - `DISABLE_OPTIMIZATION`, no robustness, no loop unrolling, SPIR-V already
//!   run through `spirv-opt -O`: within 6% of the time. A program's size
//!   decides (~12 ms per 1,000 words on a Zen 3 core), and one compile is one
//!   thread.

use super::*;

/// What a warm has made (or taken on) in this process: each is compiled
/// once, whatever number of PSOs share it.
#[derive(Default)]
pub(super) struct PrimeSeen {
    pre: std::collections::HashSet<PreLib>,
    frag: std::collections::HashSet<FragLib>,
    compute: std::collections::HashSet<[u8; 32]>,
    graphics: std::collections::HashSet<GraphicsKey>,
}

/// What became of one pipeline of a warm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Warmed {
    /// Compiled into the driver's cache by this call.
    Made,
    /// It was there already.
    Cached,
    /// Another call has made it, or is making it.
    Seen,
}

/// What [`CompilePool::prime_graphics_libs`] did with one shader library.
#[derive(Clone, Debug, PartialEq)]
pub enum Primed {
    /// Already made or taken on in this process (by another PSO).
    Seen,
    /// Made into the driver's cache (and let go): its time, and whether the
    /// driver found it in the cache already (`hit`).
    Made { ms: f64, hit: bool },
    /// The driver or the key refused it.
    Failed(String),
}

impl Primed {
    /// In a word, for the time lines.
    fn word(&self) -> &'static str {
        match self {
            Primed::Seen => "seen",
            Primed::Made { hit: true, .. } => "hit",
            Primed::Made { hit: false, .. } => "miss",
            Primed::Failed(_) => "failed",
        }
    }
}

/// [`CompilePool::prime_graphics_libs`]'s two libraries.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimeReport {
    pub pre: Primed,
    pub frag: Primed,
}

impl CompilePool {
    /// Makes the compute pipeline [`Self::compute`] would make for the same
    /// arguments, on this thread, and destroys it: the driver's cache keeps
    /// what it compiled.
    pub fn warm_compute(&self, spirv: &Arc<Spirv>, root: &RootLayout) -> Result<Warmed> {
        let sh = &self.shared;
        if !lock(&sh.primed).compute.insert(sh.compute_key(spirv, root)) {
            return Ok(Warmed::Seen);
        }
        sh.wave_fits(spirv.wave_size)?;
        let (push, push_bytes, layout) = sh.plan(&[(Stage::Compute, root)])?;
        let j = CsJob {
            ticket: NO_ROOM,
            spirv: spirv.clone(),
            push,
            push_bytes,
            layout,
        };
        made_or_cached(sh, |probe| compute_pipeline(sh, &j, probe))
    }

    /// Makes the whole (monolithic) graphics pipeline of `key` and
    /// `programs`, the one a run first looks for in the driver's cache
    /// ([`Self::graphics`]), on this thread, and destroys it.
    pub fn warm_graphics(
        &self,
        key: &GraphicsKey,
        programs: &[(Stage, Arc<Spirv>, RootLayout)],
    ) -> Result<Warmed> {
        let sh = &self.shared;
        if !lock(&sh.primed).graphics.insert(key.clone()) {
            return Ok(Warmed::Seen);
        }
        let roots: Vec<_> = programs.iter().map(|(s, _, r)| (*s, r)).collect();
        let (push, push_bytes, layout) = sh.plan(&roots)?;
        let j = GfxJob {
            ticket: NO_ROOM,
            key: key.clone(),
            programs: programs.iter().map(|(s, p, _)| (*s, p.clone())).collect(),
            push,
            push_bytes,
            layout,
        };
        made_or_cached(sh, |probe| build_graphics_monolithic(sh, &j, probe))
    }

    /// Full precompile (`victory warm --all-graphics`): makes the
    /// format-free pre-rasterization and fragment shader libraries of `key`
    /// and `programs` (what [`Self::graphics`] would link them from: the same
    /// keys, [`shader_lib_keys`]) into the driver's `VkPipelineCache`, on
    /// this thread, and destroys them at once, so a warm of tens of
    /// thousands of PSOs holds no library. Each library is made once per
    /// process ([`PrimeSeen`]): one another PSO primed already, or that the
    /// pool holds live, is [`Primed::Seen`]; the two are primed apart (a PSO
    /// whose pre library is seen still gets its new fragment library).
    /// `Unsupported` without GPL.
    pub fn prime_graphics_libs(
        &self,
        key: &GraphicsKey,
        programs: &[(Stage, Arc<Spirv>, RootLayout)],
    ) -> Result<PrimeReport> {
        let sh = &self.shared;
        if !sh.gpl {
            return Err(Error::Unsupported("graphics pipeline libraries"));
        }
        let roots: Vec<_> = programs.iter().map(|(s, _, r)| (*s, r)).collect();
        let (push, _, layout) = sh.plan(&roots)?;
        let spirv: Vec<(Stage, Arc<Spirv>)> =
            programs.iter().map(|(s, p, _)| (*s, p.clone())).collect();
        let k = shader_lib_keys(&push, layout, key, &spirv)?;
        let (new_pre, new_frag) = {
            let mut seen = lock(&sh.primed);
            let pre = !lock(&sh.libs.pre).contains_key(&k.pre) && seen.pre.insert(k.pre.clone());
            let frag =
                !lock(&sh.libs.frag).contains_key(&k.frag) && seen.frag.insert(k.frag.clone());
            (pre, frag)
        };
        let pre = if new_pre {
            let words = k.pre_programs.iter().map(|p| p.1.words.len()).sum();
            let names = || {
                let p: Vec<_> = k.pre_programs.iter().map(|p| spirv_short(p.1)).collect();
                p.join(" ")
            };
            prime(sh, "pre", words, &names, |how| {
                pre_lib(sh, &k.pre, &k.pre_programs, how)
            })
        } else {
            Primed::Seen
        };
        let frag = if new_frag {
            let words = k.pixel.map_or(0, |p| p.words.len());
            let names = || k.pixel.map(spirv_short).unwrap_or_default();
            prime(sh, "frag", words, &names, |how| {
                frag_lib(sh, &k.frag, k.pixel, how)
            })
        } else {
            Primed::Seen
        };
        Ok(PrimeReport { pre, frag })
    }
}

/// Asks `make` for a pipeline the driver has in a cache, and only then for a
/// compiled one; lets it go.
fn made_or_cached(sh: &Shared, make: impl Fn(bool) -> Result<Option<Pipeline>>) -> Result<Warmed> {
    let cached = if sh.cache_control { make(true)? } else { None };
    let (made, how) = match cached {
        Some(p) => (Some(p), Warmed::Cached),
        None => (make(false)?, Warmed::Made),
    };
    if let Some(p) = made {
        // SAFETY: made just now, by this thread; nothing else has it.
        unsafe { sh.device.destroy_pipeline(p.pipeline, None) };
    }
    Ok(how)
}

/// Makes one library ([`made_or_cached`]) and lets it go; its time is noted
/// under `kind`, with its programs' `words` and `names`.
fn prime(
    sh: &Shared,
    kind: &str,
    words: usize,
    names: &dyn Fn() -> String,
    make: impl Fn(How<'static>) -> Result<(vk::Pipeline, Feedback)>,
) -> Primed {
    let t = times::Began::now();
    let probe = How {
        flags: vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        formats: None,
    };
    let cached = match sh.cache_control.then(|| make(probe)) {
        Some(Ok((lib, _))) if lib != vk::Pipeline::null() => Some(lib),
        _ => None,
    };
    let hit = cached.is_some();
    let r = match cached.map_or_else(|| make(How::default()).map(|(lib, _)| lib), Ok) {
        Ok(lib) => {
            // SAFETY: made just now, by this thread; nothing else has it.
            unsafe { sh.device.destroy_pipeline(lib, None) };
            Primed::Made {
                ms: t.elapsed().as_secs_f64() * 1e3,
                hit,
            }
        }
        Err(e) => Primed::Failed(e.to_string()),
    };
    times::note(Work::Library, t, &kind, words, || {
        format!("{} {}", names(), r.word())
    });
    r
}
