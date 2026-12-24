//! The form of a graphics pipeline that leaves pixels of each quad out, for the title's fades
//! between levels of detail (`victory_vk::shader::quad_fade`).
//!
//! A fade lasts a few frames and can begin at any draw, so nothing waits for this form. The first
//! draw that wants it asks for it ([`faded`]); a thread of its own reads the stages' SPIR-V, makes
//! the pixel program's other form and hands the pipeline to the compile pool. Until it is there the
//! draw is made whole, as every one was before.

use std::sync::Weak;
use std::sync::mpsc::{Sender, channel};

use victory_vk::shader::pipeline::Pipeline;
use victory_vk::shader::{keep, quad_fade};

use super::*;

/// `VICTORY_VK_LOD_FADE` (on unless `0`; through `toggled!`, so an in-run A/B can flip it): whether
/// the title's quad mask is looked at.
pub(crate) fn lod_fade_on() -> bool {
    crate::toggled!("VICTORY_VK_LOD_FADE", on)
}

/// Bytes of the push block (`victory_vk`'s `MAX_PUSH`): the draw's word has to fit after the stages'.
const PUSH_BLOCK_BYTES: u32 = 256;

/// What became of the form of one set of bound formats: empty while it is asked for, then its
/// ticket, or `None` where there is none.
pub(super) type Asked = Arc<OnceLock<Option<Ticket>>>;

/// Forms asked of the compile pool, and pipelines that have none.
pub(crate) static FORMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Work the recording threads do not wait for.
enum Job {
    /// A pipeline's form: its stages in link order, its key without the mask.
    Form {
        b: &'static Backend,
        stages: Vec<Prepared>,
        key: Box<GraphicsKey>,
        asked: Asked,
    },
    /// Whether one of the stages writes memory.
    Writes {
        stages: Vec<Prepared>,
        writes: Arc<OnceLock<bool>>,
    },
}

fn hand_over(job: Job) {
    static WORK: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let work = WORK.get_or_init(|| {
        let (give, take) = channel::<Job>();
        let made = std::thread::Builder::new()
            .name("vk-quad-fade".into())
            .spawn(move || {
                victory_vk::background_thread();
                for job in take {
                    run(job);
                }
            });
        if let Err(e) = made {
            tracing::error!(error = %e, "vk: no thread for the forms of pipelines that fade");
        }
        Mutex::new(give)
    });
    // (without the thread nothing is ever made, and every fade is drawn whole)
    let _ = lock(work).send(job);
}

fn run(job: Job) {
    match job {
        Job::Form {
            b,
            stages,
            key,
            asked,
        } => {
            let made = form(b, &stages, *key);
            FORMS[usize::from(made.is_err())].fetch_add(1, Ordering::Relaxed);
            if let Err(why) = &made {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(%why, "vk: a pipeline without a form that fades is drawn whole (logged for the first 16)");
                }
            }
            let _ = asked.set(made.ok());
        }
        Job::Writes { stages, writes } => {
            let writes_memory = |p: &Prepared| match p.spirv.get() {
                Ok(s) => victory_vk::shader::pipeline::writes_storage(&s.words),
                Err(_) => true,
            };
            let _ = writes.set(stages.iter().any(writes_memory));
        }
    }
}

/// The ticket of the pipeline of `key` with a pixel program that looks at the mask.
fn form(b: &Backend, stages: &[Prepared], mut key: GraphicsKey) -> Result<Ticket, Why> {
    let ends = stages
        .iter()
        .map(|p| p.root.push_base + p.root.push_bytes());
    let at = ends.max().unwrap_or(0).next_multiple_of(4);
    if at + 4 > PUSH_BLOCK_BYTES {
        return Err(format!(
            "no room for the mask after {at} bytes of arguments"
        ));
    }
    let d = &key.depth_stencil;
    let writes_depth = d.depth_write || d.stencil.is_some() && d.stencil_write_mask != 0;
    let mut programs = Vec::with_capacity(stages.len() + 1);
    for p in stages {
        let mut spirv = p.spirv.get().map_err(|e| e.to_string())?;
        if p.stage == Stage::Pixel {
            let (own, hash) = masked(b, p.hash, &spirv, at, writes_depth)?;
            spirv = own;
            for s in key.stages.iter_mut().filter(|s| s.0 == Stage::Pixel) {
                s.1 = hash;
            }
        }
        programs.push((p.stage, spirv, p.root.clone()));
    }
    if !stages.iter().any(|p| p.stage == Stage::Pixel) {
        let words = quad_fade::mask_only(at);
        let hash = name(&[0; 32], at, false);
        let spirv = Arc::new(Spirv {
            words,
            wave_size: 0,
        });
        key.stages.insert(1, (Stage::Pixel, hash));
        programs.insert(1, (Stage::Pixel, spirv, RootLayout::default()));
    }
    let own = RootLayout {
        push_base: at,
        user_data_words: 1,
        ..RootLayout::default()
    };
    Ok(b.compile.graphics_with(&key, programs, Some(&own)))
}

/// The key of pixel program `of` with a mask at `at`.
fn name(of: &[u8; 32], at: u32, writes_depth: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"quad-fade/1");
    h.update(of);
    h.update(&at.to_le_bytes());
    h.update(&[u8::from(writes_depth)]);
    *h.finalize().as_bytes()
}

/// `quad_fade::masked` of the pixel program `spirv` (its key: `of`) and the key it goes by, made
/// once for all the pipelines that use it.
fn masked(
    b: &Backend,
    of: [u8; 32],
    spirv: &Spirv,
    at: u32,
    writes_depth: bool,
) -> Result<(Arc<Spirv>, [u8; 32]), Why> {
    static MADE: OnceLock<Mutex<HashMap<[u8; 32], Weak<Spirv>>>> = OnceLock::new();
    let made = MADE.get_or_init(Default::default);
    let hash = name(&of, at, writes_depth);
    if let Some(s) = lock(made).get(&hash).and_then(Weak::upgrade) {
        return Ok((s, hash));
    }
    let words = quad_fade::masked(&spirv.words, at, writes_depth).map_err(|e| e.to_string())?;
    let s = Arc::new(Spirv {
        words,
        wave_size: spirv.wave_size,
    });
    // As the stages' own words: from the cache again when they are wanted again (`keep`).
    let entry = Key(hash);
    if keep::on() && (b.cache.has(&entry) || b.cache.put(&entry, &s).is_ok()) {
        keep::set_origin(&s, &b.cache, entry);
    }
    lock(made).insert(hash, Arc::downgrade(&s));
    Ok((s, hash))
}

/// The form of `pso` that leaves out the pixels whose bits the draw's own word has clear
/// (`Stage::Compute`'s user data, `CompilePool::graphics_with`), drawn as [`graphics`] with the same
/// arguments; `None` while it is not made, or if it has none. Never waits.
pub(crate) fn faded(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Option<Pipeline> {
    let (g, state) = pso.drawable().ok()?;
    let rects = state.topology == RECTANGLES || ia_rects;
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let known = lock(&g.faded).get(&bound).cloned();
    let asked = known.unwrap_or_else(|| {
        let asked = Asked::default();
        let wanted = g.all_stages(pso.b, rects).and_then(|stages| {
            let hashes = stages.iter().map(|p| (p.stage, p.hash)).collect();
            let key = key_of(state, &bound, hashes, &g.locations)?;
            Ok((stages, key))
        });
        match wanted {
            Ok((stages, key)) => hand_over(Job::Form {
                b: pso.b,
                stages,
                key: Box::new(key),
                asked: asked.clone(),
            }),
            // (the whole form says why)
            Err(_) => drop(asked.set(None)),
        }
        lock(&g.faded).insert(bound, asked.clone());
        asked
    });
    let ticket = (*asked.get()?)?;
    pso.b.compile.get(ticket)?.ok()
}

impl VkPso {
    /// Whether a stage before the pixels writes memory, so that a draw matters even where no pixel
    /// of it is left. `None` until that is known (the first call asks).
    pub(crate) fn writes_before_pixels(&self) -> Option<bool> {
        let (g, _) = self.drawable().ok()?;
        let mut first = false;
        let writes = g.writes.get_or_init(|| {
            first = true;
            Default::default()
        });
        if first {
            let mut stages = g.stages.clone();
            stages.retain(|p| p.stage != Stage::Pixel);
            hand_over(Job::Writes {
                stages,
                writes: writes.clone(),
            });
        }
        writes.get().copied()
    }
}
