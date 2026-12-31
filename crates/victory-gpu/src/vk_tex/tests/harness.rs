//! The fake card and the title's descriptions the tests make.

use super::*;

pub(super) const MIB: u64 = 1 << 20;
/// Title addresses below the pool window (class A): `addr(n)`.
pub(super) const A: u64 = 0x2_0000_0000;

pub(super) fn addr(n: u64) -> u64 {
    A + n * 0x1000_0000
}

/// Host memory the engine's page table does not cover (a class A texture
/// source: not title memory shown through sections). The window is
/// `[0, 2^37)` since WP-M15 and a plain `VirtualAlloc` in this process always
/// lands inside it, so this asks for an address above it (2^38 and up, the
/// way a class A reservation sits in the real title); freed with
/// `host_free` like any `HostAlloc`.
pub(super) fn host_alloc_outside_window(
    backend: &victory_vk::backend::Backend,
    size: usize,
) -> victory_vk::platform::HostAlloc {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let len = size.next_multiple_of(64 << 10);
    for k in 0..64usize {
        let hint = (1usize << 38) + k * (1usize << 30);
        // SAFETY: a plain reservation at a hinted address; null if taken.
        let p = unsafe {
            VirtualAlloc(
                hint as *const _,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if !p.is_null() {
            assert!(!backend.engine.pages.window().contains(p as u64));
            return victory_vk::platform::HostAlloc {
                ptr: p.cast(),
                len,
                write_watch: false,
            };
        }
    }
    panic!("no host buffer above the pool window");
}

pub(super) fn e(n: u64) -> GpuEpoch {
    GpuEpoch([n, n + 1, n + 2])
}

// ---- descriptions (the decode tests' helpers) ----

const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;
pub(super) const RENDER_TARGET: u32 = 1;
pub(super) const DEPTH: u32 = 2;
pub(super) const RGBA8: u32 = 28;

/// A 2-D texture in the library's pick of layout.
pub(super) fn plain(width: u64, height: u32, format: u32, mips: u16) -> Desc {
    Desc {
        dimension: TEXTURE_2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_count: 1,
        layout: 0,
        flags: 0,
    }
}

/// A 2-D RGBA8 array in an explicit swizzle mode.
pub(super) fn array(side: u64, layers: u16, mips: u16, mode: u32) -> Desc {
    Desc {
        depth_or_array_size: layers,
        layout: 0x100 | mode,
        ..plain(side, side as u32, RGBA8, mips)
    }
}

/// A 3-D RGBA8 texture in an explicit swizzle mode.
pub(super) fn volume(side: u32, depth: u16, mips: u16, mode: u32) -> Desc {
    Desc {
        dimension: TEXTURE_3D,
        depth_or_array_size: depth,
        layout: 0x100 | mode,
        ..plain(u64::from(side), side, RGBA8, mips)
    }
}

pub(super) fn buffer(bytes: u64) -> Desc {
    Desc {
        dimension: 1,
        height: 1,
        format: 0,
        ..plain(bytes, 1, 0, 1)
    }
}

// ---- the fake card ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Create(TextureId),
    Submitted,
    Retire {
        id: TextureId,
        last: GpuEpoch,
    },
    Upload {
        id: TextureId,
        subs: Vec<u32>,
    },
    // The frontend's own steps, logged by the tests' closures.
    RemoveLookups,
    ForgetDescriptors,
    FreeTitleMemory,
    /// WP-M20b: the work of the list the release belongs to, which runs after
    /// the hook's uploads.
    ListWork,
    // WP-20b (`tests/residency.rs`). Images are the fake's own numbers
    // (`vk::Image::as_raw`), distinct for every texture and every swap.
    /// Phase 1: a new image made and its copy item submitted.
    Begin {
        id: TextureId,
        from: u32,
        to: u32,
        image: u64,
    },
    /// `repoint(key, t)` with `t.texture()` the image shown.
    Repoint {
        key: TexKey,
        image: u64,
    },
    /// A view of `image` taken through the (fake) view cache: by `repoint`.
    NewViews {
        image: u64,
    },
    /// The cached views of `image` retire at `last` (`retire_replaced`).
    ForgetViews {
        image: u64,
        last: GpuEpoch,
    },
    /// The replaced image itself retires at `last`.
    RetireReplaced {
        image: u64,
        last: GpuEpoch,
    },
}

/// WP-M20b: the calls of the texture-source guards, kept apart from `log`
/// (the exact-log tests above don't know of them); `at` is the length of
/// `log` when the call was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SrcOp {
    Guard {
        id: TextureId,
        subresources: usize,
    },
    Rearm {
        id: TextureId,
        at: usize,
    },
    Unguard {
        id: TextureId,
        at: usize,
    },
    /// `mark_source`: the source bytes marked, and whether the texture was
    /// already findable by id (a hook call from another thread must find it).
    Mark {
        id: TextureId,
        bytes: u64,
        found: bool,
    },
}

pub(super) struct FakeCard {
    /// WP-M20b: see [`SrcOp`]; `guard_ok` is what `guard_source` answers.
    pub(super) src_ops: Mutex<Vec<SrcOp>>,
    pub(super) guard_ok: AtomicBool,
    /// H32: what `rearm_batch_on` answers, and each `rearm_sources` call's
    /// ids with the length of the log at the time.
    pub(super) batch_rearm: AtomicBool,
    pub(super) rearm_batches: Mutex<Vec<(Vec<TextureId>, usize)>>,
    /// Subresources one `record_upload` takes (`None`: all).
    pub(super) ring_limit: Mutex<Option<usize>>,
    /// WP-M23b: a ring with room for this many more subresources in all
    /// (`None`: unlimited); a call that asks for more takes what is left,
    /// empties the room and counts one refusal, as `StagingRing::take`.
    pub(super) ring_room: Mutex<Option<usize>>,
    /// `record_upload` calls, `unmapped` calls, and ring refusals so far.
    pub(super) upload_calls: AtomicU64,
    pub(super) unmapped_calls: AtomicU64,
    pub(super) ring_refusals: AtomicU64,
    /// Subresources with a page nothing maps (`unmapped` says so).
    pub(super) unmapped_subs: Mutex<HashSet<u32>>,
    pub(super) log: Mutex<Vec<Op>>,
    // The backend's locks, taken by the calls that take them there:
    // `st` by `submitted`, `images` by create and retire, `views` by retire,
    // the addr `RwLock` and the arena glue's state by nothing here (a test
    // holds them to show the code under test needs none).
    pub(super) st: Mutex<()>,
    pub(super) images: Mutex<()>,
    pub(super) views: Mutex<()>,
    pub(super) addr: RwLock<()>,
    pub(super) arena_state: Mutex<()>,
    /// The table under test, for the lock probe.
    pub(super) textures: Mutex<Weak<Textures>>,
    /// Calls made while this thread held `table` or the dead queue's lock.
    pub(super) violations: AtomicU64,
    /// What `submitted()` says.
    pub(super) epoch: Mutex<GpuEpoch>,
    pub(super) create_delay: Mutex<Duration>,
    /// `create` waits while this is set (after it set `creating`).
    pub(super) hold_create: AtomicBool,
    pub(super) creating: AtomicBool,
    pub(super) creates: AtomicU64,
    pub(super) fail_create: AtomicBool,
    /// What `record_upload` returns as not done.
    pub(super) not_done: Mutex<Vec<u32>>,
    /// While set, `submitted()` checks that this key and id are out of
    /// every lookup (release step 1 before step 2).
    pub(super) expect_gone: Mutex<Option<(TexKey, TextureId)>>,
    /// `forget_watch` calls, with the length of the log at the time.
    pub(super) watch_forgets: Mutex<Vec<(TextureId, usize)>>,
    // ---- WP-20b ----
    /// The real policy (CPU only): `create` tracks and reports every level
    /// present and resident from `create_first`, as `tex::create` will.
    pub(super) policy: victory_mem::resid::ResidencyPolicy,
    /// The first level `create` makes resident (clamped to the last level).
    pub(super) create_first: AtomicU32,
    /// Fake image numbers, from 1000.
    next_image: AtomicU64,
    /// What `pressure()` says.
    pub(super) pressure: AtomicU64,
    /// VRAM reclaim #1: the images (`place.offset`, see `create`) whose
    /// free `frees_memory` says gives memory back.
    pub(super) frees_images: Mutex<HashSet<u64>>,
    /// What `swap_begin` returns as `E_copy` (each call adds one queue-0 step).
    copy_epoch: Mutex<GpuEpoch>,
    /// What `reached(e)` compares against.
    pub(super) reached_to: Mutex<GpuEpoch>,
    /// `reached` calls (vk-audit-spike-killer: the step asks once per
    /// epoch it cannot rule out).
    pub(super) reached_calls: AtomicU64,
    /// `swap_begin` fails while set.
    pub(super) fail_begin: AtomicBool,
    /// `repoint` moves `submitted()` forward by one, as a list submitted
    /// during the re-point would.
    pub(super) repoint_submits: AtomicBool,
    /// Every `record_upload`: the image and the subresources asked for.
    pub(super) uploads_to: Mutex<Vec<(u64, Vec<u32>)>>,
    /// Every image retired (`retire` or `retire_replaced`), with `last`.
    pub(super) retired_images: Mutex<Vec<(u64, GpuEpoch)>>,
    /// What `swap_begin`'s own uploads return as not done.
    pub(super) begin_not_done: Mutex<Vec<u32>>,
    /// `create` tracks a texture whatever its usage (see `create`).
    pub(super) track_any_usage: AtomicBool,
    /// What `prelude_queued` says (every image's creation transition).
    pub(super) prelude_queued: AtomicBool,
    /// Run once inside `swap_begin`, with nothing held (a release hook call
    /// that lands while phase 1 is under way).
    pub(super) during_begin: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// vk-residency-batch: `swaps_begin` calls (card items) and the jobs in
    /// each, in order.
    pub(super) begin_items: Mutex<Vec<usize>>,
    /// `swaps_begin` fails every job while set (the item did not go out).
    pub(super) fail_item: AtomicBool,
    /// `swaps_begin` fails the job of this texture only (its recording).
    pub(super) fail_job: Mutex<Option<TextureId>>,
    /// Images `swaps_begin` destroyed at once (an item that did not go out).
    pub(super) freed_now: Mutex<Vec<u64>>,
    // ---- WP-M17 (`tests/presence.rs`) ----
    /// The engine: it watches each texture's source range and queues what
    /// `presence_changed` finds, as the real one does for xmem's hooks.
    pub(super) engine: victory_mem::Engine,
    /// Which levels of the texture at a source address the title has mapped
    /// now (a test's script; no entry: every level). `presence()` reads it.
    pub(super) scripted: Mutex<std::collections::HashMap<u64, Vec<bool>>>,
    /// What `frame()` and `now_ms()` say.
    pub(super) frame: AtomicU32,
    pub(super) clock_ms: AtomicU64,
    /// What `grow_room()` says unless `use_feed` is set.
    pub(super) room: AtomicU64,
    /// The driver's figures, which the feed reads: its budget and usage.
    pub(super) budget_bytes: Arc<AtomicU64>,
    pub(super) usage_bytes: Arc<AtomicU64>,
    /// `pressure()` and `grow_room()` come from the real feed (the 250 ms
    /// rate limit and the watermarks) over `budget_bytes` and `usage_bytes`.
    pub(super) use_feed: AtomicBool,
    pub(super) feed: feed::BudgetFeed,
    /// Reads of the budget the feed made.
    pub(super) feed_reads: Arc<AtomicU64>,
    /// Presence calls and the engine feed's switch, as the textures made them.
    pub(super) presence_calls: AtomicU64,
    /// vk-residency-opt: `source_counters` calls (the real one walks the
    /// whole guard table).
    pub(super) source_counter_calls: AtomicU64,
    // ---- WP-M20a ----
    /// The title memory the sources are classified against: a glue that
    /// records reservations (no card), and a heap over a fake address space.
    pub(super) glue: Arc<crate::vk_arenas::Arenas>,
    pub(super) space: Arc<crate::vk_heap::testing::DirtySpace>,
    pub(super) heap: Arc<crate::vk_heap::Heap>,
    // ---- WP-M25 ----
    /// What `slots_naming` says: the heap slots that name each key (`None`:
    /// not known, the card answers nothing).
    pub(super) named_slots: Mutex<Option<std::collections::HashMap<TexKey, u32>>>,
    /// The bytes every image `create` makes has (`ImagePlace::size`).
    pub(super) image_bytes: AtomicU64,
    // ---- main 12-07: re-upload content hashes ----
    /// The card stages through `prepare_upload` (`supports_batch_upload`)
    /// and hashes when asked to.
    pub(super) hashing: AtomicBool,
    /// The digest of each subresource's title bytes now (absent: 0).
    pub(super) digests: Mutex<std::collections::HashMap<u32, u64>>,
    /// `prepare_upload` calls given hashes to compare with.
    pub(super) hashed_calls: AtomicU64,
    /// vk-reup-killer: the hash mode of each hashed `prepare_upload` call.
    pub(super) hash_modes: Mutex<Vec<tex::HashMode>>,
    /// vk-reup-narrow: stripes per subresource the card says it hashed
    /// (0: it gives no stripe hashes back), and the `Narrow`s of each hashed
    /// call.
    pub(super) stripe_count: AtomicU64,
    pub(super) narrows: Mutex<Vec<Vec<tex::Narrow>>>,
    /// vk-tex-hook-opt: the uploads each `emit_uploads` call was given.
    pub(super) emits: Mutex<Vec<usize>>,
    // ---- vk-fix-slot-audit ----
    /// Views `prepare_views` makes the first time it is asked about an image
    /// (later calls for it: 0, as the view cache has them); 0: none ever.
    pub(super) prepare_makes: AtomicU64,
    /// Every `prepare_views` call: the image, what it answered, and the
    /// length of `log` at the time (kept apart: the exact-log tests).
    pub(super) prepares: Mutex<Vec<(u64, usize, usize)>>,
}

impl FakeCard {
    pub(super) fn new() -> FakeCard {
        let budget_bytes = Arc::new(AtomicU64::new(0));
        let usage_bytes = Arc::new(AtomicU64::new(0));
        let feed_reads = Arc::new(AtomicU64::new(0));
        let read = {
            let (b, u, n) = (
                budget_bytes.clone(),
                usage_bytes.clone(),
                feed_reads.clone(),
            );
            Box::new(move || {
                n.fetch_add(1, Relaxed);
                victory_mem::Budget {
                    device_budget: b.load(Relaxed),
                    device_usage: u.load(Relaxed),
                    ..Default::default()
                }
            })
        };
        let glue = Arc::new(crate::vk_arenas::Arenas::new());
        let space = Arc::new(crate::vk_heap::testing::DirtySpace::default());
        let heap = Arc::new(crate::vk_heap::Heap::new(
            glue.clone(),
            space.clone(),
            Arc::new(crate::vk_heap::testing::NeverLater),
        ));
        FakeCard {
            glue,
            space,
            heap,
            src_ops: Mutex::new(Vec::new()),
            guard_ok: AtomicBool::new(true),
            batch_rearm: AtomicBool::new(false),
            rearm_batches: Mutex::new(Vec::new()),
            ring_limit: Mutex::new(None),
            ring_room: Mutex::new(None),
            upload_calls: AtomicU64::new(0),
            unmapped_calls: AtomicU64::new(0),
            ring_refusals: AtomicU64::new(0),
            unmapped_subs: Mutex::new(HashSet::new()),
            engine: victory_mem::Engine::new(Range::new(0, 1 << 37)),
            scripted: Mutex::new(Default::default()),
            frame: AtomicU32::new(0),
            clock_ms: AtomicU64::new(1_000),
            room: AtomicU64::new(u64::MAX),
            budget_bytes,
            usage_bytes,
            use_feed: AtomicBool::new(false),
            feed: feed::BudgetFeed::new(read, victory_mem::Watermarks::DEFAULT),
            feed_reads,
            presence_calls: AtomicU64::new(0),
            source_counter_calls: AtomicU64::new(0),
            log: Mutex::new(Vec::new()),
            st: Mutex::new(()),
            images: Mutex::new(()),
            views: Mutex::new(()),
            addr: RwLock::new(()),
            arena_state: Mutex::new(()),
            textures: Mutex::new(Weak::new()),
            violations: AtomicU64::new(0),
            epoch: Mutex::new(e(1)),
            create_delay: Mutex::new(Duration::ZERO),
            hold_create: AtomicBool::new(false),
            creating: AtomicBool::new(false),
            creates: AtomicU64::new(0),
            fail_create: AtomicBool::new(false),
            not_done: Mutex::new(Vec::new()),
            expect_gone: Mutex::new(None),
            watch_forgets: Mutex::new(Vec::new()),
            policy: victory_mem::resid::ResidencyPolicy::new(),
            create_first: AtomicU32::new(0),
            next_image: AtomicU64::new(1000),
            pressure: AtomicU64::new(0),
            frees_images: Mutex::new(HashSet::new()),
            copy_epoch: Mutex::new(e(10)),
            reached_to: Mutex::new(GpuEpoch::default()),
            reached_calls: AtomicU64::new(0),
            fail_begin: AtomicBool::new(false),
            repoint_submits: AtomicBool::new(false),
            uploads_to: Mutex::new(Vec::new()),
            retired_images: Mutex::new(Vec::new()),
            begin_not_done: Mutex::new(Vec::new()),
            track_any_usage: AtomicBool::new(false),
            during_begin: Mutex::new(None),
            begin_items: Mutex::new(Vec::new()),
            fail_item: AtomicBool::new(false),
            fail_job: Mutex::new(None),
            freed_now: Mutex::new(Vec::new()),
            prelude_queued: AtomicBool::new(false),
            named_slots: Mutex::new(None),
            image_bytes: AtomicU64::new(0),
            hashing: AtomicBool::new(false),
            digests: Mutex::new(std::collections::HashMap::new()),
            hashed_calls: AtomicU64::new(0),
            hash_modes: Mutex::new(Vec::new()),
            stripe_count: AtomicU64::new(0),
            narrows: Mutex::new(Vec::new()),
            emits: Mutex::new(Vec::new()),
            prepare_makes: AtomicU64::new(0),
            prepares: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn image(&self) -> vk::Image {
        vk::Image::from_raw(self.next_image.fetch_add(1, Relaxed))
    }

    pub(super) fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    pub(super) fn log(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    pub(super) fn set_epoch(&self, n: u64) {
        *self.epoch.lock().unwrap() = e(n);
    }

    /// Counts a call made while this thread holds `table` (and, unless
    /// `hook`, the dead queue's lock): every card call must be made with
    /// nothing held. The hook's `record_upload` is the one call that may be
    /// made while a test holds the dead queue's lock on purpose.
    fn probe(&self, hook: bool) {
        if let Some(t) = self.textures.lock().unwrap().upgrade() {
            if matches!(t.table.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
                self.violations.fetch_add(1, Relaxed);
            }
            if !hook
                && matches!(
                    t.dead.q.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                )
            {
                self.violations.fetch_add(1, Relaxed);
            }
            // WP-20b: the residency lock is a leaf too: no card call is made
            // with it held.
            if !hook && matches!(t.resid.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
                self.violations.fetch_add(1, Relaxed);
            }
        }
    }
}

fn null_place() -> victory_vk::mem::image_arena::ImagePlace {
    victory_vk::mem::image_arena::ImagePlace {
        memory: vk::DeviceMemory::null(),
        offset: 0,
        size: 0,
        block: 0,
    }
}

impl TexCard for FakeCard {
    fn create(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        present: Option<&[bool]>,
    ) -> Result<tex::Texture, String> {
        self.probe(false);
        self.creating.store(true, Relaxed);
        let delay = *self.create_delay.lock().unwrap();
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        while self.hold_create.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        // As `tex::create`: the image arena's lock.
        let _images = self.images.lock().unwrap();
        self.creates.fetch_add(1, Relaxed);
        if self.fail_create.load(Relaxed) {
            return Err("no memory".into());
        }
        self.push(Op::Create(id));
        // As `tex::create` (and its WP-20b successor): a texture with a
        // source is tracked, every level present, and resident from the
        // level this card was told to make.
        // WP-M17: the levels the title has present decide the first one (the
        // fake tracks no mip tail: the last level stands in for one), unless
        // a test asked for more with `create_first`.
        let from_presence = present
            .filter(|p| p.len() == desc.mips as usize && desc.source.is_some())
            .map_or(0, |p| {
                victory_mem::resid::wanted_first(p, desc.mips)
                    .unwrap_or_else(|| victory_mem::resid::floor_level(desc.mips, desc.mips))
            });
        let first = self
            .create_first
            .load(Relaxed)
            .max(from_presence)
            .min(desc.mips.saturating_sub(1));
        // As `tex::create`: the watch covers every byte of every subresource.
        if let Some(src) = &desc.source {
            let start = src.subresources.iter().map(|s| s.0).min();
            let end = src.subresources.iter().map(|s| s.0 + s.1).max();
            if let (Some(start), Some(end)) = (start, end) {
                self.engine.textures.watch(
                    id,
                    Range {
                        start: src.address + start,
                        end: src.address + end,
                    },
                );
            }
        }
        // WP-M16: only sampled-only textures are tracked (a test sets
        // `track_any_usage` to make the policy hold one anyway, which the
        // step must still refuse).
        if desc.source.is_some()
            && (self.track_any_usage.load(Relaxed) || tex::residency_eligible(desc.usage))
        {
            let sizes: Vec<u64> = (0..desc.mips)
                .map(|m| {
                    u64::from((desc.extent.width >> m).max(1) * (desc.extent.height >> m).max(1))
                        * 4
                })
                .collect();
            self.policy.track(id, &sizes, desc.mips);
            for m in 0..desc.mips {
                self.policy
                    .set_present(id, m, present.is_none_or(|p| p[m as usize]));
            }
            self.policy.set_resident(id, Some(first));
        }
        let image = self.image();
        Ok(tex::Texture {
            id,
            image,
            format: vk::Format::R8G8B8A8_UNORM,
            desc: desc.clone(),
            // The offset names the image, for `frees_memory`.
            place: victory_vk::mem::image_arena::ImagePlace {
                size: self.image_bytes.load(Relaxed),
                offset: vk::Handle::as_raw(image),
                ..null_place()
            },
            first_level: first,
        })
    }

    fn slots_naming(&self, keys: &[(TexKey, u64)]) -> Vec<u32> {
        let named = self.named_slots.lock().unwrap();
        match &*named {
            Some(m) => keys
                .iter()
                .map(|(k, _)| m.get(k).copied().unwrap_or(0))
                .collect(),
            None => Vec::new(),
        }
    }

    fn retire(&self, t: tex::Texture, last: GpuEpoch) {
        self.probe(false);
        // As `tex::retire`: views, then the arena.
        let _views = self.views.lock().unwrap();
        let _images = self.images.lock().unwrap();
        self.retired_images
            .lock()
            .unwrap()
            .push((t.image.as_raw(), last));
        self.push(Op::Retire { id: t.id, last });
    }

    fn record_upload(
        &self,
        _rec: &Rec<'_>,
        t: &tex::Texture,
        subresources: &[u32],
        tickets: &mut Vec<Ticket>,
    ) -> Result<tex::Uploaded, String> {
        // Called under the submitter's lock, and (by the hook rule) with the
        // table's lock already let go.
        self.probe(true);
        // WP-M20b: a staging ring that holds `ring_limit` subresources a call:
        // the rest come back not done (as `tex::record_upload`'s full ring).
        self.upload_calls.fetch_add(1, Relaxed);
        let mut limit = self.ring_limit.lock().unwrap().unwrap_or(usize::MAX);
        let mut ring_full = false;
        if let Some(room) = self.ring_room.lock().unwrap().as_mut() {
            let take = (*room).min(subresources.len());
            if take < subresources.len() {
                self.ring_refusals.fetch_add(1, Relaxed);
                ring_full = true;
            }
            *room -= take;
            limit = limit.min(take);
            if take == 0 {
                // Nothing staged: no upload to log, no ticket.
                return Ok(tex::Uploaded {
                    not_done: subresources.to_vec(),
                    ring_full,
                });
            }
        }
        let (done, left) = subresources.split_at(limit.min(subresources.len()));
        self.uploads_to
            .lock()
            .unwrap()
            .push((t.image.as_raw(), done.to_vec()));
        self.push(Op::Upload {
            id: t.id,
            subs: done.to_vec(),
        });
        tickets.push(Ticket(1000 + u64::from(t.id.0)));
        let mut rest = left.to_vec();
        rest.extend(self.not_done.lock().unwrap().iter().copied());
        Ok(tex::Uploaded {
            not_done: rest,
            ring_full,
        })
    }

    fn supports_batch_upload(&self) -> bool {
        self.hashing.load(Relaxed)
    }

    /// As `tex::prepare_upload_ring_planned`, with `digests` for the title's
    /// bytes: a subresource the image does not hold is done with nothing
    /// staged; with a hash plan, one whose digest is in its `prev` is
    /// skipped and every other one staged gets its digest in `new_hashes`
    /// (in every mode: the fake has no class A CPU detile). What is staged
    /// is logged as one upload (`emit_uploads` adds nothing).
    fn prepare_upload(
        &self,
        t: &tex::Texture,
        subresources: &[u32],
        hash: Option<tex::HashPlan<'_>>,
    ) -> Result<tex::PreparedUpload, String> {
        self.probe(true);
        let prev_hashes = hash.map(|h| h.prev);
        if let Some(h) = hash {
            self.hashed_calls.fetch_add(1, Relaxed);
            self.hash_modes.lock().unwrap().push(h.mode);
            self.narrows.lock().unwrap().push(h.narrow.to_vec());
        }
        let n_stripes = if hash.is_some_and(|h| h.keep) {
            self.stripe_count.load(Relaxed)
        } else {
            0
        };
        let digests = self.digests.lock().unwrap().clone();
        let bytes = |s: u32| {
            t.desc
                .source
                .as_ref()
                .and_then(|src| src.subresources.get(s as usize))
                .map_or(0, |sub| sub.1)
        };
        let (mut staged, mut fresh, mut skipped, mut skipped_b) =
            (Vec::new(), Vec::new(), Vec::new(), 0u64);
        for &s in subresources.iter().filter(|&&s| t.holds(s)) {
            let d = digests.get(&s).copied().unwrap_or(0);
            if let Some(prev) = prev_hashes {
                if prev.contains(&(s, d)) {
                    skipped.push(s);
                    skipped_b += bytes(s);
                    continue;
                }
                fresh.push((s, d));
            }
            staged.push(s);
        }
        // The ring's room, as `record_upload` (WP-M23b): what does not fit
        // comes back not done (with no hash), and the call says it was
        // refused.
        let mut not_done = Vec::new();
        let mut ring_full = false;
        if let Some(room) = self.ring_room.lock().unwrap().as_mut() {
            let take = (*room).min(staged.len());
            if take < staged.len() {
                self.ring_refusals.fetch_add(1, Relaxed);
                ring_full = true;
                not_done = staged.split_off(take);
                fresh.retain(|(s, _)| !not_done.contains(s));
            }
            *room -= take;
        }
        if !staged.is_empty() {
            self.uploads_to
                .lock()
                .unwrap()
                .push((t.image.as_raw(), staged.clone()));
            self.push(Op::Upload {
                id: t.id,
                subs: staged,
            });
        }
        let mut out = tex::PreparedUpload::unstaged(t, not_done, fresh, skipped, skipped_b);
        out.ring_full = ring_full;
        if n_stripes > 0 {
            out.stripe_hashes = out
                .new_hashes
                .iter()
                .map(|&(s, d)| (s, (0..n_stripes).map(|i| d ^ i).collect()))
                .collect();
        }
        Ok(out)
    }

    fn emit_uploads(
        &self,
        _rec: &Rec<'_>,
        batch: &[tex::PreparedUpload],
        _tickets: &mut Vec<Ticket>,
    ) {
        self.emits.lock().unwrap().push(batch.len());
    }

    fn submitted(&self) -> GpuEpoch {
        // Takes the submitter's lock, as the real one.
        let _st = self.st.lock().unwrap();
        self.probe(false);
        if let Some((key, id)) = *self.expect_gone.lock().unwrap()
            && let Some(t) = self.textures.lock().unwrap().upgrade()
        {
            match t.table.try_lock() {
                Ok(table) => {
                    if table.slots.contains_key(&key) || t.ids.contains_key(&id) {
                        self.violations.fetch_add(1, Relaxed);
                    }
                }
                Err(_) => {
                    self.violations.fetch_add(1, Relaxed);
                }
            }
        }
        self.push(Op::Submitted);
        *self.epoch.lock().unwrap()
    }

    fn forget_watch(&self, id: TextureId) {
        // No submitter lock here (the real one is two engine forgets).
        self.probe(false);
        let at = self.log.lock().unwrap().len();
        self.watch_forgets.lock().unwrap().push((id, at));
        self.engine.textures.forget(id);
        self.policy.forget(id);
    }

    fn register_source(
        &self,
        id: u64,
        address: u64,
        bytes: u64,
        skip_large: bool,
    ) -> crate::vk_heap::SourceClass {
        self.heap
            .register_texture_with_opts(id, address, bytes, skip_large)
    }

    fn forget_source(&self, id: u64) {
        self.heap.forget_texture(id);
    }

    fn guard_source(&self, id: TextureId, source: &tex::Source) -> bool {
        // No submitter lock (the real one is the engine's protect lock).
        self.probe(false);
        self.src_ops.lock().unwrap().push(SrcOp::Guard {
            id,
            subresources: source.subresources.len(),
        });
        self.guard_ok.load(Relaxed)
    }

    fn rearm_source(&self, id: TextureId) {
        // Called by the hook, under the submitter's lock.
        self.probe(true);
        let at = self.log.lock().unwrap().len();
        self.src_ops.lock().unwrap().push(SrcOp::Rearm { id, at });
    }

    fn rearm_sources(&self, ids: &[TextureId]) {
        let at = self.log.lock().unwrap().len();
        self.rearm_batches.lock().unwrap().push((ids.to_vec(), at));
        for &id in ids {
            self.rearm_source(id);
        }
    }

    fn rearm_batch_on(&self) -> bool {
        self.batch_rearm.load(Relaxed)
    }

    fn unmapped(&self, _t: &tex::Texture, rest: &[u32]) -> Vec<u32> {
        self.unmapped_calls.fetch_add(1, Relaxed);
        let set = self.unmapped_subs.lock().unwrap();
        rest.iter().copied().filter(|s| set.contains(s)).collect()
    }

    fn mark_source(&self, id: TextureId, source: &tex::Source) -> u64 {
        // As the real one: the engine's mark of the whole extent; no submitter
        // lock.
        self.probe(false);
        let start = source.subresources.iter().map(|s| s.0).min();
        let end = source.subresources.iter().map(|s| s.0 + s.1).max();
        let bytes: u64 = source.subresources.iter().map(|s| s.1).sum();
        if let (Some(start), Some(end), true) = (start, end, bytes > 0) {
            self.engine.mark_texture(
                id,
                Range {
                    start: source.address + start,
                    end: source.address + end,
                },
            );
        }
        let found = self
            .textures
            .lock()
            .unwrap()
            .upgrade()
            .is_some_and(|t| t.by_id(id).is_some());
        self.src_ops
            .lock()
            .unwrap()
            .push(SrcOp::Mark { id, bytes, found });
        bytes
    }

    fn unguard_source(&self, id: TextureId) {
        self.probe(false);
        let at = self.log.lock().unwrap().len();
        self.src_ops.lock().unwrap().push(SrcOp::Unguard { id, at });
    }

    fn presence(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        self.presence_calls.fetch_add(1, Relaxed);
        let src = desc.source.as_ref()?;
        tex::residency_eligible(desc.usage).then(|| {
            self.scripted
                .lock()
                .unwrap()
                .get(&src.address)
                .cloned()
                .unwrap_or_else(|| vec![true; desc.mips as usize])
        })
    }

    fn source_counters(&self) -> victory_mem::guard::TexSourceCounters {
        self.source_counter_calls.fetch_add(1, Relaxed);
        victory_mem::guard::TexSourceCounters::default()
    }

    /// WP-M23: the same script as `presence`, for any usage.
    fn levels_present(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        let src = desc.source.as_ref()?;
        Some(
            self.scripted
                .lock()
                .unwrap()
                .get(&src.address)
                .cloned()
                .unwrap_or_else(|| vec![true; desc.mips as usize]),
        )
    }

    fn take_presence_changed(&self) -> Vec<TextureId> {
        self.engine.take_presence_changed()
    }

    fn presence_feed(&self, on: bool) {
        self.engine.presence.set_on(on);
    }

    fn grow_room(&self) -> u64 {
        if self.use_feed.load(Relaxed) {
            return self.feed.poll(self.clock_ms.load(Relaxed)).headroom.room;
        }
        self.room.load(Relaxed)
    }

    fn reading(&self) -> feed::Reading {
        if self.use_feed.load(Relaxed) {
            return self.feed.poll(self.clock_ms.load(Relaxed));
        }
        feed::Reading::default()
    }

    fn frame(&self) -> u32 {
        self.frame.load(Relaxed)
    }

    fn now_ms(&self) -> u64 {
        self.clock_ms.load(Relaxed)
    }

    fn prelude_queued(&self, _image: vk::Image) -> bool {
        self.probe(false);
        self.prelude_queued.load(Relaxed)
    }

    fn policy(&self) -> &victory_mem::resid::ResidencyPolicy {
        &self.policy
    }

    fn frees_memory(&self, places: &[victory_vk::mem::image_arena::ImagePlace]) -> Vec<bool> {
        let set = self.frees_images.lock().unwrap();
        places.iter().map(|p| set.contains(&p.offset)).collect()
    }

    fn pressure(&self) -> u64 {
        self.probe(false);
        if self.use_feed.load(Relaxed) {
            return self
                .feed
                .poll(self.clock_ms.load(Relaxed))
                .headroom
                .pressure;
        }
        self.pressure.load(Relaxed)
    }

    fn swap_prepare(&self, t: &tex::Texture, first: u32, mv: bool) -> Result<Prepared, String> {
        // As the real one: no lock of ours held; the arena's lock for the
        // image, never the submitter's.
        self.probe(false);
        let _images = self.images.lock().unwrap();
        if self.fail_begin.load(Relaxed) {
            return Err("no memory".into());
        }
        let first = if mv { t.first_level } else { first };
        // Levels the new image holds that the old one does not come from the
        // title (a grow); the subresources are `layer * mips + level`.
        let mips = t.desc.mips;
        let n = t
            .desc
            .source
            .as_ref()
            .map_or(0, |s| s.subresources.len() as u32);
        let wanted: Vec<u32> = (0..n)
            .filter(|i| (first..t.first_level).contains(&(i % mips)))
            .collect();
        Ok(Prepared {
            new: tex::Texture {
                id: t.id,
                image: self.image(),
                format: t.format,
                desc: t.desc.clone(),
                place: t.place,
                first_level: first,
            },
            wanted,
        })
    }

    fn swaps_begin(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>> {
        // As the real one: no lock of ours held; the submitter's lock once
        // (`submitted()` for `after`, `run_item`) for every job.
        self.probe(false);
        self.begin_items.lock().unwrap().push(jobs.len());
        {
            let _st = self.st.lock().unwrap();
        }
        if self.fail_item.load(Relaxed) {
            let mut freed = self.freed_now.lock().unwrap();
            return jobs
                .into_iter()
                .map(|(_, p)| {
                    freed.push(p.new.image.as_raw());
                    Err("the item did not go out".into())
                })
                .collect();
        }
        let e_copy = *self.copy_epoch.lock().unwrap();
        let fail_job = *self.fail_job.lock().unwrap();
        let mut out = Vec::with_capacity(jobs.len());
        for (t, p) in jobs {
            self.push(Op::Begin {
                id: t.id,
                from: t.first_level,
                to: p.new.first_level,
                image: p.new.image.as_raw(),
            });
            if fail_job == Some(t.id) {
                // Retired at E_copy, as the real one does.
                self.retired_images
                    .lock()
                    .unwrap()
                    .push((p.new.image.as_raw(), e_copy));
                out.push(Err("recording failed".into()));
                continue;
            }
            out.push(Ok(Swap {
                new: p.new,
                e_copy,
                uploaded: p.wanted,
                not_done: self.begin_not_done.lock().unwrap().clone(),
            }));
        }
        // A release landing while phase 1 runs (a test's closure).
        if let Some(f) = self.during_begin.lock().unwrap().take() {
            f();
        }
        out
    }

    fn reached(&self, e: GpuEpoch) -> bool {
        // Lock-free as the real one: no `st`.
        self.probe(false);
        self.reached_calls.fetch_add(1, Relaxed);
        e.passed(&self.reached_to.lock().unwrap())
    }

    fn repoint(&self, key: TexKey, t: &VkTexture) {
        self.probe(false);
        let image = t.texture().image.as_raw();
        self.push(Op::Repoint { key, image });
        // The view cache: new views for the image the texture names now.
        self.push(Op::NewViews { image });
        if self.repoint_submits.load(Relaxed) {
            let mut ep = self.epoch.lock().unwrap();
            *ep = e(ep.0[0] + 1);
        }
    }

    fn prepare_views(
        &self,
        _key: TexKey,
        image: vk::Image,
        _desc: &tex::TextureDesc,
        _first_level: u32,
        _twinned: bool,
    ) -> usize {
        self.probe(false);
        let image = image.as_raw();
        let at = self.log.lock().unwrap().len();
        let mut p = self.prepares.lock().unwrap();
        let made = if p.iter().any(|(i, _, _)| *i == image) {
            0
        } else {
            self.prepare_makes.load(Relaxed) as usize
        };
        p.push((image, made, at));
        made
    }

    fn retire_replaced(&self, old: tex::Texture, last: GpuEpoch) {
        self.probe(false);
        let _views = self.views.lock().unwrap();
        let _images = self.images.lock().unwrap();
        let image = old.image.as_raw();
        self.retired_images.lock().unwrap().push((image, last));
        self.push(Op::ForgetViews { image, last });
        self.push(Op::RetireReplaced { image, last });
    }
}

pub(super) fn setup() -> (Arc<Textures>, Arc<FakeCard>) {
    let card = Arc::new(FakeCard::new());
    let t = Arc::new(Textures::new());
    *card.textures.lock().unwrap() = Arc::downgrade(&t);
    assert!(t.attach(card.clone()));
    (t, card)
}

/// A 256x256 RGBA8 texture of two mips (class A source at `addr(n)`).
pub(super) fn make(t: &Textures, n: u64) -> Arc<VkTexture> {
    t.get_or_create(
        TexKey::Resource(n as usize),
        &plain(256, 256, RGBA8, 2),
        addr(n),
    )
    .expect("create")
}

pub(super) fn key(n: u64) -> TexKey {
    TexKey::Resource(n as usize)
}

/// xorshift64*: the random tests' numbers, the same in every run.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) % n
    }
}

/// Title bytes of subresource `i` of `t`.
pub(super) fn sub_range(t: &VkTexture, i: usize) -> Range {
    let cur = t.texture();
    let s = cur.desc.source.as_ref().expect("a source");
    let (off, len) = s.subresources[i];
    Range {
        start: s.address + off,
        end: s.address + off + len,
    }
}

pub(super) fn rec() -> Rec<'static> {
    Rec {
        device: None,
        cb: vk::CommandBuffer::null(),
    }
}

/// Runs `f` on another thread and fails the test if it does not return:
/// it needed a lock the test is holding.
pub(super) fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(v) => v,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("blocked for 10 s, it took a lock it must not: {what}")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("panicked: {what}"),
    }
}

pub(super) fn invariant(c: &Counters) {
    assert_eq!(
        c.created,
        c.live + c.dead_depth + c.retired,
        "created = live + dead + retired: {c:?}"
    );
}
