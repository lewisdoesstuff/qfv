//! P2b phase 1: the tests pin the spec (victory-notes/vk/p2-design-2026-12-02.md
//! D2-D4 and "vk-lead's answers"; p2-memory-research §2-4; frontend-surface
//! §3.7 R01-R09), not an implementation. Phase 1 wrote them ignored and
//! failing on the unwritten bodies; phase 2 runs them all. They look at the card's calls, the lookups and the counters, never at private
//! state beyond the locks the spec names (`table`, the dead queue's `q`) and
//! the id counter.
//!
//! CPU only: [`FakeCard`] stands in for the backend. It logs every call,
//! keeps the locks the real backend has (the submitter's `st`, `images`,
//! `views`, the addr `RwLock`, the arena glue's state) and takes them in the
//! calls that take them there, so a test that holds them while running code
//! that must not need them finds a deadlock (the `within` watchdog). The
//! `gpu_` tests use the real backend.
//!
//! Build: `rbuild.sh <wt> F:/victory-target/<x> tests --features victory-gpu/vk`.
//! CPU set: the exe with `--skip ::gpu_ --skip ::warp_ --skip ::serial_`
//! after wait-quiet; the P2b tests with `--ignored`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, RwLock, Weak};
use std::time::Duration;

use ash::vk::Handle as _;
use victory_decode::texture::{Desc, source_layout};

use super::*;

const MIB: u64 = 1 << 20;
/// Title addresses below the pool window (class A): `addr(n)`.
const A: u64 = 0x2_0000_0000;

fn addr(n: u64) -> u64 {
    A + n * 0x1000_0000
}

/// Host memory the engine's page table does not cover (a class A texture
/// source: not title memory shown through sections). The window is
/// `[0, 2^37)` since WP-M15 and a plain `VirtualAlloc` in this process always
/// lands inside it, so this asks for an address above it (2^38 and up, the
/// way a class A reservation sits in the real title); freed with
/// `host_free` like any `HostAlloc`.
fn host_alloc_outside_window(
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

fn e(n: u64) -> GpuEpoch {
    GpuEpoch([n, n + 1, n + 2])
}

#[test]
fn vk_cpu_alias_watch_parses_ids_and_picks_its_frames() {
    use super::alias_watch::{due, overlaps, parse_ids};
    assert_eq!(parse_ids(Some("1703, 12,x,,7")), vec![1703, 12, 7]);
    assert!(parse_ids(None).is_empty());
    assert!(parse_ids(Some("")).is_empty());
    assert!(due(5, 300, true));
    assert!(due(600, 300, false));
    assert!(!due(601, 300, false));
    assert!(!due(0, 300, false));
    assert!(!due(600, 0, false));
    assert!(overlaps((0x100, 0x200), (0x1ff, 0x300)));
    assert!(!overlaps((0x100, 0x200), (0x200, 0x300)));
    assert!(overlaps((0x100, 0x400), (0x200, 0x300)));
}

// WP-20b: residency grow/shrink through the card seam (`tests/residency.rs`;
// a child of this module: it uses the fake card's private state).
mod residency;
// WP-M17: residency able to go live: the presence feed, the budget feed, the
// use stamps (`tests/presence.rs`).
mod presence;
// Retirement of dead superseded textures and the lean audit
// (`tests/retire.rs`).
mod retire;
// Main 12-07: the re-upload content-hash skip (`tests/reup_hash.rs`).
mod reup_hash;
// vk-wave4: the dead-queue drain on `vk-dead-drain` (`tests/dead_drain.rs`).
mod dead_drain;
// vk-audit-spike-killer: the audit's lock-light snapshot and the batched
// phase 2 (`tests/audit_snapshot.rs`).
mod audit_snapshot;
// vk-tex-sup-reup-opt: superseded at creation, the coalescing hold, the
// stale prefilter (`tests/eager_super.rs`).
mod eager_super;
// vk-tex-super-and-res-opt: clobbered subresources of superseded textures
// (`tests/clobber.rs`).
mod clobber;
// vk-w16b: the mips worker's re-points wait for their views' gate
// (`tests/views_first.rs`).
mod views_first;
// W42-2: the frame's upload budget on the batched walk and its round robin
// (`tests/budget.rs`).
mod budget;

// ---- descriptions (the decode tests' helpers) ----

const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;
const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const RGBA8: u32 = 28;

/// A 2-D texture in the library's pick of layout.
fn plain(width: u64, height: u32, format: u32, mips: u16) -> Desc {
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
fn array(side: u64, layers: u16, mips: u16, mode: u32) -> Desc {
    Desc {
        depth_or_array_size: layers,
        layout: 0x100 | mode,
        ..plain(side, side as u32, RGBA8, mips)
    }
}

/// A 3-D RGBA8 texture in an explicit swizzle mode.
fn volume(side: u32, depth: u16, mips: u16, mode: u32) -> Desc {
    Desc {
        dimension: TEXTURE_3D,
        depth_or_array_size: depth,
        layout: 0x100 | mode,
        ..plain(u64::from(side), side, RGBA8, mips)
    }
}

fn buffer(bytes: u64) -> Desc {
    Desc {
        dimension: 1,
        height: 1,
        format: 0,
        ..plain(bytes, 1, 0, 1)
    }
}

// ---- the fake card ----

#[derive(Clone, Debug, PartialEq, Eq)]
enum Op {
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
enum SrcOp {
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

struct FakeCard {
    /// WP-M20b: see [`SrcOp`]; `guard_ok` is what `guard_source` answers.
    src_ops: Mutex<Vec<SrcOp>>,
    guard_ok: AtomicBool,
    /// H32: what `rearm_batch_on` answers, and each `rearm_sources` call's
    /// ids with the length of the log at the time.
    batch_rearm: AtomicBool,
    rearm_batches: Mutex<Vec<(Vec<TextureId>, usize)>>,
    /// Subresources one `record_upload` takes (`None`: all).
    ring_limit: Mutex<Option<usize>>,
    /// WP-M23b: a ring with room for this many more subresources in all
    /// (`None`: unlimited); a call that asks for more takes what is left,
    /// empties the room and counts one refusal, as `StagingRing::take`.
    ring_room: Mutex<Option<usize>>,
    /// `record_upload` calls, `unmapped` calls, and ring refusals so far.
    upload_calls: AtomicU64,
    unmapped_calls: AtomicU64,
    ring_refusals: AtomicU64,
    /// Subresources with a page nothing maps (`unmapped` says so).
    unmapped_subs: Mutex<HashSet<u32>>,
    log: Mutex<Vec<Op>>,
    // The backend's locks, taken by the calls that take them there:
    // `st` by `submitted`, `images` by create and retire, `views` by retire,
    // the addr `RwLock` and the arena glue's state by nothing here (a test
    // holds them to show the code under test needs none).
    st: Mutex<()>,
    images: Mutex<()>,
    views: Mutex<()>,
    addr: RwLock<()>,
    arena_state: Mutex<()>,
    /// The table under test, for the lock probe.
    textures: Mutex<Weak<Textures>>,
    /// Calls made while this thread held `table` or the dead queue's lock.
    violations: AtomicU64,
    /// What `submitted()` says.
    epoch: Mutex<GpuEpoch>,
    create_delay: Mutex<Duration>,
    /// `create` waits while this is set (after it set `creating`).
    hold_create: AtomicBool,
    creating: AtomicBool,
    creates: AtomicU64,
    fail_create: AtomicBool,
    /// What `record_upload` returns as not done.
    not_done: Mutex<Vec<u32>>,
    /// While set, `submitted()` checks that this key and id are out of
    /// every lookup (release step 1 before step 2).
    expect_gone: Mutex<Option<(TexKey, TextureId)>>,
    /// `forget_watch` calls, with the length of the log at the time.
    watch_forgets: Mutex<Vec<(TextureId, usize)>>,
    // ---- WP-20b ----
    /// The real policy (CPU only): `create` tracks and reports every level
    /// present and resident from `create_first`, as `tex::create` will.
    policy: victory_mem::resid::ResidencyPolicy,
    /// The first level `create` makes resident (clamped to the last level).
    create_first: AtomicU32,
    /// Fake image numbers, from 1000.
    next_image: AtomicU64,
    /// What `pressure()` says.
    pressure: AtomicU64,
    /// VRAM reclaim #1: the images (`place.offset`, see `create`) whose
    /// free `frees_memory` says gives memory back.
    frees_images: Mutex<HashSet<u64>>,
    /// What `swap_begin` returns as `E_copy` (each call adds one queue-0 step).
    copy_epoch: Mutex<GpuEpoch>,
    /// What `reached(e)` compares against.
    reached_to: Mutex<GpuEpoch>,
    /// `reached` calls (vk-audit-spike-killer: the step asks once per
    /// epoch it cannot rule out).
    reached_calls: AtomicU64,
    /// `swap_begin` fails while set.
    fail_begin: AtomicBool,
    /// `repoint` moves `submitted()` forward by one, as a list submitted
    /// during the re-point would.
    repoint_submits: AtomicBool,
    /// Every `record_upload`: the image and the subresources asked for.
    uploads_to: Mutex<Vec<(u64, Vec<u32>)>>,
    /// Every image retired (`retire` or `retire_replaced`), with `last`.
    retired_images: Mutex<Vec<(u64, GpuEpoch)>>,
    /// What `swap_begin`'s own uploads return as not done.
    begin_not_done: Mutex<Vec<u32>>,
    /// `create` tracks a texture whatever its usage (see `create`).
    track_any_usage: AtomicBool,
    /// What `prelude_queued` says (every image's creation transition).
    prelude_queued: AtomicBool,
    /// Run once inside `swap_begin`, with nothing held (a release hook call
    /// that lands while phase 1 is under way).
    during_begin: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// vk-residency-batch: `swaps_begin` calls (card items) and the jobs in
    /// each, in order.
    begin_items: Mutex<Vec<usize>>,
    /// `swaps_begin` fails every job while set (the item did not go out).
    fail_item: AtomicBool,
    /// `swaps_begin` fails the job of this texture only (its recording).
    fail_job: Mutex<Option<TextureId>>,
    /// Images `swaps_begin` destroyed at once (an item that did not go out).
    freed_now: Mutex<Vec<u64>>,
    // ---- WP-M17 (`tests/presence.rs`) ----
    /// The engine: it watches each texture's source range and queues what
    /// `presence_changed` finds, as the real one does for xmem's hooks.
    engine: victory_mem::Engine,
    /// Which levels of the texture at a source address the title has mapped
    /// now (a test's script; no entry: every level). `presence()` reads it.
    scripted: Mutex<std::collections::HashMap<u64, Vec<bool>>>,
    /// What `frame()` and `now_ms()` say.
    frame: AtomicU32,
    clock_ms: AtomicU64,
    /// What `grow_room()` says unless `use_feed` is set.
    room: AtomicU64,
    /// The driver's figures, which the feed reads: its budget and usage.
    budget_bytes: Arc<AtomicU64>,
    usage_bytes: Arc<AtomicU64>,
    /// `pressure()` and `grow_room()` come from the real feed (the 250 ms
    /// rate limit and the watermarks) over `budget_bytes` and `usage_bytes`.
    use_feed: AtomicBool,
    feed: feed::BudgetFeed,
    /// Reads of the budget the feed made.
    feed_reads: Arc<AtomicU64>,
    /// Presence calls and the engine feed's switch, as the textures made them.
    presence_calls: AtomicU64,
    /// vk-residency-opt: `source_counters` calls (the real one walks the
    /// whole guard table).
    source_counter_calls: AtomicU64,
    // ---- WP-M20a ----
    /// The title memory the sources are classified against: a glue that
    /// records reservations (no card), and a heap over a fake address space.
    glue: Arc<crate::vk_arenas::Arenas>,
    space: Arc<crate::vk_heap::testing::DirtySpace>,
    heap: Arc<crate::vk_heap::Heap>,
    // ---- WP-M25 ----
    /// What `slots_naming` says: the heap slots that name each key (`None`:
    /// not known, the card answers nothing).
    named_slots: Mutex<Option<std::collections::HashMap<TexKey, u32>>>,
    /// The bytes every image `create` makes has (`ImagePlace::size`).
    image_bytes: AtomicU64,
    // ---- main 12-07: re-upload content hashes ----
    /// The card stages through `prepare_upload` (`supports_batch_upload`)
    /// and hashes when asked to.
    hashing: AtomicBool,
    /// The digest of each subresource's title bytes now (absent: 0).
    digests: Mutex<std::collections::HashMap<u32, u64>>,
    /// `prepare_upload` calls given hashes to compare with.
    hashed_calls: AtomicU64,
    /// vk-reup-killer: the hash mode of each hashed `prepare_upload` call.
    hash_modes: Mutex<Vec<tex::HashMode>>,
    /// vk-reup-narrow: stripes per subresource the card says it hashed
    /// (0: it gives no stripe hashes back), and the `Narrow`s of each hashed
    /// call.
    stripe_count: AtomicU64,
    narrows: Mutex<Vec<Vec<tex::Narrow>>>,
    /// vk-tex-hook-opt: the uploads each `emit_uploads` call was given.
    emits: Mutex<Vec<usize>>,
    // ---- vk-fix-slot-audit ----
    /// Views `prepare_views` makes the first time it is asked about an image
    /// (later calls for it: 0, as the view cache has them); 0: none ever.
    prepare_makes: AtomicU64,
    /// Every `prepare_views` call: the image, what it answered, and the
    /// length of `log` at the time (kept apart: the exact-log tests).
    prepares: Mutex<Vec<(u64, usize, usize)>>,
}

impl FakeCard {
    fn new() -> FakeCard {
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

    fn image(&self) -> vk::Image {
        vk::Image::from_raw(self.next_image.fetch_add(1, Relaxed))
    }

    fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn log(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    fn set_epoch(&self, n: u64) {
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
                    if table.slots.contains_key(&key) || table.by_id.contains_key(&id) {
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

    fn register_source(&self, id: u64, address: u64, bytes: u64) -> crate::vk_heap::SourceClass {
        self.heap.register_texture(id, address, bytes)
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

fn setup() -> (Arc<Textures>, Arc<FakeCard>) {
    let card = Arc::new(FakeCard::new());
    let t = Arc::new(Textures::new());
    *card.textures.lock().unwrap() = Arc::downgrade(&t);
    assert!(t.attach(card.clone()));
    (t, card)
}

/// A 256x256 RGBA8 texture of two mips (class A source at `addr(n)`).
fn make(t: &Textures, n: u64) -> Arc<VkTexture> {
    t.get_or_create(
        TexKey::Resource(n as usize),
        &plain(256, 256, RGBA8, 2),
        addr(n),
    )
    .expect("create")
}

// vk-lead 12-02 (rung 1, run 1114): a texture released before any batch flushed its creation
// transition takes the transition out of the prelude when it retires, so the next batch never
// records a barrier on the destroyed image (the run's crash: nvoglv64 read 0x33a inside
// Prelude::record, the first batch after a 10 s pipeline stall). Fails on the code before: the
// transition stayed queued.
#[test]
fn gpu_vk_tex_a_texture_released_before_its_transition_ran_leaves_the_prelude() {
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    let card: Arc<dyn TexCard> = Arc::new(BackendTexCard::new(backend));
    t.attach(card);
    let d = plain(64, 64, RGBA8, 1);
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let vt = t
        .get_or_create(key(77), &d, mem.ptr as u64)
        .expect("create");
    let image = vt.texture().image;
    assert!(
        backend.prelude.queued(image),
        "the creation transition is queued"
    );
    drop(vt);
    assert!(t.release(&key(77), || {}, || {}, || {}));
    t.drain_dead();
    assert!(
        !backend.prelude.queued(image),
        "the retired image's transition left the prelude"
    );
    // A batch records what is left of the prelude; the dead image is not in it.
    let h = backend.submit.handle();
    let e = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
    assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
    let t0 = std::time::Instant::now();
    while backend.submit.retire().pending() > 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    victory_vk::platform::host_free(mem);
    invariant(&t.counters());
}

fn key(n: u64) -> TexKey {
    TexKey::Resource(n as usize)
}

/// Title bytes of subresource `i` of `t`.
fn sub_range(t: &VkTexture, i: usize) -> Range {
    let cur = t.texture();
    let s = cur.desc.source.as_ref().expect("a source");
    let (off, len) = s.subresources[i];
    Range {
        start: s.address + off,
        end: s.address + off + len,
    }
}

fn rec() -> Rec<'static> {
    Rec {
        device: None,
        cb: vk::CommandBuffer::null(),
    }
}

/// Runs `f` on another thread and fails the test if it does not return:
/// it needed a lock the test is holding.
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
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

fn invariant(c: &Counters) {
    assert_eq!(
        c.created,
        c.live + c.dead_depth + c.retired,
        "created = live + dead + retired: {c:?}"
    );
}

// ---- conversion (D3) ----

#[test]
fn conversion_2d_chain_takes_the_layouts_mips_and_source() {
    // 256x256 RGBA8, the library's 4 KiB pick, mips 0: the full chain.
    let d = plain(256, 256, RGBA8, 0);
    let (td, why) = texture_desc(&d, A).unwrap();
    let s = source_layout(&d).unwrap();
    assert_eq!(why, None);
    assert_eq!(td.dxgi, RGBA8);
    assert_eq!(td.image_type, vk::ImageType::TYPE_2D);
    assert_eq!(
        td.extent,
        vk::Extent3D {
            width: 256,
            height: 256,
            depth: 1
        }
    );
    assert_eq!((td.mips, td.layers), (9, 1), "mips 0 resolves to the chain");
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_1);
    let src = td.source.expect("a plain sampled texture has a source");
    assert_eq!((src.address, src.tiling), (A, s.swizzle));
    assert_eq!(src.subresources, s.subresources);
    assert_eq!(src.subresources.len(), 9);
    // An explicit count is kept, with that many subresources.
    let (td, _) = texture_desc(&plain(256, 256, RGBA8, 3), A).unwrap();
    assert_eq!(td.mips, 3);
    assert_eq!(td.source.unwrap().subresources.len(), 3);
    // 1-D: height 1 whatever the layout says.
    let one_d = Desc {
        dimension: 2,
        ..plain(128, 1, RGBA8, 1)
    };
    let (td, _) = texture_desc(&one_d, A).unwrap();
    assert_eq!(td.image_type, vk::ImageType::TYPE_1D);
    assert_eq!(
        (td.extent.width, td.extent.height, td.extent.depth),
        (128, 1, 1)
    );
}

#[test]
fn conversion_array_has_layers_times_mips_subresources() {
    let d = array(128, 4, 3, 5);
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, None);
    assert_eq!((td.layers, td.mips, td.extent.depth), (4, 3, 1));
    let src = td.source.unwrap();
    // `layer * mips + mip`, as source_layout lays them out.
    assert_eq!(src.subresources, source_layout(&d).unwrap().subresources);
    assert_eq!(src.subresources.len(), 12);
}

#[test]
fn conversion_cube_is_six_square_layers_of_a_2d_image() {
    let d = array(128, 6, 8, 5);
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, None);
    // What `tex::create` turns into a cube-compatible image.
    assert_eq!(td.image_type, vk::ImageType::TYPE_2D);
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_1);
    assert_eq!(td.layers, 6);
    assert_eq!(td.extent.width, td.extent.height);
    assert_eq!(td.source.unwrap().subresources.len(), 48);
    // Two cubes: twelve layers.
    let (td, _) = texture_desc(&array(128, 12, 2, 5), A).unwrap();
    assert_eq!(td.layers, 12);
}

#[test]
fn conversion_depth_render_target_and_msaa_have_no_source_not_addressable() {
    // The library's own pick for depth is an XOR mode; so is a render
    // target's, and so is anything multisampled.
    let depth = Desc {
        flags: DEPTH,
        ..plain(256, 256, 40, 1)
    };
    let (td, why) = texture_desc(&depth, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert!(td.source.is_none());
    assert!(
        td.usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
    let target = Desc {
        flags: RENDER_TARGET,
        ..plain(256, 256, RGBA8, 1)
    };
    let (td, why) = texture_desc(&target, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert!(td.source.is_none());
    let msaa = Desc {
        sample_count: 4,
        layout: 0x109,
        ..plain(256, 256, RGBA8, 1)
    };
    let (td, why) = texture_desc(&msaa, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
    assert_eq!(td.samples, vk::SampleCountFlags::TYPE_4);
    // A texture still comes out: size, mips and layers are the layout's.
    assert_eq!((td.mips, td.layers), (1, 1));
}

#[test]
fn conversion_depth_stencil_has_no_source_planes() {
    // D24S8 in an addressable mode: only the plane count tells it apart.
    let d = Desc {
        layout: 0x105,
        ..plain(128, 128, 45, 3)
    };
    let (td, why) = texture_desc(&d, A).unwrap();
    assert_eq!(why, Some(NoSource::Planes));
    assert!(td.source.is_none());
    assert_eq!(td.mips, 3);
    // As the library's depth pick it is not addressable either: the first
    // reason that holds (addressable, planes, slabs) is the one counted.
    let z = Desc {
        flags: DEPTH,
        ..plain(128, 128, 45, 1)
    };
    let (_, why) = texture_desc(&z, A).unwrap();
    assert_eq!(why, Some(NoSource::NotAddressable));
}

#[test]
fn conversion_3d_thick_and_single_slab_both_have_sources() {
    // 64^3 RGBA8 in 64 KiB blocks: four slabs; subresource 0 spans all four slabs.
    let (td, why) = texture_desc(&volume(64, 64, 1, 9), A).unwrap();
    assert_eq!(why, None);
    let src = td
        .source
        .expect("multi-slab 3-D texture must have a source");
    assert_eq!(src.subresources.len(), 1);
    assert_eq!(src.subresources[0].0, 0);
    assert!(src.subresources[0].1 >= 64 * 64 * 64 * 4);
    assert_eq!(td.image_type, vk::ImageType::TYPE_3D);
    assert_eq!(td.layers, 1, "a 3-D image has no layers");
    assert_eq!(
        td.extent,
        vk::Extent3D {
            width: 64,
            height: 64,
            depth: 64
        }
    );
    // No deeper than its block: one slab, and it has a source.
    let (td, why) = texture_desc(&volume(32, 16, 0, 9), A).unwrap();
    assert_eq!(why, None);
    assert_eq!((td.mips, td.extent.depth), (6, 16));
    assert_eq!(td.source.unwrap().subresources.len(), 6);
}

#[test]
fn conversion_buffer_and_no_layout_are_the_other_reasons() {
    assert_eq!(texture_desc(&buffer(4096), A), Err(NoSource::Buffer));
    // No layout (format 66 has none) but explicit mips and extents: an image
    // can still be asked for, with no source.
    let (td, why) = texture_desc(&plain(16, 16, 66, 1), A).unwrap();
    assert_eq!(why, Some(NoSource::NoLayout));
    assert!(td.source.is_none());
    assert_eq!((td.dxgi, td.mips, td.layers), (66, 1, 1));
    assert_eq!((td.extent.width, td.extent.height), (16, 16));
    // Nothing to make an image from: mips 0 without a layout, extents that do
    // not fit, no layers.
    assert_eq!(
        texture_desc(&plain(16, 16, 66, 0), A),
        Err(NoSource::NoLayout)
    );
    assert_eq!(
        texture_desc(&plain(1 << 33, 16, RGBA8, 1), A),
        Err(NoSource::NoLayout)
    );
    let none = Desc {
        depth_or_array_size: 0,
        ..plain(16, 16, RGBA8, 1)
    };
    assert_eq!(texture_desc(&none, A), Err(NoSource::NoLayout));
    // And never the packed footprint in its place: a format with a footprint
    // but no layout gets no source.
    assert!(victory_decode::texture::footprint(&plain(16, 16, 5, 1)).is_some());
    let (td, why) = texture_desc(&plain(16, 16, 5, 1), A).unwrap();
    assert_eq!((td.source.is_none(), why), (true, Some(NoSource::NoLayout)));
}

#[test]
fn usage_bits_come_from_the_resource_flags() {
    use vk::ImageUsageFlags as U;
    let table = [
        (0, U::SAMPLED),
        (1, U::SAMPLED | U::COLOR_ATTACHMENT),
        (2, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (4, U::SAMPLED | U::STORAGE),
        (1 | 4, U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE),
        // Depth/stencil attachment + unordered access: no STORAGE (WP-M18b).
        (2 | 4, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        // Bit 3: deny shader resource.
        (8, U::empty()),
        (1 | 8, U::COLOR_ATTACHMENT),
        (2 | 8, U::DEPTH_STENCIL_ATTACHMENT),
        (4 | 8, U::STORAGE),
        // The flags that run 2 logged: depth + unordered access, with the
        // console's own bits above bit 3.
        (2_150_629_382, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (25_165_830, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT),
        (0x8000_0000, U::SAMPLED),
    ];
    // (A colour format; a depth/stencil format also drops STORAGE: below.)
    for (flags, want) in table {
        assert_eq!(usage_of(flags, RGBA8), want, "flags {flags:#x}");
    }
    assert_eq!(usage_of(4, 45), U::SAMPLED, "D24S8 with only the UAV flag");
    assert_eq!(usage_of(4, 20), U::SAMPLED, "D32S8 with only the UAV flag");
    assert!(is_depth_stencil(0, 40) && !is_depth_stencil(0, RGBA8));
    // And through the conversion, for the depth + UAV array run 1000 logged
    // (format 53, 6 layers).
    let logged = Desc {
        depth_or_array_size: 6,
        flags: 2_150_629_382,
        ..plain(128, 128, 53, 1)
    };
    let (td, _) = texture_desc(&logged, A).unwrap();
    assert_eq!(td.usage, U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT);
    assert_eq!(td.layers, 6);
    assert!(td.source.is_none(), "a depth texture has no source");
}

/// Main 12-13 (run 2242: `id=2121`, a 2560x1440 B4G4R4A4 render target,
/// flags 0xc00001, skipped as unrenderable A4R4G4B4): a 16-bit colour
/// texture the card renders to or writes as unordered access is made in the
/// RGBA8 stand-in, and its views (render target views among them) name it; a
/// sampled-only one keeps its own format. (Default environment: stand-ins on.)
#[test]
fn sixteen_bit_colour_targets_are_made_rgba8() {
    use vk::ImageUsageFlags as U;
    assert_eq!(image_dxgi(1, 115), 28, "B4G4R4A4 render target");
    assert_eq!(image_dxgi(0xc0_0001, 115), 28, "run 2242's id=2121 flags");
    assert_eq!(image_dxgi(1, 86), 28, "B5G5R5A1 render target");
    assert_eq!(
        image_dxgi(4, 86),
        28,
        "B5G5R5A1 unordered access (run 1231)"
    );
    assert_eq!(image_dxgi(1 | 4, 115), 28);
    assert_eq!(image_dxgi(0, 115), 115, "sampled only: stays 16-bit");
    assert_eq!(image_dxgi(0, 86), 86, "sampled only: stays 16-bit");
    assert_eq!(image_dxgi(8, 115), 115, "deny-shader-resource alone");
    // R9G9B9E5 keeps its own format (its R32_UINT views and DLSS).
    assert_eq!(image_dxgi(1, 67), 67);
    assert_eq!(image_dxgi(4, 67), 67);
    // Depth is unchanged.
    assert_eq!(image_dxgi(2, 39), 40);
    assert_eq!(image_dxgi(1, RGBA8), RGBA8);
    // Views of the stand-in (render target views through `target_view`).
    assert_eq!(crate::vkdesc::view_dxgi(28, 115), 28);
    assert_eq!(crate::vkdesc::view_dxgi(28, 86), 28);
    assert_eq!(
        crate::vkdesc::view_dxgi(28, 0),
        28,
        "no format: the image's"
    );
    assert_eq!(crate::vkdesc::view_dxgi(28, 28), 28);
    assert_eq!(crate::vkdesc::view_dxgi(115, 115), 115, "no stand-in");
    // Through the conversion: a colour attachment, nothing uploaded (the
    // title's memory has 2-byte texels, the image 4).
    let rt = Desc {
        flags: 0xc0_0001,
        ..plain(256, 128, 115, 1)
    };
    let (td, why) = texture_desc(&rt, A).unwrap();
    assert_eq!(td.dxgi, 28);
    assert!(td.usage.contains(U::COLOR_ATTACHMENT | U::SAMPLED));
    assert!(!td.usage.contains(U::STORAGE));
    assert!(td.source.is_none(), "a stand-in has no source");
    assert!(why.is_some());
    let sampled = plain(256, 128, 115, 1);
    let (td, _) = texture_desc(&sampled, A).unwrap();
    assert_eq!(td.dxgi, 115);
    assert_eq!(td.usage, U::SAMPLED);
}

// ---- ids ----

#[test]
fn ids_are_never_reused() {
    let (t, _card) = setup();
    let mut seen = HashSet::new();
    let mut last = 0;
    for round in 0..3 {
        let made: Vec<_> = (0..4).map(|i| make(&t, round * 10 + i)).collect();
        for m in &made {
            assert!(seen.insert(m.id()), "id {} given twice", m.id());
            assert!(m.id() > last, "ids only go up");
            last = m.id();
            assert_eq!(u64::from(m.texture_id().0), m.id());
        }
        // Release them all: their ids are never given out again.
        for i in 0..4 {
            assert!(t.release(&key(round * 10 + i), || {}, || {}, || {}));
        }
        drop(made);
        t.drain_dead();
    }
    // From many threads at once.
    let threads: Vec<_> = (0..8u64)
        .map(|n| {
            let t = t.clone();
            std::thread::spawn(move || {
                (0..25)
                    .map(|i| make(&t, 1000 + n * 100 + i).id())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for h in threads {
        for id in h.join().unwrap() {
            assert!(seen.insert(id), "id {id} given twice across threads");
        }
    }
}

#[test]
fn ids_past_u32_are_refused_never_wrapped() {
    // `TextureId` is 32 bits: the id after u32::MAX is refused, and keeps
    // being refused (no wrap to an id a plan might still carry).
    let (t, card) = setup();
    t.next_id.store(u64::from(u32::MAX) - 1, Relaxed);
    let last = make(&t, 1);
    assert_eq!(last.id(), u64::from(u32::MAX));
    for n in 2..4 {
        let r = t.get_or_create(key(n), &plain(64, 64, RGBA8, 1), addr(n));
        assert_eq!(r.err(), Some(CreateError::IdsExhausted));
    }
    assert_eq!(card.creates.load(Relaxed), 1, "the card was not asked");
}

// ---- the drop (D4: the leaf push) ----

#[test]
fn a_drop_under_held_foreign_locks_pushes_and_takes_nothing_else() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let list = a.clone();
    drop(a);
    // Release: the frontend's Arc goes, the list's stays, so no retire yet.
    card.set_epoch(5);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(!card.log().iter().any(|op| matches!(op, Op::Retire { .. })));
    // The last Arc drops where a `Retire` closure drops it: under the
    // submitter's lock, with the backend's other locks held by this thread
    // (and the table's, which only a title thread's map operation holds).
    let _st = card.st.lock().unwrap();
    let _images = card.images.lock().unwrap();
    let _views = card.views.lock().unwrap();
    let _addr = card.addr.write().unwrap();
    let _arena = card.arena_state.lock().unwrap();
    let _table = t.table.lock().unwrap();
    within("the drop of the last Arc", move || drop(list));
    assert!(
        !card.log().iter().any(|op| matches!(op, Op::Retire { .. })),
        "the drop never calls tex::retire"
    );
    drop((_table, _arena, _addr, _views, _images, _st));
    assert_eq!(t.counters().dead_depth, 1, "pushed");
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(card.violations.load(Relaxed), 0);
}

// ---- the drain ----

#[test]
fn the_drain_retires_at_the_last_stored_at_release() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let list = a.clone();
    drop(a);
    card.set_epoch(5);
    t.release(&key(1), || {}, || {}, || {});
    // Work submitted after the release moves the submitted epoch on; the
    // retire is still at the epoch of the release.
    card.set_epoch(9);
    assert_eq!(t.drain_dead(), 0, "a list still names it");
    assert_eq!(list.last(), Some(e(5)));
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(t.drain_dead(), 0, "drained once");
    let log = card.log();
    assert_eq!(
        log.iter()
            .filter_map(|op| match op {
                Op::Retire { id: i, last } if *i == id => Some(*last),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![e(5)]
    );
    // The drain called the card with nothing of ours held.
    assert_eq!(card.violations.load(Relaxed), 0);
    let c = t.counters();
    assert_eq!((c.retired, c.retired_unreleased, c.dead_depth), (1, 0, 0));
}

#[test]
fn a_texture_dropped_without_a_release_retires_at_submitted_read_at_the_drain() {
    let (t, card) = setup();
    let a = make(&t, 1);
    // A texture whose frontend entry is gone without a Release (a creation
    // that lost a race, a teardown): no stored `last`.
    {
        let mut table = t.table.lock().unwrap();
        table.slots.clear();
        table.by_id.clear();
    }
    card.set_epoch(7);
    drop(a);
    assert_eq!(t.counters().dead_depth, 1);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(
        card.log().last(),
        Some(&Op::Retire {
            id: TextureId(1),
            last: e(7)
        })
    );
    assert!(card.log().contains(&Op::Submitted));
    assert_eq!(t.counters().retired_unreleased, 1);
}

// ---- release (R09) ----

#[test]
fn release_runs_in_the_order_of_d4() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    drop(a);
    card.set_epoch(5);
    *card.expect_gone.lock().unwrap() = Some((key(1), id));
    let (c0, c1, c2) = (card.clone(), card.clone(), card.clone());
    let had = t.release(
        &key(1),
        move || c0.push(Op::RemoveLookups),
        move || c1.push(Op::ForgetDescriptors),
        move || c2.push(Op::FreeTitleMemory),
    );
    assert!(had);
    assert_eq!(
        card.log(),
        vec![
            Op::Create(id),
            // 1: the frontend's own lookups (PLACED_TEXTURES, TARGETS_AT,
            // the table of textures), and ours (the key table and the
            // hook's id lookup, checked inside `submitted`); then 2:
            Op::RemoveLookups,
            Op::Submitted,
            // 3:
            Op::ForgetDescriptors,
            // 4 (the frontend's Arc was the last) and the drain:
            Op::Retire { id, last: e(5) },
            // 5:
            Op::FreeTitleMemory,
        ]
    );
    // `submitted` took `st` with the table free and the texture already out
    // of the key table and the hook's lookup.
    assert_eq!(card.violations.load(Relaxed), 0);
    assert!(t.lookup(&key(1)).is_none());
    assert!(t.by_id(id).is_none());
}

#[test]
fn the_title_memory_is_freed_after_the_retire_is_queued() {
    let (t, card) = setup();
    // The frontend's Arc is the last holder: the retire is queued before the
    // title memory goes.
    make(&t, 1);
    let c = card.clone();
    t.release(
        &key(1),
        || {},
        || {},
        move || {
            let retired = c.log().iter().any(|op| matches!(op, Op::Retire { .. }));
            assert!(
                retired,
                "free_title_memory ran before tex::retire was queued"
            );
            c.push(Op::FreeTitleMemory);
        },
    );
    assert!(card.log().contains(&Op::FreeTitleMemory));

    // A list still names it: the retire waits for the list (its `last` is
    // already stored), the title memory does not wait for it. It is safe:
    // the texture is out of the hook's lookup and the release's
    // `submitted()` ordered every hook upload before it.
    let list = make(&t, 2);
    let c = card.clone();
    t.release(&key(2), || {}, || {}, move || c.push(Op::FreeTitleMemory));
    let log = card.log();
    assert!(
        !log.iter()
            .any(|op| matches!(op, Op::Retire { id, .. } if *id == list.texture_id())),
        "no retire while a list holds the Arc"
    );
    assert_eq!(log.last(), Some(&Op::FreeTitleMemory));
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert!(matches!(card.log().last(), Some(Op::Retire { .. })));
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn release_of_a_resource_no_draw_used_still_runs_the_frontends_steps() {
    let (t, card) = setup();
    let (c0, c1, c2) = (card.clone(), card.clone(), card.clone());
    let had = t.release(
        &key(77),
        move || c0.push(Op::RemoveLookups),
        move || c1.push(Op::ForgetDescriptors),
        move || c2.push(Op::FreeTitleMemory),
    );
    assert!(!had);
    assert_eq!(
        card.log(),
        vec![
            Op::RemoveLookups,
            Op::ForgetDescriptors,
            Op::FreeTitleMemory
        ]
    );
}

// ---- the release hook ----

#[test]
fn the_hook_skips_unknown_or_forgotten_ids_and_counts_them() {
    let (t, card) = setup();
    let known = make(&t, 1);
    let gone = make(&t, 2);
    let (gone_id, gone_range) = (gone.texture_id(), sub_range(&gone, 0));
    drop(gone);
    t.release(&key(2), || {}, || {}, || {});
    // A third, released while a list still holds its Arc: the Weak is alive,
    // but a released texture must get no upload (its image dies at `last`,
    // which a later release's upload could outlive).
    let held = make(&t, 3);
    t.release(&key(3), || {}, || {}, || {});
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (gone_id, gone_range),                      // forgotten
        (held.texture_id(), sub_range(&held, 0)),   // released, list-held
        (known.texture_id(), sub_range(&known, 0)), // known
    ];
    let mut uploads = Vec::new();
    t.on_release_with(&rec(), &dirty, &mut uploads);
    let log = card.log();
    let ups: Vec<_> = log
        .iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![&Op::Upload {
            id: known.texture_id(),
            subs: vec![0]
        }]
    );
    let c = t.counters();
    assert_eq!((c.hook_skips, c.hook_uploads), (3, 1));
    assert_eq!(uploads.len(), 1);
}

#[test]
fn the_hook_records_one_upload_per_texture_with_its_dirty_subresources() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let b = make(&t, 2);
    *card.not_done.lock().unwrap() = vec![1];
    // Two ranges of one texture (mip 1, then mip 0), one of another, and a
    // second range of the first again: one call each, in order of first
    // appearance, subresources ascending without repeats.
    let dirty = [
        (a.texture_id(), sub_range(&a, 1)),
        (b.texture_id(), sub_range(&b, 0)),
        (a.texture_id(), sub_range(&a, 0)),
        (a.texture_id(), sub_range(&a, 1)),
    ];
    let mut uploads = vec![Ticket(1)];
    t.on_release_with(&rec(), &dirty, &mut uploads);
    let ups: Vec<_> = card
        .log()
        .into_iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![
            Op::Upload {
                id: a.texture_id(),
                subs: vec![0, 1]
            },
            Op::Upload {
                id: b.texture_id(),
                subs: vec![0]
            },
        ]
    );
    // The tickets were appended to the release's, not replaced.
    assert_eq!(
        uploads,
        vec![
            Ticket(1),
            Ticket(1000 + a.id() as u64),
            Ticket(1000 + b.id() as u64)
        ]
    );
    // `record_upload` said subresource 1 was not done, for both calls.
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done, c.hook_skips), (2, 2, 0));
    assert_eq!(
        card.violations.load(Relaxed),
        0,
        "no lock of ours held in the card call"
    );
}

// ---- WP-M20b: texture-source guards ----

/// The guard calls (guard, re-arm, unguard); the initial marks are
/// [`src_marks`].
fn src_ops(card: &FakeCard) -> Vec<SrcOp> {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| !matches!(o, SrcOp::Mark { .. }))
        .cloned()
        .collect()
}

fn src_marks(card: &FakeCard) -> Vec<SrcOp> {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| matches!(o, SrcOp::Mark { .. }))
        .cloned()
        .collect()
}

/// The source bytes of a texture: the sum of its subresources.
fn source_bytes(t: &VkTexture) -> u64 {
    let cur = t.texture();
    let s = cur.desc.source.as_ref().expect("a source");
    s.subresources.iter().map(|r| r.1).sum()
}

/// Position of the first log entry that satisfies `f`.
fn pos(card: &FakeCard, f: impl Fn(&Op) -> bool) -> usize {
    card.log().iter().position(f).expect("in the log")
}

/// A texture with a source is guarded at create (only then: a refusal by the
/// card is counted as nothing). A Release ends the guard, before the
/// release's `submitted()`; a texture dropped without one is unguarded at its
/// retire.
#[test]
fn a_texture_source_is_guarded_at_create_and_unguarded_at_release_or_retire() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    assert_eq!(
        src_ops(&card),
        vec![SrcOp::Guard {
            id,
            subresources: 2
        }]
    );
    assert_eq!(t.counters().src_guarded, 1);

    // The card says it is not class B: created all the same, not counted.
    card.guard_ok.store(false, Relaxed);
    let other = make(&t, 3);
    card.guard_ok.store(true, Relaxed);
    assert_eq!(t.counters().src_guarded, 1);

    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    let ops = src_ops(&card);
    let unguards: Vec<usize> = ops
        .iter()
        .filter_map(|o| match o {
            SrcOp::Unguard { id: i, at } if *i == id => Some(*at),
            _ => None,
        })
        .collect();
    assert_eq!(unguards.len(), 2, "at Release, and again at the retire");
    assert!(
        unguards[0] <= pos(&card, |o| *o == Op::Submitted),
        "the guard ends in Release's step 1b, before `submitted()`"
    );
    assert!(unguards[1] <= pos(&card, |o| matches!(o, Op::Retire { id: i, .. } if *i == id)));
    assert_eq!(t.counters().src_unguarded, 1);

    // Dropped without a Release (its frontend entry gone, as in a creation
    // that lost a race): the retire unguards it.
    let loose = other.texture_id();
    {
        let mut table = t.table.lock().unwrap();
        table.slots.clear();
        table.by_id.clear();
    }
    drop(other);
    assert_eq!(t.drain_dead(), 1);
    assert!(
        src_ops(&card).contains(&SrcOp::Unguard {
            id: loose,
            at: pos(
                &card,
                |o| matches!(o, Op::Retire { id: i, .. } if *i == loose)
            )
        }),
        "{:?}",
        src_ops(&card)
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// A texture without a source (a buffer-like, not addressable) is not guarded.
#[test]
fn a_texture_without_a_source_is_not_guarded() {
    let (t, card) = setup();
    // The depth array run 1000 logged: no source (`Planes`).
    let depth = Desc {
        depth_or_array_size: 6,
        flags: 2_150_629_382,
        ..plain(128, 128, 53, 1)
    };
    let d = t.get_or_create(key(5), &depth, addr(5)).expect("create");
    assert!(d.texture().desc.source.is_none());
    assert!(src_ops(&card).is_empty(), "{:?}", src_ops(&card));
    let c = t.counters();
    assert_eq!((c.src_guarded, c.src_rearms), (0, 0));
    assert_eq!((c.initial_marks, c.initial_mark_bytes), (0, 0), "no source");
    assert!(src_marks(&card).is_empty());
}

/// WP-M20b, the run 1120 hole: a vk texture is made lazily, at its first use,
/// so the title may have written its source long before: DirectStorage
/// loads, CPU fills, the Bink planes. Nothing else would ever upload those
/// bytes (the zero-filled image waits for a write that never comes). The
/// create marks the whole source, after the guard (a store racing the create
/// faults and marks again) and after the texture is findable by id (a hook
/// call on another thread finds it), and counts it. The next submission's
/// plan names every subresource, and the hook uploads all of them before the
/// list's own work, with no later write.
#[test]
fn a_texture_made_over_bytes_the_title_wrote_earlier_is_uploaded_whole_at_the_next_release() {
    let (t, card) = setup();
    let a = make(&t, 1); // a 256x256 RGBA8 of two mips, class A source
    let id = a.texture_id();
    let total = source_bytes(&a);
    assert_eq!(
        src_marks(&card),
        vec![SrcOp::Mark {
            id,
            bytes: total,
            found: true
        }]
    );
    assert!(
        matches!(
            card.src_ops.lock().unwrap()[..],
            [SrcOp::Guard { .. }, SrcOp::Mark { .. }]
        ),
        "guard first, then mark: {:?}",
        card.src_ops.lock().unwrap()
    );
    let c = t.counters();
    assert_eq!((c.initial_marks, c.initial_mark_bytes), (1, total));

    // The next submission: the plan drains the mark, the hook uploads, the
    // list's work follows. No write anywhere.
    let plan = card.engine.begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures.iter().map(|d| d.0).collect::<Vec<_>>(),
        vec![id]
    );
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    card.push(Op::ListWork);
    assert_eq!(
        card.log(),
        vec![
            Op::Create(id),
            Op::Upload {
                id,
                subs: vec![0, 1]
            },
            Op::ListWork
        ],
        "every subresource, before the list"
    );
    // Once: nothing more is marked.
    assert!(
        card.engine
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );

    // A source the engine does not guard (the card says not class B) is
    // marked all the same.
    card.guard_ok.store(false, Relaxed);
    let b = make(&t, 2);
    assert_eq!(t.counters().src_guarded, 1);
    assert_eq!(t.counters().initial_marks, 2);
    let plan = card.engine.begin_submission(3, &[]);
    assert_eq!(
        plan.dirty_textures.iter().map(|d| d.0).collect::<Vec<_>>(),
        vec![b.texture_id()]
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// WP-M20b: a subresource with a page nothing maps is not retried at every
/// hook (a streamed texture's unmapped finer mips: tens of thousands of
/// textures); it is counted, and xmem's map of its pages (a mark) uploads it.
/// One on a page the card owns stays in the retry set (those pages come back
/// to the CPU with no map event).
#[test]
fn an_unmapped_subresource_is_dropped_from_the_retry_set_and_a_map_mark_uploads_it() {
    let (t, card) = setup();
    let a = make(&t, 1); // two mips
    let id = a.texture_id();
    let uploads = |card: &FakeCard| {
        card.log()
            .into_iter()
            .filter_map(|o| match o {
                Op::Upload { id: i, subs } if i == id => Some(subs),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    // Subresource 1 has an unmapped page: the upload says not done for it.
    *card.not_done.lock().unwrap() = vec![1];
    card.unmapped_subs.lock().unwrap().insert(1);
    let plan = card.engine.begin_submission(1, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(uploads(&card), vec![vec![0, 1]]);
    let c = t.counters();
    assert_eq!((c.hook_not_done, c.dropped_unmapped), (1, 1));
    assert!(t.table.lock().unwrap().pending.is_empty(), "not kept");
    // Later releases, no new mark: not tried again.
    for _ in 0..3 {
        t.on_release_with(&rec(), &[], &mut Vec::new());
    }
    assert_eq!(uploads(&card).len(), 1);
    assert_eq!(t.counters().hook_not_done, 1);

    // The title maps its pages: xmem's `mapped()` marks the texture over the
    // address; the next hook uploads it.
    card.unmapped_subs.lock().unwrap().clear();
    card.not_done.lock().unwrap().clear();
    card.engine.mark_textures(sub_range(&a, 1));
    let plan = card.engine.begin_submission(2, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(uploads(&card), vec![vec![0, 1], vec![1]]);

    // A card-owned subresource (not done, not unmapped) is kept and retried.
    *card.not_done.lock().unwrap() = vec![1];
    card.engine.mark_textures(sub_range(&a, 1));
    let plan = card.engine.begin_submission(3, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    assert_eq!(
        t.table.lock().unwrap().pending.get(&id).map(|s| s.len()),
        Some(1)
    );
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads(&card).len(), 4, "retried by id");
    assert_eq!(t.counters().dropped_unmapped, 1);
}

/// WP-M20b: a first upload bigger than the staging ring comes back partly not
/// done. The rest is kept by id and finished by later hooks, each
/// subresource once, and nothing is left when it is done.
#[test]
fn a_first_upload_bigger_than_the_ring_is_finished_by_later_releases() {
    let (t, card) = setup();
    *card.ring_limit.lock().unwrap() = Some(1);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, 4), addr(1))
        .expect("create");
    let id = a.texture_id();
    let plan = card.engine.begin_submission(1, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    // Later releases carry nothing new: the leftovers are retried by id.
    for _ in 0..5 {
        t.on_release_with(&rec(), &[], &mut Vec::new());
    }
    let ups: Vec<Vec<u32>> = card
        .log()
        .into_iter()
        .filter_map(|o| match o {
            Op::Upload { id: i, subs } if i == id => Some(subs),
            _ => None,
        })
        .collect();
    assert_eq!(ups, vec![vec![0], vec![1], vec![2], vec![3]], "each once");
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done), (4, 3 + 2 + 1));
    // The pending set is empty: a fifth call found nothing to do.
    assert!(t.table.lock().unwrap().pending.is_empty());
}

/// The hook guards each dirty texture's source again **before** it reads any
/// byte of it: the card sees the re-arm before the upload, for a texture
/// whose range hits no subresource too (the units a fault opened must go back
/// on whatever came of it). An id nothing knows gets none, and nor does a
/// retry of subresources an earlier call left.
#[test]
fn the_hook_guards_a_texture_again_before_it_reads_its_bytes() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let b = make(&t, 2);
    let (ia, ib) = (a.texture_id(), b.texture_id());
    let far = Range::new(addr(2) + 0x800_0000, 16); // inside no subresource
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (ia, sub_range(&a, 0)),
        (ib, far),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let rearms: Vec<(TextureId, usize)> = src_ops(&card)
        .iter()
        .filter_map(|o| match o {
            SrcOp::Rearm { id, at } => Some((*id, *at)),
            _ => None,
        })
        .collect();
    assert_eq!(
        rearms.iter().map(|r| r.0).collect::<Vec<_>>(),
        vec![ia, ib],
        "one for each dirty texture, none for the unknown id"
    );
    let upload_a = pos(&card, |o| matches!(o, Op::Upload { id, .. } if *id == ia));
    assert!(
        rearms[0].1 <= upload_a,
        "the re-arm of a came after its upload began: {rearms:?} vs {upload_a}"
    );
    assert!(
        !card
            .log()
            .iter()
            .any(|o| matches!(o, Op::Upload { id, .. } if *id == ib)),
        "the far range hit nothing"
    );
    assert_eq!(t.counters().src_rearms, 2);

    // The retry of the subresource a's upload left (not done): no re-arm.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(t.counters().src_rearms, 2);
    assert!(
        card.log()
            .iter()
            .filter(|o| matches!(o, Op::Upload { id, .. } if *id == ia))
            .count()
            >= 2,
        "a's leftover was retried"
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// H32 (`VICTORY_VK_TEX_REARM_OPT`): the batched walk re-arms a batch's
/// dirty textures at once, on the walk's thread, before any turn of the
/// batch reads a byte (none of their uploads comes before it), and the
/// turns do not re-arm them again; an id the walk does not know gets none.
/// A later retry of a leftover subresource re-arms nothing, as before.
#[test]
fn a_batch_is_re_armed_at_once_before_any_of_its_uploads() {
    let (t, card) = setup();
    card.hashing.store(true, Relaxed);
    card.batch_rearm.store(true, Relaxed);
    let a = make(&t, 1);
    let b = make(&t, 2);
    let (ia, ib) = (a.texture_id(), b.texture_id());
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (TextureId(9999), Range::new(addr(1), 16)), // never made
        (ia, sub_range(&a, 0)),
        (ib, sub_range(&b, 0)),
    ];
    let before = card.log().len();
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let batches = card.rearm_batches.lock().unwrap().clone();
    let mut all: Vec<TextureId> = batches.iter().flat_map(|b| b.0.clone()).collect();
    all.sort_by_key(|i| i.0);
    let mut want = vec![ia, ib];
    want.sort_by_key(|i| i.0);
    assert_eq!(
        all, want,
        "each dirty texture once, in a batch: {batches:?}"
    );
    let log = card.log();
    for (ids, at) in &batches {
        for id in ids {
            if let Some(k) = log
                .iter()
                .enumerate()
                .skip(before)
                .find(|(_, o)| matches!(o, Op::Upload { id: i, .. } if i == id))
                .map(|(k, _)| k)
            {
                assert!(
                    *at <= k,
                    "{id:?} uploaded at {k} before its batch re-arm at {at}"
                );
            }
        }
    }
    let rearms = |card: &FakeCard| {
        src_ops(card)
            .iter()
            .filter(|o| matches!(o, SrcOp::Rearm { .. }))
            .count()
    };
    assert_eq!(rearms(&card), 2, "no second re-arm in the turns");
    assert_eq!(t.counters().src_rearms, 2);
    // A retry of what was left: no re-arm, batched or not.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(rearms(&card), 2);
    assert_eq!(t.counters().src_rearms, 2);
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn the_hook_takes_no_lock_that_is_taken_before_st_and_calls_nothing_that_takes_st() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let dirty = vec![
        (a.texture_id(), sub_range(&a, 0)),
        (TextureId(4242), Range::new(addr(1), 16)), // unknown: the skip path too
    ];
    card.log.lock().unwrap().clear();
    // As the submitter runs it: `st` is held (and is not re-entrant), and so
    // are the locks that are taken before `st` (the backend's addr RwLock,
    // images, views, the arena glue's state), and the dead queue's.
    let _st = card.st.lock().unwrap();
    let _addr = card.addr.write().unwrap();
    let _images = card.images.lock().unwrap();
    let _views = card.views.lock().unwrap();
    let _arena = card.arena_state.lock().unwrap();
    let _dead = t.dead.q.lock().unwrap();
    let t2 = t.clone();
    let uploads = within("the release hook body", move || {
        let mut uploads = Vec::new();
        t2.on_release_with(&rec(), &dirty, &mut uploads);
        uploads
    });
    assert_eq!(uploads.len(), 1);
    // The card saw one record_upload and nothing else: no create, no
    // retire, no submitted.
    assert_eq!(
        card.log(),
        vec![Op::Upload {
            id: a.texture_id(),
            subs: vec![0]
        }]
    );
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn a_creation_in_progress_does_not_hold_the_table_the_hook_takes() {
    let (t, card) = setup();
    let a = make(&t, 1);
    card.hold_create.store(true, Relaxed);
    card.creating.store(false, Relaxed);
    let t2 = t.clone();
    let maker = std::thread::spawn(move || make(&t2, 2));
    while !card.creating.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // `tex::create` is under way for texture 2 (a slow one, outside any
    // lock): the hook (which runs under `st`) still gets through for 1.
    let (t3, dirty) = (t.clone(), vec![(a.texture_id(), sub_range(&a, 0))]);
    within("the hook during a creation", move || {
        let mut uploads = Vec::new();
        t3.on_release_with(&rec(), &dirty, &mut uploads);
    });
    assert!(t.by_id(a.texture_id()).is_some());
    card.hold_create.store(false, Relaxed);
    maker.join().unwrap();
    assert_eq!(
        card.violations.load(Relaxed),
        0,
        "create ran with the table held"
    );
}

// ---- lazy creation ----

#[test]
fn lazy_create_happens_once_under_races() {
    let (t, card) = setup();
    *card.create_delay.lock().unwrap() = Duration::from_millis(30);
    let barrier = Arc::new(Barrier::new(16));
    let threads: Vec<_> = (0..16)
        .map(|_| {
            let (t, b) = (t.clone(), barrier.clone());
            std::thread::spawn(move || {
                b.wait();
                make(&t, 5)
            })
        })
        .collect();
    let got: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(
        got.iter().all(|g| Arc::ptr_eq(g, &got[0])),
        "every thread got the one texture"
    );
    assert_eq!(card.creates.load(Relaxed), 1, "tex::create ran once");
    assert_eq!(t.counters().created, 1);
    assert!(Arc::ptr_eq(&t.lookup(&key(5)).unwrap(), &got[0]));
    assert!(Arc::ptr_eq(&t.by_id(got[0].texture_id()).unwrap(), &got[0]));
    // (No `violations` check here: the probe cannot tell which thread holds
    // the table, and the 15 waiters take it too. That `create` runs with it
    // free is pinned by the single-thread tests.)
}

/// WP-M18b: a texture whose source lies in the title heap's `Buffer` region
/// (`create_heap` memory, a buffer block) gets no write watch, so its CPU
/// writes read stale: counted, with the bytes it covers. One over the watched
/// `Other` region, or at any other address, is not.
#[test]
fn a_texture_over_unwatched_title_heap_memory_is_counted() {
    use crate::vk_heap::{self, Purpose};
    let (t, _card) = setup();
    let desc = plain(64, 64, RGBA8, 1);
    let size = victory_decode::texture::footprint(&desc)
        .expect("a layout")
        .size;
    let buffer = vk_heap::alloc(0x10_0000, 0x1_0000, Purpose::Buffer).expect("heap memory");
    let other = vk_heap::alloc(0x10_0000, 0x1_0000, Purpose::Other).expect("heap memory");
    let before = vk_heap::unwatched_textures();
    // Over Buffer-region memory: counted.
    t.get_or_create(key(1), &desc, buffer.at).expect("made");
    assert_eq!(
        vk_heap::unwatched_textures(),
        (before.0 + 1, before.1 + size)
    );
    // Over the watched region, a class A address elsewhere: not.
    t.get_or_create(key(2), &desc, other.at).expect("made");
    t.get_or_create(key(3), &desc, addr(3)).expect("made");
    assert_eq!(
        vk_heap::unwatched_textures(),
        (before.0 + 1, before.1 + size)
    );
    // A second texture over the same block counts too (each is a texture).
    t.get_or_create(key(4), &plain(32, 32, RGBA8, 1), buffer.at + 0x8_0000)
        .expect("made");
    assert_eq!(vk_heap::unwatched_textures().0, before.0 + 2);
}

// ---- WP-M20a: textures by where their source bytes are ----

/// A class A reservation of 16 MiB at `at` (what xmem tells the glue).
fn reserve_class_a(card: &FakeCard, at: u64) {
    card.glue
        .on_reserved(at as usize, (16 * MIB) as usize, 0x2004, 0x3000);
    card.glue.on_committed(at as usize, (16 * MIB) as usize);
}

/// Every class is counted at create (count and the bytes the source covers),
/// including a texture with no source and one over memory nothing records.
#[test]
fn m20a_textures_are_counted_by_where_their_source_is() {
    use crate::vk_heap::{Purpose, SourceClass as S};
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let pool = crate::vk_arenas::PLACEHOLDER_FLOOR + 0x4000_0000;
    card.glue
        .on_reserved(pool as usize, (16 * MIB) as usize, 0x404, 0x2040_2000);
    let buffer = card
        .heap
        .alloc(MIB, 0x1_0000, Purpose::Buffer)
        .expect("room");
    let other = card
        .heap
        .alloc(MIB, 0x1_0000, Purpose::Other)
        .expect("room");
    let desc = plain(64, 64, RGBA8, 1);
    let size = source_layout(&desc)
        .expect("a layout")
        .subresources
        .iter()
        .map(|&(o, l)| o + l)
        .max()
        .unwrap();
    let ask = |n: u64, d: &Desc, at: u64| t.get_or_create(key(n), d, at).expect("made");
    let target = Desc {
        flags: RENDER_TARGET,
        ..plain(64, 64, RGBA8, 1)
    };
    // A class A reservation at a fixed address: the kernel does not watch it.
    reserve_class_a(&card, addr(2));
    card.space
        .unwatched
        .lock()
        .unwrap()
        .push((addr(2), 16 * MIB));
    let kept = [
        ask(1, &desc, addr(1) + 0x1_0000),
        ask(2, &desc, addr(1) + 0x2_0000),
        ask(3, &desc, other.at),
        ask(4, &desc, buffer.at),
        ask(5, &desc, pool),
        ask(6, &desc, 0x2010fd50000), // the Rust heap: nothing records it
        ask(7, &target, addr(1) + 0x4_0000),
        ask(8, &desc, addr(2) + 0x1_0000),
    ];
    let c = t.counters();
    let by = |s: S| (c.class_created[s.index()], c.class_bytes[s.index()]);
    assert_eq!(by(S::TitleWatched), (2, 2 * size));
    assert_eq!(by(S::TitleUnwatched), (1, size));
    assert_eq!(by(S::HeapOther), (1, size));
    assert_eq!(by(S::HeapBuffer), (1, size));
    assert_eq!(by(S::ClassB), (1, size));
    assert_eq!(by(S::ClassC), (0, 0));
    assert_eq!(by(S::Unhomed), (1, size));
    // No source: the bytes are the footprint the title asked for.
    let foot = victory_decode::texture::footprint(&target)
        .expect("a layout")
        .size;
    assert_eq!(by(S::NoSource), (1, foot));
    assert_eq!(c.class_created.iter().sum::<u64>(), c.created);
    let classes: Vec<S> = kept.iter().map(|k| k.source_class()).collect();
    assert_eq!(
        classes,
        [
            S::TitleWatched,
            S::TitleWatched,
            S::HeapOther,
            S::HeapBuffer,
            S::ClassB,
            S::Unhomed,
            S::NoSource,
            S::TitleUnwatched
        ]
    );
}

/// Uploads are counted per class, the first of each subresource apart from the
/// ones after it: the class that is never marked shows no second upload.
#[test]
fn m20a_reuploads_are_counted_per_class() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, 2), addr(1) + 0x1_0000)
        .expect("class A");
    let u = t
        .get_or_create(key(2), &plain(256, 256, RGBA8, 2), addr(2))
        .expect("unhomed");
    let both = |t0: &VkTexture, i: usize| (t0.texture_id(), sub_range(t0, i));
    let k = |c: &Counters, s: S| (c.class_uploads[s.index()], c.class_reuploads[s.index()]);
    t.on_release_with(&rec(), &[both(&a, 0), both(&u, 0)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(k(&c, S::TitleWatched), (1, 0), "mip 0, first time");
    assert_eq!(k(&c, S::Unhomed), (1, 0));
    // The same subresource again, and a new one.
    t.on_release_with(&rec(), &[both(&a, 0), both(&a, 1)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(k(&c, S::TitleWatched), (2, 1));
    assert_eq!(k(&c, S::Unhomed), (1, 0), "never marked again");
    // A subresource the card did not do is not counted; its retry is the first.
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &[both(&u, 1)], &mut Vec::new());
    assert_eq!(k(&t.counters(), S::Unhomed), (1, 0));
    card.not_done.lock().unwrap().clear();
    t.on_release_with(&rec(), &[both(&u, 0)], &mut Vec::new());
    let c = t.counters();
    assert_eq!(
        k(&c, S::Unhomed),
        (2, 1),
        "the pending mip 1 is done now, mip 0 again"
    );
}

/// `VICTORY_VK_PLANE_LOG_FROM_FRAME` (default 65): nothing is logged before
/// the frame, and the cap of 16 per class counts from it (run 1121 filled
/// every cap before the intro movie began).
#[test]
fn m20a_the_per_class_log_starts_at_the_asked_frame_and_its_cap_counts_from_there() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    t.set_log_from_frame(10);
    let make_a = |n: u64| {
        t.get_or_create(key(n), &plain(64, 64, RGBA8, 1), addr(1) + n * 0x1_0000)
            .expect("class A")
    };
    // Frame 9: the movie has not begun; a class that would have filled its
    // cap is silent.
    card.frame.store(9, Relaxed);
    let early: Vec<_> = (1..=40).map(make_a).collect();
    assert_eq!(t.counters().class_logged, [0; S::COUNT]);
    // Frame 10: the first 16 count from here, and no more.
    card.frame.store(10, Relaxed);
    let late: Vec<_> = (41..=60).map(make_a).collect();
    let c = t.counters();
    assert_eq!(c.class_logged[S::TitleWatched.index()], 16);
    assert_eq!(c.class_created[S::TitleWatched.index()], 60);
    // Another class has its own cap: three unhomed textures, three lines.
    for n in 0..3 {
        t.get_or_create(
            key(100 + n),
            &plain(64, 64, RGBA8, 1),
            addr(5) + n * 0x1_0000,
        )
        .expect("unhomed");
    }
    let c = t.counters();
    assert_eq!(c.class_logged[S::Unhomed.index()], 3);
    assert_eq!(c.class_logged[S::TitleWatched.index()], 16);
    drop((early, late));
}

#[test]
fn m20a_the_log_frame_defaults_to_65() {
    if std::env::var_os("VICTORY_VK_PLANE_LOG_FROM_FRAME").is_none() {
        assert_eq!(log_from_frame_from_env(), 65);
    }
}

/// A class A texture's source range is held while it lives; Release (and a
/// drop without one, at the drain) takes it away.
#[test]
fn m20a_the_source_range_goes_at_release_and_at_a_drop_without_one() {
    use crate::vk_heap::SourceClass as S;
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let held = || card.heap.class_harvest(S::TitleWatched).1;
    let a = t
        .get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1))
        .unwrap();
    let b = t
        .get_or_create(key(2), &plain(64, 64, RGBA8, 1), addr(1) + 0x10_0000)
        .unwrap();
    assert_eq!(held(), 2);
    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(held(), 1, "Release took the range");
    // Dropped without a Release (the frontend's table lost it): the drain.
    {
        let mut table = t.table.lock().unwrap();
        table.slots.clear();
        table.by_id.clear();
    }
    drop(b);
    t.drain_dead();
    assert_eq!(held(), 0);
}

/// A texture made through the table has its source range in the harvest from
/// the create (no hand-made range): exactly the extent its subresources
/// cover, and a CPU write inside it is found while one outside is not read.
/// (The engine's marking is the heap tests' with the real engine.)
#[test]
fn m20a_a_class_a_texture_made_through_the_table_is_harvested_over_its_source_extent() {
    let (t, card) = setup();
    reserve_class_a(&card, addr(1));
    let at = addr(1) + 0x1_0000;
    let desc = plain(128, 128, RGBA8, 1);
    let extent = source_layout(&desc)
        .expect("a layout")
        .subresources
        .iter()
        .map(|&(o, l)| o + l)
        .max()
        .unwrap();
    let _a = t.get_or_create(key(1), &desc, at).unwrap();
    card.space
        .dirty
        .lock()
        .unwrap()
        .extend([(at + 0x2000, 0x1000), (at + extent + 0x1_0000, 0x1000)]);
    assert_eq!(card.heap.harvest_writes(), 1, "the page inside only");
    assert_eq!(
        card.space.asked.lock().unwrap().clone(),
        vec![(at, extent.next_multiple_of(0x1000))]
    );
}

/// WP-M18b (H08 gate): the title flags some depth textures for unordered
/// access, but a depth/stencil image can't be a storage image on the card
/// (D24S8 and D32S8 with STORAGE: VK_ERROR_FORMAT_NOT_SUPPORTED, VVL
/// imageCreateMaxMipLevels-02251). vkdesc already refuses UAV views of depth.
/// So a depth/stencil image (the DS flag, or a depth/stencil format) gets no
/// STORAGE; a colour image keeps it.
#[test]
fn depth_stencil_images_get_no_storage_usage_and_colour_keeps_it() {
    use vk::ImageUsageFlags as U;
    let usage = |format: u32, flags: u32| {
        let d = Desc {
            flags,
            ..plain(64, 64, format, 1)
        };
        texture_desc(&d, addr(1)).expect("a description").0.usage
    };
    const DS_UAV: u32 = 2 | 4;
    // Depth + stencil formats with the DS and UAV flags (the logged ones),
    // and with the UAV flag alone: the depth/stencil attachment and sampling
    // stay, STORAGE goes.
    for (name, format) in [
        ("D16S8 (console 118, the PC's D24S8)", 118),
        ("D32S8 (typeless 19)", 19),
        ("D32S8 (20)", 20),
        ("D32 (40)", 40),
    ] {
        let got = usage(format, DS_UAV);
        assert!(!got.contains(U::STORAGE), "{name} with DS|UAV: {got:?}");
        assert!(
            got.contains(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED),
            "{name}"
        );
        let got = usage(format, 4);
        assert!(!got.contains(U::STORAGE), "{name} with UAV only: {got:?}");
    }
    // The DS flag alone makes it depth/stencil whatever the format says.
    assert!(!usage(RGBA8, DS_UAV).contains(U::STORAGE), "DS flag");
    // Colour keeps STORAGE.
    assert_eq!(
        usage(RGBA8, 1 | 4),
        U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE
    );
    assert_eq!(usage(RGBA8, 4), U::SAMPLED | U::STORAGE);
}

#[test]
fn a_failed_creation_is_counted_not_cached_and_can_be_asked_again() {
    let (t, card) = setup();
    card.fail_create.store(true, Relaxed);
    let r = t.get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1));
    assert!(matches!(r, Err(CreateError::Card(_))));
    assert!(t.lookup(&key(1)).is_none());
    let c = t.counters();
    assert_eq!((c.created, c.create_failed, c.live), (0, 1, 0));
    card.fail_create.store(false, Relaxed);
    assert!(
        t.get_or_create(key(1), &plain(64, 64, RGBA8, 1), addr(1))
            .is_ok()
    );
    assert_eq!(t.counters().created, 1);
}

#[test]
fn a_buffer_makes_no_texture_and_is_counted() {
    let (t, card) = setup();
    let r = t.get_or_create(key(1), &buffer(4096), addr(1));
    assert_eq!(r.err(), Some(CreateError::NoTexture(NoSource::Buffer)));
    assert_eq!(card.creates.load(Relaxed), 0);
    assert_eq!(t.counters().no_source[NoSource::Buffer.index()], 1);
}

// ---- R04: the placed key ----

#[test]
fn the_r04_key_normalises_the_filler_words() {
    let words: [u32; 14] = [3, 0xdead, 0, 256, 256, 1, 1, 28, 1, 0, 0, 0, 0, 0xbeef];
    let mut other = words;
    other[1] = 0x1111;
    other[13] = 0x2222;
    // Words 1 and 13 are zeroed: two views of one texture that differ only
    // there are one key (and one texture).
    let k = placed_key(A, &words, false);
    assert_eq!(k, placed_key(A, &other, false));
    let mut blank = words;
    blank[1] = 0;
    blank[13] = 0;
    assert_eq!(
        k,
        TexKey::Placed {
            address: A,
            desc: blank
        }
    );
    // Any other word, or the address, is part of the key.
    for i in (0..14).filter(|&i| i != 1 && i != 13) {
        let mut d = words;
        d[i] ^= 1;
        assert_ne!(placed_key(A, &d, false), k, "word {i}");
    }
    assert_ne!(placed_key(A + 0x10000, &words, false), k);
    // `VICTORY_PLACED_FILLER=1` keeps them.
    assert_ne!(placed_key(A, &words, true), placed_key(A, &other, true));
    assert_ne!(placed_key(A, &words, true), k);
    // One texture for both spellings.
    let (t, card) = setup();
    let d = plain(256, 256, RGBA8, 1);
    let a = t
        .get_or_create(placed_key(A, &words, false), &d, A)
        .unwrap();
    let b = t
        .get_or_create(placed_key(A, &other, false), &d, A)
        .unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(card.creates.load(Relaxed), 1);
}

// ---- counters ----

#[test]
fn counters_count_creates_retires_reasons_hook_heaps_uploads_and_the_dead_queue() {
    let (t, card) = setup();
    assert_eq!(t.counters(), Counters::default());

    // Four textures, one per outcome that matters, plus the two refusals.
    let sampled = make(&t, 1);
    let ask = |n: u64, d: &Desc| t.get_or_create(key(n), d, addr(n));
    let depth = ask(
        2,
        &Desc {
            flags: DEPTH,
            ..plain(256, 256, 40, 1)
        },
    )
    .unwrap();
    let planes = ask(
        3,
        &Desc {
            layout: 0x105,
            ..plain(128, 128, 45, 1)
        },
    )
    .unwrap();
    let slabs = ask(4, &volume(64, 64, 1, 9)).unwrap();
    assert_eq!(
        ask(5, &buffer(64)).err(),
        Some(CreateError::NoTexture(NoSource::Buffer))
    );
    assert_eq!(
        ask(6, &plain(16, 16, 66, 0)).err(),
        Some(CreateError::NoTexture(NoSource::NoLayout))
    );
    let c = t.counters();
    assert_eq!((c.created, c.live, c.retired, c.dead_depth), (4, 4, 0, 0));
    // NotAddressable, Planes, Slabs, NoLayout, Buffer.
    assert_eq!(c.no_source, [1, 1, 1, 1, 1]);
    assert_eq!(c.create_failed, 0);
    invariant(&c);

    // The dead queue: a list holds the depth texture across its release.
    let list = depth.clone();
    drop((sampled, depth, planes, slabs));
    t.release(&key(1), || {}, || {}, || {}); // the frontend's Arc was the last
    t.release(&key(2), || {}, || {}, || {}); // `list` still holds it
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (3, 1, 0));
    invariant(&c);
    drop(list);
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (2, 1, 1));
    invariant(&c);
    assert_eq!(t.drain_dead(), 1);
    let c = t.counters();
    assert_eq!((c.live, c.retired, c.dead_depth), (2, 2, 0));
    invariant(&c);

    // The hook: one id nothing has, one upload.
    let known = t.lookup(&key(3)).unwrap();
    let dirty = [
        (TextureId(5000), Range::new(addr(3), 16)),
        (known.texture_id(), Range::new(addr(3), 16)),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let c = t.counters();
    assert_eq!(
        (c.hook_skips, c.hook_uploads, c.hook_not_done, c.hook_errors),
        (1, 0, 0, 0)
    );
    // (`known` has no source, so no subresource is dirty: no upload call.)
    assert!(!card.log().iter().any(|op| matches!(op, Op::Upload { .. })));

    // D2: create_heap and allocate_upload, calls and bytes.
    t.note_heap(32 * MIB);
    t.note_heap(MIB);
    for _ in 0..3 {
        t.note_allocate_upload(0x280);
    }
    let c = t.counters();
    assert_eq!((c.heap_calls, c.heap_bytes), (2, 33 * MIB));
    assert_eq!((c.upload_calls, c.upload_bytes), (3, 3 * 0x280));
    // All-time counters never go down: releasing the rest.
    t.release(&key(3), || {}, || {}, || {});
    t.release(&key(4), || {}, || {}, || {});
    drop(known);
    t.drain_dead();
    let c = t.counters();
    assert_eq!((c.created, c.live, c.retired, c.dead_depth), (4, 0, 4, 0));
    assert_eq!(c.no_source, [1, 1, 1, 1, 1]);
    invariant(&c);
}

#[test]
fn the_global_counters_start_at_zero() {
    // The process-global instance (nothing in the CPU set feeds it).
    assert_eq!(super::counters(), Counters::default());
}

// ---- phase 2: vk-mem's decisions ----

#[test]
fn release_stops_the_watch_in_step_one_before_submitted() {
    // The title memory can be freed and reused long before the deferred
    // retire: the engine's watch and the policy's entry go at Release.
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let list = a.clone();
    drop(a);
    let c = card.clone();
    t.release(&key(1), move || c.push(Op::RemoveLookups), || {}, || {});
    // Once, with the log at [Create, RemoveLookups]: before `Submitted`.
    assert_eq!(*card.watch_forgets.lock().unwrap(), vec![(id, 2)]);
    assert_eq!(card.log()[2], Op::Submitted);
    // The list still names it, so the retire is later; no second forget.
    drop(list);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(card.watch_forgets.lock().unwrap().len(), 1);
    assert_eq!(card.violations.load(Relaxed), 0);
    // A resource no draw used has nothing to forget.
    t.release(&key(9), || {}, || {}, || {});
    assert_eq!(card.watch_forgets.lock().unwrap().len(), 1);
}

#[test]
fn the_engines_and_the_policys_forgets_are_idempotent() {
    // `tex::retire` forgets again what Release already forgot.
    let engine = victory_mem::Engine::new(Range::new(1 << 34, 1 << 30));
    let policy = victory_mem::ResidencyPolicy::new();
    let (dead, live) = (TextureId(3), TextureId(4));
    let span = Range::new(A, 0x10000);
    engine.textures.watch(dead, span);
    policy.track(dead, &[0x10000, 0x4000], 2);
    // As `tex::create`: every level reported present.
    policy.set_present(dead, 0, true);
    policy.set_present(dead, 1, true);
    assert_eq!(engine.textures.len(), 1);
    assert_eq!(policy.wanted(dead), Some(0));
    for _ in 0..3 {
        engine.textures.forget(dead);
        policy.forget(dead);
    }
    assert!(engine.textures.is_empty());
    assert_eq!(policy.wanted(dead), None);
    // The range is reused by a new texture; a late forget of the dead id
    // leaves the new one's watch alone.
    engine.textures.watch(live, span);
    policy.track(live, &[0x10000], 1);
    policy.set_present(live, 0, true);
    engine.textures.forget(dead);
    policy.forget(dead);
    assert_eq!(engine.textures.over(span), vec![(live, span)]);
    assert_eq!(policy.wanted(live), Some(0));
    // Never watched: a no-op.
    engine.textures.forget(TextureId(99));
    policy.forget(TextureId(99));
    assert_eq!(engine.textures.len(), 1);
}

#[test]
fn a_not_done_subresource_is_uploaded_at_the_next_release() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    let both = [(id, sub_range(&a, 0)), (id, sub_range(&a, 1))];
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &both, &mut Vec::new());
    // The next release has nothing dirty and the page is mapped now: the
    // subresource that was left is done.
    card.not_done.lock().unwrap().clear();
    t.on_release_with(&rec(), &[], &mut Vec::new());
    // And only once.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let ups: Vec<_> = card
        .log()
        .into_iter()
        .filter(|op| matches!(op, Op::Upload { .. }))
        .collect();
    assert_eq!(
        ups,
        vec![
            Op::Upload {
                id,
                subs: vec![0, 1]
            },
            Op::Upload { id, subs: vec![1] },
        ]
    );
    let c = t.counters();
    assert_eq!((c.hook_uploads, c.hook_not_done, c.hook_skips), (2, 1, 0));
}

#[test]
fn a_pending_subresource_is_merged_with_the_next_dirty_list_in_one_call() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    *card.not_done.lock().unwrap() = vec![1];
    t.on_release_with(&rec(), &[(id, sub_range(&a, 1))], &mut Vec::new());
    card.not_done.lock().unwrap().clear();
    // This release dirties subresource 0; 1 comes along, ascending.
    t.on_release_with(&rec(), &[(id, sub_range(&a, 0))], &mut Vec::new());
    assert_eq!(
        card.log().last(),
        Some(&Op::Upload {
            id,
            subs: vec![0, 1]
        })
    );
    assert_eq!(t.counters().hook_uploads, 2);
}

#[test]
fn a_release_drops_the_pending_subresources() {
    let (t, card) = setup();
    let a = make(&t, 1);
    let id = a.texture_id();
    *card.not_done.lock().unwrap() = vec![0, 1];
    t.on_release_with(&rec(), &[(id, sub_range(&a, 0))], &mut Vec::new());
    card.not_done.lock().unwrap().clear();
    t.release(&key(1), || {}, || {}, || {});
    let before = card.log().len();
    // The texture is gone (a list still holds it): no upload, and no skip
    // counted for ids nobody dirtied.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert!(
        !card.log()[before..]
            .iter()
            .any(|op| matches!(op, Op::Upload { .. }))
    );
    assert_eq!(t.counters().hook_skips, 0);
    drop(a);
}

#[test]
fn texture_desc_applies_pc_format() {
    // Console D16 + S8 (118-120) is the PC's D24S8 family (45-47): what
    // `fmt::from_dxgi` takes. Everything else is as it was.
    for (console, pc) in [
        (118, 45),
        (119, 46),
        (120, 47),
        (28, 28),
        (98, 98),
        (66, 66),
    ] {
        let d = Desc {
            layout: 0x105,
            flags: if console >= 118 { DEPTH } else { 0 },
            ..plain(256, 256, console, 1)
        };
        let (td, _) = texture_desc(&d, A).unwrap();
        assert_eq!(td.dxgi, pc, "console {console}");
    }
    // The title's 2560x1440 depth target: no source, depth + stencil.
    let target = Desc {
        flags: DEPTH,
        ..plain(2560, 1440, 118, 1)
    };
    let (td, why) = texture_desc(&target, A).unwrap();
    assert_eq!(td.dxgi, 45);
    assert!(td.source.is_none() && why.is_some());
    assert!(
        td.usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
}

// ---- the real card ----

/// One backend for the process (made on first use).
fn real_backend() -> &'static victory_vk::backend::Backend {
    use std::sync::OnceLock;
    static B: OnceLock<&'static victory_vk::backend::Backend> = OnceLock::new();
    B.get_or_init(|| {
        crate::gate::card("vk_tex");
        let dir: &'static tempfile::TempDir = Box::leak(Box::new(tempfile::tempdir().unwrap()));
        let cfg = victory_vk::backend::Config {
            // `VICTORY_VK_VVL=1` (the validation layer, which `Device::new`
            // reads itself) and the config agree; the gpu tests that check
            // for validation errors read them with `take_messages`.
            vvl: std::env::var("VICTORY_VK_VVL").is_ok_and(|v| v == "1"),
            heap_slots: victory_vk::desc::TITLE_SLOTS,
            sampler_slots: 4096,
            compile_threads: 1,
            cache_dir: dir.path().to_path_buf(),
            staging_slab: 64 << 20,
            staging_slabs: 2,
            fence_slots: 64,
            device_extra: Default::default(),
            hdr: None,
        };
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()))
    })
}

/// Sampled descs a title makes, by hand: runs 1000 and the other house runs
/// log only the *depth + unordered access* descs (below), so these are
/// representative, not logged: an RGBA8 chain, BC7 and BC1 (a cube) in the
/// library's 4 KiB pick, and a linear 16-bit texture.
fn sampled_descs() -> Vec<(&'static str, Desc)> {
    vec![
        ("rgba8 256 chain", plain(256, 256, RGBA8, 0)),
        ("bc7 512 chain", plain(512, 512, 98, 0)),
        (
            "bc1 cube 128",
            Desc {
                depth_or_array_size: 6,
                ..plain(128, 128, 71, 0)
            },
        ),
        (
            "r16 linear 100x60",
            Desc {
                layout: 1,
                ..plain(100, 60, 56, 1)
            },
        ),
    ]
}

/// The descs run 1000 (`runs/1000-house-rel-pgo-use/victory.log`, "depth
/// texture with unordered access") logged, flags and all: shadow-cascade
/// style arrays of format 53, and the 2560x1440 targets (19, 118). The card
/// makes them with no source.
fn logged_depth_descs() -> Vec<(&'static str, Desc)> {
    let uav = 2_150_629_382;
    let d = |w: u64, h: u32, layers: u16, format: u32, flags: u32| Desc {
        depth_or_array_size: layers,
        flags,
        ..plain(w, h, format, 1)
    };
    vec![
        ("512x512x1 f53", d(512, 512, 1, 53, uav)),
        ("256x256x3 f53", d(256, 256, 3, 53, uav)),
        ("128x128x6 f53", d(128, 128, 6, 53, uav)),
        ("2560x1440 f19", d(2560, 1440, 1, 19, 25_165_830)),
        ("2560x1440 f118", d(2560, 1440, 1, 118, uav)),
    ]
}

/// A by-hand `tex::TextureDesc` for a 2-D sampled texture (what
/// `texture_desc` must produce for it; the real-card test below must not
/// depend on the todo).
fn by_hand(d: &Desc, address: u64) -> tex::TextureDesc {
    let s = source_layout(d).expect("a layout");
    tex::TextureDesc {
        dxgi: d.format,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width: s.width,
            height: s.height,
            depth: 1,
        },
        mips: s.mips,
        layers: s.layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED,
        source: Some(tex::Source {
            address,
            tiling: s.swizzle,
            subresources: s.subresources,
        }),
    }
}

/// Creates a texture with the real card from `td` over a class A host
/// buffer, writes the buffer from the CPU, uploads every dirty subresource
/// in a release-like item and waits for it.
fn create_and_upload(
    backend: &'static victory_vk::backend::Backend,
    card: &BackendTexCard,
    n: u32,
    desc: &Desc,
    make_desc: &dyn Fn(&Desc, u64) -> tex::TextureDesc,
) {
    use victory_vk::submit::QueueKind;
    let size = victory_decode::texture::layout(desc).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    assert!(
        !backend.engine.pages.window().contains(address),
        "the host buffer fell in the pool window"
    );
    let td = make_desc(desc, address);
    let t = card.create(TextureId(n), &td, None).unwrap();
    assert_ne!(t.image, vk::Image::null());
    assert_eq!(backend.engine.textures.len() > 0, td.source.is_some());
    let h = backend.submit.handle();
    // The creation prelude (UNDEFINED -> GENERAL, the zero fill).
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    // The CPU write, then the upload of what it dirtied.
    // SAFETY: `mem` is `mem.len >= size` bytes of our own committed memory.
    unsafe { std::ptr::write_bytes(mem.ptr, 0x5a, size) };
    let all = tex::dirty_subresources(
        &t,
        Range {
            start: address,
            end: address + size as u64,
        },
    );
    assert_eq!(all.len(), td.source.as_ref().unwrap().subresources.len());
    let mut tickets = Vec::new();
    let mut rest = None;
    let epoch = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            rest = Some(card.record_upload(
                &Rec {
                    device: Some(d),
                    cb,
                },
                &t,
                &all,
                &mut tickets,
            ));
        })
        .unwrap();
    assert_eq!(
        rest.unwrap().unwrap(),
        tex::Uploaded::default(),
        "all of it done, the ring not full"
    );
    assert!(!tickets.is_empty());
    backend.staging.commit(&tickets, epoch);
    assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
    backend.staging.recycle(epoch);
    card.retire(t, epoch);
    assert!(backend.engine.textures.is_empty());
    victory_vk::platform::host_free(mem);
}

#[test]
fn gpu_vk_tex_card_creates_and_uploads_hand_built_descs_on_the_real_backend() {
    // The card seam alone (no table, no conversion): `tex::create`, an upload
    // after a CPU write through `record_upload`, `tex::retire`.
    let backend = real_backend();
    let card = BackendTexCard::new(backend);
    for (n, (name, d)) in sampled_descs().iter().enumerate() {
        eprintln!("case {name}");
        create_and_upload(backend, &card, 1 + n as u32, d, &by_hand);
    }
    // The logged depth descs make an image with no source.
    for (n, (name, d)) in logged_depth_descs().iter().enumerate() {
        eprintln!("case {name}");
        // The description's own extent and layers (the layout may not know
        // these console format numbers).
        let td = tex::TextureDesc {
            dxgi: victory_decode::format::pc_format(d.format),
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: d.width as u32,
                height: d.height,
                depth: 1,
            },
            mips: u32::from(d.mip_levels),
            layers: u32::from(d.depth_or_array_size),
            samples: vk::SampleCountFlags::TYPE_1,
            usage: usage_of_by_hand(d.flags),
            source: None,
        };
        match card.create(TextureId(100 + n as u32), &td, None) {
            Ok(t) => {
                if d.format == 118 {
                    // Console D16 + S8 (the title's 2560x1440 depth target)
                    // is the PC's D24S8 through `pc_format`, with both
                    // aspects.
                    assert_eq!(t.format, vk::Format::D24_UNORM_S8_UINT, "{name}");
                    let info = victory_vk::fmt::from_dxgi(td.dxgi).unwrap();
                    assert_eq!(
                        info.aspect,
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                    );
                }
                // The creation prelude names the image: out before it goes.
                let h = backend.submit.handle();
                let e = h
                    .run_item(
                        victory_vk::submit::QueueKind::Graphics,
                        GpuEpoch::default(),
                        &mut |dev, cb| backend.prelude.record(dev, cb),
                    )
                    .unwrap();
                assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
                card.retire(t, e);
            }
            Err(e) => panic!("{name}: refused: {e}"),
        }
    }
}

/// `usage_of`'s table for the logged flags, by hand (the real function is
/// todo): depth + sampled, and storage for a colour image only (a
/// depth/stencil image can't be a storage image: WP-M18b).
fn usage_of_by_hand(flags: u32) -> vk::ImageUsageFlags {
    let mut u = vk::ImageUsageFlags::SAMPLED;
    if flags & 2 != 0 {
        u |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if flags & 4 != 0 && flags & 2 == 0 {
        u |= vk::ImageUsageFlags::STORAGE;
    }
    u
}

#[test]
fn gpu_vk_tex_title_descs_through_the_table_and_the_hook_on_the_real_backend() {
    // The whole path on the real backend: `get_or_create` (conversion and
    // `tex::create`), an upload after a CPU write through the hook body, and
    // Release with its drain.
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    t.attach(Arc::new(BackendTexCard::new(backend)));
    let h = backend.submit.handle();
    let mut n = 0u64;
    for (name, d) in sampled_descs().into_iter().chain(logged_depth_descs()) {
        n += 1;
        eprintln!("case {name}");
        let size = victory_decode::texture::layout(&d).unwrap().size as usize;
        let mem = host_alloc_outside_window(backend, size);
        let address = mem.ptr as u64;
        let vt = match t.get_or_create(key(n), &d, address) {
            Ok(vt) => vt,
            Err(e) => panic!("{name}: {e:?}"),
        };
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        if vt.texture().desc.source.is_some() {
            // SAFETY: our own committed memory, `size` bytes.
            unsafe { std::ptr::write_bytes(mem.ptr, 0x5a, size) };
            let dirty = [(
                vt.texture_id(),
                Range {
                    start: address,
                    end: address + size as u64,
                },
            )];
            let mut tickets = Vec::new();
            let epoch = h
                .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
                    t.on_release_with(
                        &Rec {
                            device: Some(dev),
                            cb,
                        },
                        &dirty,
                        &mut tickets,
                    )
                })
                .unwrap();
            assert!(!tickets.is_empty(), "{name}: the hook recorded an upload");
            backend.staging.commit(&tickets, epoch);
            assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
            backend.staging.recycle(epoch);
        }
        drop(vt);
        assert!(t.release(&key(n), || {}, || {}, || {}));
        victory_vk::platform::host_free(mem);
    }
    let c = t.counters();
    invariant(&c);
    assert_eq!((c.live, c.dead_depth), (0, 0));
    assert!(backend.engine.textures.is_empty());
}

/// WP-M18b: each depth/stencil texture made with the UAV flag counts one
/// `storage_dropped_depth`; colour textures and depth ones without the flag
/// don't.
#[test]
fn a_dropped_storage_usage_on_a_depth_texture_is_counted() {
    let (t, _card) = setup();
    let made = |n: u64, format: u32, flags: u32| {
        let d = Desc {
            flags,
            ..plain(64, 64, format, 1)
        };
        t.get_or_create(key(n), &d, addr(n)).expect("made");
    };
    made(1, 118, 2 | 4);
    made(2, 19, 4);
    assert_eq!(t.counters().storage_dropped_depth, 2);
    made(3, RGBA8, 1 | 4);
    made(4, 118, 2);
    made(5, 118, 0);
    assert_eq!(t.counters().storage_dropped_depth, 2, "nothing to drop");
}

/// WP-M18b: D24S8 and D32S8 textures flagged for UAV and depth/stencil, made
/// through the real path, give no validation message (run with
/// `VICTORY_VK_VVL=1`) and no STORAGE usage.
#[test]
fn gpu_vk_tex_depth_stencil_with_uav_flags_makes_no_validation_messages() {
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    t.attach(Arc::new(BackendTexCard::new(backend)));
    let h = backend.submit.handle();
    // Messages of earlier tests in this process are theirs.
    let _ = victory_vk::device::take_messages();
    for (n, (name, format)) in [
        ("D24S8 (console 118)", 118u32),
        ("D32S8 (19)", 19),
        ("D32 (40)", 40),
    ]
    .into_iter()
    .enumerate()
    {
        let d = Desc {
            flags: 2 | 4,
            ..plain(256, 256, format, 1)
        };
        let vt = t
            .get_or_create(key(500 + n as u64), &d, addr(n as u64))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(
            !vt.texture()
                .desc
                .usage
                .contains(vk::ImageUsageFlags::STORAGE),
            "{name}: no storage usage on a depth/stencil image"
        );
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        drop(vt);
        assert!(t.release(&key(500 + n as u64), || {}, || {}, || {}));
    }
    t.drain_dead();
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// WP-M20a, the run 1120 case on the real backend: a texture over a class A
/// reservation the title made (write-watched, as xmem makes them), uploaded;
/// the CPU rewrites its bytes; nothing marks it but the heap's harvest at the
/// next `ExecuteCommandLists`; after that the hook uploads it again and the
/// image holds the new bytes (read back; run with `VICTORY_VK_VVL=1`).
#[test]
fn gpu_vk_tex_a_class_a_texture_the_cpu_rewrites_holds_the_new_bytes_after_the_harvest() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    // The title's reservation: write-watched memory below 2^40, committed,
    // reported to the glue as class A (a home in the engine's table).
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    // 64x64 RGBA8, linear: one subresource, 256-byte rows (what comes back is
    // what was written).
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    assert_eq!(size, 64 * 64 * 4, "tight rows");
    let source = at + 0x2000;
    let vt = t.get_or_create(key(1), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    let write = |seed: u8| {
        // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add((i * 7 % 251) as u8);
        }
        bytes.to_vec()
    };
    let upload = |dirty: &[(TextureId, Range)]| {
        let mut tickets = Vec::new();
        let epoch = h
            .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
                t.on_release_with(
                    &Rec {
                        device: Some(d),
                        cb,
                    },
                    dirty,
                    &mut tickets,
                )
            })
            .unwrap();
        assert!(!tickets.is_empty(), "the hook recorded an upload");
        backend.staging.commit(&tickets, epoch);
        assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
        backend.staging.recycle(epoch);
        epoch
    };
    let read = |epoch: GpuEpoch| {
        backend
            .read_back(
                vt.texture().image,
                vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                4,
                epoch,
            )
            .expect("read back")
    };
    // First bytes, uploaded as the create's first marking would.
    let first = write(1);
    let all = [(vt.texture_id(), Range::new(source, size as u64))];
    assert_eq!(read(upload(&all)), first, "the first upload");
    // (Whatever the create marked is behind us.)
    let _ = backend.engine.begin_submission(0, &[]);
    // The CPU rewrites the texture's bytes. Nothing tells the engine: before
    // the harvest no submission names the texture (run 1120's green movie).
    let second = write(100);
    assert_ne!(first, second);
    assert!(
        !backend
            .engine
            .begin_submission(1, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id()),
        "nothing but the harvest can name it"
    );
    heap.harvest_writes();
    // After the harvest the engine's plan names the texture.
    let plan = backend.engine.begin_submission(2, &[]);
    let dirty: Vec<_> = plan
        .dirty_textures
        .iter()
        .filter(|(id, _)| *id == vt.texture_id())
        .copied()
        .collect();
    assert!(!dirty.is_empty(), "the harvest marked the texture");
    assert!(
        dirty
            .iter()
            .all(|&(_, r)| r.start >= source && r.end <= source + size as u64 + 0x1000),
        "inside the texture's pages: {dirty:?}"
    );
    assert_eq!(
        read(upload(&dirty)),
        second,
        "the image holds the CPU's new bytes"
    );
    // Nothing more to do until the CPU writes again.
    heap.harvest_writes();
    assert!(
        !backend
            .engine
            .begin_submission(3, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id())
    );
    let c = t.counters();
    assert!(c.class_reuploads[SourceClass::TitleWatched.index()] >= 1);
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 0);
}

/// WP-M20b, on the real backend (class A reservation, as M20a's test): the
/// title wrote the texture's bytes **before** its vk texture existed (made at
/// first use). Nothing writes it afterwards and no harvest runs; the create
/// marked the source, so the next submission's plan names the texture, the
/// hook uploads it, and a read of the image after that upload (what a list
/// recorded after the hook samples or copies) is the bytes. Run with
/// `VICTORY_VK_VVL=1`. (Covers plan -> hook -> image on the real engine,
/// staging ring and card; the recorder's own first use is vk-lead's path.)
#[test]
fn gpu_vk_tex_a_texture_made_over_bytes_written_before_holds_them_after_the_first_release() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    let source = at + 0x2000;
    // The bytes are there first.
    // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
    let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = 9u8.wrapping_add((i * 13 % 249) as u8);
    }
    let want = bytes.to_vec();
    let _ = backend.engine.begin_submission(0, &[]); // earlier marks, gone
    let vt = t.get_or_create(key(2), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    assert_eq!(t.counters().initial_marks, 1);
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    // The next submission: the plan names the texture; the hook uploads.
    let plan = backend.engine.begin_submission(1, &[]);
    let dirty: Vec<_> = plan
        .dirty_textures
        .iter()
        .filter(|(id, _)| *id == vt.texture_id())
        .copied()
        .collect();
    assert!(!dirty.is_empty(), "the create marked the source");
    let mut tickets = Vec::new();
    let epoch = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            t.on_release_with(
                &Rec {
                    device: Some(d),
                    cb,
                },
                &dirty,
                &mut tickets,
            )
        })
        .unwrap();
    assert!(!tickets.is_empty(), "the hook recorded an upload");
    backend.staging.commit(&tickets, epoch);
    assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
    backend.staging.recycle(epoch);
    let got = backend
        .read_back(
            vt.texture().image,
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            4,
            epoch,
        )
        .expect("read back");
    assert_eq!(got, want, "the image holds the bytes written before it");
    // Nothing more is marked.
    assert!(
        !backend
            .engine
            .begin_submission(2, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id())
    );
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(2), || {}, || {}, || {}));
}

#[test]
fn gpu_vk_tex_forget_watch_stops_the_engine_and_policy_and_retire_after_it_is_harmless() {
    // Release's step 1 on the real engine and policy; `tex::retire`'s own
    // forgets, later, are no-ops.
    let backend = real_backend();
    let card = BackendTexCard::new(backend);
    let d = plain(256, 256, RGBA8, 0);
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    let id = TextureId(200);
    let t = card.create(id, &by_hand(&d, address), None).unwrap();
    assert_eq!(backend.engine.textures.len(), 1);
    assert_eq!(backend.policy.wanted(id), Some(0));
    card.forget_watch(id);
    assert!(backend.engine.textures.is_empty());
    assert_eq!(backend.policy.wanted(id), None);
    // The range goes to a new texture (as freed title memory would); the
    // dead one's retire leaves that watch alone.
    let again = card
        .create(TextureId(201), &by_hand(&d, address), None)
        .unwrap();
    // The creation prelude goes out before the images are retired (it names
    // them: a later test's release would otherwise record dead images).
    let h = backend.submit.handle();
    let e = h
        .run_item(
            victory_vk::submit::QueueKind::Graphics,
            GpuEpoch::default(),
            &mut |dev, cb| backend.prelude.record(dev, cb),
        )
        .unwrap();
    assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
    card.retire(t, backend.submit.handle().submitted());
    assert_eq!(backend.engine.textures.len(), 1);
    assert_eq!(backend.policy.wanted(TextureId(201)), Some(0));
    card.retire(again, backend.submit.handle().submitted());
    assert!(backend.engine.textures.is_empty());
    victory_vk::platform::host_free(mem);
}

// ---- WP-M23: the card-budget audit ----

#[test]
fn the_audit_counts_live_textures_overlaps_the_backlog_and_unmapped_levels() {
    let (t, card) = setup();
    // Two textures of one description over one source (a second resource
    // object over memory a live one still holds), and a third elsewhere.
    let a = make(&t, 1);
    let b = t
        .get_or_create(key(100), &plain(256, 256, RGBA8, 2), addr(1))
        .expect("a second texture over the same source");
    let c = make(&t, 2);
    // The title unmapped the finer level of the third.
    card.scripted
        .lock()
        .unwrap()
        .insert(addr(2), vec![false, true]);
    // An upload the ring had no room for: two subresources wait.
    lock(&t.table)
        .pending
        .entry(c.texture_id())
        .or_default()
        .extend([0u32, 1]);
    let (r, pending_textures, pending_subs) = t.audit();
    assert_eq!((r.live, r.resource, r.placed, r.no_source), (3, 3, 0, 0));
    assert_eq!((r.same_shape.clusters, r.same_shape.textures), (1, 2));
    assert_eq!(r.format_dup.clusters + r.other.clusters, 0);
    assert_eq!(r.unmapped_textures, 1, "{r:?}");
    assert!(r.unmapped_src_bytes > 0);
    assert_eq!((pending_textures, pending_subs), (1, 2));
    drop((a, b, c));
}

// ---- WP-M25: superseded textures ----

/// A newer texture of the same description over `addr(n)`, under `key(k)`.
fn over(t: &Textures, k: u64, n: u64) -> Arc<VkTexture> {
    t.get_or_create(key(k), &plain(256, 256, RGBA8, 2), addr(n))
        .expect("a newer texture over the same source")
}

/// Run 1150 in miniature: three old textures, each with a newer one over its
/// source. The first is named by two heap slots and was named a few frames
/// ago; the second has no slot and was last named 900 frames back; the third
/// has no slot and was never named. The audit says which are retirable.
#[test]
fn m25_the_audit_reads_the_slots_and_last_use_of_the_superseded() {
    let (t, card) = setup();
    card.image_bytes.store(MIB, Relaxed);
    let (o1, o2, o3) = (make(&t, 1), make(&t, 2), make(&t, 3));
    let (n1, n2, n3) = (over(&t, 101, 1), over(&t, 102, 2), over(&t, 103, 3));
    *card.named_slots.lock().unwrap() = Some([(key(1), 2)].into());
    card.policy.note_use(o1.texture_id(), 995);
    card.policy.note_use(o2.texture_id(), 100);
    card.policy.note_use(n1.texture_id(), 1000); // the clock
    let (r, _, _) = t.audit();
    let s = r.sup;
    let tl = |n: u64| audit::Tally {
        textures: n,
        bytes: n * MIB,
    };
    let none = audit::Tally::default();
    assert!(s.slots_known, "{s:?}");
    assert_eq!(s.old, tl(3), "{s:?}");
    assert_eq!(s.old_unnamed, tl(2), "{s:?}");
    assert_eq!(s.old_by_age, [tl(1), none, tl(1), tl(1)], "{s:?}");
    assert_eq!(s.old_unnamed_by_age, [none, none, tl(1), tl(1)], "{s:?}");
    assert_eq!((s.direct, s.direct_covered), (tl(3), tl(3)), "{s:?}");
    assert_eq!(s.retirable_by_age, [none, none, tl(1), tl(1)], "{s:?}");
    // The flags the hook reads.
    for o in [&o1, &o2, &o3] {
        assert!(o.superseded());
    }
    for n in [&n1, &n2, &n3] {
        assert!(!n.superseded());
    }
    // The title releases the newer one over the first: nothing overlaps it
    // any more, and the next pass clears its flag.
    assert!(t.release(&key(101), || {}, || {}, || {}));
    drop(n1);
    t.drain_dead();
    let (r, _, _) = t.audit();
    assert!(!o1.superseded() && o2.superseded() && o3.superseded());
    assert_eq!(r.sup.direct, tl(2));
    assert_eq!(r.sup.old, tl(2));
}

/// A card that cannot say which slots name a texture leaves the "no slot"
/// figures at 0 and says so; the age figures are still read.
#[test]
fn m25_a_card_that_does_not_know_the_slots_is_reported_as_such() {
    let (t, card) = setup();
    card.image_bytes.store(MIB, Relaxed);
    let o = make(&t, 1);
    let n = over(&t, 101, 1);
    card.policy.note_use(o.texture_id(), 10);
    card.policy.note_use(n.texture_id(), 20);
    let (r, _, _) = t.audit();
    assert!(!r.sup.slots_known);
    assert_eq!(r.sup.old.textures, 1);
    assert_eq!(r.sup.old_unnamed, audit::Tally::default());
    assert_eq!(
        r.sup.retirable_by_age,
        [audit::Tally::default(); audit::AGES]
    );
    assert_eq!(
        r.sup.old_by_age[0].textures, 1,
        "10 frames before the clock"
    );
    drop(n);
}

fn sub_bytes(t: &VkTexture, i: usize) -> u64 {
    t.texture().desc.source.as_ref().unwrap().subresources[i].1
}

/// The release hook's marks and uploads that land on a superseded texture are
/// counted apart: the marks (a dirty texture per release), the subresources
/// done and their source bytes. What the card did not do is not counted.
#[test]
fn m25_marks_and_uploads_on_superseded_textures_are_counted() {
    let (t, card) = setup();
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    let lone = make(&t, 2);
    // Before any audit pass nothing is flagged: all of it counts as ordinary.
    t.on_release_with(
        &rec(),
        &[(lone.texture_id(), sub_range(&lone, 0))],
        &mut Vec::new(),
    );
    let c = t.counters();
    assert_eq!((c.marks, c.marks_superseded), (1, 0));
    assert_eq!((c.done_subs, c.done_subs_superseded), (1, 0));
    assert_eq!(c.done_src_bytes, sub_bytes(&lone, 0));

    t.audit();
    assert!(old.superseded() && !new.superseded() && !lone.superseded());
    // The card does not do subresource 1 of any texture (a full ring, say).
    *card.not_done.lock().unwrap() = vec![1];
    let dirty = [
        (old.texture_id(), sub_range(&old, 0)),
        (new.texture_id(), sub_range(&new, 0)),
        (old.texture_id(), sub_range(&old, 1)),
        (lone.texture_id(), sub_range(&lone, 1)),
    ];
    t.on_release_with(&rec(), &dirty, &mut Vec::new());
    let c = t.counters();
    // Three textures marked in this release, one of them superseded.
    assert_eq!((c.marks, c.marks_superseded), (1 + 3, 1));
    // Done: old sub 0, new sub 0 (sub 1 of each came back not done); lone had
    // only sub 1, which is not done.
    assert_eq!((c.done_subs, c.done_subs_superseded), (1 + 2, 1));
    assert_eq!(
        (c.done_src_bytes, c.done_src_bytes_superseded),
        (
            sub_bytes(&lone, 0) + sub_bytes(&old, 0) + sub_bytes(&new, 0),
            sub_bytes(&old, 0)
        )
    );
}

// ---- WP-M23b: a full staging ring stops the release hook's walk ----

/// The ids with something still pending, with what is pending (id order).
fn pending_of(t: &Textures) -> Vec<(u32, Vec<u32>)> {
    let table = t.table.lock().unwrap();
    let mut v: Vec<(u32, Vec<u32>)> = table
        .pending
        .iter()
        .map(|(id, s)| (id.0, s.iter().copied().collect()))
        .collect();
    v.sort();
    v
}

/// The uploads the card was given, in order, as `(id, subresources)`.
fn uploads_of(card: &FakeCard) -> Vec<(u32, Vec<u32>)> {
    card.log()
        .into_iter()
        .filter_map(|o| match o {
            Op::Upload { id, subs } if !subs.is_empty() => Some((id.0, subs)),
            _ => None,
        })
        .collect()
}

/// The first release after `n` textures were made: their initial marks.
fn first_release(t: &Textures, card: &FakeCard, frame: u32) {
    let plan = card.engine.begin_submission(frame, &[]);
    t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
}

/// Run 1139's storm in miniature (48,644 refusals): the ring has room for 3
/// of 12 two-subresource textures. The walk used to call `record_upload`
/// (and then `unmapped`) for all 12; it must stop at the first refusal, keep
/// the other textures' subresources pending, and a later release with room
/// uploads each of them once.
#[test]
fn a_full_ring_stops_the_walk_and_the_rest_waits_untouched() {
    let (t, card) = setup();
    let made: Vec<_> = (1..=12).map(|n| make(&t, n)).collect();
    let ids: Vec<u32> = made.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(6); // three textures' worth
    first_release(&t, &card, 1);

    // Three whole textures, then the fourth is refused: four calls, not twelve.
    let calls = card.upload_calls.load(Relaxed);
    eprintln!(
        "walk: {calls} record_upload calls, {} unmapped calls for 12 pending and a ring of 3",
        card.unmapped_calls.load(Relaxed)
    );
    assert!(
        calls <= 4,
        "{calls} record_upload calls for a ring that holds 3"
    );
    assert_eq!(card.ring_refusals.load(Relaxed), 1);
    assert!(
        card.unmapped_calls.load(Relaxed) <= 1,
        "the unvisited textures were not asked about unmapped pages ({})",
        card.unmapped_calls.load(Relaxed)
    );
    let done: Vec<u32> = uploads_of(&card).iter().map(|u| u.0).collect();
    assert_eq!(done, ids[..3], "the oldest first");

    // Nothing was lost: the refused texture and the eight unvisited ones wait
    // with both their subresources.
    let waiting: Vec<(u32, Vec<u32>)> = ids[3..].iter().map(|&i| (i, vec![0, 1])).collect();
    assert_eq!(pending_of(&t), waiting);
    let c = t.counters();
    assert_eq!((c.walk_stopped, c.walk_skipped), (1, 8));

    // Every dirty texture was guarded again, visited or not.
    let rearmed: std::collections::BTreeSet<u32> = card
        .src_ops
        .lock()
        .unwrap()
        .iter()
        .filter_map(|o| match o {
            SrcOp::Rearm { id, .. } => Some(id.0),
            _ => None,
        })
        .collect();
    assert_eq!(rearmed.len(), 12, "{rearmed:?}");

    // A later release with room uploads each remaining subresource once.
    *card.ring_room.lock().unwrap() = None;
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let mut per: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    for (id, subs) in uploads_of(&card) {
        per.entry(id).or_default().extend(subs);
    }
    for id in &ids {
        assert_eq!(per[id], vec![0, 1], "texture {id}: each subresource once");
    }
    assert!(pending_of(&t).is_empty());
    drop(made);
}

/// The texture that was refused is the first one tried next time (ascending
/// id, as before), not starved behind newer ones.
#[test]
fn the_refused_texture_goes_first_next_time() {
    let (t, card) = setup();
    let made: Vec<_> = (1..=6).map(|n| make(&t, n)).collect();
    let ids: Vec<u32> = made.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(3); // one and a half textures
    first_release(&t, &card, 1);
    // Texture 1 whole, texture 2 half (sub 0), refused on sub 1.
    assert_eq!(
        uploads_of(&card),
        vec![(ids[0], vec![0, 1]), (ids[1], vec![0])]
    );
    assert_eq!(pending_of(&t)[0], (ids[1], vec![1]), "the refused is first");
    // Room for two more subresources: texture 2's rest, then texture 3's first.
    *card.ring_room.lock().unwrap() = Some(2);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    let next: Vec<(u32, Vec<u32>)> = uploads_of(&card).into_iter().skip(2).collect();
    assert_eq!(next, vec![(ids[1], vec![1]), (ids[2], vec![0])]);
    drop(made);
}

/// No texture waits forever: with one texture's room per release and a new
/// texture arriving every release, the first five textures are all uploaded
/// within five releases of the start, in id order.
#[test]
fn an_old_pending_texture_is_uploaded_within_a_bounded_number_of_releases() {
    let (t, card) = setup();
    let mut keep = Vec::new();
    let first: Vec<_> = (1..=5).map(|n| make(&t, n)).collect();
    let first_ids: Vec<u32> = first.iter().map(|m| m.texture_id().0).collect();
    *card.ring_room.lock().unwrap() = Some(0);
    first_release(&t, &card, 1); // refused at once; all five pending
    assert_eq!(pending_of(&t).len(), 5);
    for round in 0..5u64 {
        // A newer texture arrives, with its own dirty range, every release.
        keep.push(make(&t, 100 + round));
        *card.ring_room.lock().unwrap() = Some(2);
        let plan = card.engine.begin_submission(2 + round as u32, &[]);
        t.on_release_with(&rec(), &plan.dirty_textures, &mut Vec::new());
    }
    let done: Vec<u32> = uploads_of(&card).iter().map(|u| u.0).collect();
    assert_eq!(done, first_ids, "the first five, oldest first, none passed");
    drop((first, keep));
}

// ---- WP-M28: superseded textures no slot names go stale ----

/// An old texture (key 1) with a newer one over its source (key 101) and a
/// lone one (key 3, over its own); the audit has flagged the old one; the
/// card says no slot names anything; the gate is on.
fn stale_setup() -> (
    Arc<Textures>,
    Arc<FakeCard>,
    Arc<VkTexture>,
    Arc<VkTexture>,
    Arc<VkTexture>,
) {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    let lone = make(&t, 3);
    t.audit();
    assert!(old.superseded() && !new.superseded() && !lone.superseded());
    (t, card, old, new, lone)
}

/// The re-arms the card was asked for `id`.
fn rearms_of(card: &FakeCard, id: TextureId) -> usize {
    card.src_ops
        .lock()
        .unwrap()
        .iter()
        .filter(|o| matches!(o, SrcOp::Rearm { id: i, .. } if *i == id))
        .count()
}

/// The uploads the card was given for `id`.
fn uploaded(card: &FakeCard, id: TextureId) -> Vec<Vec<u32>> {
    uploads_of(card)
        .into_iter()
        .filter(|u| u.0 == id.0)
        .map(|u| u.1)
        .collect()
}

/// Dirties subresource `i` of `t` in one release.
fn dirty_one(t: &Textures, x: &VkTexture, i: usize) {
    t.on_release_with(
        &rec(),
        &[(x.texture_id(), sub_range(x, i))],
        &mut Vec::new(),
    );
}

/// The decision, when every condition holds: the texture goes stale at its
/// dirty mark; its guard is not armed again; no upload, nothing pending; the
/// counters say what was dropped. Found dirty again, it stays stale and the
/// bytes dropped add up.
#[test]
fn m28_a_superseded_unnamed_sampled_texture_goes_stale_when_found_dirty() {
    let (t, card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 0, "no re-arm");
    assert!(uploaded(&card, old.texture_id()).is_empty(), "no upload");
    assert!(pending_of(&t).is_empty());
    let c = t.counters();
    assert_eq!(
        (c.went_stale, c.named_stale, c.stale_now),
        (1, 0, 1),
        "{c:?}"
    );
    assert_eq!(c.stale_bytes_skipped, sub_bytes(&old, 0));
    // The mark is still counted (the walk saw the texture dirty).
    assert_eq!((c.marks, c.marks_superseded), (1, 1));
    // Dirty again (a store the guard still faulted on): still stale, no
    // second `went_stale`, the bytes add up.
    dirty_one(&t, &old, 1);
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (1, 1));
    assert_eq!(
        c.stale_bytes_skipped,
        sub_bytes(&old, 0) + sub_bytes(&old, 1)
    );
    assert_eq!(rearms_of(&card, old.texture_id()), 0);
    assert!(uploaded(&card, old.texture_id()).is_empty());
}

/// The gate off: the decision does nothing; the texture is guarded again and
/// uploaded as before.
#[test]
fn m28_with_the_gate_off_nothing_changes() {
    let (t, card, old, _new, _lone) = stale_setup();
    t.stale_on.store(false, Relaxed);
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    let c = t.counters();
    assert_eq!(
        (
            c.went_stale,
            c.named_stale,
            c.stale_bytes_skipped,
            c.stale_now
        ),
        (0, 0, 0, 0)
    );
    // `on_named` of a table with the gate off does nothing either.
    t.on_named_with(key(1), old.id());
    assert!(pending_of(&t).is_empty());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
}

/// Not superseded: a texture no newer one overlaps never goes stale.
#[test]
fn m28_a_texture_that_is_not_superseded_does_not_go_stale() {
    let (t, card, _old, _new, lone) = stale_setup();
    dirty_one(&t, &lone, 0);
    assert!(!lone.is_stale());
    assert_eq!(rearms_of(&card, lone.texture_id()), 1);
    assert_eq!(uploaded(&card, lone.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// A heap slot names it: not stale (the answer is asked with the lock held).
#[test]
fn m28_a_texture_a_slot_names_does_not_go_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    // The gate is the audit's answer (`superseded_unslotted`): audit again.
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// vk-fix-mottled-tex (runs 1813/1816/1817: a billboard showing other
/// textures and a generator in mottled BC blocks until exit): a superseded
/// texture a live heap slot names never goes stale, however cold (last named
/// long ago: a bindless slot written once and sampled every frame) or hot
/// (re-uploaded again and again) it is. Every title write lands; a stale one
/// would keep its old image, since only a 0 -> 1 naming revives it and a slot
/// that stays never makes one.
#[test]
fn m28_a_superseded_texture_a_live_slot_names_never_goes_stale_cold_or_hot() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    // One slot names the old texture; it was last named 999 frames before
    // the clock (cold by the 12-06 rule's 15 frames).
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    card.policy.note_use(old.texture_id(), 1);
    card.policy.note_use(new.texture_id(), 1000);
    t.audit();
    assert!(old.superseded() && !new.superseded());
    assert!(
        !old.superseded_unslotted.load(Relaxed),
        "named: not unslotted, however cold"
    );
    // Hot: written and uploaded again and again (the 12-06 rule staled it
    // from the second re-upload).
    for round in 0..6 {
        dirty_one(&t, &old, round % 2);
    }
    assert!(old.reup_count.load(Relaxed) >= 2, "hot");
    // The audit again (it runs every few seconds): still not unslotted.
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_bytes_skipped), (0, 0), "{c:?}");
    assert!(
        uploaded(&card, old.texture_id()).len() >= 3,
        "the writes landed: {:?}",
        uploaded(&card, old.texture_id())
    );
    // The slot goes: from the next audit on, it may go stale. (The count is
    // cleared so the hot deferral, 4+ re-uploads in one frame, does not hold
    // the write back before the decision: every release here is frame 1.)
    *card.named_slots.lock().unwrap() = Some(Default::default());
    old.reup_count.store(0, Relaxed);
    t.audit();
    dirty_one(&t, &old, 1);
    assert!(old.is_stale());
    drop(new);
}

/// The audit's gate, as a function: superseded and no slot (`Some(0)`).
/// The 12-06 cold rule (`VICTORY_VK_STALE_NAMED=1` only) also took a named
/// texture whose last-named stamp was old.
#[test]
fn m28_unslotted_is_superseded_and_named_by_no_slot() {
    assert!(unslotted(true, Some(0), Some(990), 1000, None));
    assert!(unslotted(true, Some(0), None, 1000, None));
    assert!(
        !unslotted(true, Some(1), Some(5), 1000, None),
        "named, however cold"
    );
    assert!(!unslotted(true, Some(3), None, 1000, None));
    assert!(!unslotted(true, None, None, 1000, None), "slots unknown");
    assert!(
        !unslotted(false, Some(0), None, 1000, None),
        "not superseded"
    );
    // The old rule: a stamp at least `cold` frames old counts, slots or not.
    let cold = Some(COLD_SUPER_FRAMES);
    assert!(unslotted(true, Some(1), Some(5), 1000, cold));
    assert!(unslotted(true, Some(1), None, 1000, cold));
    assert!(!unslotted(true, Some(1), Some(990), 1000, cold));
    assert!(!unslotted(false, Some(1), Some(5), 1000, cold));
}

/// The card cannot say which slots name textures: never stale.
#[test]
fn m28_a_card_that_does_not_know_the_slots_never_makes_a_texture_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    *card.named_slots.lock().unwrap() = None;
    t.audit();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
}

/// A texture a copy, resolve or present read is sticky: never stale.
#[test]
fn m28_a_copy_source_does_not_go_stale() {
    let (t, card, old, _new, _lone) = stale_setup();
    old.note_copy_src();
    old.note_copy_src();
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// A texture with a storage usage (not sampled only) never goes stale.
#[test]
fn m28_a_texture_with_a_storage_usage_does_not_go_stale() {
    let (t, card, _old, _new, _lone) = stale_setup();
    let uav = Desc {
        flags: 4,
        ..plain(256, 256, RGBA8, 2)
    };
    let old = t.get_or_create(key(5), &uav, addr(5)).expect("create");
    let _new = over(&t, 105, 5);
    t.audit();
    assert!(old.superseded());
    assert!(old.texture().desc.source.is_some(), "it has a source");
    dirty_one(&t, &old, 0);
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0]]);
    assert_eq!(t.counters().went_stale, 0);
}

/// What an earlier release left pending for the texture goes with its dirty
/// subresources (the visit's path).
#[test]
fn m28_the_pending_entry_of_a_texture_that_goes_stale_is_dropped() {
    let (t, card, old, _new, _lone) = stale_setup();
    lock(&t.table)
        .pending
        .entry(old.texture_id())
        .or_default()
        .extend([1u32]);
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert!(pending_of(&t).is_empty());
    assert!(uploaded(&card, old.texture_id()).is_empty());
    let c = t.counters();
    assert_eq!(
        c.stale_bytes_skipped,
        sub_bytes(&old, 0) + sub_bytes(&old, 1)
    );
}

/// The stop's path (`defer`): a full ring stops the walk at a texture before
/// it; the dirty old one it did not visit goes stale there, and its pending
/// entry (still in the table) goes too.
#[test]
fn m28_a_texture_the_stopped_walk_did_not_visit_goes_stale_and_leaves_pending() {
    let (t, card) = setup();
    t.stale_on.store(true, Relaxed);
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let first = make(&t, 1);
    let old = make(&t, 2);
    let _new = over(&t, 102, 2);
    t.audit();
    assert!(old.superseded());
    // Both wait; the ring has no room: the first is refused, the walk stops.
    for x in [&first, &old] {
        lock(&t.table)
            .pending
            .entry(x.texture_id())
            .or_default()
            .extend([0u32, 1]);
    }
    *card.ring_room.lock().unwrap() = Some(0);
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 0);
    assert_eq!(pending_of(&t), vec![(first.texture_id().0, vec![0, 1])]);
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now), (1, 1));
    assert_eq!(
        c.stale_bytes_skipped,
        sub_bytes(&old, 0) + sub_bytes(&old, 1)
    );
    // Room again: only the first texture is uploaded.
    *card.ring_room.lock().unwrap() = None;
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(&card, first.texture_id()), vec![vec![0, 1]]);
    assert!(uploaded(&card, old.texture_id()).is_empty());
}

/// A slot names a stale texture: its guard is armed again, and every
/// subresource is queued, so the next release uploads them all.
#[test]
fn m28_naming_a_stale_texture_queues_every_subresource_and_arms_it() {
    let (t, card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert!(old.is_stale());
    t.on_named_with(key(1), old.id());
    assert!(!old.is_stale());
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
    assert_eq!(pending_of(&t), vec![(old.texture_id().0, vec![0, 1])]);
    let c = t.counters();
    assert_eq!((c.named_stale, c.stale_now, c.went_stale), (1, 0, 1));
    // The next release uploads them, with the re-arm before the read.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploaded(&card, old.texture_id()), vec![vec![0, 1]]);
    assert!(pending_of(&t).is_empty());
    // Naming it again does nothing.
    t.on_named_with(key(1), old.id());
    assert_eq!(t.counters().named_stale, 1);
    assert_eq!(rearms_of(&card, old.texture_id()), 1);
}

/// Naming a texture that is not stale does nothing: no re-arm, nothing
/// queued, nothing counted. (Unknown ids and keys are no-ops too.)
#[test]
fn m28_naming_a_texture_that_is_not_stale_does_nothing() {
    let (t, card, old, _new, lone) = stale_setup();
    t.on_named_with(key(1), old.id());
    t.on_named_with(key(3), lone.id());
    t.on_named_with(key(99), 4242);
    // A key that is not the texture's.
    t.on_named_with(key(3), old.id());
    assert!(pending_of(&t).is_empty());
    assert!(
        card.src_ops
            .lock()
            .unwrap()
            .iter()
            .all(|o| !matches!(o, SrcOp::Rearm { .. }))
    );
    let c = t.counters();
    assert_eq!((c.named_stale, c.went_stale, c.stale_now), (0, 0, 0));
}

/// A stale texture the title releases leaves the gauge, and nothing of it
/// stays pending.
#[test]
fn m28_releasing_a_stale_texture_takes_it_out_of_the_gauge() {
    let (t, _card, old, _new, _lone) = stale_setup();
    dirty_one(&t, &old, 0);
    assert_eq!(t.counters().stale_now, 1);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(t.counters().stale_now, 0);
    drop(old);
}

/// The lock order: the decision holds the stale lock while it asks the card
/// for the slots (vkdesc's map), and `on_named_with` holds it while it takes
/// `table`; neither takes the stale lock while holding `table`. A release
/// that holds `table` must not be able to deadlock with a thread naming the
/// texture: run both many times against each other.
#[test]
fn m28_deciding_and_naming_from_two_threads_do_not_deadlock() {
    let (t, _card, old, _new, _lone) = stale_setup();
    let (t2, old2) = (t.clone(), old.clone());
    let namer = std::thread::spawn(move || {
        for _ in 0..200 {
            t2.on_named_with(key(1), old2.id());
        }
    });
    let t3 = t.clone();
    let old3 = old.clone();
    within("the decision against on_named", move || {
        for i in 0..200 {
            dirty_one(&t3, &old3, i % 2);
        }
    });
    namer.join().unwrap();
    // Whatever the interleaving, no texture is stale and also queued: the
    // counters balance.
    let c = t.counters();
    assert_eq!(c.went_stale, c.named_stale + c.stale_now, "{c:?}");
}

/// WP-M28, on the real backend (class A reservation, as M20a's test): a
/// superseded texture no slot names goes stale when the title's rewrite is
/// found dirty: no upload, the image keeps the old bytes. The title writes
/// again, unseen. A slot names it (`on_named_with`): every subresource is
/// queued, and the next release's upload makes the image hold the **new**
/// bytes (read back from the card copy). Run with `VICTORY_VK_VVL=1`.
#[test]
fn gpu_vk_tex_m28_a_stale_texture_named_again_holds_the_new_bytes() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    t.stale_on.store(true, Relaxed);
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    let source = at + 0x2000;
    let vt = t.get_or_create(key(1), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    // No heap slot names it: the real reverse map has none. (The audit's
    // flag, `superseded`, is set below by hand; its own tests are M25's.)
    assert_eq!(
        crate::vkdesc::slots_naming(&[(key(1), vt.id())]),
        vec![0],
        "no slot names it"
    );
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    let write = |seed: u8| {
        // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add((i * 7 % 251) as u8);
        }
        bytes.to_vec()
    };
    // One release: the hook over `dirty`; the tickets it made (none when the
    // texture was let go), committed and waited for.
    let release = |dirty: &[(TextureId, Range)]| {
        let mut tickets = Vec::new();
        let epoch = h
            .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
                t.on_release_with(
                    &Rec {
                        device: Some(d),
                        cb,
                    },
                    dirty,
                    &mut tickets,
                )
            })
            .unwrap();
        let made = tickets.len();
        if made > 0 {
            backend.staging.commit(&tickets, epoch);
        }
        assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
        if made > 0 {
            backend.staging.recycle(epoch);
        }
        (epoch, made)
    };
    let read = |epoch: GpuEpoch| {
        backend
            .read_back(
                vt.texture().image,
                vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                4,
                epoch,
            )
            .expect("read back")
    };
    let mine = |plan: &victory_mem::SubmissionPlan| -> Vec<(TextureId, Range)> {
        plan.dirty_textures
            .iter()
            .filter(|(id, _)| *id == vt.texture_id())
            .copied()
            .collect()
    };
    // The first bytes, as the create's first marking uploads them (the
    // texture is not flagged yet).
    vt.superseded.store(false, Relaxed);
    let first = write(1);
    let all = [(vt.texture_id(), Range::new(source, size as u64))];
    let (epoch, made) = release(&all);
    assert!(made > 0, "the first upload");
    assert_eq!(read(epoch), first, "the first upload");
    // (Whatever the create marked is behind us.) The audit pass flags it.
    let _ = backend.engine.begin_submission(0, &[]);
    vt.superseded.store(true, Relaxed);

    // The title rewrites the texture; the harvest names it; the release finds
    // it dirty: stale. No upload; the card copy keeps the old bytes.
    let second = write(100);
    heap.harvest_writes();
    let dirty = mine(&backend.engine.begin_submission(1, &[]));
    assert!(!dirty.is_empty(), "the harvest marked the texture");
    let (epoch, made) = release(&dirty);
    assert_eq!(made, 0, "a stale texture is not uploaded");
    assert!(vt.is_stale());
    assert_eq!(
        read(epoch),
        first,
        "the card copy still holds the old bytes"
    );
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now, c.named_stale), (1, 1, 0));
    assert!(c.stale_bytes_skipped > 0);

    // The title writes again: nothing needs to be seen.
    let third = write(200);
    assert_ne!(second, third);
    heap.harvest_writes();
    let dirty = mine(&backend.engine.begin_submission(2, &[]));
    let (_, made) = release(&dirty);
    assert_eq!(made, 0);
    assert!(vt.is_stale());

    // A slot names it: everything is queued; the next release uploads it, and
    // the card copy holds the newest bytes, which no walk ever saw dirty.
    t.on_named_with(key(1), vt.id());
    assert!(!vt.is_stale());
    assert_eq!(pending_of(&t), vec![(vt.texture_id().0, vec![0])]);
    let (epoch, made) = release(&[]);
    assert!(made > 0, "the queued subresources are uploaded");
    assert_eq!(read(epoch), third, "the image holds the new bytes");
    let c = t.counters();
    assert_eq!((c.named_stale, c.stale_now), (1, 0));
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
}

// ---- vk texback (`crate::vk_texback`) ----

/// A texture of a `VICTORY_TEXTURE_BACK` kind with a source is flagged at
/// creation (by kind, as D3D12's filter: flags do not matter), another is
/// not; a recording notes a flagged texture once. Exempt (a class B landing,
/// `BACK_EXEMPT`), its dirty marks upload nothing, as the landing's own
/// marks would otherwise put the landed (older) bytes back over the card's;
/// before that, and for every other texture, a dirty mark uploads as ever.
/// Released, it says so (a landing then writes nothing).
#[test]
fn texback_textures_are_flagged_by_kind_and_an_exempt_one_is_not_reuploaded() {
    crate::texback::set_test_kinds(Some(vec![(256, 256, 41)]));
    let (t, card) = setup();
    // Linear, as the water's height map is (run b2); the library's pick for a
    // render target is an XOR mode, which has no source to land in.
    let target = |d: Desc| Desc {
        flags: RENDER_TARGET | 4,
        layout: 1,
        ..d
    };
    let ocean = t
        .get_or_create(key(1), &target(plain(256, 256, 41, 1)), addr(1))
        .expect("create");
    let other = t
        .get_or_create(key(2), &target(plain(256, 256, RGBA8, 1)), addr(2))
        .expect("create");
    let unflagged = t
        .get_or_create(
            key(3),
            &Desc {
                layout: 1,
                ..plain(256, 256, 41, 1)
            },
            addr(3),
        )
        .expect("create");
    // The library's pick for a render target: no source, so not flagged.
    let xor = t
        .get_or_create(
            key(5),
            &Desc {
                flags: RENDER_TARGET | 4,
                ..plain(256, 256, 41, 1)
            },
            addr(5),
        )
        .expect("create");
    crate::texback::set_test_kinds(Some(Vec::new()));
    let off = t
        .get_or_create(key(4), &target(plain(256, 256, 41, 1)), addr(4))
        .expect("create");
    crate::texback::set_test_kinds(None);
    assert!(ocean.texback(), "the water's kind");
    assert!(!other.texback(), "another format");
    assert!(unflagged.texback(), "by kind, whatever its flags");
    assert!(!off.texback(), "VICTORY_TEXTURE_BACK=0");
    assert_eq!(
        xor.texback(),
        xor.texture().desc.source.is_some(),
        "flagged only with a source to land in"
    );

    let mut wanted = Vec::new();
    for x in [&ocean, &other, &ocean, &off] {
        crate::vk_texback::note(&mut wanted, x);
    }
    assert_eq!(wanted.len(), 1, "the flagged texture, once");
    assert!(Arc::ptr_eq(&wanted[0], &ocean));

    first_release(&t, &card, 1);
    card.log.lock().unwrap().clear();
    dirty_one(&t, &ocean, 0);
    assert_eq!(
        uploaded(&card, ocean.texture_id()),
        vec![vec![0]],
        "not exempt yet: the title's store uploads"
    );
    card.log.lock().unwrap().clear();
    ocean.set_back_exempt();
    assert!(ocean.back_exempt());
    let before = BACK_EXEMPT_SKIPS.load(Relaxed);
    dirty_one(&t, &ocean, 0);
    assert!(
        uploaded(&card, ocean.texture_id()).is_empty(),
        "an exempt texture's marks upload nothing"
    );
    assert!(BACK_EXEMPT_SKIPS.load(Relaxed) > before, "counted");
    dirty_one(&t, &other, 0);
    assert_eq!(
        uploaded(&card, other.texture_id()),
        vec![vec![0]],
        "another texture's marks still upload"
    );

    assert!(!ocean.released());
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(
        ocean.released(),
        "a landing after the release writes nothing"
    );
}
