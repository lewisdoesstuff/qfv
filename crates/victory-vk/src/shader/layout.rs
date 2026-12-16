//! The binding model every vk shader follows, and the types that carry it:
//! [`Stage`], [`RootLayout`] (what a title program expects outside the view
//! heap), [`Target`] (device facts that key the translation cache) and
//! [`Spirv`] (a translated program).
//!
//! The SPIR-V itself comes from `victory-shader`'s direct emitter
//! (`emit_spirv`), which follows the same model:
//! - user data (`b0` in USER_DATA_SPACE) -> push constants, after the root
//!   descriptors: a stage's part of the push block, at
//!   [`RootLayout::push_base`], is `[u64 address; root views][u32; user
//!   data]`, then one zero word if it has static samplers;
//! - root CBV/SRV/UAV (`b/t/u<i>` in ROOT_CBV_SPACE) -> device addresses in
//!   the push block, in [`RootLayout::root_views`] order;
//! - the SM 6.6 view heap (ResourceDescriptorHeap) -> set [`HEAP_SET`]
//!   binding 0, one mutable descriptor array (raw/structured buffers as
//!   SSBOs, typed buffers as texel buffers, textures as images, CBVs as UBOs);
//! - the sampler heap -> set [`SAMPLER_HEAP_SET`] binding 0;
//! - immediate samplers `s<n>` in SAMPLER_SPACE -> fixed slots of the
//!   sampler heap ([`RootLayout::static_samplers`]; review D2), so no
//!   pipeline layout depends on them.
//!
//! **Per-stage push parts** (task 2). A stage whose part starts at
//! `push_base` has its addresses at `push_base` and its user data right
//! after them: the [`StagePush`] layout (`shader/pipeline.rs`) with nothing
//! moved at record time.
//!
//! **Static samplers** (task 2). A stage with static samplers has one more
//! root constant after its user data, the **static base word**, which the
//! recorder always writes as 0. Each `s<n>` reads `0 + slot`, where the slot
//! is its entry in `static_samplers`.
//!
//! [`StagePush`]: crate::shader::pipeline::StagePush
//!
//! (Until Stage 1 of the 12-11 cleanup this module was `shader::layout`, which
//! also loaded dxil-spirv's C library; the direct emitter is now the only
//! route, and the types stayed.)
//!
//! Owner: vk-lead (the binding model is a hard seam).

/// Descriptor set of the view heap (set 0 binding 0).
pub const HEAP_SET: u32 = 0;
/// Descriptor set of the sampler heap (binding 0), static samplers included.
pub const SAMPLER_HEAP_SET: u32 = 1;

/// victory-shader's register spaces (victory_shader::emit::shader.rs; kept
/// as numbers so this crate does not depend on the translator).
pub const USER_DATA_SPACE: u32 = 0;
pub const SAMPLER_SPACE: u32 = 0;
pub const ROOT_CBV_SPACE: u32 = 1;

/// The pipeline stage a DXIL program is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Geometry,
    Mesh,
    Amplification,
}

/// A root view kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootViewKind {
    Cbv,
    Srv,
    Uav,
}

/// What the translated program expects outside the heap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootLayout {
    /// User-data dwords (push constants after the root descriptors).
    pub user_data_words: u32,
    /// Root views by (register in ROOT_CBV_SPACE, kind); position = its
    /// index among the push block's addresses.
    pub root_views: Vec<(u32, RootViewKind)>,
    /// Byte offset of this stage's part of the pipeline's push block (review
    /// D2: VS/MS, GS and PS each have their own user data and root views in
    /// one 256-byte block; compute: 0). A multiple of 8. Applied by the
    /// remap as padding root descriptors (module doc).
    pub push_base: u32,
    /// The program's static samplers as `(D3D register, sampler-heap slot)`
    /// (they are entries of the sampler heap, so layouts don't depend on
    /// them). The slots must be the same from run to run, or the
    /// translation cache misses: `SamplerHeap` keeps its assignment on disk
    /// (re-review C-new-4). Non-empty: the stage's part ends with the
    /// static base word (module doc).
    pub static_samplers: Vec<(u32, u32)>,
    /// D3 (main, 12-02): bit `i` set = root view `i` (an SRV or UAV; a CBV's
    /// bit is ignored) is the title's, read through a bounded storage-buffer
    /// descriptor at set [`ROOT_VIEW_SET`] binding = its root descriptor
    /// index, with robustBufferAccess2 (zeros past the view's end). Its push
    /// slot stays (unused by the program). Clear bits stay device addresses.
    pub bounded: u32,
    /// Wave 30 (`VICTORY_VK_W30_BDA_ROOTS`): bit `i` set = root view `i` (an
    /// SRV or UAV, not bounded) is the title's and is read through its push
    /// slot's device address with a room check in the SPIR-V: the stage's
    /// part ends with one room word per such view (the view's length in
    /// 32-bit words, `min(range, maxStorageBufferRange) / 4`; 0 = null) and
    /// then the 64-bit **sink** address ([`Self::rooms_at`],
    /// [`Self::sink_at`]). An access past the room goes to the sink (a
    /// load gives 0, a store or atomic is dropped), as robustBufferAccess2
    /// does for a bounded descriptor (D3), with no set-2 record per draw.
    /// The stage stays robust ([`Self::robust`]) for its heap SSBOs.
    pub bda_rooms: u32,
}

/// Wave 30: `VICTORY_VK_W30_BDA_ROOTS` (startup switch, default `1` since
/// 12-13; `victory`'s `vk_env` exports `1` when unset, so the keys are the
/// ones the explicit setting made): `1` reads every title root SRV/UAV
/// through its device address with a room check ([`RootLayout::bda_rooms`])
/// instead of a bounded set-2 descriptor (D3); `2` does so for root SRVs only
/// (root UAVs stay bounded); `0` keeps every root view bounded (D3, as
/// before Wave 30).
pub fn w30_bda_roots() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| w30_mode(std::env::var("VICTORY_VK_W30_BDA_ROOTS").ok().as_deref()))
}

/// [`w30_bda_roots`]'s rule for the switch's value: `0` and `2` as named,
/// anything else (unset included) `1`.
pub(crate) fn w30_mode(v: Option<&str>) -> u32 {
    match v.map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// The set of bounded root views (D3): one storage-buffer binding per root
/// descriptor index of the pipeline's push block (256 bytes / 8).
pub const ROOT_VIEW_SET: u32 = 2;
pub const ROOT_VIEW_BINDINGS: u32 = 32;

impl RootLayout {
    /// The layout a title program is translated for (frontend
    /// surface E5): its user data (at least one word), then its root views
    /// by (register, kind), as victory-shader's host side orders them
    /// (`host::root_signature_for`). `bounded`: the title's root SRV/UAVs
    /// read through bounded descriptors (D3, main 12-02); every one of them
    /// then sets its bit.
    pub fn for_title(
        root_cbvs: &[u8],
        root_srvs: &[u8],
        root_uavs: &[u8],
        user_data_words: u32,
        bounded: bool,
    ) -> RootLayout {
        let mut views: Vec<(u32, RootViewKind)> = root_cbvs
            .iter()
            .map(|&r| (u32::from(r), RootViewKind::Cbv))
            .chain(root_srvs.iter().map(|&r| (u32::from(r), RootViewKind::Srv)))
            .chain(root_uavs.iter().map(|&r| (u32::from(r), RootViewKind::Uav)))
            .collect();
        views.sort_unstable();
        views.dedup();
        let mut root = RootLayout {
            user_data_words: user_data_words.max(1),
            root_views: views,
            ..Default::default()
        };
        if bounded {
            root.bounded = u32::MAX;
            root.bounded = root.bounded_views();
        }
        root
    }

    /// Wave 30: moves the bounded root views `mode` names
    /// ([`w30_bda_roots`]: 1 every one, 2 the SRVs) to [`Self::bda_rooms`].
    /// Mode 0 (or no bounded view) changes nothing.
    pub fn use_bda_rooms(&mut self, mode: u32) {
        if mode == 0 {
            return;
        }
        let moved = self
            .root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| {
                i < 32
                    && self.bounded & (1 << i) != 0
                    && (k == RootViewKind::Srv || (mode == 1 && k == RootViewKind::Uav))
            })
            .fold(0u32, |m, (i, _)| m | 1 << i);
        self.bounded &= !moved;
        self.bda_rooms |= moved;
    }

    /// Whether the stage reads a title root SRV/UAV (bounded, or with a
    /// room check): it is made robust (`VK_EXT_pipeline_robustness`,
    /// storage buffers), every other stage has robustness disabled.
    pub fn robust(&self) -> bool {
        self.bounded_views() != 0 || self.room_views() != 0
    }

    /// Wave 30: `bda_rooms` with only the bits of SRV/UAV root views that
    /// exist and are not bounded.
    pub fn room_views(&self) -> u32 {
        if self.bda_rooms == 0 {
            return 0;
        }
        self.root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| {
                k != RootViewKind::Cbv
                    && i < 32
                    && self.bda_rooms & (1 << i) != 0
                    && self.bounded & (1 << i) == 0
            })
            .fold(0, |m, (i, _)| m | 1 << i)
    }

    /// Wave 30: byte offset (from `push_base`) of the first room word: after
    /// the addresses, the user data and the static base word.
    pub fn rooms_at(&self) -> u32 {
        self.root_views.len() as u32 * 8 + self.root_constant_words() * 4
    }

    /// Wave 30: byte offset (from `push_base`) of the sink address, after
    /// the room words; `None` without room-checked views.
    pub fn sink_at(&self) -> Option<u32> {
        let n = self.room_views().count_ones();
        (n != 0).then(|| self.rooms_at() + n * 4)
    }

    /// `bounded` with only the bits of SRV/UAV root views that exist.
    pub fn bounded_views(&self) -> u32 {
        self.root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| {
                k != RootViewKind::Cbv && i < 32 && self.bounded & (1 << i) != 0
            })
            .fold(0, |m, (i, _)| m | 1 << i)
    }

    /// Bytes of this stage's part of the push block (from `push_base`):
    /// addresses, user data, then the static base word if any, then (Wave
    /// 30) the room words and the sink address.
    pub fn push_bytes(&self) -> u32 {
        match self.sink_at() {
            Some(sink) => sink + 8,
            None => self.root_views.len() as u32 * 8 + self.root_constant_words() * 4,
        }
    }

    /// The root constants of the stage's part: the user data, plus the
    /// static base word when there are static samplers.
    pub fn root_constant_words(&self) -> u32 {
        self.user_data_words + u32::from(!self.static_samplers.is_empty())
    }

    /// Byte offset of the static base word from `push_base` (the recorder
    /// writes 0 there); `None` without static samplers.
    pub fn static_base_at(&self) -> Option<u32> {
        (!self.static_samplers.is_empty())
            .then(|| self.root_views.len() as u32 * 8 + self.user_data_words * 4)
    }

    /// Every field, in a fixed byte form, for cache keys. The destructuring
    /// below names every field, so a new field doesn't compile until it is
    /// added here (and the cache can't serve stale translations).
    pub fn key_bytes(&self) -> Vec<u8> {
        let RootLayout {
            user_data_words,
            root_views,
            push_base,
            static_samplers,
            bounded,
            bda_rooms,
        } = self;
        // /2: push padding and static samplers in the sampler heap (task 2).
        // /3: bounded root views (D3).
        // /4: typed heap buffers read the texel array (r1v), with the switch.
        // /5: heap CBVs as SSBOs (VICTORY_VK_CBV_SSBO), with the switch.
        // /6: heap textures read the image array (r1w), with the switch.
        let mut out = b"RootLayout/6".to_vec();
        let mut put = |w: u32| out.extend_from_slice(&w.to_le_bytes());
        put(u32::from(crate::desc::texel_array()));
        put(u32::from(crate::desc::image_array()));
        put(u32::from(crate::desc::cbv_ssbo()));
        put(*user_data_words);
        put(*push_base);
        put(root_views.len() as u32);
        for &(reg, kind) in root_views {
            put(reg);
            put(kind as u32);
        }
        put(static_samplers.len() as u32);
        for &(reg, slot) in static_samplers {
            put(reg);
            put(slot);
        }
        put(*bounded);
        // Wave 30: only when set, so a layout without room-checked views
        // keys exactly as before (the warm cache stays valid).
        if *bda_rooms != 0 {
            out.extend_from_slice(b"W30rooms");
            out.extend_from_slice(&bda_rooms.to_le_bytes());
        }
        // H19 (`desc::cbv_vec4`): root CBV rows `Aligned 16` (only where there is a root
        // CBV) and heap CBV rows as one `uvec4`; with both off, the key of before.
        let h19 = h19_bits(
            crate::desc::root_cbv_a16(),
            crate::desc::heap_cbv_vec4(),
            root_views.iter().any(|&(_, k)| k == RootViewKind::Cbv),
        );
        if h19 != 0 {
            out.extend_from_slice(b"H19cbv");
            out.extend_from_slice(&h19.to_le_bytes());
        }
        out
    }
}

/// H19's part of [`RootLayout::key_bytes`]: bit 0 root CBVs `Aligned 16` (in a layout with
/// a root CBV), bit 1 heap CBVs as `uvec4` rows.
fn h19_bits(root_a16: bool, heap_vec4: bool, has_root_cbv: bool) -> u32 {
    u32::from(root_a16 && has_root_cbv) | u32::from(heap_vec4) << 1
}

/// Device facts the translation depends on.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub f16_denorm_preserve: bool,
    pub f64_denorm_preserve: bool,
    pub compute_derivatives_khr: bool,
    pub barycentric_khr: bool,
}

impl Target {
    /// Every field, in a fixed byte form, for cache keys (as
    /// [`RootLayout::key_bytes`]).
    pub fn key_bytes(&self) -> Vec<u8> {
        let Target {
            subgroup_min,
            subgroup_max,
            f16_denorm_preserve,
            f64_denorm_preserve,
            compute_derivatives_khr,
            barycentric_khr,
        } = self;
        let mut out = b"Target/1".to_vec();
        for w in [
            *subgroup_min,
            *subgroup_max,
            *f16_denorm_preserve as u32,
            *f64_denorm_preserve as u32,
            *compute_derivatives_khr as u32,
            *barycentric_khr as u32,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

impl Default for Target {
    /// RTX 5070 Ti, driver 621.40 (M0).
    fn default() -> Self {
        Target {
            subgroup_min: 32,
            subgroup_max: 32,
            f16_denorm_preserve: true,
            f64_denorm_preserve: false,
            compute_derivatives_khr: true,
            barycentric_khr: true,
        }
    }
}

/// A translated program.
#[derive(Clone, Debug)]
pub struct Spirv {
    pub words: Vec<u32>,
    /// The program's `[WaveSize(n)]` (compute): the pipeline needs
    /// `requiredSubgroupSize` n, and a card without it cannot run it (as
    /// D3D12 refuses the PSO). 0: any.
    pub wave_size: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_push_block_is_addresses_then_user_data() {
        let r = RootLayout {
            user_data_words: 5,
            root_views: vec![(2, RootViewKind::Cbv), (0, RootViewKind::Srv)],
            ..Default::default()
        };
        assert_eq!(r.push_bytes(), 2 * 8 + 5 * 4);
    }

    #[test]
    fn vk_cpu_a_title_root_layout_orders_views_and_bounds_srvs_and_uavs() {
        // Frontend surface E5 (as victory-shader's test_host built it) and
        // D3 (main 12-02): every title root SRV/UAV is bounded, CBVs never.
        let r = RootLayout::for_title(&[2, 0], &[1, 1], &[0], 0, true);
        assert_eq!(r.user_data_words, 1, "at least one word");
        assert_eq!(
            r.root_views,
            vec![
                (0, RootViewKind::Cbv),
                (0, RootViewKind::Uav),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Cbv),
            ]
        );
        assert_eq!(r.bounded, 0b0110);
        assert!(r.robust());
        let plain = RootLayout::for_title(&[2, 0], &[1, 1], &[0], 5, false);
        assert_eq!((plain.bounded, plain.user_data_words), (0, 5));
    }

    #[test]
    fn vk_cpu_bounded_root_views_change_the_key_and_the_robustness() {
        // D3 (main, 12-02): the title's root SRV/UAVs are bounded storage
        // buffers at ROOT_VIEW_SET; CBVs and clear bits stay device addresses
        // in the push block. The bit changes the cache key; no bits, no
        // robustness.
        let root = RootLayout {
            root_views: vec![
                (0, RootViewKind::Cbv),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Uav),
                (3, RootViewKind::Srv),
            ],
            // PS part at byte 64: 8 padding root descriptors.
            push_base: 64,
            // The CBV's bit is ignored; SRV 1 and UAV 2 are bounded, SRV 3 not.
            bounded: 0b0111,
            ..Default::default()
        };
        assert!(root.robust());
        assert_eq!(root.bounded_views(), 0b0110);
        // Bindings fit the set.
        assert!(root.push_base / 8 + root.root_views.len() as u32 <= ROOT_VIEW_BINDINGS);
        let plain = RootLayout {
            bounded: 0,
            ..root.clone()
        };
        assert_ne!(root.key_bytes(), plain.key_bytes());
        assert!(!plain.robust());
        let cbv_only = RootLayout {
            root_views: vec![(0, RootViewKind::Cbv)],
            bounded: 1,
            ..Default::default()
        };
        assert!(!cbv_only.robust(), "a CBV's bit is ignored");
    }

    #[test]
    fn vk_cpu_a_stage_part_at_push_base_follows_its_addresses_with_user_data() {
        // The part's size is from `push_base`: addresses, user data; no
        // static base word without static samplers.
        let root = RootLayout {
            user_data_words: 2,
            root_views: vec![(0, RootViewKind::Cbv), (1, RootViewKind::Srv)],
            push_base: 64,
            ..Default::default()
        };
        assert_eq!(root.push_bytes(), 2 * 8 + 2 * 4);
        assert_eq!(root.root_constant_words(), 2);
        assert_eq!(root.static_base_at(), None);
    }

    #[test]
    fn vk_cpu_static_samplers_add_the_base_word_after_the_user_data() {
        let root = RootLayout {
            user_data_words: 3,
            root_views: vec![(0, RootViewKind::Cbv)],
            push_base: 16,
            static_samplers: vec![(0, 2040), (5, 2047)],
            bounded: 0,
            bda_rooms: 0,
        };
        // The base word follows the user data and is counted in the stage's part.
        assert_eq!(root.root_constant_words(), 4);
        assert_eq!(root.push_bytes(), 8 + 4 * 4);
        assert_eq!(root.static_base_at(), Some(8 + 3 * 4));
    }

    #[test]
    fn vk_cpu_root_layout_key_changes_with_the_binding_model() {
        // Translations cached under an older binding model must miss: /2 the
        // set-2 static samplers, /3 bounded root views in set 2 (D3), /4 typed heap
        // buffers in the texel array (r1v), /5 heap CBVs as SSBOs, /6 textures
        // in the image array (r1w). The direct emitter keeps /6 (the warm
        // cache stays valid across the dxil-spirv removal).
        let k = RootLayout::default().key_bytes();
        assert!(k.starts_with(b"RootLayout/6"));
    }

    #[test]
    fn vk_cpu_h19_switches_key_the_layout_only_when_on() {
        use crate::desc::cbv_vec4::TEST_SWITCHES;
        let cbv = RootLayout::for_title(&[0], &[1], &[], 1, false);
        let srv = RootLayout::for_title(&[], &[1], &[], 1, false);
        let key = |l: &RootLayout, a16, vec4| {
            TEST_SWITCHES.set(Some((a16, vec4)));
            let k = l.key_bytes();
            TEST_SWITCHES.set(None);
            k
        };
        let ends = |k: &[u8], bits: u32| {
            let mut tail = b"H19cbv".to_vec();
            tail.extend_from_slice(&bits.to_le_bytes());
            k.ends_with(&tail)
        };
        // Both off: no H19 part (the key of before).
        let off = key(&cbv, false, false);
        assert!(!off.windows(6).any(|w| w == b"H19cbv"));
        assert!(ends(&key(&cbv, true, false), 1));
        assert!(ends(&key(&cbv, false, true), 2));
        assert!(ends(&key(&cbv, true, true), 3));
        // No root CBV: the root bit is not keyed.
        assert_eq!(key(&srv, true, false), key(&srv, false, false));
        assert!(ends(&key(&srv, true, true), 2));
        assert_eq!(h19_bits(true, true, false), 2);
    }

    #[test]
    fn vk_cpu_w30_rooms_move_bounded_views_and_extend_the_part() {
        // Wave 30: mode 1 moves every bounded SRV/UAV to the room check, mode
        // 2 the SRVs only; the part grows by a room word a view and the sink.
        let d3 = RootLayout::for_title(&[2, 0], &[1, 3], &[0], 2, true);
        // Views: (0 Cbv) (0 Uav) (1 Srv) (2 Cbv) (3 Srv).
        assert_eq!(d3.bounded, 0b10110);
        let mut all = d3.clone();
        all.use_bda_rooms(1);
        assert_eq!((all.bounded, all.bda_rooms), (0, 0b10110));
        assert_eq!(all.bounded_views(), 0);
        assert_eq!(all.room_views(), 0b10110);
        assert!(all.robust(), "heap SSBOs keep their robustness");
        assert_eq!(all.rooms_at(), 5 * 8 + 2 * 4);
        assert_eq!(all.sink_at(), Some(5 * 8 + 2 * 4 + 3 * 4));
        assert_eq!(all.push_bytes(), 5 * 8 + 2 * 4 + 3 * 4 + 8);
        let mut srvs = d3.clone();
        srvs.use_bda_rooms(2);
        assert_eq!((srvs.bounded, srvs.bda_rooms), (0b00010, 0b10100));
        assert_eq!(srvs.push_bytes(), 5 * 8 + 2 * 4 + 2 * 4 + 8);
        // Mode 0 and a CBV-only layout: nothing moves, the key is as before.
        let mut off = d3.clone();
        off.use_bda_rooms(0);
        assert_eq!(off, d3);
        assert_eq!(off.key_bytes(), d3.key_bytes());
        let mut cbv = RootLayout::for_title(&[0], &[], &[], 1, true);
        let before = cbv.key_bytes();
        cbv.use_bda_rooms(1);
        assert_eq!(cbv.key_bytes(), before, "no room view, the same key");
        assert_eq!(cbv.sink_at(), None);
        // A room view changes the key.
        assert_ne!(all.key_bytes(), d3.key_bytes());
        assert_ne!(all.key_bytes(), srvs.key_bytes());
        // The static base word comes before the rooms.
        let mut s = all.clone();
        s.static_samplers = vec![(0, 7)];
        assert_eq!(s.rooms_at(), 5 * 8 + 3 * 4);
    }
}
