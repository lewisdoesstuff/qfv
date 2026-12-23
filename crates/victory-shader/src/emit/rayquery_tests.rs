//! Hardware ray tracing (`VICTORY_HW_RT=1`, or `VICTORY_VK_HW_RT=1` with
//! `VICTORY_BACKEND=vk`; `lower/rayquery.rs`): the lifting of the console's
//! traversal loops to DXR 1.1 `RayQuery`.
//!
//! - A node test that is not a traversal loop (the synthetic program of
//!   `intersect_tests.rs`) is not lifted: the program keeps its software walk
//!   (in its forced-miss form), and says why.
//! - With the switch off nothing is counted and nothing about the program or
//!   the translation key changes.
//! - A `RayQuery` program as `rayquery/emit_query.rs` emits it (handle in the entry, the
//!   structure at [`SLOT_TLAS_BASE`], `Proceed` loop, committed getters)
//!   passes `dxil.dll`, makes a compute pipeline on WARP with the root
//!   signature the host builds for it, and goes through vk-main's
//!   `emit_spirv` to `SPV_KHR_ray_query` (the getters the opcodes name).
//! - Offline, by hand (`--ignored`): the title's ray-tracing programs of a
//!   local `known-shaders.bin` (`VICTORY_KNOWN_SHADERS`, never in the
//!   repository), how many of their loops are lifted, and that every lifted
//!   one validates. It prints counts and the programs' short hashes only.
//!
//! From sandbar hwrt-direct (1f07fbe34, 41c11df75, 7bbd5e56b), adapted to
//! vk-main (its `TEST_MISS`, the miss switch on by default, `Parts::geometry`,
//! no `HostShader::ray_queries`); the lifting is ported from
//! Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c, original by dakisback2 85b0b11b.

use super::bitcode::{Attr, Cast, Term, pred};
use super::intersect_tests::{WHOLE, native, program};
use super::shader::{SLOT_TLAS_BASE, SLOT_TLAS_MAX, Shader, rq_op};
use super::{HostShader, TEST_HW_RT, lower, validator};
use crate::native::HwStage;
use crate::{io, ir, resource, structure};

/// `TEST_HW_RT` set for the scope (and the host's 32-lane waves, as NVIDIA's).
struct HwRt(Option<bool>, Option<u32>);

impl HwRt {
    fn on(on: bool) -> Self {
        Self(
            TEST_HW_RT.replace(Some(on)),
            lower::TEST_HOST_WAVE.replace(Some(32)),
        )
    }
}

impl Drop for HwRt {
    fn drop(&mut self) {
        TEST_HW_RT.set(self.0);
        lower::TEST_HOST_WAVE.set(self.1);
    }
}

/// `TEST_MISS` set for the scope: `Some(true)` as `VICTORY_BVH_MISS=1` (on by
/// default here), `Some(false)` as `VICTORY_BVH_MISS=0` (the walk).
struct Miss(Option<bool>);

impl Miss {
    fn set(on: bool) -> Self {
        Self(super::lower::intersect::TEST_MISS.with(|c| c.replace(Some(on))))
    }
}

impl Drop for Miss {
    fn drop(&mut self) {
        super::lower::intersect::TEST_MISS.with(|c| c.set(self.0));
    }
}

fn lowered(words: &[u32]) -> (Vec<u8>, super::RayQueries) {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    })
    .expect("lowered");
    assert!(l.tlas_srvs.is_empty() || l.ray_queries.lifted() > 0);
    (l.dxil, l.ray_queries)
}

#[test]
fn a_node_test_outside_a_traversal_loop_keeps_the_software_walk_and_says_why() {
    let words = program(true, WHOLE);
    let (walk, none) = {
        let _g = HwRt::on(false);
        let _m = Miss::set(false);
        lowered(&words)
    };
    assert_eq!(
        none,
        super::RayQueries::default(),
        "nothing is counted with the switch off"
    );
    let (on, rq) = {
        let _g = HwRt::on(true);
        lowered(&words)
    };
    assert_eq!(rq.found, [1, 0], "the one bvh64 site is found");
    assert_eq!(rq.lifted, [0, 0], "and not lifted");
    assert!(rq.tlas_srvs.is_empty());
    let why = rq.why.expect("a reason");
    assert!(why.contains("not inside a natural loop"), "{why}");
    let missed = {
        let _g = HwRt::on(false);
        let _m = Miss::set(true);
        lowered(&words).0
    };
    assert_ne!(missed, walk, "the miss form is not the walk");
    assert_eq!(
        on, missed,
        "the program falls back to the software walk's miss form"
    );
}

/// Off, the switch changes nothing: the program is the one lowered with no
/// test override at all, both node-test forms.
#[test]
fn with_the_switch_off_the_program_is_unchanged() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let plain = {
            // (the host's waves as `HwRt` gives them, the switch as the
            // process has it: unset in the tests)
            let old = lower::TEST_HOST_WAVE.replace(Some(32));
            let out = lowered(&words);
            lower::TEST_HOST_WAVE.set(old);
            out
        };
        let off = {
            let _g = HwRt::on(false);
            lowered(&words)
        };
        assert_eq!(off, plain, "wide={wide}");
        assert_eq!(off.1, super::RayQueries::default(), "wide={wide}");
    }
}

/// Inserts `hw` into `off` before any trailing suffix that
/// `translation_settings` appends after the hardware ray-tracing tokens
/// (such as `lower::class_slice::settings_key()`).
fn with_hw_rt(off: &str, hw: &str) -> String {
    let tail = crate::emit::lower::class_slice::settings_key().to_owned()
        + crate::emit::bitcode::legacy::settings_key()
        + crate::emit::lower::turns::settings_key();
    match off.strip_suffix(&tail) {
        Some(head) => format!("{head}{hw}{tail}"),
        None => format!("{off}{hw}"),
    }
}

/// The translation key names the switch only when it is on.
#[test]
fn the_translation_key_names_hardware_ray_tracing_only_when_on() {
    let off = {
        let _g = HwRt::on(false);
        super::translation_settings()
    };
    assert!(!off.contains("hw-rt"), "{off}");
    let on = {
        let _g = HwRt::on(true);
        super::translation_settings()
    };
    // (Wave 25A's guard, on by default, names itself when lifting)
    let guard = if super::rq_miss_guard() {
        " rq-miss-guard=1"
    } else {
        ""
    };
    assert_eq!(on, with_hw_rt(&off, &format!(" hw-rt=1{guard}")));
    let unlifted = {
        let _g = HwRt::on(true);
        let old = super::TEST_HW_RT_LIFT.replace(Some(false));
        let s = super::translation_settings();
        super::TEST_HW_RT_LIFT.set(old);
        s
    };
    assert_eq!(unlifted, with_hw_rt(&off, " hw-rt=1 hw-rt-lift=0"));
}

/// `ray_queries` (the TLAS slots beside `HostShader`): empty with the switch
/// off, and for a container that does not translate.
#[test]
fn ray_queries_are_empty_off_and_for_what_does_not_translate() {
    {
        let _g = HwRt::on(false);
        assert_eq!(
            super::ray_queries(b"not a container"),
            super::RayQueries::default()
        );
    }
    let _g = HwRt::on(true);
    assert_eq!(
        super::ray_queries(b"not a container"),
        super::RayQueries::default()
    );
}

/// `VICTORY_HW_RT_LIFT=0` (sandbar 7bbd5e56b diagnostic): with hardware ray
/// tracing on, no loop is lifted and the program is the software walk's
/// forced-miss form, both node-test forms.
#[test]
fn with_hw_rt_lift_0_the_program_is_the_fallback_miss_form() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::set(true);
            lowered(&words).0
        };
        let (unlifted, rq) = {
            let _g = HwRt::on(true);
            let old = super::TEST_HW_RT_LIFT.replace(Some(false));
            let out = lowered(&words);
            super::TEST_HW_RT_LIFT.set(old);
            out
        };
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: nothing lifted");
        assert!(rq.tlas_srvs.is_empty(), "wide={wide}: no structure bound");
        assert_eq!(unlifted, missed, "wide={wide}: the fallback-miss form");
    }
}

/// With hardware ray tracing the title's builder never runs (the HLE
/// `xboxbvh` replaces it), so the console structures are never written: a
/// loop left on the software walk misses every node even with
/// `VICTORY_BVH_MISS=0`, or it would walk memory nobody filled (sandbar
/// #3706: a device removal after about 100 s). Both node-test forms.
#[test]
fn with_hardware_ray_tracing_the_fallback_misses_even_with_bvh_miss_0() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let walk = {
            let _g = HwRt::on(false);
            let _m = Miss::set(false);
            lowered(&words).0
        };
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::set(true);
            lowered(&words).0
        };
        let _g = HwRt::on(true);
        let _m = Miss::set(false);
        assert!(
            super::lower::intersect::bvh_miss(),
            "wide={wide}: hardware path, the fallback misses"
        );
        let (fallback, rq) = lowered(&words);
        assert_eq!(
            rq.lifted,
            [0, 0],
            "wide={wide}: not lifted, so the fallback"
        );
        assert_ne!(fallback, walk, "wide={wide}: not the walk");
        assert_eq!(fallback, missed, "wide={wide}: the miss form");
    }
}

#[test]
fn a_node_test_of_the_32_bit_form_alone_is_not_lifted_either() {
    let words = program(false, WHOLE);
    let _g = HwRt::on(true);
    let (_, rq) = lowered(&words);
    assert_eq!(rq.found, [0, 1]);
    assert_eq!(rq.lifted, [0, 0]);
    assert!(rq.why.is_some());
}

/// The matrix getters in DXIL's order (dxcompiler's opcode table, and
/// `emit_spirv/rayquery.rs`'s `matrix_getter`): sandbar 1f07fbe34 had 187
/// and 188 swapped.
#[test]
fn the_matrix_getters_are_dxil_s_opcodes() {
    assert_eq!(rq_op::CANDIDATE_OBJ_TO_WORLD_3X4, 186);
    assert_eq!(rq_op::CANDIDATE_WORLD_TO_OBJ_3X4, 187);
    assert_eq!(rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 188);
    assert_eq!(rq_op::COMMITTED_WORLD_TO_OBJ_3X4, 189);
    // (and the slots are `victory-gpu` `vkrt`'s: t230..=t241)
    assert_eq!((SLOT_TLAS_BASE, SLOT_TLAS_MAX), (230, 241));
}

/// A compute program as `emit_ray_query` builds one: the handle allocated in
/// the entry block, `TraceRayInline` on the structure at [`SLOT_TLAS_BASE`],
/// a `Proceed` loop committing non-opaque triangles, the committed getters,
/// stored to the root UAV `u0`. Not finished.
fn ray_query_shader() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let zero = s.m.i32(0);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let (ox, oy, oz) = (f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0));
    let (dx, dy, dz) = (f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0));
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    s.ray_query_trace_inline(
        entry,
        rq,
        tlas,
        zero,
        mask,
        [ox, oy, oz],
        tmin,
        [dx, dy, dz],
        tmax,
    );
    let (head, body, commit, latch, done) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );
    s.m.terminate(entry, Term::Br(head));
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, body, done));
    let kind = s.ray_query_state_i32(body, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(body, pred::EQ, kind, zero);
    s.m.terminate(body, Term::CondBr(triangle, commit, latch));
    s.ray_query_commit_non_opaque(commit, rq);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));
    let i32t = s.t.i32;
    let void = s.t.void;
    let status = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let u = s.ray_query_state_vec_f32(done, rq, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, 0);
    let u = s.m.cast(done, Cast::Bitcast, u, i32t);
    let front = s.ray_query_state_i1(done, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
    let front = s.m.cast(done, Cast::ZExt, front, i32t);
    let instance = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_INSTANCE_ID);
    let row = s.ray_query_state_matrix_f32(done, rq, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
    let row = s.m.cast(done, Cast::Bitcast, row, i32t);
    let undef = s.m.undef(i32t);
    let (mask4, align) = (s.m.i8(15), s.m.i32(4));
    let (at0, at16) = (s.m.i32(0), s.m.i32(16));
    s.op(
        done,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, at0, undef, status, t, u, front, mask4, align],
    );
    s.op(
        done,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, at16, undef, instance, row, zero, zero, mask4, align],
    );
    s.m.terminate(done, Term::Ret);
    s
}

fn ray_query_program() -> HostShader {
    HostShader {
        stage: HwStage::Cs,
        dxil: ray_query_shader().finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TLAS_BASE],
        root_uavs: vec![0],
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    }
}

#[test]
fn a_ray_query_program_declares_inline_ray_tracing() {
    let cs = ray_query_program();
    let c = crate::dxbc::Container::parse(&cs.dxil).expect("a container");
    let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().expect("8 bytes"));
    assert_ne!(features & 0x10_0000, 0, "SFI0 declares Raytracing_Tier_1_1");
}

/// The lifter's builder calls as vk-main's `emit_spirv` reads them (the vk
/// backend's path, `translate_spirv`): the root TLAS SRV is the structure's
/// address in the push block, and each getter is the `SPV_KHR_ray_query` op
/// its DXIL opcode names (the committed object-to-world row is
/// `OpRayQueryGetIntersectionObjectToWorldKHR`, not world-to-object).
#[test]
fn a_ray_query_program_goes_through_emit_spirv() {
    use crate::emit_spirv::writer::spv;
    use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    let mut s = ray_query_shader();
    s.clean_up();
    let layout = SpirvLayout {
        root_views: vec![
            (u32::from(SLOT_TLAS_BASE), SpirvRootViewKind::Srv),
            (0, SpirvRootViewKind::Uav),
        ],
        ..Default::default()
    };
    let words = crate::emit_spirv::emit_shader(&mut s, &layout).expect("SPIR-V");
    assert_eq!(words.first(), Some(&0x0723_0203), "a SPIR-V module");
    let mut ops = std::collections::HashMap::<u16, usize>::new();
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] as u16);
        assert!(count > 0, "a word count");
        *ops.entry(op).or_default() += 1;
        at += count;
    }
    let n = |op: u16| ops.get(&op).copied().unwrap_or(0);
    assert_eq!(
        n(spv::OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR),
        1,
        "the root TLAS address"
    );
    assert_eq!(n(spv::OP_RAY_QUERY_INITIALIZE_KHR), 1);
    assert_eq!(n(spv::OP_RAY_QUERY_PROCEED_KHR), 1);
    assert_eq!(n(spv::OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR), 1);
    assert_eq!(n(spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR), 1);
    assert_eq!(n(spv::OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR), 0);
}

#[test]
fn a_ray_query_program_validates_and_makes_a_pipeline_on_warp() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_RAYTRACING_TIER_1_1,
    };
    let mut cs = ray_query_program();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v
            .validate(&mut cs.dxil)
            .expect("dxil.dll accepts the RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
    let host = super::host::Host::new(true).expect("WARP");
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: the query writes the structure of the given size.
    let tier = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    }
    .is_ok()
        && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !tier {
        eprintln!("WARP without DXR 1.1 here: pipeline not made");
        return;
    }
    host.compute_pipeline(&cs)
        .expect("a compute pipeline with the structure as root SRV t230");
}

/// `cargo test -p victory-shader --features host rayquery_tests -- --ignored --nocapture`
/// with `VICTORY_KNOWN_SHADERS` the path of a local `known-shaders.bin`.
#[test]
#[ignore = "reads a local shader cache of the title (VICTORY_KNOWN_SHADERS)"]
fn the_local_shader_cache_lifts_its_ray_queries() {
    let Some(path) = std::env::var_os("VICTORY_KNOWN_SHADERS") else {
        eprintln!("VICTORY_KNOWN_SHADERS not set: skipped");
        return;
    };
    let bytes = std::fs::read(&path).expect("the shader cache");
    let _g = HwRt::on(true);
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let (mut programs, mut whole, mut partly, mut none, mut failed, mut invalid) =
        (0, 0, 0, 0, 0, 0);
    let (mut found, mut lifted) = ([0u32; 2], [0u32; 2]);
    let mut reasons: std::collections::BTreeMap<String, u32> = Default::default();
    let mut pos = 0;
    while pos + 37 <= bytes.len() {
        let hash = &bytes[pos + 1..pos + 9];
        let len = u32::from_le_bytes(bytes[pos + 33..pos + 37].try_into().expect("4")) as usize;
        pos += 37;
        let Some(container) = bytes.get(pos..pos + len) else {
            break;
        };
        pos += len;
        let Ok(c) = crate::dxbc::Container::parse(container) else {
            continue;
        };
        let Some(part) = c.part(crate::dxbc::FourCC::DXIL) else {
            continue;
        };
        let Ok(natives) = crate::native_programs(part.data) else {
            continue;
        };
        let walks = natives.iter().filter(|n| n.stage == HwStage::Cs).any(|n| {
            crate::gfx10::decode(&n.code).is_ok_and(|insts| {
                insts
                    .iter()
                    .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
            })
        });
        if !walks {
            continue;
        }
        programs += 1;
        let short: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        match super::translate(container) {
            Ok(mut hs) => {
                let rq = super::ray_queries(container);
                for k in 0..2 {
                    found[k] += u32::from(rq.found[k]);
                    lifted[k] += u32::from(rq.lifted[k]);
                }
                if let Some(why) = &rq.why {
                    *reasons.entry(why.clone()).or_default() += 1;
                }
                let (n, m) = (rq.lifted(), rq.found());
                match (n, m) {
                    (0, _) => none += 1,
                    (n, m) if n == m => whole += 1,
                    _ => partly += 1,
                }
                eprintln!(
                    "{short} lifted {n} of {m} (bvh64 {}/{}, bvh32 {}/{}) {:?}",
                    rq.lifted[0], rq.found[0], rq.lifted[1], rq.found[1], rq.why
                );
                if n > 0
                    && let Some(v) = v.as_mut()
                    && let Err(e) = v.validate(&mut hs.dxil)
                {
                    invalid += 1;
                    eprintln!("  {short} does not validate: {e}");
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("{short} not translated: {e}");
            }
        }
    }
    eprintln!(
        "ray-tracing programs {programs}: all lifted {whole}, partly {partly}, none {none}, not translated {failed}, lifted not validating {invalid}; loops bvh64 {}/{}, bvh32 {}/{}",
        lifted[0], found[0], lifted[1], found[1]
    );
    for (why, n) in &reasons {
        eprintln!("  {n:5} {why}");
    }
    assert_eq!(invalid, 0, "every lifted program validates");
}

// ---- Wave 25A: committed getters only on a hit (`emit::rq_miss_guard`) -----------------
//
// `SPV_KHR_ray_query` leaves `OpRayQueryGetIntersection{T,Barycentrics,FrontFace,..}KHR`
// with `RayQueryCommittedIntersectionKHR` undefined while `CommittedStatus` is
// `CommittedNothing`; on Blackwell the missed rays of `prologue`'s dark hallway read NaNs
// there. With the guard, `emit_ray_query` reads them only behind a branch on
// `CommittedStatus == COMMITTED_TRIANGLE_HIT` (`rayquery/emit_query.rs`'s `committed_live_outs`,
// `committed_so_far`, `committed_branch`). A synthetic traversal loop the analysis would
// lift is out of reach here (as for the tests above), so these build a program as
// `emit_ray_query` does, through the same functions, and read the SPIR-V the vk backend
// gets.

use super::bitcode::{Op, V};
use super::lower::rayquery::{self as rq_emit, LiveOutKind};

/// What a lifted query leaves, in the order [`miss_guard_shader`] stores them.
const KINDS: [LiveOutKind; 6] = [
    LiveOutKind::CommittedRayT,
    LiveOutKind::CommittedHitSentinel,
    LiveOutKind::CommittedBaryU,
    LiveOutKind::CommittedBaryV,
    LiveOutKind::CommittedFrontFace,
    LiveOutKind::DeadZero,
];

/// A compute program as `emit_ray_query` makes one for a Template B loop with a
/// non-opaque callback: lanes 0..16 trace (the active-mask guard, `merge` joining the
/// others' initial values and whether the lane traced), the callback commits a candidate
/// nearer than the committed-so-far `T`, the live-outs of [`KINDS`] after the loop, and
/// a committed instance id and object-to-world element read after it; everything stored
/// to `u0`. `guarded`: as with `VICTORY_SHADER_RQ_MISS_GUARD` on; else as before.
fn miss_guard_shader(guarded: bool) -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let (i32t, i1t, f32t, void) = (s.t.i32, s.t.i1, s.t.f32, s.t.void);
    let zero = s.m.i32(0);
    let k_ff = s.m.i32(0xff);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let origin = [f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0)];
    let dir = [f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0)];
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    let tmax_i = s.m.i32(100.0f32.to_bits());
    let k0 = s.m.i32(0);
    let tid = s.op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
    let k16 = s.m.i32(16);
    let active = s.m.cmp(entry, pred::IULT, tid, k16);
    let [trace, head, check, cb_body, commit, latch, done, merge] =
        std::array::from_fn(|_| s.m.new_block());
    s.m.terminate(entry, Term::CondBr(active, trace, merge));
    s.ray_query_trace_inline(trace, rq, tlas, zero, mask, origin, tmin, dir, tmax);
    s.m.terminate(trace, Term::Br(head));
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, check, done));
    let kind = s.ray_query_state_i32(check, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(check, pred::EQ, kind, zero);
    s.m.terminate(check, Term::CondBr(triangle, cb_body, latch));

    // The callback's committed-so-far `T`, `u`, `v`, front face and hit sentinel.
    let cand_t = s.ray_query_state_f32(cb_body, rq, rq_op::CANDIDATE_TRIANGLE_RAY_T);
    let (cb_end, so_far) = if guarded {
        let miss = [tmax_i, zero, zero, k_ff];
        let (join, so_far) =
            rq_emit::committed_so_far(&mut s, rq, cb_body, [true, true, true], true, miss);
        let sent = so_far.sentinel.expect("a sentinel");
        let [u, v, ff] = [so_far.u, so_far.v, so_far.ff].map(|x| x.expect("wanted"));
        (join, [so_far.t, u, v, ff, sent])
    } else {
        // (as `emit_ray_query` reads them with the guard off)
        let t = s.ray_query_state_f32(cb_body, rq, rq_op::COMMITTED_RAY_T);
        let t = s.m.cast(cb_body, Cast::Bitcast, t, i32t);
        let st = s.ray_query_state_i32(cb_body, rq, rq_op::COMMITTED_STATUS);
        let k1 = s.m.i32(1);
        let hit = s.m.cmp(cb_body, pred::EQ, st, k1);
        let k8 = s.m.i32(8);
        let sent = s.m.select(cb_body, hit, k8, zero);
        let mut uv = [zero; 2];
        for (c, x) in uv.iter_mut().enumerate() {
            let b = rq_op::COMMITTED_TRIANGLE_BARYCENTRICS;
            let w = s.ray_query_state_vec_f32(cb_body, rq, b, c as u8);
            *x = s.m.cast(cb_body, Cast::Bitcast, w, i32t);
        }
        let ff = s.ray_query_state_i1(cb_body, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
        let k_fe = s.m.i32(0xfe);
        let ff = s.m.select(cb_body, ff, k_fe, k_ff);
        (cb_body, [t, uv[0], uv[1], ff, sent])
    };
    let (mask4, align) = (s.m.i8(15), s.m.i32(4));
    let undef = s.m.undef(i32t);
    let at32 = s.m.i32(32);
    let store = |s: &mut Shader, b: usize, at: V, w: [V; 4]| {
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, at, undef, w[0], w[1], w[2], w[3], mask4, align],
        );
    };
    store(
        &mut s,
        cb_end,
        at32,
        [so_far[1], so_far[2], so_far[3], so_far[4]],
    );
    let old_t = s.m.cast(cb_end, Cast::Bitcast, so_far[0], f32t);
    let nearer = s.m.cmp(cb_end, pred::OLT, cand_t, old_t);
    s.m.terminate(cb_end, Term::CondBr(nearer, commit, latch));
    s.ray_query_commit_non_opaque(commit, rq);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));

    // The live-outs, joined at `merge` with the initial values of the lanes that did
    // not trace.
    let (rq_end, vals) = if guarded {
        let miss = [Some(tmax_i), None, Some(zero), Some(zero), Some(k_ff), None];
        rq_emit::committed_live_outs(&mut s, rq, done, &KINDS, &miss, &[])
    } else {
        let vals = rq_emit::committed_live_outs_unguarded(&mut s, rq, done, &KINDS, &[]);
        (done, vals)
    };
    s.m.terminate(rq_end, Term::Br(merge));
    let inits = [tmax_i, zero, zero, zero, k_ff, zero];
    let merged: Vec<V> = vals
        .iter()
        .zip(inits)
        .map(|(&v, init)| {
            let phi = s.m.phi(merge, i32t);
            s.m.set_phi(phi, vec![(v, rq_end), (init, entry)]);
            phi
        })
        .collect();
    let traced = s.m.phi(merge, i1t);
    let (yes, no) = (s.m.bool(true), s.m.bool(false));
    s.m.set_phi(traced, vec![(yes, rq_end), (no, entry)]);

    // A committed attribute read after the loop.
    let attrs = |s: &mut Shader, b: usize| {
        let inst = s.ray_query_state_i32(b, rq, rq_op::COMMITTED_INSTANCE_ID);
        let row = s.ray_query_state_matrix_f32(b, rq, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
        let row = s.m.cast(b, Cast::Bitcast, row, i32t);
        vec![inst, row]
    };
    let (end, words) = if guarded {
        let (hit, join, miss_from) = rq_emit::committed_branch(&mut s, merge, rq, Some(traced));
        let words = attrs(&mut s, hit);
        (
            join,
            rq_emit::committed_join(&mut s, join, hit, &miss_from, words),
        )
    } else {
        (merge, attrs(&mut s, merge))
    };
    let (at0, at16) = (s.m.i32(0), s.m.i32(16));
    store(
        &mut s,
        end,
        at0,
        [merged[0], merged[1], merged[2], merged[3]],
    );
    store(
        &mut s,
        end,
        at16,
        [merged[4], merged[5], words[0], words[1]],
    );
    s.m.terminate(end, Term::Ret);
    s
}

/// [`miss_guard_shader`] cleaned up as the lowering's are, written as SPIR-V by the vk
/// backend's emitter.
fn miss_guard_spirv(guarded: bool) -> Vec<u32> {
    use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    let mut s = miss_guard_shader(guarded);
    s.clean_up();
    let layout = SpirvLayout {
        root_views: vec![
            (u32::from(SLOT_TLAS_BASE), SpirvRootViewKind::Srv),
            (0, SpirvRootViewKind::Uav),
        ],
        ..Default::default()
    };
    crate::emit_spirv::emit_shader(&mut s, &layout).expect("SPIR-V")
}

/// The committed hit getters of a SPIR-V module (`(opcode, label of its block)`) that a
/// path from their function's entry reaches without taking the hit edge of a branch on
/// `OpRayQueryGetIntersectionTypeKHR(committed) == 1` (or the miss edge of `!= 1`, or
/// either through `OpLogicalNot`), and how many committed getters there are in all. The
/// type getter itself (`CommittedStatus`) is defined whenever the query is initialized.
fn unguarded_committed_getters(words: &[u32]) -> (Vec<(u16, u32)>, usize) {
    use crate::emit_spirv::writer::spv;
    use std::collections::{HashMap, HashSet};
    const OP_I_NOT_EQUAL: u16 = 171;
    const OP_RETURN_VALUE: u16 = 254;
    let getters = [
        spv::OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
    ];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] as u16);
        assert!(
            count > 0 && at + count <= words.len(),
            "word {at}: a word count"
        );
        insts.push((op, &words[at..at + count]));
        at += count;
    }
    let constants: HashMap<u32, u32> = insts
        .iter()
        .filter(|(op, w)| *op == spv::OP_CONSTANT && w.len() == 4)
        .map(|(_, w)| (w[2], w[3]))
        .collect();
    let is_one = |id: u32| constants.get(&id) == Some(&1);
    let status: HashSet<u32> = insts
        .iter()
        .filter(|(op, w)| *op == spv::OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR && is_one(w[4]))
        .map(|(_, w)| w[2])
        .collect();
    // Conditions true exactly on a committed triangle (`hit`) and exactly off one (`miss`).
    let (mut hit, mut miss) = (HashSet::new(), HashSet::new());
    for (op, w) in &insts {
        let compares = |w: &[u32]| {
            (status.contains(&w[3]) && is_one(w[4])) || (status.contains(&w[4]) && is_one(w[3]))
        };
        match *op {
            spv::OP_I_EQUAL if compares(w) => {
                hit.insert(w[2]);
            }
            OP_I_NOT_EQUAL if compares(w) => {
                miss.insert(w[2]);
            }
            spv::OP_LOGICAL_NOT if hit.contains(&w[3]) => {
                miss.insert(w[2]);
            }
            spv::OP_LOGICAL_NOT if miss.contains(&w[3]) => {
                hit.insert(w[2]);
            }
            _ => {}
        }
    }
    // Per function: blocks, their edges less the hit edges, and the committed getters.
    let (mut bad, mut all) = (Vec::new(), 0);
    let mut entry: Option<u32> = None;
    let mut block = 0;
    let mut edges: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut found: Vec<(u16, u32)> = Vec::new();
    for (op, w) in &insts {
        match *op {
            spv::OP_LABEL => {
                block = w[1];
                entry.get_or_insert(block);
                edges.entry(block).or_default();
            }
            spv::OP_BRANCH => edges.entry(block).or_default().push(w[1]),
            spv::OP_BRANCH_CONDITIONAL => {
                let e = edges.entry(block).or_default();
                if !hit.contains(&w[1]) {
                    e.push(w[2]);
                }
                if !miss.contains(&w[1]) {
                    e.push(w[3]);
                }
            }
            spv::OP_SWITCH => {
                let e = edges.entry(block).or_default();
                e.push(w[2]);
                e.extend(w[3..].chunks(2).filter_map(|c| c.get(1).copied()));
            }
            op if getters.contains(&op) && is_one(w[4]) => {
                all += 1;
                found.push((op, block));
            }
            spv::OP_RETURN | OP_RETURN_VALUE | spv::OP_UNREACHABLE | spv::OP_KILL => {}
            spv::OP_FUNCTION_END => {
                let mut seen = HashSet::new();
                let mut work: Vec<u32> = entry.take().into_iter().collect();
                while let Some(b) = work.pop() {
                    if seen.insert(b) {
                        work.extend(edges.get(&b).into_iter().flatten().copied());
                    }
                }
                bad.extend(found.drain(..).filter(|(_, b)| seen.contains(b)));
                edges.clear();
            }
            _ => {}
        }
    }
    (bad, all)
}

/// With the guard, no committed `T`, barycentric, front face or attribute getter runs
/// unless `CommittedStatus` is a committed triangle, in the callback, after the loop and
/// in the attribute read; and the module passes the SPIR-V structure checks. Without
/// it (the program as before) the same reads are reachable on a miss: what the check
/// is for.
#[test]
fn committed_getters_run_only_behind_a_committed_status_branch() {
    use crate::emit_spirv::writer::spv;
    let guarded = miss_guard_spirv(true);
    crate::emit_spirv::tests::validate_spirv_structure(&guarded)
        .expect("the guarded module is structurally valid SPIR-V");
    let (bad, all) = unguarded_committed_getters(&guarded);
    assert!(
        bad.is_empty(),
        "committed getters reachable on a miss: {bad:?}"
    );
    // T, u, v, front face in the callback and after the loop; instance id and the
    // object-to-world element after it: none folded away.
    assert_eq!(all, 10, "every committed read is still there");

    let unguarded = miss_guard_spirv(false);
    crate::emit_spirv::tests::validate_spirv_structure(&unguarded).expect("valid SPIR-V");
    let (bad, all) = unguarded_committed_getters(&unguarded);
    assert_eq!(all, 10);
    let ops: std::collections::BTreeSet<u16> = bad.iter().map(|&(op, _)| op).collect();
    for op in [
        spv::OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        // (DXIL's `CommittedInstanceID` is SPIR-V's `InstanceCustomIndex`)
        spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
    ] {
        assert!(
            ops.contains(&op),
            "unguarded, opcode {op} runs on a miss: {bad:?}"
        );
    }
}

/// The guarded program passes `dxil.dll` (the D3D12 host's form of the same lowering).
#[test]
fn the_guarded_ray_query_program_validates() {
    let mut s = miss_guard_shader(true);
    s.clean_up();
    let mut dxil = s.finish();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v
            .validate(&mut dxil)
            .expect("dxil.dll accepts the guarded RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
}

/// The incoming values of phi `v`.
fn phi_incoming(s: &Shader, v: V) -> Vec<(V, usize)> {
    let V::Inst(i) = v else {
        panic!("{v:?} is not an instruction")
    };
    match &s.m.insts[i as usize].op {
        Op::Phi(incoming) => incoming.clone(),
        _ => panic!("{v:?} is not a phi"),
    }
}

/// On a miss each live-out is what the software loop leaves: the ray's `TMax` for `T`,
/// the loop's initial value for the barycentrics and front face; the sentinel is 0 and
/// a dead value 0, with no join. The getters are in the block the status branch takes on
/// a hit, and `done_blk` keeps none of them.
#[test]
fn a_miss_gives_the_software_loop_s_values() {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let rq = s.allocate_ray_query(entry, 0);
    let done = s.m.new_block();
    s.m.terminate(entry, Term::Br(done));
    let tmax_i = s.m.i32(100.0f32.to_bits());
    let (u0, v0, ff0) = (s.m.i32(7), s.m.i32(9), s.m.i32(0xff));
    let miss = [Some(tmax_i), None, Some(u0), Some(v0), Some(ff0), None];
    let (join, vals) = rq_emit::committed_live_outs(&mut s, rq, done, &KINDS, &miss, &[]);
    assert_ne!(join, done);
    let Some(Term::CondBr(_, hit_blk, to_join)) = s.m.blocks[done].term else {
        panic!("done_blk branches on the status")
    };
    assert_eq!(to_join, join, "a miss goes straight to the join");
    for (k, want) in [(0, tmax_i), (2, u0), (3, v0), (4, ff0)] {
        let incoming = phi_incoming(&s, vals[k]);
        assert_eq!(incoming.len(), 2, "{:?}", KINDS[k]);
        assert!(
            incoming.contains(&(want, done)),
            "{:?}: {incoming:?}",
            KINDS[k]
        );
        assert!(
            incoming.iter().any(|&(_, b)| b == hit_blk),
            "{:?}",
            KINDS[k]
        );
    }
    assert_eq!(vals[5], s.m.i32(0), "dead: 0");
    let V::Inst(sent) = vals[1] else { panic!() };
    assert!(
        matches!(s.m.insts[sent as usize].op, Op::Select(..)),
        "the sentinel selects on the status, no getter"
    );
    // `done_blk` reads the status alone; the four getters are in `hit_blk`.
    let calls = |s: &Shader, b: usize| {
        s.m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(s.m.insts[i as usize].op, Op::Call(..)))
            .count()
    };
    assert_eq!(calls(&s, done), 1, "CommittedStatus");
    assert_eq!(calls(&s, hit_blk), 4, "T, u, v, front face");
}

/// A query that reads nothing committed (only dead values) is emitted as without the
/// guard, byte for byte: no status read, no branch.
#[test]
fn a_query_reading_nothing_committed_is_unchanged_by_the_guard() {
    let kinds = [LiveOutKind::DeadZero, LiveOutKind::IterOverflowZero];
    let build = |guarded: bool| {
        let mut s = ray_query_shader_prefix();
        let (entry, done) = (s.entry, s.m.new_block());
        let rq = s.allocate_ray_query(entry, 0);
        s.m.terminate(entry, Term::Br(done));
        let end = if guarded {
            rq_emit::committed_live_outs(&mut s, rq, done, &kinds, &[None, None], &[]).0
        } else {
            rq_emit::committed_live_outs_unguarded(&mut s, rq, done, &kinds, &[]);
            done
        };
        s.m.terminate(end, Term::Ret);
        s.finish()
    };
    assert_eq!(build(true), build(false));
}

/// A compute program's start, for the tests that build their own.
fn ray_query_shader_prefix() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    s
}

/// `VICTORY_SHADER_RQ_MISS_GUARD=0`: the live-outs are read as before Wave 25A, byte for
/// byte (the code below is `emit_ray_query`'s step 6 as it was, on a `Shader`); with the
/// guard the program differs.
#[test]
fn without_the_guard_the_live_outs_are_the_old_code_byte_for_byte() {
    /// `emit_ray_query`'s step 6 before Wave 25A (`self.as_int` being a bitcast in
    /// `self.cur`, which was `done_blk`).
    fn old(s: &mut Shader, rq: V, done_blk: usize, kinds: &[LiveOutKind], zero: V) -> Vec<V> {
        let as_int = |s: &mut Shader, f: V| {
            let i32t = s.t.i32;
            s.m.cast(done_blk, Cast::Bitcast, f, i32t)
        };
        let mut cached_t: Option<V> = None;
        let mut cached_sent: Option<V> = None;
        let mut cached_u: Option<V> = None;
        let mut cached_v: Option<V> = None;
        let mut cached_ff: Option<V> = None;
        let mut rq_live_vals = Vec::with_capacity(kinds.len());
        for &kind in kinds {
            let v = match kind {
                LiveOutKind::CommittedRayT => *cached_t.get_or_insert_with(|| {
                    let f = s.ray_query_state_f32(done_blk, rq, rq_op::COMMITTED_RAY_T);
                    as_int(s, f)
                }),
                LiveOutKind::CommittedHitSentinel => *cached_sent.get_or_insert_with(|| {
                    let st_i = s.ray_query_state_i32(done_blk, rq, rq_op::COMMITTED_STATUS);
                    let k1 = s.m.i32(1);
                    let hit = s.m.cmp(done_blk, pred::EQ, st_i, k1);
                    let k8 = s.m.i32(8);
                    s.m.select(done_blk, hit, k8, zero)
                }),
                LiveOutKind::CommittedBaryU => *cached_u.get_or_insert_with(|| {
                    let f = s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        0,
                    );
                    as_int(s, f)
                }),
                LiveOutKind::CommittedBaryV => *cached_v.get_or_insert_with(|| {
                    let f = s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        1,
                    );
                    as_int(s, f)
                }),
                LiveOutKind::CommittedFrontFace => *cached_ff.get_or_insert_with(|| {
                    let ff =
                        s.ray_query_state_i1(done_blk, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
                    let k_fe = s.m.i32(0xfe);
                    let k_ff = s.m.i32(0xff);
                    s.m.select(done_blk, ff, k_fe, k_ff)
                }),
                LiveOutKind::IterOverflowZero | LiveOutKind::DeadZero => zero,
                LiveOutKind::Accumulator(_) => unreachable!("none here"),
            };
            rq_live_vals.push(v);
        }
        rq_live_vals
    }
    // Every kind, some twice (each getter is read once).
    let kinds = [KINDS.as_slice(), &KINDS[..3]].concat();
    let build = |how: u8| {
        let mut s = ray_query_shader_prefix();
        let entry = s.entry;
        let uav = s.root_uav_handle(0);
        let rq = s.allocate_ray_query(entry, 0);
        let zero = s.m.i32(0);
        let done = s.m.new_block();
        s.m.terminate(entry, Term::Br(done));
        let (end, vals) = match how {
            0 => (done, old(&mut s, rq, done, &kinds, zero)),
            1 => (
                done,
                rq_emit::committed_live_outs_unguarded(&mut s, rq, done, &kinds, &[]),
            ),
            _ => {
                let tmax_i = s.m.i32(100.0f32.to_bits());
                let miss: Vec<Option<V>> = kinds
                    .iter()
                    .map(|k| match k {
                        LiveOutKind::CommittedRayT => Some(tmax_i),
                        LiveOutKind::CommittedBaryU
                        | LiveOutKind::CommittedBaryV
                        | LiveOutKind::CommittedFrontFace => Some(zero),
                        _ => None,
                    })
                    .collect();
                rq_emit::committed_live_outs(&mut s, rq, done, &kinds, &miss, &[])
            }
        };
        let (void, i32t) = (s.t.void, s.t.i32);
        let (mask, align, undef) = (s.m.i8(15), s.m.i32(4), s.m.undef(i32t));
        for (n, w) in vals.chunks(4).enumerate() {
            let at = s.m.i32(16 * n as u32);
            let mut args = vec![uav, at, undef];
            args.extend((0..4).map(|k| w.get(k).copied().unwrap_or(zero)));
            args.extend([mask, align]);
            s.op(end, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        s.m.terminate(end, Term::Ret);
        s.finish()
    };
    let (old, unguarded, guarded) = (build(0), build(1), build(2));
    assert_eq!(unguarded, old, "the switch off: the old code's module");
    assert_ne!(guarded, old, "the switch on: the guarded module");
}

/// The guard keys the translation apart when the loops are lifted (so a cache made
/// before serves none of the unguarded programs), and `=0` keys as before plus the
/// switch's own entry; with hardware ray tracing off or unlifted nothing changes.
#[test]
fn the_translation_key_names_the_miss_guard_when_lifting() {
    let key = |hw: bool, lift: bool, guard: bool| {
        let _g = HwRt::on(hw);
        let old_lift = super::TEST_HW_RT_LIFT.replace(Some(lift));
        let old_guard = super::TEST_RQ_MISS_GUARD.replace(Some(guard));
        let s = super::translation_settings();
        super::TEST_HW_RT_LIFT.set(old_lift);
        super::TEST_RQ_MISS_GUARD.set(old_guard);
        s
    };
    let off = key(false, true, false);
    assert_eq!(
        key(false, true, true),
        off,
        "no hardware ray tracing: unchanged"
    );
    assert_eq!(key(true, true, false), with_hw_rt(&off, " hw-rt=1"));
    assert_eq!(
        key(true, true, true),
        with_hw_rt(&off, " hw-rt=1 rq-miss-guard=1")
    );
    assert_eq!(
        key(true, false, true),
        with_hw_rt(&off, " hw-rt=1 hw-rt-lift=0")
    );
    // On by default.
    assert!(super::rq_miss_guard() || std::env::var_os("VICTORY_SHADER_RQ_MISS_GUARD").is_some());
}

// ---- VICTORY_HWRT_MIN_T: a running minimum of hit distances below the committed hit -----
//
// `accumulator_is_min_t` marks a callback accumulator that keeps the nearest candidate `t`
// (`v_min_f32`, or `t` taken under `t < acc`); with the switch, after the loop such a
// live-out is kept only where it is below the committed `T` and is its initial value
// otherwise (local 03cdd3b1c, Darner 33ceb0a). With Wave 25A's guard the committed `T` it
// compares with is read only on a committed triangle and is the ray's `TMax` on a miss.

/// GFX10 words of `insts` and `s_endpgm`, as bytes, built to a program.
fn min_t_program(insts: &[u32]) -> ir::Program {
    let words: Vec<u32> = insts.iter().copied().chain([0xBF81_0000]).collect();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&bytes, false, 8).expect("ir::build")
}

/// VOP2 `op vdst, v<src0>, v<src1>`.
const fn vop2(op: u32, vdst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | vdst << 17 | src1 << 9 | (256 + src0)
}

/// VOPC `op vcc, v<src0>, v<src1>`.
const fn vopc(op: u32, src0: u32, src1: u32) -> u32 {
    0x7C00_0000 | op << 17 | src1 << 9 | (256 + src0)
}

/// `v_mov_b32 v<vdst>, v<src0>`.
const fn vmov(vdst: u32, src0: u32) -> u32 {
    0x7E00_0200 | vdst << 17 | (256 + src0)
}

const V_CNDMASK_B32: u32 = 0x01;
const V_ADD_F32: u32 = 0x03;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
const V_CMP_LT_F32: u32 = 0x01;
const V_CMP_GT_F32: u32 = 0x04;

/// Whether the accumulator in `v1` (its value on entry the old one) becomes, in `v3` after
/// `insts`, a running minimum of the candidate `t` in `v2`; and the instructions' names.
fn is_min_t(insts: &[u32]) -> (bool, Vec<&'static str>) {
    let p = min_t_program(insts);
    let all: Vec<&ir::Inst> = p.blocks.iter().flat_map(|b| &b.insts).collect();
    let names = all.iter().map(|i| i.name()).collect();
    let first_read = |r| all.iter().find_map(|i| i.read(r)).expect("read");
    let (hp, t) = (first_read(ir::Reg::V(1)), first_read(ir::Reg::V(2)));
    let next = all
        .iter()
        .rev()
        .find_map(|i| i.write(ir::Reg::V(3)))
        .expect("v3 written");
    (
        lower::rayquery::test_accumulator_is_min_t(&p, hp, next, t),
        names,
    )
}

/// `acc = v_min_f32(acc, t)` (either order, through a `v_mov_b32`) and `acc = t` under
/// `t < acc` (`v_cmp_lt_f32 t, acc` or `v_cmp_gt_f32 acc, t`) are running minima.
#[test]
fn a_min_of_the_candidate_t_or_a_nearer_t_is_a_running_minimum() {
    let (yes, names) = is_min_t(&[vop2(V_MIN_F32, 3, 1, 2)]);
    assert_eq!(names[0], "v_min_f32");
    assert!(yes, "v_min_f32 acc, t");
    assert!(is_min_t(&[vop2(V_MIN_F32, 3, 2, 1)]).0, "v_min_f32 t, acc");
    let (yes, names) = is_min_t(&[vmov(4, 2), vop2(V_MIN_F32, 3, 1, 4)]);
    assert_eq!(names[0], "v_mov_b32");
    assert!(yes, "through a copy of t");

    let (yes, names) = is_min_t(&[vopc(V_CMP_LT_F32, 2, 1), vop2(V_CNDMASK_B32, 3, 1, 2)]);
    assert_eq!(names[..2], ["v_cmp_lt_f32", "v_cndmask_b32"]);
    assert!(yes, "t under t < acc");
    let (yes, names) = is_min_t(&[vopc(V_CMP_GT_F32, 1, 2), vop2(V_CNDMASK_B32, 3, 1, 2)]);
    assert_eq!(names[0], "v_cmp_gt_f32");
    assert!(yes, "t under acc > t");
    assert!(
        is_min_t(&[
            vmov(4, 2),
            vopc(V_CMP_LT_F32, 4, 1),
            vop2(V_CNDMASK_B32, 3, 1, 4),
        ])
        .0,
        "a copy of t under copy < acc"
    );
}

/// A maximum, a sum, `t` under `t > acc`, under no compare, or a value without `t` is not.
#[test]
fn a_max_a_sum_or_a_farther_t_is_not_a_running_minimum() {
    let (no, names) = is_min_t(&[vop2(V_MAX_F32, 3, 1, 2)]);
    assert_eq!(names[0], "v_max_f32");
    assert!(!no, "v_max_f32");
    let (no, names) = is_min_t(&[vop2(V_ADD_F32, 3, 1, 2)]);
    assert_eq!(names[0], "v_add_f32");
    assert!(!no, "v_add_f32");
    assert!(
        !is_min_t(&[vopc(V_CMP_GT_F32, 2, 1), vop2(V_CNDMASK_B32, 3, 1, 2),]).0,
        "t under t > acc"
    );
    assert!(
        !is_min_t(&[vopc(V_CMP_LT_F32, 1, 2), vop2(V_CNDMASK_B32, 3, 1, 2),]).0,
        "t under acc < t"
    );
    // (t read, into v5, but never in v3)
    assert!(!is_min_t(&[vmov(5, 2), vop2(V_MIN_F32, 3, 1, 1)]).0, "no t");
    assert!(
        !is_min_t(&[vop2(V_CNDMASK_B32, 3, 1, 2)]).0,
        "t under no compare"
    );
}

/// What [`min_t_shader`] leaves to look at.
struct MinT {
    s: Shader,
    done: usize,
    end: usize,
    acc_phi: V,
    acc_init: V,
    tmax_i: V,
    /// The accumulator's live-out and the committed `T` live-out.
    vals: [V; 2],
}

/// A compute program as `emit_ray_query` makes one for a query whose non-opaque callback
/// keeps the nearest candidate `t` in accumulator 0 (`acc = t < acc ? t : acc`) and
/// commits every candidate; after the loop the accumulator and the committed `T` are stored
/// to `u0`. `guarded`: as with `VICTORY_SHADER_RQ_MISS_GUARD` on; `clamp`: as with
/// `VICTORY_HWRT_MIN_T=1` (the accumulator marked `Accumulator::min_t`).
fn min_t_shader(guarded: bool, clamp: bool) -> MinT {
    let mut s = ray_query_shader_prefix();
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let zero = s.m.i32(0);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let origin = [f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0)];
    let dir = [f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0)];
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    let tmax_i = s.m.i32(100.0f32.to_bits());
    let acc_init = s.m.i32(1.0e30f32.to_bits());
    let [trace, head, check, cb, latch, done] = std::array::from_fn(|_| s.m.new_block());
    s.m.terminate(entry, Term::Br(trace));
    s.ray_query_trace_inline(trace, rq, tlas, zero, mask, origin, tmin, dir, tmax);
    s.m.terminate(trace, Term::Br(head));
    let acc_phi = s.m.phi(head, i32t);
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, check, done));
    let kind = s.ray_query_state_i32(check, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(check, pred::EQ, kind, zero);
    s.m.terminate(check, Term::CondBr(triangle, cb, latch));
    let cand_t = s.ray_query_state_f32(cb, rq, rq_op::CANDIDATE_TRIANGLE_RAY_T);
    let acc_f = s.m.cast(cb, Cast::Bitcast, acc_phi, f32t);
    let nearer = s.m.cmp(cb, pred::OLT, cand_t, acc_f);
    let cand_i = s.m.cast(cb, Cast::Bitcast, cand_t, i32t);
    let next = s.m.select(cb, nearer, cand_i, acc_phi);
    s.ray_query_commit_non_opaque(cb, rq);
    s.m.terminate(cb, Term::Br(latch));
    let latch_phi = s.m.phi(latch, i32t);
    s.m.set_phi(latch_phi, vec![(acc_phi, check), (next, cb)]);
    s.m.set_phi(acc_phi, vec![(acc_init, trace), (latch_phi, latch)]);
    s.m.terminate(latch, Term::Br(head));

    let kinds = [LiveOutKind::Accumulator(0), LiveOutKind::CommittedRayT];
    let (end, mut vals, t) = if guarded {
        rq_emit::committed_live_outs_with_t(
            &mut s,
            rq,
            done,
            &kinds,
            &[None, Some(tmax_i)],
            &[acc_phi],
            clamp.then_some(tmax_i),
        )
    } else {
        let vals = rq_emit::committed_live_outs_unguarded(&mut s, rq, done, &kinds, &[acc_phi]);
        let t = clamp.then(|| {
            // (as `emit_ray_query` reads it with the guard off)
            let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
            s.m.cast(done, Cast::Bitcast, t, i32t)
        });
        (done, vals, t)
    };
    if let Some(t) = t {
        rq_emit::clamp_min_t(
            &mut s,
            end,
            t,
            &kinds,
            &mut vals,
            &[acc_phi],
            &[acc_init],
            &[true],
        );
    }
    let (mask4, align, undef, at0) = (s.m.i8(15), s.m.i32(4), s.m.undef(i32t), s.m.i32(0));
    s.op(
        end,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, at0, undef, vals[0], vals[1], zero, zero, mask4, align],
    );
    s.m.terminate(end, Term::Ret);
    MinT {
        s,
        done,
        end,
        acc_phi,
        acc_init,
        tmax_i,
        vals: [vals[0], vals[1]],
    }
}

/// The op of instruction `v`.
fn op_of(s: &Shader, v: V) -> Op {
    let V::Inst(i) = v else {
        panic!("{v:?} is not an instruction")
    };
    s.m.insts[i as usize].op.clone()
}

/// With the guard, the clamped accumulator is `acc < T ? acc : init` in the join, where
/// `T` is the join of `CommittedRayT` (read in the block only a committed triangle reaches)
/// and the ray's `TMax` (a miss): the same join as the committed `T` live-out, one getter.
#[test]
fn the_min_t_clamp_compares_with_the_guarded_committed_t() {
    let m = min_t_shader(true, true);
    let s = &m.s;
    let Some(Term::CondBr(_, hit_blk, to_join)) = s.m.blocks[m.done].term else {
        panic!("done_blk branches on the status")
    };
    assert_eq!(to_join, m.end, "a miss goes straight to the join");
    let Op::Select(c, keep, other) = op_of(s, m.vals[0]) else {
        panic!("the accumulator's live-out selects")
    };
    assert_eq!(
        (keep, other),
        (m.acc_phi, m.acc_init),
        "acc, else its initial value"
    );
    let V::Inst(sel) = m.vals[0] else { panic!() };
    assert!(s.m.blocks[m.end].body.contains(&sel), "in the join");
    let Op::Cmp(p, a, b) = op_of(s, c) else {
        panic!("a compare")
    };
    assert_eq!(
        p,
        pred::OLT,
        "ordered less than: a NaN keeps the initial value"
    );
    assert!(matches!(op_of(s, a), Op::Cast(Cast::Bitcast, x) if x == m.acc_phi));
    let Op::Cast(Cast::Bitcast, t) = op_of(s, b) else {
        panic!("the committed T as a float")
    };
    assert_eq!(t, m.vals[1], "the committed T live-out's own join");
    let incoming = phi_incoming(s, t);
    assert_eq!(incoming.len(), 2);
    assert!(
        incoming.contains(&(m.tmax_i, m.done)),
        "TMax on a miss: {incoming:?}"
    );
    let (hit_t, _) = *incoming
        .iter()
        .find(|&&(_, b)| b == hit_blk)
        .expect("CommittedRayT on a hit");
    let Op::Cast(Cast::Bitcast, getter) = op_of(s, hit_t) else {
        panic!("the getter's bits")
    };
    assert!(matches!(op_of(s, getter), Op::Call(..)), "CommittedRayT");
    let V::Inst(g) = getter else { panic!() };
    assert!(s.m.blocks[hit_blk].body.contains(&g), "read only on a hit");

    // The accumulator alone (no committed T live-out) still reads it only on a hit.
    let mut s = ray_query_shader_prefix();
    let entry = s.entry;
    let rq = s.allocate_ray_query(entry, 0);
    let done = s.m.new_block();
    s.m.terminate(entry, Term::Br(done));
    let tmax_i = s.m.i32(100.0f32.to_bits());
    let acc = s.m.i32(5);
    let kinds = [LiveOutKind::Accumulator(0)];
    let (join, vals, t) = rq_emit::committed_live_outs_with_t(
        &mut s,
        rq,
        done,
        &kinds,
        &[None],
        &[acc],
        Some(tmax_i),
    );
    assert_ne!(join, done, "a status branch for the committed T alone");
    assert_eq!(vals, [acc], "the accumulator itself is not changed here");
    let t = t.expect("the committed T");
    assert!(phi_incoming(&s, t).contains(&(tmax_i, done)));
}

/// The clamped program's committed getters all sit behind the status branch (no
/// `SPV_KHR_ray_query` read with nothing committed) and the module is structurally valid
/// SPIR-V and passes `dxil.dll`; with the guard off the clamp's `CommittedRayT` read runs on
/// a miss, as the live-outs' own did before Wave 25A.
#[test]
fn the_min_t_clamp_reads_no_committed_t_on_a_miss() {
    use crate::emit_spirv::writer::spv;
    use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    let spirv = |guarded: bool| {
        let mut s = min_t_shader(guarded, true).s;
        s.clean_up();
        let layout = SpirvLayout {
            root_views: vec![
                (u32::from(SLOT_TLAS_BASE), SpirvRootViewKind::Srv),
                (0, SpirvRootViewKind::Uav),
            ],
            ..Default::default()
        };
        crate::emit_spirv::emit_shader(&mut s, &layout).expect("SPIR-V")
    };
    let guarded = spirv(true);
    crate::emit_spirv::tests::validate_spirv_structure(&guarded)
        .expect("the clamped module is structurally valid SPIR-V");
    let (bad, all) = unguarded_committed_getters(&guarded);
    assert!(
        bad.is_empty(),
        "committed getters reachable on a miss: {bad:?}"
    );
    assert_eq!(all, 1, "one CommittedRayT for the live-out and the clamp");

    let unguarded = spirv(false);
    crate::emit_spirv::tests::validate_spirv_structure(&unguarded).expect("valid SPIR-V");
    let (bad, _) = unguarded_committed_getters(&unguarded);
    assert!(
        bad.iter()
            .any(|&(op, _)| op == spv::OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
        "unguarded, CommittedRayT runs on a miss: {bad:?}"
    );

    let mut s = min_t_shader(true, true).s;
    s.clean_up();
    let mut dxil = s.finish();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v
            .validate(&mut dxil)
            .expect("dxil.dll accepts the clamped RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
}

/// Without the switch (no committed `T` asked for) the guarded live-outs are
/// `committed_live_outs`'s, byte for byte; with it the program differs.
#[test]
fn without_the_min_t_switch_the_guarded_program_is_unchanged() {
    let build = |how: u8| {
        let mut s = ray_query_shader_prefix();
        let entry = s.entry;
        let uav = s.root_uav_handle(0);
        let rq = s.allocate_ray_query(entry, 0);
        let done = s.m.new_block();
        s.m.terminate(entry, Term::Br(done));
        let tmax_i = s.m.i32(100.0f32.to_bits());
        let acc = s.m.i32(5);
        let kinds = [LiveOutKind::Accumulator(0), LiveOutKind::CommittedRayT];
        let miss = [None, Some(tmax_i)];
        let (end, vals) = match how {
            0 => rq_emit::committed_live_outs(&mut s, rq, done, &kinds, &miss, &[acc]),
            1 => {
                let (end, vals, t) = rq_emit::committed_live_outs_with_t(
                    &mut s,
                    rq,
                    done,
                    &kinds,
                    &miss,
                    &[acc],
                    None,
                );
                assert!(t.is_none());
                (end, vals)
            }
            _ => {
                let (end, mut vals, t) = rq_emit::committed_live_outs_with_t(
                    &mut s,
                    rq,
                    done,
                    &kinds,
                    &miss,
                    &[acc],
                    Some(tmax_i),
                );
                let init = s.m.i32(7);
                let t = t.expect("asked for");
                rq_emit::clamp_min_t(&mut s, end, t, &kinds, &mut vals, &[acc], &[init], &[true]);
                (end, vals)
            }
        };
        let (void, i32t) = (s.t.void, s.t.i32);
        let (mask, align, undef, at, zero) = (
            s.m.i8(15),
            s.m.i32(4),
            s.m.undef(i32t),
            s.m.i32(0),
            s.m.i32(0),
        );
        let args = [uav, at, undef, vals[0], vals[1], zero, zero, mask, align];
        s.op(end, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        s.m.terminate(end, Term::Ret);
        s.finish()
    };
    let (old, off, on) = (build(0), build(1), build(2));
    assert_eq!(off, old, "the switch off: the guarded module as before");
    assert_ne!(on, old, "the switch on: the clamp");
}

/// The switch keys the translation apart only when on with lifted loops (` hw-rt-min-t=1`);
/// off (unset or `=0`) the key is the one before, so a warm cache keeps its programs.
#[test]
fn the_translation_key_names_min_t_only_when_on_and_lifting() {
    let key = |hw: bool, lift: bool, min_t: bool| {
        let _g = HwRt::on(hw);
        let old_lift = super::TEST_HW_RT_LIFT.replace(Some(lift));
        let old_guard = super::TEST_RQ_MISS_GUARD.replace(Some(true));
        let old_min_t = super::TEST_HW_RT_MIN_T.replace(Some(min_t));
        let s = super::translation_settings();
        super::TEST_HW_RT_LIFT.set(old_lift);
        super::TEST_RQ_MISS_GUARD.set(old_guard);
        super::TEST_HW_RT_MIN_T.set(old_min_t);
        s
    };
    let off = key(false, true, false);
    assert_eq!(
        key(false, true, true),
        off,
        "no hardware ray tracing: unchanged"
    );
    assert_eq!(
        key(true, true, false),
        with_hw_rt(&off, " hw-rt=1 rq-miss-guard=1"),
        "off: the key as before"
    );
    assert_eq!(
        key(true, true, true),
        with_hw_rt(&off, " hw-rt=1 rq-miss-guard=1 hw-rt-min-t=1")
    );
    assert_eq!(
        key(true, false, true),
        with_hw_rt(&off, " hw-rt=1 hw-rt-lift=0"),
        "unlifted: nothing to clamp"
    );
    // Off by default; `=0` is off.
    if std::env::var_os("VICTORY_HWRT_MIN_T").is_none_or(|v| v == "0") {
        assert!(!super::hw_rt_min_t());
    }
}
