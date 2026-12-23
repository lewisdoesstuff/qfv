//! Title memory by address (`emit/lower/memory.rs`) in the direct SPIR-V emitter: the copies'
//! views lie in a run of heap slots that starts at the null slot, so their indices keep the
//! clamp the lowering gave them (the run's last slot) and never get the one to the null slot
//! every other view index has. With that one too, each read by address gave 0 and each store
//! was dropped.

use super::super::tests::validate_spirv_structure;
use super::super::{SpirvLayout, SpirvRootViewKind, capture_for_test};
use super::bindless_tests::{NULL, Switches, umins_to};
use crate::emit::shader::VIEW_LIMITS_HERE;
use crate::emit::{SLOT_FAULTS, SLOT_MEMORY};
use crate::native::{ComputeIo, NativeProgram, RootParam, StageIo};
use crate::{Container, HwStage, RootType, emit, io, ir, resource, structure};

/// The last slot of the run of copy views: `NULL_VIEW_SLOT + mempath::RUN - 1`.
const LAST: u32 = NULL + 4095;

/// Reads the title dword at the 40-bit address in `s[0:1]`, adds 1, stores it 4 bytes on, and
/// adds 1 atomically 8 bytes on.
fn program() -> NativeProgram {
    let words: [u32; 11] = [
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E06_0201, // v_mov_b32 v3, s1
        0xDC30_8000,
        0x017D_0002, // global_load_dword v1, v[2:3], off
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xDC70_8004,
        0x007D_0102, // global_store_dword v[2:3], v1, off offset:4
        0xDCC8_8008,
        0x007D_0102, // global_atomic_add v[2:3], v1, off offset:8
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The SPIR-V of [`program`] before and after the SSA passes, on a host whose null slot is
/// [`NULL`] and whose run of memory views ends at `last` (0: it says nothing of one).
fn emitted(last: u32) -> [Vec<u32>; 2] {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            VIEW_LIMITS_HERE.set(None);
        }
    }
    VIEW_LIMITS_HERE.set(Some((NULL, last)));
    let _reset = Reset;
    let native = program();
    let lower = || {
        let bytes = crate::dxbc::build(&[]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        emit::emit(&c, &native, &p, &st, &io, &res).unwrap()
    };
    let host = lower();
    assert!(host.root_srvs.contains(&SLOT_MEMORY));
    assert!(host.root_uavs.contains(&SLOT_FAULTS));
    let views = |of: &[u8], kind| of.iter().map(move |&r| (u32::from(r), kind)).collect();
    let mut root_views: Vec<_> = views(&host.root_srvs, SpirvRootViewKind::Srv);
    root_views.extend::<Vec<_>>(views(&host.root_uavs, SpirvRootViewKind::Uav));
    let layout = SpirvLayout {
        root_views,
        user_data_words: 8,
        view_heap_limit: NULL,
        ..SpirvLayout::default()
    };
    let words = || capture_for_test(&layout, lower).1.map(|(words, _)| words);
    let both = [crate::ssa::before_passes(words), words()].map(Result::unwrap);
    for w in &both {
        validate_spirv_structure(w).unwrap_or_else(|e| panic!("invalid SPIR-V: {e}"));
    }
    both
}

/// Each instruction of the SSA form says which console instruction it was made for.
#[test]
fn what_the_program_does_is_told_by_console_instruction() {
    use crate::ssa::op::Op;
    emitted(LAST);
    let m = crate::ssa::LAST.take().expect("the passes ran");
    // (the load at byte 8, the sum at 20, the store at 24, the atomic at 32)
    let made_for = |op: Op| -> Vec<u32> {
        let of = m.placed().filter(|&v| m.op(v) == op);
        let mut at: Vec<u32> = of.filter_map(|v| m.inst(v).origin.offset()).collect();
        at.dedup();
        at
    };
    assert_eq!(made_for(Op::AtomicIAdd), [32]);
    assert!(made_for(Op::Load).contains(&8));
    assert!(made_for(Op::Store).contains(&24));
    let listing = crate::ssa::print::program(&m);
    assert!(listing.contains(" @0x14"), "{listing}");
}

#[test]
fn memory_views_keep_their_run_past_the_null_slot() {
    for words in emitted(LAST) {
        assert!(umins_to(&words, LAST) > 0, "the lowering's clamp");
        assert_eq!(umins_to(&words, NULL), 0, "a clamp to the null slot");
    }
}

/// So with the view table switch, whose own rule sends an index below the table to the null slot.
#[test]
fn memory_views_keep_their_run_with_bindless_views_on() {
    let _s = Switches::set(true, false);
    for words in emitted(LAST) {
        assert!(umins_to(&words, LAST) > 0);
        assert_eq!(umins_to(&words, NULL), 0);
    }
}

/// A host that says nothing of a run past its heap: the view limit, as for any view.
#[test]
fn without_a_run_memory_views_are_clamped_to_the_null_slot() {
    for words in emitted(0) {
        assert!(umins_to(&words, NULL) > 0);
    }
}
