//! `VICTORY_VK_BINDLESS_VIEWS` / `VICTORY_VK_BINDLESS_VERIFY` in the direct SPIR-V emitter: a
//! compute program reading a raw buffer it picks from the view heap at the index the lowering
//! gives (`emit/lower/bindless.rs`), emitted with the switches off, on and verifying. With the
//! switch on, `create_handle_from_heap` keeps view table descriptors (at or past
//! `VT_DESC_BASE`) below `VT_DESC_END` and clamps every other index to the null slot as before.

use super::super::tests::validate_spirv_structure;
use super::super::writer::spv;
use super::super::{SpirvLayout, SpirvRootViewKind, emit_shader};
use crate::emit::SLOT_RECORD_VERIFY;
use crate::emit::bindless::{TEST_VERIFY, TEST_VIEWS, emit_index};
use crate::emit::bitcode::{Attr, Bin, Term};
use crate::emit::shader::{SLOT_RECORDS, SLOT_STRIDES, Shader, VT_DESC_BASE, VT_DESC_END};

/// The vk host's null slot (`victory_vk::desc::NULL_VIEW_SLOT`).
pub(super) const NULL: u32 = 1_245_184;

const OP_CONSTANT: u32 = 43;
const OP_EXT_INST: u32 = 12;
const OP_ATOMIC_I_ADD: u32 = 234;

/// The switches in this thread while it lives.
pub(super) struct Switches;

impl Switches {
    pub(super) fn set(views: bool, verify: bool) -> Self {
        TEST_VIEWS.with(|c| c.set(views));
        TEST_VERIFY.with(|c| c.set(verify));
        Switches
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        TEST_VIEWS.with(|c| c.set(false));
        TEST_VERIFY.with(|c| c.set(false));
    }
}

/// The instructions of a module: (opcode, operands after the opcode word).
fn insts(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (op, len) = (words[at] & 0xFFFF, (words[at] >> 16) as usize);
        assert!(len > 0 && at + len <= words.len(), "framing at word {at}");
        out.push((op, &words[at + 1..at + len]));
        at += len;
    }
    out
}

fn count(words: &[u32], opcode: u32) -> usize {
    insts(words).iter().filter(|(op, _)| *op == opcode).count()
}

/// Whether a 32-bit `OpConstant` of value `v` is declared.
fn has_constant(words: &[u32], v: u32) -> bool {
    insts(words)
        .iter()
        .any(|(op, a)| *op == OP_CONSTANT && a.len() == 3 && a[2] == v)
}

/// GLSL.std.450 `UMin`s whose second operand is the constant `limit`.
pub(super) fn umins_to(words: &[u32], limit: u32) -> usize {
    let all = insts(words);
    let ids: Vec<u32> = all
        .iter()
        .filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3 && a[2] == limit)
        .map(|(_, a)| a[1])
        .collect();
    all.iter()
        .filter(|(op, a)| {
            *op == OP_EXT_INST && a.len() == 6 && a[3] == spv::GLSL_U_MIN && ids.contains(&a[5])
        })
        .count()
}

/// One lane per title slot (`threadId` x): reads dword 0 of the raw buffer at the view index
/// the switches give it and stores it to root UAV 1.
fn program(views: bool, verify: bool, limit: u32) -> Vec<u32> {
    let _s = Switches::set(views, verify);
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (i32t, f32t, void, res) = (s.t.i32, s.t.f32, s.t.void, s.t.res_ret);
    let zero = s.m.i32(0);
    let slot = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let index = if views {
        emit_index(&mut s, e, slot, verify, NULL)
    } else {
        slot
    };
    let h = s.heap_handle(e, index, false, true, (11, 0));
    let two = s.m.i32(2);
    let byte = s.m.bin(e, Bin::Shl, slot, two);
    let (undef_i, undef_f) = (s.m.undef(i32t), s.m.undef(f32t));
    let (mask, align) = (s.m.i8(1), s.m.i32(4));
    let load = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[h, byte, undef_i, mask, align],
    );
    let x = s.m.extract(e, load, 0);
    let dst = s.root_uav_handle(1);
    s.op(
        e,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, byte, undef_i, x, undef_f, undef_f, undef_f, mask, align,
        ],
    );
    s.m.terminate(e, Term::Ret);
    let mut root_views: Vec<(u32, SpirvRootViewKind)> = s
        .root_srvs
        .iter()
        .map(|&(r, _)| (u32::from(r), SpirvRootViewKind::Srv))
        .collect();
    root_views.extend(
        s.root_uavs
            .iter()
            .map(|&(r, _)| (u32::from(r), SpirvRootViewKind::Uav)),
    );
    let layout = SpirvLayout {
        root_views,
        view_heap_limit: limit,
        ..SpirvLayout::default()
    };
    let words = crate::ssa::before_passes(|| emit_shader(&mut s, &layout))
        .unwrap_or_else(|e| panic!("emit_shader: {e}"));
    validate_spirv_structure(&words).unwrap_or_else(|e| panic!("invalid SPIR-V: {e}"));
    words
}

#[test]
fn off_clamps_view_indices_to_the_null_slot_as_before() {
    let words = program(false, false, NULL);
    assert_eq!(umins_to(&words, NULL), 1);
    assert!(!has_constant(&words, VT_DESC_BASE));
    assert!(!has_constant(&words, VT_DESC_END - 1));
    assert_eq!(count(&words, u32::from(spv::OP_U_GREATER_THAN_EQUAL)), 0);
    // VERIFY alone is nothing.
    assert_eq!(program(false, true, NULL), words);
}

#[test]
fn on_keeps_view_table_descriptors_and_nulls_the_rest() {
    let words = program(true, false, NULL);
    // The handle's clamp: past VT_DESC_BASE to the table's end, else to the null slot.
    assert!(has_constant(&words, VT_DESC_BASE));
    assert_eq!(umins_to(&words, VT_DESC_END - 1), 1);
    assert!(count(&words, u32::from(spv::OP_U_GREATER_THAN_EQUAL)) >= 1);
    // The lowering's own clamp of the slot (to the null slot) and the handle's.
    assert_eq!(umins_to(&words, NULL), 2);
    assert!(count(&words, u32::from(spv::OP_SELECT)) >= 3);
    assert_eq!(count(&words, OP_ATOMIC_I_ADD), 0);
    // No null slot given (a host that sets none): the table's end alone.
    let words = program(true, false, 0);
    assert_eq!(umins_to(&words, VT_DESC_END - 1), 1);
}

#[test]
fn verify_counts_and_keeps_the_slot_path() {
    let words = program(true, true, NULL);
    // The picture's index is the slot, clamped as before: no view table descriptor.
    assert!(!has_constant(&words, VT_DESC_BASE));
    assert!(!has_constant(&words, VT_DESC_END - 1));
    assert_eq!(umins_to(&words, NULL), 1);
    assert_eq!(count(&words, OP_ATOMIC_I_ADD), 1);
    assert_ne!(words, program(false, false, NULL));
    assert_ne!(words, program(true, false, NULL));
}

#[test]
fn the_records_and_counters_are_root_views() {
    let _s = Switches::set(true, true);
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let e = s.entry;
    let zero = s.m.i32(0);
    let i32t = s.t.i32;
    let slot = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let _ = emit_index(&mut s, e, slot, true, NULL);
    let srvs: Vec<u8> = s.root_srvs.iter().map(|r| r.0).collect();
    let uavs: Vec<u8> = s.root_uavs.iter().map(|r| r.0).collect();
    assert_eq!(srvs, [SLOT_RECORDS, SLOT_STRIDES]);
    assert_eq!(uavs, [SLOT_RECORD_VERIFY]);
}
