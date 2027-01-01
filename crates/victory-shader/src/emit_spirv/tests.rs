//! Unit & structural SPIR-V validation tests for `emit_spirv`.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::{
    HEAP_SET, ROOT_VIEW_SET, SAMPLER_HEAP_SET, SpirvLayout, SpirvRootViewKind, emit_shader,
};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, Ty, V, pred};
use crate::emit::container::SigElement;
use crate::emit::shader::Shader;

mod corpus;
mod ray_query;
mod validator;

pub(crate) use validator::validate_spirv_structure;
use validator::{
    Inst, assert_invalid, decode, entry_point, module, name_words, op_words, reg, string_of,
};

use reg::*;

// ---- Emitter helpers ----

const KIND_ARBITRARY: u8 = 0;
const KIND_VERTEX_ID: u8 = 1;
const KIND_INSTANCE_ID: u8 = 2;
const KIND_POSITION: u8 = 3;
const KIND_TARGET: u8 = 16;
const COMP_I32: u8 = 4;
const COMP_F32: u8 = 9;

const F32_ZERO: u32 = 0x0000_0000;
const F32_QUARTER: u32 = 0x3E80_0000;
const F32_HALF: u32 = 0x3F00_0000;
const F32_ONE: u32 = 0x3F80_0000;

fn sig(name: &str, index: u32, kind: u8, comp: u8, cols: u8, usage: u8) -> SigElement {
    SigElement {
        name: name.to_string(),
        index,
        kind,
        comp,
        interp: 0,
        row: Some(index),
        col: 0,
        cols,
        usage,
        half: false,
    }
}

/// `loadInput` of `sig_id` at `col`, as `ret` (f32 or i32), vertex undefined.
fn load_input(s: &mut Shader, block: usize, ret: Ty, sig_id: u32, col: u8) -> V {
    let sig = s.m.i32(sig_id);
    let row = s.m.i32(0);
    let c = s.m.i8(col);
    let vertex = s.m.undef(s.t.i32);
    let suffix = if ret == s.t.i32 { "i32" } else { "f32" };
    let name = format!("loadInput.{suffix}");
    s.op(block, &name, Attr::ReadNone, ret, 4, &[sig, row, c, vertex])
}

/// `storeOutput` of `value` to `sig_id` at `col`.
fn store_output(s: &mut Shader, block: usize, sig_id: u32, col: u8, value: V) {
    let void = s.t.void;
    let sig = s.m.i32(sig_id);
    let row = s.m.i32(0);
    let c = s.m.i8(col);
    s.op(
        block,
        "storeOutput.f32",
        Attr::NoUnwind,
        void,
        5,
        &[sig, row, c, value],
    );
}

/// Emits `s` and checks the result is structurally valid SPIR-V.
pub(crate) fn compile(s: &mut Shader, layout: &SpirvLayout) -> Vec<u32> {
    let words = crate::ssa::before_passes(|| emit_shader(s, layout))
        .unwrap_or_else(|e| panic!("emit_shader failed: {e}"));
    validate_spirv_structure(&words).unwrap_or_else(|e| panic!("invalid SPIR-V: {e}"));
    words
}

fn insts_of(words: &[u32]) -> Vec<Inst<'_>> {
    decode(words).unwrap_or_default()
}

pub(crate) fn count_op(words: &[u32], opcode: u16) -> usize {
    insts_of(words).iter().filter(|i| i.op == opcode).count()
}

pub(crate) fn entry_model(words: &[u32]) -> Option<u32> {
    insts_of(words)
        .iter()
        .find(|i| i.op == OP_ENTRY_POINT)
        .and_then(|i| i.words.get(1).copied())
}

fn exec_mode_literals(words: &[u32], mode: u32) -> Option<Vec<u32>> {
    insts_of(words)
        .iter()
        .find(|i| i.op == OP_EXECUTION_MODE && i.words.get(2) == Some(&mode))
        .map(|i| i.words[3..].to_vec())
}

fn has_const_bits(words: &[u32], bits: u32) -> bool {
    insts_of(words)
        .iter()
        .any(|i| i.op == OP_CONSTANT && i.words.len() == 4 && i.words[3] == bits)
}

fn has_capability(words: &[u32], cap: u32) -> bool {
    insts_of(words)
        .iter()
        .any(|i| i.op == OP_CAPABILITY && i.words.get(1) == Some(&cap))
}

fn has_decoration(words: &[u32], dec: u32, value: u32) -> bool {
    insts_of(words).iter().any(|i| {
        i.op == OP_DECORATE && i.words.get(2) == Some(&dec) && i.words.get(3) == Some(&value)
    })
}

// ---- Emitter tests ----

#[test]
fn spirv_writer_header_smoke() {
    use super::writer::{SpirvWriter, spv};
    let mut w = SpirvWriter::new(spv::EXEC_GL_COMPUTE);
    w.exec_mode(spv::MODE_LOCAL_SIZE, &[64, 1, 1]);
    let lbl = w.alloc_id();
    w.label(lbl);
    w.emit_void(spv::OP_RETURN, &[]);
    let words = w.finish();
    assert_eq!(words[0], spv::MAGIC);
    assert_eq!(words[1], spv::VERSION_1_6);
    assert!(words.len() > 10);
    validate_spirv_structure(&words).unwrap();
}

#[test]
fn emit_pixel_constant_color() {
    let mut s = Shader::new(true);
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    let entry = s.entry;
    for (col, bits) in [F32_ONE, F32_HALF, F32_QUARTER, F32_ONE]
        .into_iter()
        .enumerate()
    {
        let value = s.m.f32(bits);
        store_output(&mut s, entry, 0, col as u8, value);
    }
    s.m.terminate(entry, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert_eq!(entry_model(&words), Some(EXEC_FRAGMENT));
    for bits in [F32_ONE, F32_HALF, F32_QUARTER] {
        assert!(
            has_const_bits(&words, bits),
            "constant 0x{bits:08x} missing"
        );
    }
    assert!(
        count_op(&words, OP_STORE) >= 1,
        "no OpStore to the colour output"
    );
}

/// `out[tid] = in[tid] + bitcast<f32>(user_data[0])`, with `in` the root SRV
/// at register 0 and `out` the root UAV at register 1. `bounded` picks the
/// set-2 bounded SSBOs; otherwise both root views are 64-bit addresses in
/// push constants.
fn compute_add_buffer(bounded: bool) -> Vec<u32> {
    compute_add_buffer_with(if bounded { 0b11 } else { 0 }, 0)
}

/// [`compute_add_buffer`] with the layout's `bounded` and (Wave 30) `bda_rooms` bits.
fn compute_add_buffer_with(bounded: u32, bda_rooms: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.user_data = 4;
    let e = s.entry;
    let (i32t, f32t, void, res, cbuf) = (s.t.i32, s.t.f32, s.t.void, s.t.res_ret, s.t.cbuf_ret);

    let zero = s.m.i32(0);
    let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let two = s.m.i32(2);
    let byte = s.m.bin(e, Bin::Shl, tid, two);

    // user data dword 0, read through the user-data CBV, reinterpreted as f32
    let ud = s.user_data_handle();
    let row = s.m.i32(0);
    let cb = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[ud, row],
    );
    let word0 = s.m.extract(e, cb, 0);
    let addend = s.m.cast(e, Cast::Bitcast, word0, f32t);

    let src = s.root_srv_handle(0);
    let dst = s.root_uav_handle(1);
    let undef_i = s.m.undef(i32t);
    let undef_f = s.m.undef(f32t);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let load = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, byte, undef_i, mask, align],
    );
    let x = s.m.extract(e, load, 0);
    let sum = s.m.bin(e, Bin::Add, x, addend);
    s.op(
        e,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, byte, undef_i, sum, undef_f, undef_f, undef_f, mask, align,
        ],
    );
    s.m.terminate(e, Term::Ret);

    let layout = SpirvLayout {
        user_data_words: 4,
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        push_base: 0,
        static_samplers: Vec::new(),
        bounded,
        bda_rooms,
        ..Default::default()
    };
    compile(&mut s, &layout)
}

/// Wave 30: `old = atomicAdd(uav0[tid], 1)` (32-bit, or 64-bit with `wide`, element
/// `tid`), then `uav1[tid] = old` (its low word) and `uav1[64 + tid] = srv2[tid]`; the
/// three root views are room-checked (`bda_rooms`) or bounded.
fn atomic_rooms_program(wide: bool, bda_rooms: u32, bounded: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.user_data = 1;
    let e = s.entry;
    let (i32t, void, res) = (s.t.i32, s.t.void, s.t.res_ret);
    let zero = s.m.i32(0);
    let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let two = s.m.i32(2);
    let byte4 = s.m.bin(e, Bin::Shl, tid, two);
    let counters = s.root_uav_handle(0);
    let out = s.root_uav_handle(1);
    let src = s.root_srv_handle(2);
    let undef = s.m.undef(i32t);
    let add = s.m.i32(0);
    let old32 = if wide {
        let i64t = s.m.int(64);
        let three = s.m.i32(3);
        let byte8 = s.m.bin(e, Bin::Shl, tid, three);
        let one = s.m.int_const(i64t, 1);
        let old = s.op(
            e,
            "atomicBinOp.i64",
            Attr::NoUnwind,
            i64t,
            78,
            &[counters, add, byte8, undef, undef, one],
        );
        s.m.cast(e, Cast::Trunc, old, i32t)
    } else {
        let one = s.m.i32(1);
        s.op(
            e,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32t,
            78,
            &[counters, add, byte4, undef, undef, one],
        )
    };
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    s.op(
        e,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[out, byte4, undef, old32, undef, undef, undef, mask, align],
    );
    let load = s.op(
        e,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res,
        139,
        &[src, byte4, undef, mask, align],
    );
    let x = s.m.extract(e, load, 0);
    let c256 = s.m.i32(256);
    let byte_hi = s.m.bin(e, Bin::Add, byte4, c256);
    s.op(
        e,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[out, byte_hi, undef, x, undef, undef, undef, mask, align],
    );
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        user_data_words: 1,
        root_views: vec![
            (0, SpirvRootViewKind::Uav),
            (1, SpirvRootViewKind::Uav),
            (2, SpirvRootViewKind::Srv),
        ],
        bounded,
        bda_rooms,
        ..Default::default()
    };
    compile(&mut s, &layout)
}

/// Wave 30 (`VICTORY_VK_W30_BDA_ROOTS`): room-checked root views are reached through their
/// push-block addresses; every access compares its word against the room word and selects
/// the sink past it (loads then select 0), with no set-2 descriptor; the push block grows
/// by a room word a view and the sink. Without the bits the program is exactly as before.
#[test]
fn w30_room_checked_root_views_select_the_sink_past_the_room() {
    let plain = compute_add_buffer_with(0, 0);
    assert_eq!(
        plain,
        compute_add_buffer(false),
        "no bits: the program of before"
    );
    let words = compute_add_buffer_with(0, 0b11);
    assert_eq!(entry_model(&words), Some(EXEC_GL_COMPUTE));
    assert!(
        !has_decoration(&words, DEC_DESCRIPTOR_SET, ROOT_VIEW_SET),
        "no set 2"
    );
    assert!(count_op(&words, OP_CONVERT_U_TO_PTR) >= 2, "addresses");
    // One load and one store, each checked: a compare and an address select each, and the
    // load's value select.
    assert!(
        count_op(&words, OP_U_LESS_THAN) >= 2,
        "a room compare an access"
    );
    assert!(
        count_op(&words, OP_SELECT) >= 3,
        "address selects and the zero select"
    );
    assert_ne!(words, plain);
    spirv_val(&words);
    // Bits on CBVs or on bounded views are ignored: bounded wins.
    let bounded = compute_add_buffer_with(0b11, 0b11);
    assert_eq!(bounded, compute_add_buffer(true));
    // The push block: 2 addresses, 4 user words, 2 rooms, the sink.
    let layout = SpirvLayout {
        user_data_words: 4,
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        bda_rooms: 0b11,
        ..Default::default()
    };
    assert_eq!(layout.room_at(0), Some(16 + 16));
    assert_eq!(layout.room_at(1), Some(16 + 16 + 4));
    assert_eq!(layout.sink_at(), Some(16 + 16 + 8));
    let cbv = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Cbv)],
        bda_rooms: 1,
        ..Default::default()
    };
    assert_eq!(
        (cbv.room_views(), cbv.room_at(0), cbv.sink_at()),
        (0, None, None)
    );
}

/// Wave 30: 32- and 64-bit atomics, stores and loads on room-checked views are valid SPIR-V
/// (`spirv-val`): an atomic past the room works on the sink and gives 0.
#[test]
fn w30_room_checked_atomics_loads_and_stores_validate() {
    for wide in [false, true] {
        let words = atomic_rooms_program(wide, 0b111, 0);
        assert!(
            !has_decoration(&words, DEC_DESCRIPTOR_SET, ROOT_VIEW_SET),
            "wide {wide}"
        );
        assert!(count_op(&words, OP_ATOMIC_I_ADD) >= 1, "wide {wide}");
        // atomic, two stores, one load: four compares.
        assert!(count_op(&words, OP_U_LESS_THAN) >= 4, "wide {wide}");
        spirv_val(&words);
        // Mixed: the counters bounded, the rest room-checked.
        let mixed = atomic_rooms_program(wide, 0b110, 0b001);
        assert!(
            has_decoration(&mixed, DEC_DESCRIPTOR_SET, ROOT_VIEW_SET),
            "wide {wide}"
        );
        spirv_val(&mixed);
    }
}

/// Wave 30 on the card: loads past the room (or from a null view) read 0, stores and
/// atomics past it land in the sink, and nothing past a room is touched (the guard words
/// after each view's data stay). Run through gpu-test.sh (`VICTORY_GPU_LOCK=1`).
#[test]
fn vk_gpu_w30_room_checked_root_views_stay_inside_their_rooms() {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::{Kit, ROOM_GUARD, ROOM_PAD, RoomView};

    let Some(kit) = Kit::for_test() else {
        eprintln!("no Vulkan device (set VICTORY_GPU_LOCK=1); skipped");
        return;
    };
    let f = |x: f32| x.to_bits();
    // out[tid] = in[tid] + 7.0 over 64 threads.
    let add = kit
        .compute_spirv(
            &compute_add_buffer_with(0, 0b11),
            &RootLayout {
                user_data_words: 4,
                root_views: vec![(0, RootViewKind::Srv), (1, RootViewKind::Uav)],
                bda_rooms: 0b11,
                ..Default::default()
            },
        )
        .expect("the room-checked program");
    let src: Vec<u32> = (0..64).map(|i| f(i as f32)).collect();
    let run = |src: Option<Vec<u32>>, src_room: u32, dst_room: u32, dst_null: bool| {
        let views = [
            RoomView {
                data: src,
                room_words: src_room,
            },
            RoomView {
                data: (!dst_null).then(|| vec![0u32; 64]),
                room_words: dst_room,
            },
        ];
        kit.dispatch_rooms(&add, &views, &[f(7.0), 0, 0, 0], [1, 1, 1])
            .expect("the dispatch")
    };
    let guard = vec![ROOM_GUARD; ROOM_PAD];
    // Whole rooms: every thread reads and writes its own word.
    let (v, sink) = run(Some(src.clone()), 64, 64, false);
    let want: Vec<u32> = (0..64).map(|i| f(i as f32 + 7.0)).collect();
    assert_eq!(v[1][..64], want[..]);
    assert_eq!(v[1][64..], guard[..], "nothing past the view");
    assert_eq!(v[0][64..], guard[..]);
    assert_eq!(sink, guard, "the sink untouched");
    // A source room of 4 words: threads 4.. read 0. A destination room of 8: threads 8..
    // write the sink, not the view.
    let (v, sink) = run(Some(src.clone()), 4, 8, false);
    for i in 0..64usize {
        let x = if i < 4 { i as f32 } else { 0.0 };
        let want = if i < 8 { f(x + 7.0) } else { 0 };
        assert_eq!(v[1][i], want, "thread {i}");
    }
    assert_eq!(v[1][64..], guard[..]);
    assert_ne!(sink[0], ROOM_GUARD, "stores past the room land in the sink");
    assert_eq!(sink[1..], guard[1..], "at the sink's first word only");
    // A null source (address 0, room 0) and a null destination: no fault.
    let (v, _) = run(None, 0, 64, false);
    assert!(
        v[1][..64].iter().all(|&w| w == f(7.0)),
        "a null view reads 0"
    );
    let (v, sink) = run(Some(src.clone()), 64, 0, true);
    assert!(v[1].is_empty());
    assert!(
        (0..64).any(|i| sink[0] == f(i as f32 + 7.0)),
        "the sink took the null view's stores: {:#x}",
        sink[0]
    );

    // Atomics: 32- and 64-bit, with the counters' room cut to half.
    for wide in [false, true] {
        let prog = kit
            .compute_spirv(
                &atomic_rooms_program(wide, 0b111, 0),
                &RootLayout {
                    user_data_words: 1,
                    root_views: vec![
                        (0, RootViewKind::Uav),
                        (1, RootViewKind::Uav),
                        (2, RootViewKind::Srv),
                    ],
                    bda_rooms: 0b111,
                    ..Default::default()
                },
            )
            .expect("the atomic program");
        let per: usize = if wide { 2 } else { 1 };
        // 32 elements of room (64 or 128 words of data): threads 32.. use the sink.
        let counters: Vec<u32> = (0..64 * per)
            .map(|i| (i / per * 10) as u32 * u32::from(i % per == 0))
            .collect();
        let views = [
            RoomView {
                data: Some(counters.clone()),
                room_words: (32 * per) as u32,
            },
            RoomView {
                data: Some(vec![0; 128]),
                room_words: 128,
            },
            RoomView {
                data: Some((100..164).collect()),
                room_words: 16,
            },
        ];
        let (v, sink) = kit
            .dispatch_rooms(&prog, &views, &[0], [1, 1, 1])
            .expect("the atomic dispatch");
        for i in 0..64usize {
            let before = (i * 10) as u32;
            if i < 32 {
                assert_eq!(v[0][i * per], before + 1, "wide {wide}: element {i} added");
                assert_eq!(
                    v[1][i], before,
                    "wide {wide}: element {i} returned its old value"
                );
            } else {
                assert_eq!(
                    v[0][i * per],
                    counters[i * per],
                    "wide {wide}: element {i} untouched"
                );
                assert_eq!(v[1][i], 0, "wide {wide}: an atomic past the room gives 0");
            }
            let want = if i < 16 { 100 + i as u32 } else { 0 };
            assert_eq!(v[1][64 + i], want, "wide {wide}: load {i}");
        }
        assert_eq!(v[0][64 * per..], guard[..], "wide {wide}");
        assert_eq!(v[1][128..], guard[..], "wide {wide}");
        assert_ne!(
            sink[0], ROOM_GUARD,
            "wide {wide}: the atomics past the room hit the sink"
        );
    }
    kit.vvl_check().expect("Vulkan validation error");
}

#[test]
fn emit_compute_add_buffer_bda() {
    let words = compute_add_buffer(false);
    assert_eq!(entry_model(&words), Some(EXEC_GL_COMPUTE));
    assert_eq!(
        exec_mode_literals(&words, MODE_LOCAL_SIZE),
        Some(vec![64, 1, 1])
    );
    assert!(
        count_op(&words, OP_F_ADD) >= 1,
        "Bin::Add on f32 should be OpFAdd"
    );
    assert!(
        count_op(&words, OP_CONVERT_U_TO_PTR) >= 1,
        "unbounded root views should be reached through PhysicalStorageBuffer addresses"
    );
}

#[test]
fn emit_compute_add_buffer_bounded() {
    let words = compute_add_buffer(true);
    assert_eq!(entry_model(&words), Some(EXEC_GL_COMPUTE));
    assert_eq!(
        exec_mode_literals(&words, MODE_LOCAL_SIZE),
        Some(vec![64, 1, 1])
    );
    assert!(
        count_op(&words, OP_F_ADD) >= 1,
        "Bin::Add on f32 should be OpFAdd"
    );
    assert!(
        has_decoration(&words, DEC_DESCRIPTOR_SET, ROOT_VIEW_SET),
        "bounded root views should be set-2 descriptors"
    );
    assert_eq!(
        count_op(&words, OP_CONVERT_U_TO_PTR),
        0,
        "bounded root views are SSBOs, not addresses"
    );
}

#[test]
fn emit_vertex_passthrough() {
    let mut s = Shader::new(false);
    s.inputs
        .push(sig("POSITION", 0, KIND_ARBITRARY, COMP_F32, 4, 0b1111));
    s.inputs
        .push(sig("SV_VertexID", 1, KIND_VERTEX_ID, COMP_I32, 1, 0b1));
    s.outputs
        .push(sig("SV_Position", 0, KIND_POSITION, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let (f32t, i32t) = (s.t.f32, s.t.i32);

    let mut p = Vec::new();
    for col in 0..4u8 {
        p.push(load_input(&mut s, e, f32t, 0, col));
    }
    let vid = load_input(&mut s, e, i32t, 1, 0);
    let vid_f = s.m.cast(e, Cast::SiToFp, vid, f32t);
    let w = s.m.bin(e, Bin::Add, p[3], vid_f);
    for col in 0..3u8 {
        store_output(&mut s, e, 0, col, p[col as usize]);
    }
    store_output(&mut s, e, 0, 3, w);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert_eq!(entry_model(&words), Some(EXEC_VERTEX));
    assert!(
        has_decoration(&words, DEC_BUILTIN, BI_POSITION),
        "SV_Position is BuiltIn Position"
    );
    assert!(
        has_decoration(&words, DEC_BUILTIN, BI_VERTEX_INDEX)
            || has_decoration(&words, DEC_BUILTIN, BI_VERTEX_ID),
        "SV_VertexID needs a vertex-index BuiltIn"
    );
    assert!(
        count_op(&words, OP_CONVERT_S_TO_F) >= 1,
        "SV_VertexID is converted to float"
    );
}

#[test]
fn emit_control_flow_phi() {
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("TEXCOORD", 0, KIND_ARBITRARY, COMP_F32, 2, 0b11));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let f32t = s.t.f32;
    let x = load_input(&mut s, e, f32t, 0, 0);
    let y = load_input(&mut s, e, f32t, 0, 1);

    let then_b = s.m.new_block();
    let else_b = s.m.new_block();
    let join = s.m.new_block();

    let cond = s.m.cmp(e, pred::OGT, x, y);
    s.m.terminate(e, Term::CondBr(cond, then_b, else_b));

    let t_val = s.m.bin(then_b, Bin::Add, x, y);
    s.m.terminate(then_b, Term::Br(join));

    let f_val = s.m.bin(else_b, Bin::Sub, x, y);
    s.m.terminate(else_b, Term::Br(join));

    let phi = s.m.phi(join, f32t);
    s.m.set_phi(phi, vec![(t_val, then_b), (f_val, else_b)]);
    let picked = s.m.select(join, cond, phi, x);
    store_output(&mut s, join, 0, 0, phi);
    store_output(&mut s, join, 0, 1, picked);
    store_output(&mut s, join, 0, 2, x);
    let one = s.m.f32(F32_ONE);
    store_output(&mut s, join, 0, 3, one);
    s.m.terminate(join, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert_eq!(entry_model(&words), Some(EXEC_FRAGMENT));
    assert!(count_op(&words, OP_PHI) >= 1);
    assert_eq!(count_op(&words, OP_BRANCH_CONDITIONAL), 1);
    assert!(
        count_op(&words, OP_F_ORD_GREATER_THAN) >= 1,
        "OGT compare should be OpFOrdGreaterThan"
    );
    assert!(count_op(&words, OP_SELECT) >= 1);
}

#[test]
fn emit_subgroup_wave_ops() {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    s.wave_size = Some(32);
    let e = s.entry;
    let (i32t, void) = (s.t.i32, s.t.void);

    let lane = s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
    let limit = s.m.i32(16);
    let low_lanes = s.m.cmp(e, pred::IULT, lane, limit);
    let ballot_ty =
        s.m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
    let ballot = s.op(
        e,
        "waveActiveBallot",
        Attr::NoUnwind,
        ballot_ty,
        116,
        &[low_lanes],
    );
    let first = s.op(
        e,
        "waveReadLaneFirst.i32",
        Attr::NoUnwind,
        i32t,
        118,
        &[lane],
    );
    // DXIL barrier mode 9 = SyncThreadGroup (1) | GroupSharedMemoryFence (8).
    let mode = s.m.i32(9);
    s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[mode]);

    let count = s.m.extract(e, ballot, 0);
    let sum = s.m.bin(e, Bin::Add, first, count);
    let uav = s.root_uav_handle(0);
    let byte = {
        let two = s.m.i32(2);
        s.m.bin(e, Bin::Shl, lane, two)
    };
    let undef_i = s.m.undef(i32t);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    s.op(
        e,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[
            uav, byte, undef_i, sum, undef_i, undef_i, undef_i, mask, align,
        ],
    );
    s.m.terminate(e, Term::Ret);

    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Uav)],
        ..SpirvLayout::default()
    };
    let words = compile(&mut s, &layout);
    assert_eq!(entry_model(&words), Some(EXEC_GL_COMPUTE));
    assert!(has_capability(&words, CAP_GROUP_NON_UNIFORM));
    assert!(has_capability(&words, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert_eq!(
        exec_mode_literals(&words, MODE_SUBGROUP_SIZE),
        None,
        "Vulkan sets subgroup size at pipeline creation, not via Kernel-only ExecutionMode 35"
    );
    assert!(count_op(&words, OP_GROUP_NON_UNIFORM_BALLOT) >= 1);
    assert!(count_op(&words, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 1);
    assert!(count_op(&words, OP_CONTROL_BARRIER) >= 1);
}

#[test]
fn emit_texture_sample() {
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("TEXCOORD", 0, KIND_ARBITRARY, COMP_F32, 2, 0b11));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    s.samplers = 1;
    let e = s.entry;
    let (f32t, i32t, res) = (s.t.f32, s.t.i32, s.t.res_ret);

    let u = load_input(&mut s, e, f32t, 0, 0);
    let v = load_input(&mut s, e, f32t, 0, 1);

    // Texture2D (resource kind 2) from the descriptor heap, index 0.
    let index = s.m.i32(0);
    let tex = s.heap_handle(e, index, false, false, (2, 0));
    // Immediate sampler 0 as a static sampler.
    let smp = s.sampler_handle(e, 0);

    let z = s.m.f32(F32_ZERO);
    let w = s.m.f32(F32_ZERO);
    let undef_i = s.m.undef(i32t);
    let clamp = s.m.f32(F32_ZERO);
    let args = [tex, smp, u, v, z, w, undef_i, undef_i, undef_i, clamp];
    let sample = s.op(e, "sample.f32", Attr::ReadOnly, res, 60, &args);
    for col in 0..4u8 {
        let ch = s.m.extract(e, sample, u32::from(col));
        store_output(&mut s, e, 0, col, ch);
    }
    s.m.terminate(e, Term::Ret);

    let layout = SpirvLayout {
        static_samplers: vec![(0, 0)],
        ..SpirvLayout::default()
    };
    let words = compile(&mut s, &layout);
    assert_eq!(entry_model(&words), Some(EXEC_FRAGMENT));
    assert!(count_op(&words, OP_SAMPLED_IMAGE) >= 1);
    assert!(count_op(&words, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 1);
    assert!(
        has_decoration(&words, DEC_DESCRIPTOR_SET, HEAP_SET),
        "texture heap is set 0"
    );
    assert!(
        has_decoration(&words, DEC_DESCRIPTOR_SET, SAMPLER_HEAP_SET),
        "static sampler is in set 1"
    );
}

#[test]
fn vk_gpu_direct_spirv_runs_on_nvidia() {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::Kit;

    let Some(kit) = Kit::for_test() else {
        eprintln!("no Vulkan device (set VICTORY_GPU_LOCK=1); skipped");
        return;
    };
    let words = compute_add_buffer(false);
    let vk_root = RootLayout {
        user_data_words: 4,
        root_views: vec![(0, RootViewKind::Srv), (0, RootViewKind::Uav)],
        push_base: 0,
        static_samplers: Vec::new(),
        bounded: 0,
        bda_rooms: 0,
    };
    let prog = kit
        .compute_spirv(&words, &vk_root)
        .expect("NVIDIA vkCreateComputePipelines failed on direct SPIR-V");
    let src = vec![10u32, 20, 30, 40];
    let dst = vec![0u32; 64];
    let _out = kit
        .dispatch(&prog, &[], &[src, dst], &[7, 0, 0, 0], [1, 1, 1])
        .expect("NVIDIA dispatch failed on direct SPIR-V");
    kit.vvl_check().expect("Vulkan validation error");
}

/// `dxil-spirv` option 19: the clip position is `Invariant`, so a depth
/// prepass and the main pass agree. `SV_InstanceID` excludes the base
/// instance (`InstanceIndex - BaseInstance`), as D3D12's does.
#[test]
fn emit_vertex_invariant_position_and_instance_id_base() {
    let mut s = Shader::new(false);
    s.inputs
        .push(sig("POSITION", 0, KIND_ARBITRARY, COMP_F32, 4, 0b1111));
    s.inputs
        .push(sig("SV_InstanceID", 1, KIND_INSTANCE_ID, COMP_I32, 1, 0b1));
    s.outputs
        .push(sig("SV_Position", 0, KIND_POSITION, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let (f32t, i32t) = (s.t.f32, s.t.i32);
    let mut p = Vec::new();
    for col in 0..4u8 {
        p.push(load_input(&mut s, e, f32t, 0, col));
    }
    let iid = load_input(&mut s, e, i32t, 1, 0);
    let iid_f = s.m.cast(e, Cast::SiToFp, iid, f32t);
    let w = s.m.bin(e, Bin::Add, p[3], iid_f);
    for col in 0..3u8 {
        store_output(&mut s, e, 0, col, p[col as usize]);
    }
    store_output(&mut s, e, 0, 3, w);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    let insts = insts_of(&words);
    // OpDecorate <var> Invariant (no operand), on the Position output only.
    let invariant: Vec<u32> = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE && i.words.get(2) == Some(&DEC_INVARIANT))
        .map(|i| i.words[1])
        .collect();
    assert_eq!(
        invariant.len(),
        1,
        "exactly the Position output is Invariant"
    );
    let pos_var = insts
        .iter()
        .find(|i| {
            i.op == OP_DECORATE
                && i.words.get(2) == Some(&DEC_BUILTIN)
                && i.words.get(3) == Some(&BI_POSITION)
        })
        .map(|i| i.words[1])
        .expect("BuiltIn Position variable");
    assert_eq!(invariant[0], pos_var);
    // BaseInstance is read and subtracted from InstanceIndex.
    assert!(has_decoration(&words, DEC_BUILTIN, BI_INSTANCE_INDEX));
    assert!(has_decoration(&words, DEC_BUILTIN, BI_BASE_INSTANCE));
    assert!(has_capability(&words, CAP_DRAW_PARAMETERS));
    assert!(
        count_op(&words, OP_I_SUB) >= 1,
        "SV_InstanceID = InstanceIndex - BaseInstance"
    );
}

/// `SV_VertexID` excludes `BaseVertex` (`VertexIndex - BaseVertex`), matching
/// D3D12 / `dxil-spirv`.
#[test]
fn emit_vertex_id_subtracts_base_vertex() {
    let mut s = Shader::new(false);
    s.inputs
        .push(sig("SV_VertexID", 0, KIND_VERTEX_ID, COMP_I32, 1, 0b1));
    s.outputs
        .push(sig("SV_Position", 0, KIND_POSITION, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let (f32t, i32t) = (s.t.f32, s.t.i32);
    let vid = load_input(&mut s, e, i32t, 0, 0);
    let vid_f = s.m.cast(e, Cast::SiToFp, vid, f32t);
    let zero = s.m.f32(0.0f32.to_bits());
    let one = s.m.f32(1.0f32.to_bits());
    store_output(&mut s, e, 0, 0, vid_f);
    store_output(&mut s, e, 0, 1, zero);
    store_output(&mut s, e, 0, 2, zero);
    store_output(&mut s, e, 0, 3, one);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert!(has_decoration(&words, DEC_BUILTIN, BI_VERTEX_INDEX));
    assert!(has_decoration(&words, DEC_BUILTIN, BI_BASE_VERTEX));
    assert!(has_capability(&words, CAP_DRAW_PARAMETERS));
    assert!(
        count_op(&words, OP_I_SUB) >= 1,
        "SV_VertexID = VertexIndex - BaseVertex"
    );
}

/// Pixel `SV_Position.w` is clip-space `w` (`1.0 / gl_FragCoord.w`), matching
/// D3D12 / `dxil-spirv`.
#[test]
fn emit_pixel_sv_position_w_inverts_frag_coord_w() {
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("SV_Position", 0, KIND_POSITION, COMP_F32, 4, 0b1111));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let f32t = s.t.f32;
    let x = load_input(&mut s, e, f32t, 0, 0);
    let w = load_input(&mut s, e, f32t, 0, 3);
    store_output(&mut s, e, 0, 0, x);
    store_output(&mut s, e, 0, 1, x);
    store_output(&mut s, e, 0, 2, x);
    store_output(&mut s, e, 0, 3, w);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert!(has_decoration(&words, DEC_BUILTIN, BI_FRAG_COORD));
    assert!(
        count_op(&words, OP_F_DIV) >= 1,
        "SV_Position.w = 1.0 / FragCoord.w"
    );
}

/// `FirstbitHi` / `FirstbitSHi` return bit index from MSB (`31 - Find*Msb`,
/// `-1` when input is `0` / `-1`), and `Saturate`/`FMax`/`FMin` use NaN-ignoring
/// `NClamp`/`NMax`/`NMin`, matching D3D12 / `dxil-spirv`.
#[test]
fn emit_firstbit_hi_and_nan_ignoring_min_max_clamp() {
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("TEXCOORD", 0, KIND_ARBITRARY, COMP_F32, 4, 0b1111));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let (f32t, i32t) = (s.t.f32, s.t.i32);
    let a = load_input(&mut s, e, f32t, 0, 0);
    let b = load_input(&mut s, e, f32t, 0, 1);
    let ai = s.m.cast(e, Cast::Bitcast, a, i32t);
    let bi = s.m.cast(e, Cast::Bitcast, b, i32t);
    let fb_u = s.op(e, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[ai]);
    let fb_s = s.op(e, "unaryBits.i32", Attr::ReadNone, i32t, 34, &[bi]);
    let fb_sum = s.m.bin(e, Bin::Add, fb_u, fb_s);
    let fb_f = s.m.cast(e, Cast::Bitcast, fb_sum, f32t);
    let sat = s.op(e, "unary.f32", Attr::ReadNone, f32t, 7, &[a]);
    let mx = s.op(e, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]);
    let mn = s.op(e, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]);
    store_output(&mut s, e, 0, 0, fb_f);
    store_output(&mut s, e, 0, 1, sat);
    store_output(&mut s, e, 0, 2, mx);
    store_output(&mut s, e, 0, 3, mn);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    let ext_ops: Vec<u32> = insts_of(&words)
        .iter()
        .filter(|i| i.op == OP_EXT_INST)
        .map(|i| i.words[4])
        .collect();
    assert!(ext_ops.contains(&75), "FindUMsb (75)");
    assert!(ext_ops.contains(&74), "FindSMsb (74)");
    assert!(
        count_op(&words, OP_I_SUB) >= 2,
        "31 - msb for both FirstbitHi/SHi"
    );
    assert!(
        count_op(&words, OP_SELECT) >= 2,
        "-1 select for both FirstbitHi/SHi"
    );
    assert!(ext_ops.contains(&81), "NClamp (81) for Saturate");
    assert!(ext_ops.contains(&80), "NMax (80) for FMax");
    assert!(ext_ops.contains(&79), "NMin (79) for FMin");
    assert!(!ext_ops.contains(&43), "no FClamp (43)");
    assert!(!ext_ops.contains(&40), "no FMax (40)");
    assert!(!ext_ops.contains(&37), "no FMin (37)");
}

/// `WaveReadLaneAt` uses `OpGroupNonUniformShuffle` for a dynamic lane index
/// and `OpGroupNonUniformBroadcast` for a constant lane index.
#[test]
fn emit_wave_read_lane_at_shuffle_and_broadcast() {
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("TEXCOORD", 0, KIND_ARBITRARY, COMP_F32, 4, 0b1111));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    let e = s.entry;
    let (f32t, i32t) = (s.t.f32, s.t.i32);
    let a = load_input(&mut s, e, f32t, 0, 0);
    let b = load_input(&mut s, e, f32t, 0, 1);
    let dyn_lane = s.m.cast(e, Cast::FpToUi, b, i32t);
    let const_lane = s.m.i32(3);
    let shuf = s.op(
        e,
        "waveReadLaneAt.f32",
        Attr::ReadNone,
        f32t,
        117,
        &[a, dyn_lane],
    );
    let bcast = s.op(
        e,
        "waveReadLaneAt.f32",
        Attr::ReadNone,
        f32t,
        117,
        &[a, const_lane],
    );
    store_output(&mut s, e, 0, 0, shuf);
    store_output(&mut s, e, 0, 1, bcast);
    store_output(&mut s, e, 0, 2, a);
    store_output(&mut s, e, 0, 3, b);
    s.m.terminate(e, Term::Ret);

    let words = compile(&mut s, &SpirvLayout::default());
    assert!(has_capability(&words, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert_eq!(count_op(&words, OP_GROUP_NON_UNIFORM_SHUFFLE), 1);
    assert_eq!(count_op(&words, OP_GROUP_NON_UNIFORM_BROADCAST), 1);
}

// ---------------------------------------------------------------------------------------
// T3.4 P2 / P3 (`options.rs`)
// ---------------------------------------------------------------------------------------

/// The `OpSourceExtension` texts of a module.
fn source_extensions(words: &[u32]) -> Vec<String> {
    insts_of(words)
        .iter()
        .filter(|i| i.op == OP_SOURCE_EXTENSION)
        .map(|i| string_of(&i.words[1..]))
        .collect()
}

/// A compute program that loads one dword of bounded root SRV 0 (and, with `store`, writes
/// it to bounded root UAV 1).
fn bounded_load(store: bool) -> Vec<u32> {
    bounded_load_with(store, false)
}

/// [`bounded_load`], with `heap` also a load of a raw view of the heap (a storage buffer
/// that is not a bounded root view).
fn bounded_load_with(store: bool, heap: bool) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let e = s.entry;
    let (i32t, f32t, void, res) = (s.t.i32, s.t.f32, s.t.void, s.t.res_ret);
    let zero = s.m.i32(0);
    let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let two = s.m.i32(2);
    let byte = s.m.bin(e, Bin::Shl, tid, two);
    let src = s.root_srv_handle(0);
    let undef_i = s.m.undef(i32t);
    let undef_f = s.m.undef(f32t);
    let (mask, align) = (s.m.i8(1), s.m.i32(4));
    let load = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, byte, undef_i, mask, align],
    );
    let mut x = s.m.extract(e, load, 0);
    if heap {
        let slot = s.m.i32(0);
        let h = s.heap_handle(e, slot, false, false, (11, 0));
        let other = s.op(
            e,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[h, byte, undef_i, mask, align],
        );
        let y = s.m.extract(e, other, 0);
        x = s.m.bin(e, Bin::Add, x, y);
    }
    if store {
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
    }
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        bounded: 0b11,
        ..Default::default()
    };
    compile(&mut s, &layout)
}

#[test]
fn narrow_clamps_bounded_loads_and_marks_a_read_only_program() {
    const OP_ARRAY_LENGTH: u16 = 68;
    let off = bounded_load(false);
    assert!(source_extensions(&off).is_empty(), "switch off: no marker");
    assert_eq!(count_op(&off, OP_ARRAY_LENGTH), 0);
    super::options::TEST_NARROW.set(Some(true));
    let on = bounded_load(false);
    let stored = bounded_load(true);
    let heap = bounded_load_with(false, true);
    super::options::TEST_NARROW.set(None);
    assert_eq!(source_extensions(&on), vec![super::options::NARROW_MARKER]);
    assert!(
        count_op(&on, OP_ARRAY_LENGTH) >= 1,
        "clamped against the view's length"
    );
    assert!(count_op(&on, OP_SELECT) >= 2, "index and value selected");
    // a store to a bounded view keeps the stage robust
    assert!(source_extensions(&stored).is_empty());
    // Wave 19C: so does any other storage buffer (a heap view's read past its end would
    // read garbage without robustness, as run 2051's house geometry did)
    assert!(
        count_op(&heap, OP_ARRAY_LENGTH) >= 1,
        "the bounded load is still clamped"
    );
    assert!(
        source_extensions(&heap).is_empty(),
        "a heap storage buffer keeps the stage robust"
    );
    // the same text as the pipeline looks for
    assert_eq!(
        super::options::NARROW_MARKER,
        victory_vk::shader::pipeline::NARROW_MARKER
    );
}

/// A compute program writing `kind` (0 add, 1 mul, 2 fma) of packed user-data words 0..2
/// to root UAV 0 through the packed f16 op.
fn packed_f16_program(kind: u32, clamp: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    s.user_data = 4;
    let e = s.entry;
    let (i32t, void, cbuf) = (s.t.i32, s.t.void, s.t.cbuf_ret);
    let ud = s.user_data_handle();
    let row = s.m.i32(0);
    let cb = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[ud, row],
    );
    let w: Vec<V> = (0..3).map(|k| s.m.extract(e, cb, k)).collect();
    let (k, c) = (s.m.i32(kind), s.m.i32(clamp));
    let r = s.op(
        e,
        "victoryPackedF16",
        Attr::ReadNone,
        i32t,
        super::options::PACKED_F16,
        &[k, c, w[0], w[1], w[2]],
    );
    let dst = s.root_uav_handle(0);
    let (zero, undef_i) = (s.m.i32(0), s.m.undef(i32t));
    let (mask, align) = (s.m.i8(1), s.m.i32(4));
    s.op(
        e,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, zero, undef_i, r, undef_i, undef_i, undef_i, mask, align,
        ],
    );
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        user_data_words: 4,
        root_views: vec![(0, SpirvRootViewKind::Uav)],
        ..Default::default()
    };
    compile(&mut s, &layout)
}

#[test]
fn packed_f16_is_native_f16vec2_math() {
    for (kind, clamp) in [(0, 0), (1, 1), (2, 0)] {
        let words = packed_f16_program(kind, clamp);
        assert!(has_capability(&words, CAP_FLOAT16), "kind {kind}");
        // three operands in, one result out
        assert!(count_op(&words, OP_BITCAST) >= 3, "kind {kind}");
        let ext = count_op(&words, OP_EXT_INST);
        match kind {
            0 => assert!(count_op(&words, OP_F_ADD) >= 1),
            1 => assert!(count_op(&words, OP_F_MUL) >= 1 && ext >= 1, "mul + clamp"),
            _ => assert!(ext >= 1, "fma"),
        }
    }
}

// ---- Early depth (vk Bug 2) ----

/// `spirv-val --target-env vulkan1.3` over `words`, where a `spirv-val` is on `PATH` (t3's
/// `~/vb/vktools`; none on this PC): panics with its message if it rejects the module, and
/// does nothing without one (the structural checks above still run).
pub(crate) fn spirv_val(words: &[u32]) {
    use std::io::Write;
    let child = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        eprintln!("spirv-val not on PATH: only the structural checks ran");
        return;
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val rejected the module: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    eprintln!("spirv-val: module valid");
}

fn early_fragment_tests(words: &[u32]) -> usize {
    insts_of(words)
        .iter()
        .filter(|i| i.op == OP_EXECUTION_MODE && i.words.get(2) == Some(&MODE_EARLY_FRAGMENT_TESTS))
        .inspect(|i| assert_eq!(i.words.len(), 3, "EarlyFragmentTests takes no operands"))
        .count()
}

/// The title's glass, as the host sees it: a pixel program that discards (a condition on an
/// input: `OpDemoteToHelperInvocation`), keeps a value with an atomic on root UAV 1 (its
/// depth and motion), and writes a colour; `early` sets `flags::EARLY_DEPTH_STENCIL` as the
/// lowering does under `VICTORY_EARLY_DEPTH`. `depth` adds an `SV_Depth` export.
fn glass_program(early: bool, depth: bool, bounded: bool) -> Vec<u32> {
    use crate::emit::shader::flags;
    let mut s = Shader::new(true);
    s.inputs
        .push(sig("TEXCOORD", 0, KIND_ARBITRARY, COMP_F32, 1, 0b1));
    s.outputs
        .push(sig("SV_Target", 0, KIND_TARGET, COMP_F32, 4, 0b1111));
    if depth {
        s.outputs.push(sig("SV_Depth", 1, 17, COMP_F32, 1, 0b1));
    }
    if early {
        s.flags |= flags::EARLY_DEPTH_STENCIL;
    }
    let e = s.entry;
    let (f32t, i32t, void) = (s.t.f32, s.t.i32, s.t.void);
    let x = load_input(&mut s, e, f32t, 0, 0);
    let half = s.m.f32(F32_HALF);
    let kill = s.m.cmp(e, pred::OLT, x, half);
    s.op(e, "discard", Attr::NoUnwind, void, 82, &[kill]);
    let uav = s.root_uav_handle(1);
    let add = s.m.i32(0);
    let byte = s.m.i32(0);
    let undef = s.m.undef(i32t);
    let one = s.m.i32(1);
    s.op(
        e,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[uav, add, byte, undef, undef, one],
    );
    for col in 0..4 {
        store_output(&mut s, e, 0, col, x);
    }
    if depth {
        store_output(&mut s, e, 1, 0, x);
    }
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        root_views: vec![(1, SpirvRootViewKind::Uav)],
        bounded: if bounded { 0b10 } else { 0 },
        ..Default::default()
    };
    compile(&mut s, &layout)
}

/// `flags::EARLY_DEPTH_STENCIL` (DXIL ForceEarlyDepthStencil) is
/// `OpExecutionMode %main EarlyFragmentTests` on the direct route, also with a discard
/// (demote) and an atomic to a view in the same program: the title's glass, whose atomics
/// must not land for pixels behind characters' heads (vk Bug 2).
#[test]
fn early_depth_flag_emits_early_fragment_tests() {
    for bounded in [false, true] {
        let words = glass_program(true, false, bounded);
        assert_eq!(entry_model(&words), Some(EXEC_FRAGMENT));
        assert_eq!(early_fragment_tests(&words), 1, "bounded {bounded}");
        assert_eq!(exec_mode_literals(&words, MODE_DEPTH_REPLACING), None);
        assert!(
            count_op(&words, OP_DEMOTE_TO_HELPER_INVOCATION) >= 1,
            "the discard"
        );
        assert!(count_op(&words, OP_ATOMIC_I_ADD) >= 1, "the atomic");
        spirv_val(&words);
    }
}

/// Without the flag, no `EarlyFragmentTests` (the late test, as before); and never beside
/// `DepthReplacing`, which SPIR-V for Vulkan does not allow with it, even if the flag were set
/// on a program that writes depth.
#[test]
fn early_fragment_tests_only_with_the_flag_and_never_with_depth_replacing() {
    let late = glass_program(false, false, true);
    assert_eq!(early_fragment_tests(&late), 0);
    spirv_val(&late);
    for early in [false, true] {
        let words = glass_program(early, true, true);
        assert_eq!(early_fragment_tests(&words), 0, "early {early}");
        assert_eq!(
            exec_mode_literals(&words, MODE_DEPTH_REPLACING),
            Some(vec![])
        );
        spirv_val(&words);
    }
}

/// The names of a module's `OpExtension`s, in order.
fn extension_names(words: &[u32]) -> Vec<String> {
    insts_of(words)
        .iter()
        .filter(|i| i.op == OP_EXTENSION)
        .map(|i| {
            let bytes: Vec<u8> = i.words[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        })
        .collect()
}

/// AMD (12-16): a compute program with quad derivatives names
/// `SPV_NV_compute_shader_derivatives` unless the host is not NVIDIA's
/// (`emit::host_khr_derivatives`), then `SPV_KHR_compute_shader_derivatives`
/// (what non-NVIDIA drivers take). Off (an NVIDIA host) the module and the
/// translation settings are what they were; on, only the extension's words
/// differ and the settings gain ` derivs=khr`.
#[test]
fn compute_derivatives_extension_follows_the_host() {
    use crate::emit::TEST_KHR_DERIVATIVES;
    let build = || {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        s.quad_derivatives = true;
        let e = s.entry;
        s.m.terminate(e, Term::Ret);
        compile(&mut s, &SpirvLayout::default())
    };
    TEST_KHR_DERIVATIVES.set(None);
    assert!(
        !crate::emit::host_khr_derivatives(),
        "no test sets the host value"
    );
    let nv = build();
    let nv_settings = crate::emit::translation_settings();
    TEST_KHR_DERIVATIVES.set(Some(false));
    assert_eq!(build(), nv, "off: the module as before, word for word");
    assert_eq!(crate::emit::translation_settings(), nv_settings);
    TEST_KHR_DERIVATIVES.set(Some(true));
    let khr = build();
    let khr_settings = crate::emit::translation_settings();
    TEST_KHR_DERIVATIVES.set(None);

    assert!(!nv_settings.contains("derivs"), "{nv_settings}");
    assert_eq!(khr_settings, format!("{nv_settings} derivs=khr"));
    let (nv_ext, khr_ext) = (extension_names(&nv), extension_names(&khr));
    assert!(
        nv_ext.contains(&"SPV_NV_compute_shader_derivatives".to_string()),
        "{nv_ext:?}"
    );
    assert!(
        !nv_ext
            .iter()
            .any(|e| e.contains("KHR_compute_shader_derivatives"))
    );
    assert!(
        khr_ext.contains(&"SPV_KHR_compute_shader_derivatives".to_string()),
        "{khr_ext:?}"
    );
    assert!(
        !khr_ext
            .iter()
            .any(|e| e.contains("NV_compute_shader_derivatives"))
    );
    // ComputeDerivativeGroupQuadsKHR / DerivativeGroupQuadsKHR share the NV numbers.
    for w in [&nv, &khr] {
        assert!(has_capability(w, 5288), "the quads capability");
        assert_eq!(exec_mode_literals(w, 5289), Some(vec![]), "the quads mode");
    }
    let rest = |w: &[u32]| -> Vec<Vec<u32>> {
        insts_of(w)
            .iter()
            .filter(|i| i.op != OP_EXTENSION)
            .map(|i| i.words.to_vec())
            .collect()
    };
    assert_eq!(rest(&nv), rest(&khr), "only the extension differs");
    spirv_val(&khr);
}

// ---- GPU Wave 5: Vectorized BDA loads/stores (`VICTORY_SHADER_VEC_BDA`) ----

fn bda_vec_program(mask: u8, align: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (void, i32t, res) = (s.t.void, s.t.i32, s.t.res_ret);
    let src = s.root_srv_handle(0);
    let dst = s.root_uav_handle(1);
    let off = s.m.i32(0);
    let undef_i = s.m.undef(i32t);
    let mask_v = s.m.i8(mask);
    let align_v = s.m.i32(align);
    let loaded = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, off, undef_i, mask_v, align_v],
    );
    let mut vals = Vec::with_capacity(4);
    for c in 0..4u32 {
        vals.push(s.m.extract(e, loaded, c));
    }
    s.op(
        e,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, off, undef_i, vals[0], vals[1], vals[2], vals[3], mask_v, align_v,
        ],
    );
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        ..Default::default()
    };
    compile(&mut s, &layout)
}

#[test]
fn vec_bda_vectorizes_contiguous_loads_and_stores() {
    use super::options::TEST_VEC_BDA;
    // Record vector type IDs and check OpLoad/OpStore counts & alignments.
    let vec_len = |words: &[u32], ty_id: u32| -> Option<u32> {
        insts_of(words)
            .into_iter()
            .find(|i| i.op == 23 /* OpTypeVector */ && i.words.get(1) == Some(&ty_id))
            .and_then(|i| i.words.get(3).copied())
    };
    let bda_loads = |words: &[u32]| -> Vec<(Option<u32>, Option<u32>)> {
        insts_of(words)
            .into_iter()
            .filter(|i| i.op == OP_LOAD && i.words.get(4) == Some(&2 /* Aligned */))
            .map(|i| (vec_len(words, i.words[1]), i.words.get(5).copied()))
            .collect()
    };
    let bda_stores = |words: &[u32]| -> Vec<Option<u32>> {
        insts_of(words)
            .into_iter()
            .filter(|i| i.op == OP_STORE && i.words.get(3) == Some(&2 /* Aligned */))
            .filter_map(|i| i.words.get(4).copied())
            .map(Some)
            .collect()
    };

    // mask 0xF, align 16 -> single uvec4 load Aligned 16 and single uvec4 store Aligned 16.
    TEST_VEC_BDA.set(Some(true));
    let on_16 = bda_vec_program(0xF, 16);
    assert_eq!(bda_loads(&on_16), vec![(Some(4), Some(16))]);
    assert_eq!(bda_stores(&on_16), vec![Some(16)]);
    spirv_val(&on_16);

    // mask 0xF, align 4 -> single uvec4 load Aligned 4 and single uvec4 store Aligned 4.
    let on_4 = bda_vec_program(0xF, 4);
    assert_eq!(bda_loads(&on_4), vec![(Some(4), Some(4))]);
    assert_eq!(bda_stores(&on_4), vec![Some(4)]);
    spirv_val(&on_4);

    // mask 0xC, align 16 -> single uvec2 load Aligned 8 (never 16 at +8 offset).
    let on_c = bda_vec_program(0xC, 16);
    assert_eq!(bda_loads(&on_c), vec![(Some(2), Some(8))]);
    assert_eq!(bda_stores(&on_c), vec![Some(8)]);
    spirv_val(&on_c);

    // mask 0x6, align 16 -> single uvec2 load Aligned 4 (at +4 offset).
    let on_6 = bda_vec_program(0x6, 16);
    assert_eq!(bda_loads(&on_6), vec![(Some(2), Some(4))]);
    assert_eq!(bda_stores(&on_6), vec![Some(4)]);
    spirv_val(&on_6);

    // Disabled -> 4 scalar loads/stores Aligned 4.
    TEST_VEC_BDA.set(Some(false));
    let off = bda_vec_program(0xF, 16);
    assert_eq!(bda_loads(&off).len(), 4);
    assert_eq!(bda_stores(&off).len(), 4);
    TEST_VEC_BDA.set(None);
}

// ---- GPU Wave 9A: Safe room-checked root buffer vectorization (`VICTORY_SHADER_VEC_SSBO`) ----

fn bda_room_vec_program(mask: u8, align: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (void, i32t, res) = (s.t.void, s.t.i32, s.t.res_ret);
    let src = s.root_srv_handle(0);
    let dst = s.root_uav_handle(1);
    let off = s.m.i32(0);
    let undef_i = s.m.undef(i32t);
    let mask_v = s.m.i8(mask);
    let align_v = s.m.i32(align);
    let loaded = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, off, undef_i, mask_v, align_v],
    );
    let mut vals = Vec::with_capacity(4);
    for c in 0..4u32 {
        vals.push(s.m.extract(e, loaded, c));
    }
    s.op(
        e,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, off, undef_i, vals[0], vals[1], vals[2], vals[3], mask_v, align_v,
        ],
    );
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        bda_rooms: 0b01, // view 0 is room-checked (`Access::BdaRoom`)
        ..Default::default()
    };
    compile(&mut s, &layout)
}

#[test]
fn vec_ssbo_bda_room_vectorizes_safely_and_validates() {
    use super::options::TEST_VEC_SSBO;
    let vec_len = |words: &[u32], ty_id: u32| -> Option<u32> {
        insts_of(words)
            .into_iter()
            .find(|i| i.op == 23 /* OpTypeVector */ && i.words.get(1) == Some(&ty_id))
            .and_then(|i| i.words.get(3).copied())
    };
    let bda_loads = |words: &[u32]| -> Vec<(Option<u32>, Option<u32>)> {
        insts_of(words)
            .into_iter()
            .filter(|i| i.op == OP_LOAD && i.words.get(4) == Some(&2 /* Aligned */))
            .map(|i| (vec_len(words, i.words[1]), i.words.get(5).copied()))
            .collect()
    };

    // mask 0xF, align 16 -> 1x uvec4 Aligned 16 (fast path) + 4x scalar Aligned 4 (slow fallback).
    TEST_VEC_SSBO.set(Some(true));
    let on_16 = bda_room_vec_program(0xF, 16);
    let l16 = bda_loads(&on_16);
    assert_eq!(
        l16.iter()
            .filter(|&&(v, a)| v == Some(4) && a == Some(16))
            .count(),
        1,
        "{l16:?}"
    );
    assert_eq!(
        l16.iter()
            .filter(|&&(v, a)| v.is_none() && a == Some(4))
            .count(),
        4,
        "{l16:?}"
    );
    spirv_val(&on_16);

    // mask 0xF, align 4 -> 1x uvec4 Aligned 4 (never claims 16) + 4x scalar Aligned 4 fallback.
    let on_4 = bda_room_vec_program(0xF, 4);
    let l4 = bda_loads(&on_4);
    assert_eq!(
        l4.iter()
            .filter(|&&(v, a)| v == Some(4) && a == Some(4))
            .count(),
        1,
        "{l4:?}"
    );
    assert_eq!(
        l4.iter()
            .filter(|&&(v, a)| v.is_none() && a == Some(4))
            .count(),
        4,
        "{l4:?}"
    );
    spirv_val(&on_4);

    // mask 0x6, align 16 -> 1x uvec2 Aligned 4 (at +4 offset, never claims 8/16) + 2x scalar fallback.
    let on_6 = bda_room_vec_program(0x6, 16);
    let l6 = bda_loads(&on_6);
    assert_eq!(
        l6.iter()
            .filter(|&&(v, a)| v == Some(2) && a == Some(4))
            .count(),
        1,
        "{l6:?}"
    );
    assert_eq!(
        l6.iter()
            .filter(|&&(v, a)| v.is_none() && a == Some(4))
            .count(),
        2,
        "{l6:?}"
    );
    spirv_val(&on_6);

    // Disabled -> 4 scalar loads Aligned 4, no vector loads.
    TEST_VEC_SSBO.set(Some(false));
    let off = bda_room_vec_program(0xF, 16);
    let loff = bda_loads(&off);
    assert_eq!(loff.len(), 4, "{loff:?}");
    assert!(
        loff.iter().all(|&(v, a)| v.is_none() && a == Some(4)),
        "{loff:?}"
    );
    TEST_VEC_SSBO.set(None);
}

#[test]
fn vec_ssbo_heap_ssbo_stays_scalar_for_alignment_safety() {
    use super::options::TEST_VEC_SSBO;
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (void, i32t, res) = (s.t.void, s.t.i32, s.t.res_ret);
    let idx = s.m.i32(0);
    let is_sampler = s.m.bool(false);
    let non_uniform = s.m.bool(false);
    let h = s.op(
        e,
        "createHandleFromHeap",
        Attr::ReadOnly,
        s.t.handle,
        218,
        &[idx, is_sampler, non_uniform],
    );
    let undef_i = s.m.undef(i32t);
    let mask_v = s.m.i8(0xF);
    let align_v = s.m.i32(16);
    let loaded = s.op(
        e,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[h, idx, undef_i, mask_v, align_v],
    );
    let mut vals = Vec::with_capacity(4);
    for c in 0..4u32 {
        vals.push(s.m.extract(e, loaded, c));
    }
    let dst = s.root_uav_handle(0);
    s.op(
        e,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, idx, undef_i, vals[0], vals[1], vals[2], vals[3], mask_v, align_v,
        ],
    );
    s.m.terminate(e, Term::Ret);
    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Uav)],
        ..Default::default()
    };

    // Even with VEC_SSBO=true, HEAP_SSBO_VAR must emit 4 scalar u32 loads (never uvec4/uvec2)
    // because BufferDesc::Storage descriptors can be 4B-aligned (misaligned_ssbo_ro).
    TEST_VEC_SSBO.set(Some(true));
    let words = compile(&mut s, &layout);
    TEST_VEC_SSBO.set(None);
    let vec_len = |ty_id: u32| -> Option<u32> {
        insts_of(&words)
            .into_iter()
            .find(|i| i.op == 23 /* OpTypeVector */ && i.words.get(1) == Some(&ty_id))
            .and_then(|i| i.words.get(3).copied())
    };
    let ssbo_loads: Vec<Option<u32>> = insts_of(&words)
        .into_iter()
        .filter(|i| i.op == OP_LOAD && i.words.get(4) != Some(&2 /* Aligned */))
        .map(|i| vec_len(i.words[1]))
        .collect();
    assert!(
        ssbo_loads.len() >= 4 && ssbo_loads.iter().all(|v| v.is_none()),
        "HEAP_SSBO_VAR must never emit vector loads: {ssbo_loads:?}"
    );
    spirv_val(&words);
}

#[test]
fn vec_ssbo_bda_room_skips_loop_header() {
    // Regression test for Wave 9A (#3334): a rawBufferLoad on Access::BdaRoom inside a
    // loop header block must NOT split the header with OpSelectionMerge before OpLoopMerge.
    use super::options::TEST_VEC_SSBO;
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let entry = s.entry;
    let loop_hdr = s.m.new_block();
    let exit = s.m.new_block();
    let (void, i32t, res) = (s.t.void, s.t.i32, s.t.res_ret);
    let src = s.root_srv_handle(0);
    let dst = s.root_uav_handle(1);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let four = s.m.i32(4);
    let undef_i = s.m.undef(i32t);
    let mask_v = s.m.i8(0xF);
    let align_v = s.m.i32(16);
    s.m.terminate(entry, Term::Br(loop_hdr));

    let i = s.m.phi(loop_hdr, i32t);
    let loaded = s.op(
        loop_hdr,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, i, undef_i, mask_v, align_v],
    );
    let mut vals = Vec::with_capacity(4);
    for c in 0..4u32 {
        vals.push(s.m.extract(loop_hdr, loaded, c));
    }
    s.op(
        loop_hdr,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[
            dst, i, undef_i, vals[0], vals[1], vals[2], vals[3], mask_v, align_v,
        ],
    );
    let next = s.m.bin(loop_hdr, Bin::Add, i, one);
    let cond = s.m.cmp(loop_hdr, pred::IULT, next, four);
    s.m.set_phi(i, vec![(zero, entry), (next, loop_hdr)]);
    s.m.terminate(loop_hdr, Term::CondBr(cond, loop_hdr, exit));
    s.m.terminate(exit, Term::Ret);

    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        bda_rooms: 0b01, // view 0 is room-checked (`Access::BdaRoom`)
        ..Default::default()
    };

    TEST_VEC_SSBO.set(Some(true));
    let words = compile(&mut s, &layout);
    TEST_VEC_SSBO.set(None);

    // Must validate cleanly with zero OpSelectionMerge inside the loop header.
    let sel_merges = insts_of(&words)
        .into_iter()
        .filter(|i| i.op == OP_SELECTION_MERGE)
        .count();
    assert_eq!(
        sel_merges, 0,
        "loop header must not be split by OpSelectionMerge"
    );
    spirv_val(&words);
}

#[test]
fn vec_ssbo_bda_room_xyz_load_and_vec4_store() {
    use super::options::TEST_VEC_SSBO;
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let entry = s.entry;
    let (void, i32t, res) = (s.t.void, s.t.i32, s.t.res_ret);
    let src = s.root_srv_handle(0);
    let dst = s.root_uav_handle(1);
    let zero = s.m.i32(0);
    let undef_i = s.m.undef(i32t);
    let mask_xyz = s.m.i8(0x7);
    let mask_xyzw = s.m.i8(0xF);
    let align8 = s.m.i32(8);
    let align16 = s.m.i32(16);

    let loaded = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[src, zero, undef_i, mask_xyz, align8],
    );
    let x = s.m.extract(entry, loaded, 0);
    let y = s.m.extract(entry, loaded, 1);
    let z = s.m.extract(entry, loaded, 2);
    s.op(
        entry,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[dst, zero, undef_i, x, y, z, x, mask_xyzw, align16],
    );
    s.m.terminate(entry, Term::Ret);

    let layout = SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)],
        bda_rooms: 0b11, // both SRV 0 and UAV 1 are room-checked (`Access::BdaRoom`)
        ..Default::default()
    };

    TEST_VEC_SSBO.set(Some(true));
    let words = compile(&mut s, &layout);
    TEST_VEC_SSBO.set(None);

    let vec_len = |ty_id: u32| -> Option<u32> {
        insts_of(&words)
            .into_iter()
            .find(|i| i.op == 23 /* OpTypeVector */ && i.words.get(1) == Some(&ty_id))
            .and_then(|i| i.words.get(3).copied())
    };
    let has_uvec2_load = insts_of(&words).into_iter().any(|i| {
        i.op == OP_LOAD
            && i.words.get(4) == Some(&2 /* Aligned */)
            && i.words.get(5) == Some(&8)
            && vec_len(i.words[1]) == Some(2)
    });
    assert!(
        has_uvec2_load,
        "0x7 BdaRoom load must emit Aligned 8 uvec2 load"
    );
    let has_uvec4_store = insts_of(&words).into_iter().any(|i| {
        i.op == OP_STORE && i.words.get(3) == Some(&2 /* Aligned */) && i.words.get(4) == Some(&16)
    });
    assert!(
        has_uvec4_store,
        "0xF BdaRoom store must emit Aligned 16 uvec4 store"
    );
    spirv_val(&words);
}
