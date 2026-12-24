//! Wave H19 (Astra #2): constant buffer rows as one 16-byte load, no branch.
//!
//! - root CBVs (`SpirvLayout::root_cbv_a16`): one `uvec4` load through the device address,
//!   `Aligned 16`;
//! - heap CBVs (`SpirvLayout::cbv_vec4`, with `cbv_ssbo`): one access chain and one `uvec4`
//!   load from a `Block { uvec4[] }` (stride 16, `NonWritable`) variable on set 0 binding 0,
//!   beside the `u32[]` one the raw views read: no other binding, no other descriptor.
//!
//! The shape tests check the SPIR-V (and `spirv-val` where it is on the PATH); the `vk_gpu_`
//! test runs one program reading a raw storage buffer, a heap CBV and a root CBV through the
//! aliased binding 0 on the card (with `VICTORY_VK_VVL=1` under the validation layer), the
//! host's 16-byte guard (`victory_vk::desc::cbv_vec4`) included. The ignored
//! `h19_hot_shader_report` measures real programs before and after.

use super::tests::{compile, count_op, spirv_val};
use super::{SpirvLayout, SpirvRootViewKind};
use crate::emit::bitcode::{Attr, Bin, Term, V};
use crate::emit::shader::Shader;

const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_ALIASED: u32 = 20;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const SC_STORAGE_BUFFER: u32 = 12;
const MEM_OP_ALIGNED: u32 = 2;

/// Words of each output row a thread writes (see [`h19_program`]).
const OUT_WORDS: usize = 12;
const THREADS: usize = 64;

/// The module's instructions as `(opcode, operands)`.
fn insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16).max(1) as usize;
        out.push((
            (words[i] & 0xffff) as u16,
            &words[i + 1..(i + n).min(words.len())],
        ));
        i += n;
    }
    out
}

/// What the program's binding-0 storage-buffer variables look like: per variable on set 0
/// binding 0, its element type (`Some(4)`: `uvec4`, `Some(1)`: a scalar) and its
/// decorations.
#[derive(Debug, Default)]
struct Binding0 {
    /// `(variable, vec4 elements, decorations)`.
    vars: Vec<(u32, bool, Vec<u32>)>,
    /// The `uvec4[]` runtime arrays' `ArrayStride`s.
    v4_strides: Vec<u32>,
}

fn binding0(words: &[u32]) -> Binding0 {
    use std::collections::HashMap;
    let all = insts(words);
    let mut decs: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut vec4 = std::collections::HashSet::new();
    let mut rt_of: HashMap<u32, u32> = HashMap::new(); // runtime array -> element
    let mut struct_of: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ptr_of: HashMap<u32, (u32, u32)> = HashMap::new(); // ptr -> (class, pointee)
    let mut vars = Vec::new();
    for &(op, o) in &all {
        match op {
            OP_DECORATE => decs.entry(o[0]).or_default().push((o[1], o[2..].to_vec())),
            OP_TYPE_VECTOR if o[2] == 4 => {
                vec4.insert(o[0]);
            }
            OP_TYPE_RUNTIME_ARRAY => {
                rt_of.insert(o[0], o[1]);
            }
            OP_TYPE_STRUCT => {
                struct_of.insert(o[0], o[1..].to_vec());
            }
            OP_TYPE_POINTER => {
                ptr_of.insert(o[0], (o[1], o[2]));
            }
            // (result type, result id, storage class): `(variable, pointer type)`
            OP_VARIABLE if o[2] == SC_STORAGE_BUFFER => vars.push((o[1], o[0])),
            _ => {}
        }
    }
    let dec_of = |id: u32, d: u32| {
        decs.get(&id)
            .and_then(|v| v.iter().find(|(k, _)| *k == d))
            .map(|(_, lits)| lits.clone())
    };
    let mut out = Binding0::default();
    for (var, ptr) in vars {
        if dec_of(var, DEC_DESCRIPTOR_SET) != Some(vec![0])
            || dec_of(var, DEC_BINDING) != Some(vec![0])
        {
            continue;
        }
        // ptr -> runtime array of blocks -> block struct -> runtime array -> element
        let Some(&(_, arr)) = ptr_of.get(&ptr) else {
            continue;
        };
        let Some(&blk) = rt_of.get(&arr) else {
            continue;
        };
        let Some(members) = struct_of.get(&blk) else {
            continue;
        };
        let Some(&inner) = rt_of.get(&members[0]) else {
            continue;
        };
        let is_v4 = vec4.contains(&inner);
        if is_v4 {
            out.v4_strides
                .extend(dec_of(members[0], DEC_ARRAY_STRIDE).unwrap_or_default());
        }
        let ds: Vec<u32> = decs
            .get(&var)
            .map_or(Vec::new(), |v| v.iter().map(|(k, _)| *k).collect());
        out.vars.push((var, is_v4, ds));
    }
    out
}

/// The `Aligned` literals of every `OpLoad` that has a memory operand.
fn load_alignments(words: &[u32]) -> Vec<u32> {
    insts(words)
        .iter()
        .filter(|(op, o)| *op == OP_LOAD && o.len() >= 5 && o[3] & MEM_OP_ALIGNED != 0)
        .map(|(_, o)| o[4])
        .collect()
}

/// A compute program of 64 threads: thread `t` (row `r = t & 3`) writes 12 words to the raw
/// heap UAV at slot 2, from word `12 t`:
/// - `[0]` the raw heap SRV at slot 0, word `t`;
/// - `[1..5]` heap CBV slot 1, row `r` (a per-lane row);
/// - `[5..9]` root CBV 0, row `r`;
/// - `[9]` heap CBV row 4, component 1 (a constant row; the CBV's last row);
/// - `[10]` root CBV row 2, component 2; `[11]` 0.
fn h19_program(layout: &SpirvLayout) -> Vec<u32> {
    compile(&mut h19_shader(true), layout)
}

/// [`h19_program`], its words put in the heap's buffer 2 or in root UAV 1.
fn h19_shader(heap: bool) -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([THREADS as u32, 1, 1]);
    let e = s.entry;
    let (i32t, void, res, cbuf) = (s.t.i32, s.t.void, s.t.res_ret, s.t.cbuf_ret);
    let zero = s.m.i32(0);
    let tid = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let two = s.m.i32(2);
    let three = s.m.i32(3);
    let byte = s.m.bin(e, Bin::Shl, tid, two);
    let r = s.m.bin(e, Bin::And, tid, three);
    let undef_i = s.m.undef(i32t);
    let (mask1, mask4, align) = (s.m.i8(1), s.m.i8(0xF), s.m.i32(4));
    // raw SRV
    let raw_slot = s.m.i32(0);
    let raw = s.heap_handle(e, raw_slot, false, false, (11, 0));
    let load = s.op(
        e,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res,
        139,
        &[raw, byte, undef_i, mask1, align],
    );
    let x = s.m.extract(e, load, 0);
    // heap CBV
    let cb_slot = s.m.i32(1);
    let cb = s.heap_handle(e, cb_slot, false, false, (13, 256));
    let hv = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[cb, r],
    );
    let h: Vec<V> = (0..4).map(|k| s.m.extract(e, hv, k)).collect();
    let row4 = s.m.i32(4);
    let hc = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[cb, row4],
    );
    let hc1 = s.m.extract(e, hc, 1);
    // root CBV
    let rc = s.root_cbv_handle(0);
    let rv = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[rc, r],
    );
    let rw: Vec<V> = (0..4).map(|k| s.m.extract(e, rv, k)).collect();
    let row2 = s.m.i32(2);
    let rcc = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        cbuf,
        59,
        &[rc, row2],
    );
    let rc2 = s.m.extract(e, rcc, 2);
    // out[12 t ..]
    let out = if heap {
        let slot = s.m.i32(2);
        s.heap_handle(e, slot, false, false, (11 | 0x1000, 0))
    } else {
        s.root_uav_handle(1)
    };
    let c48 = s.m.i32(OUT_WORDS as u32 * 4);
    let base = s.m.bin(e, Bin::Mul, tid, c48);
    let quads = [
        [x, h[0], h[1], h[2]],
        [h[3], rw[0], rw[1], rw[2]],
        [rw[3], hc1, rc2, zero],
    ];
    for (j, q) in quads.iter().enumerate() {
        let off = s.m.i32(16 * j as u32);
        let at = s.m.bin(e, Bin::Add, base, off);
        s.op(
            e,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[out, at, undef_i, q[0], q[1], q[2], q[3], mask4, align],
        );
    }
    s.m.terminate(e, Term::Ret);
    s
}

/// The program's layout: root CBV 0, heap CBVs as storage buffers, H19's two switches.
fn layout(a16: bool, vec4: bool) -> SpirvLayout {
    SpirvLayout {
        root_views: vec![(0, SpirvRootViewKind::Cbv)],
        cbv_ssbo: true,
        root_cbv_a16: a16,
        cbv_vec4: vec4,
        ..Default::default()
    }
}

#[test]
fn h19_heap_cbv_rows_are_one_uvec4_load_from_a_second_binding_0_variable() {
    let off = h19_program(&layout(false, false));
    let on = h19_program(&layout(true, true));
    spirv_val(&off);
    spirv_val(&on);
    // Off: one binding-0 storage variable (`u32[]`, Aliased), as before.
    let b_off = binding0(&off);
    assert_eq!(b_off.vars.len(), 1, "{b_off:?}");
    assert!(!b_off.vars[0].1);
    // On: the same `u32[]` one (the raw view) and a `uvec4[]` one, both set 0 binding 0;
    // the second not `Aliased`, its array of stride 16.
    let b_on = binding0(&on);
    assert_eq!(b_on.vars.len(), 2, "{b_on:?}");
    let (scalar, v4): (Vec<_>, Vec<_>) = b_on.vars.iter().partition(|v| !v.1);
    assert_eq!((scalar.len(), v4.len()), (1, 1), "{b_on:?}");
    assert!(scalar[0].2.contains(&DEC_ALIASED));
    assert!(!v4[0].2.contains(&DEC_ALIASED), "{b_on:?}");
    assert_eq!(b_on.v4_strides, vec![16]);
    // No branch added: the same blocks, selections and conditional branches.
    for op in [OP_LABEL, OP_SELECTION_MERGE, OP_BRANCH_CONDITIONAL] {
        assert_eq!(count_op(&on, op), count_op(&off, op), "opcode {op}");
    }
    // Two heap CBV rows: 8 `u32` loads and access chains become 2 of each.
    assert_eq!(count_op(&off, OP_LOAD) - count_op(&on, OP_LOAD), 6);
    assert_eq!(
        count_op(&off, OP_ACCESS_CHAIN) - count_op(&on, OP_ACCESS_CHAIN),
        6
    );
    assert!(
        on.len() < off.len(),
        "{} words, {} before",
        on.len(),
        off.len()
    );
}

/// The `uvec4[]` view is `NonWritable`, but not where the program writes buffers of the heap and
/// reads them through the `u32[]` view: there the card's compiler would take those reads for
/// reads of memory nothing writes (`resources::without_read_only_heap`).
#[test]
fn h19_the_uvec4_view_is_read_only_where_no_read_can_meet_a_write() {
    let mut layout = layout(true, true);
    layout.root_views.push((1, SpirvRootViewKind::Uav));
    for heap in [true, false] {
        let before = compile(&mut h19_shader(heap), &layout);
        let after = super::emit_shader(&mut h19_shader(heap), &layout).unwrap();
        for words in [before, after] {
            spirv_val(&words);
            let b = binding0(&words);
            let v4: Vec<_> = b.vars.iter().filter(|v| v.1).collect();
            assert_eq!(v4.len(), 1);
            assert_eq!(v4[0].2.contains(&DEC_NON_WRITABLE), !heap, "{b:?}");
        }
    }
}

#[test]
fn h19_root_cbv_rows_are_one_load_aligned_16() {
    let off = h19_program(&layout(false, false));
    let on = h19_program(&layout(true, false));
    spirv_val(&on);
    // Two root CBV rows (one per-lane, one constant): `Aligned 4`, then `Aligned 16`; the
    // same instructions otherwise.
    assert_eq!(load_alignments(&off), vec![4, 4]);
    assert_eq!(load_alignments(&on), vec![16, 16]);
    assert_eq!(on.len(), off.len());
    for op in [OP_LABEL, OP_SELECTION_MERGE, OP_BRANCH_CONDITIONAL, OP_LOAD] {
        assert_eq!(count_op(&on, op), count_op(&off, op), "opcode {op}");
    }
    // The heap switch alone leaves root CBVs at `Aligned 4`.
    assert_eq!(
        load_alignments(&h19_program(&layout(false, true))),
        vec![4, 4]
    );
}

#[test]
fn h19_heap_vec4_needs_cbv_ssbo() {
    // Without `cbv_ssbo` heap CBVs are uniform buffers (their `uvec4[4096]` rows), the
    // switch changes nothing there.
    let ubo = |vec4| SpirvLayout {
        cbv_ssbo: false,
        ..layout(false, vec4)
    };
    assert_eq!(h19_program(&ubo(false)), h19_program(&ubo(true)));
}

/// The words thread `t` writes ([`h19_program`]), from the raw view's words, the heap CBV's
/// rows as the card reads them (`heap_row(r)`) and the root CBV's dwords.
fn expected(raw: &[u32], heap_row: &dyn Fn(usize) -> [u32; 4], root: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for t in 0..THREADS {
        let r = t & 3;
        let h = heap_row(r);
        out.push(raw[t]);
        out.extend_from_slice(&h);
        out.extend_from_slice(&root[4 * r..4 * r + 4]);
        out.push(heap_row(4)[1]);
        out.push(root[2 * 4 + 2]);
        out.push(0);
    }
    out
}

/// H19 on the card (t3's RTX 3070 Ti; `VICTORY_VK_VVL=1`): one program reads a raw storage
/// buffer (binding 0's `u32[]` view), a heap CBV (binding 0's `uvec4[]` view of the same
/// descriptor kind) and a root CBV (`Aligned 16`) and every word is the one the console
/// reads, both ways. A CBV off 16 bytes and one ending inside a row are bound as the host
/// binds them (`cbv_vec4::on_rows`): the program runs to the end (no misaligned 128-bit
/// load) and reads what the guard says, in a stage with and without robustness. Through
/// t3-gpu-test.sh (`VICTORY_GPU_LOCK=1`).
#[test]
fn vk_gpu_h19_aliased_binding_0_and_aligned_root_cbv_read_the_right_words() {
    use victory_vk::desc::cbv_vec4::on_rows;
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::{BufferKind, Kit, TestView};

    let Some(kit) = Kit::for_test() else {
        eprintln!("no Vulkan device (set VICTORY_GPU_LOCK=1); skipped");
        return;
    };
    let root_layout = RootLayout {
        root_views: vec![(0, RootViewKind::Cbv)],
        ..Default::default()
    };
    let raw: Vec<u32> = (0..THREADS as u32).map(|i| 1000 + i).collect();
    // Five rows of heap CBV, four of root CBV.
    let cbv: Vec<u32> = (0..20).map(|w| 0x100 + w).collect();
    let root: Vec<u32> = (0..16).map(|w| 0x2000 + w).collect();
    let row_of = |words: &[u32], skip: usize, len_words: usize| {
        let words = words.to_vec();
        move |r: usize| -> [u32; 4] {
            std::array::from_fn(|k| {
                let i = 4 * r + k;
                if i < len_words {
                    words.get(skip + i).copied().unwrap_or(0)
                } else {
                    0
                }
            })
        }
    };
    let exact = row_of(&cbv, 0, 20);
    let want = expected(&raw, &exact, &root);
    for (a16, vec4) in [(false, false), (true, true), (true, false), (false, true)] {
        for robust in [false, true] {
            let words = h19_program(&layout(a16, vec4));
            kit.validate_spirv_module(&words)
                .unwrap_or_else(|e| panic!("a16 {a16} vec4 {vec4}: {e}"));
            let prog = if robust {
                kit.compute_robust(&words, &root_layout)
            } else {
                kit.compute_spirv(&words, &root_layout)
            }
            .unwrap_or_else(|e| panic!("pipeline: {e}"));
            let run = |data: &[u32], offset: u32, len: u32| {
                let views = [
                    TestView::Buffer {
                        data: &raw,
                        kind: BufferKind::Raw,
                    },
                    TestView::CbvSsbo { data, offset, len },
                    TestView::RawUav((THREADS * OUT_WORDS) as u32),
                ];
                kit.dispatch(&prog, &views, std::slice::from_ref(&root), &[], [1, 1, 1])
            };
            let tag = format!("a16 {a16} vec4 {vec4} robust {robust}");
            // 1. On 16 bytes, whole rows: every word exact.
            let got = run(&cbv, 0, 80).unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!(got[0], want, "{tag}: aligned");
            // 2. The title's CBV 4 bytes into its buffer (off 16 bytes). The host's guard
            //    (with the heap switch) binds it on 16 bytes: rows read 4 bytes early, no
            //    fault, and the descriptor is a legal one (a storage descriptor off
            //    minStorageBufferOffsetAlignment is VUID-VkDescriptorGetInfoEXT-type-12266,
            //    which the validation layer reports: without the switch the host makes that
            //    one as it did, so that case runs in the ignored probe below, not here).
            let mut padded = vec![0xDEAD_0000u32];
            padded.extend_from_slice(&cbv);
            if vec4 {
                let (at, len) = on_rows(0x1_0000 + 4, 80);
                assert_eq!((at, len), (0x1_0000, 96));
                let got = run(&padded, (at - 0x1_0000) as u32, len as u32)
                    .unwrap_or_else(|e| panic!("{tag}: off 16: {e}"));
                let early = row_of(&padded, 0, 24);
                assert_eq!(
                    got[0],
                    expected(&raw, &early, &root),
                    "{tag}: guarded, rows early"
                );
            }
            // 3. A CBV of 72 bytes (row 4 half inside): with the guard its range is whole
            //    rows (80): words 16 and 17 exact, 18 and 19 the bytes after the CBV (here
            //    the rest of the buffer, which holds them). Without the switch the words
            //    past the end are 0 in a robust stage.
            let (at, len) = if vec4 {
                on_rows(0x1_0000, 72)
            } else {
                (0x1_0000, 72)
            };
            let got = run(&cbv, (at - 0x1_0000) as u32, len as u32)
                .unwrap_or_else(|e| panic!("{tag}: part row: {e}"));
            let mut w = want.clone();
            if !vec4 && robust {
                // (only `[9]`, row 4 word 1, reads row 4: inside, so the same)
                w = expected(&raw, &row_of(&cbv, 0, 18), &root);
            }
            assert_eq!(got[0], w, "{tag}: part row");
        }
    }
    kit.vvl_check().expect("Vulkan validation error");
}

/// What the card does with a `uvec4` row load from a storage descriptor **off 16 bytes**
/// (the case the host's guard keeps from happening) and from one whose range ends inside a
/// row, in a robust stage, with no guard. Ignored: it may lose the device (run alone, by
/// name, through t3-gpu-test.sh; it prints what it saw).
#[test]
#[ignore]
fn vk_gpu_h19_probe_unguarded_cbv_vec4() {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::{BufferKind, Kit, TestView};

    let Some(kit) = Kit::for_test() else { return };
    let root_layout = RootLayout {
        root_views: vec![(0, RootViewKind::Cbv)],
        ..Default::default()
    };
    let raw: Vec<u32> = (0..THREADS as u32).map(|i| 1000 + i).collect();
    let mut padded = vec![0xDEAD_0000u32, 0xDEAD_0001, 0xDEAD_0002];
    padded.extend((0..20).map(|w| 0x100 + w));
    let root: Vec<u32> = (0..16).map(|w| 0x2000 + w).collect();
    for (robust, vec4) in [(false, false), (true, false), (false, true), (true, true)] {
        let words = h19_program(&layout(true, vec4));
        let prog = if robust {
            kit.compute_robust(&words, &root_layout)
        } else {
            kit.compute_spirv(&words, &root_layout)
        }
        .unwrap();
        // (offset in bytes, len): the partial row first (no fault expected), then off 16.
        for (offset, len) in [(12u32, 72u32), (4, 80), (8, 80), (12, 80)] {
            let views = [
                TestView::Buffer {
                    data: &raw,
                    kind: BufferKind::Raw,
                },
                TestView::CbvSsbo {
                    data: &padded,
                    offset,
                    len,
                },
                TestView::RawUav((THREADS * OUT_WORDS) as u32),
            ];
            match kit.dispatch(&prog, &views, std::slice::from_ref(&root), &[], [1, 1, 1]) {
                Ok(out) => {
                    let o = &out[0];
                    // thread 1 (row 1) and thread 0's row 4 word 1
                    eprintln!(
                        "probe vec4={vec4} robust={robust} offset={offset} len={len}: row1 = {:#x?} row4.y = {:#x}",
                        &o[OUT_WORDS + 1..OUT_WORDS + 5],
                        o[9]
                    );
                }
                Err(e) => eprintln!(
                    "probe vec4={vec4} robust={robust} offset={offset} len={len}: ERROR {e}"
                ),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Real programs: before / after
// ---------------------------------------------------------------------------------------

/// The layouts of a translated program as the backend makes them (`vkpipe`'s
/// `root_to_spirv_layout`, heap CBVs as storage buffers), with H19's switches `a16`/`vec4`.
fn real_layouts(
    host: &crate::emit::HostShader,
    a16: bool,
    vec4: bool,
) -> (victory_vk::shader::layout::RootLayout, SpirvLayout) {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    let mut vk_root = RootLayout::for_title(
        &host.root_cbvs,
        &host.root_srvs,
        &host.root_uavs,
        host.user_data_dwords(),
        true,
    );
    vk_root.static_samplers = (0..host.samplers.len() as u32).map(|i| (i, i)).collect();
    let layout = SpirvLayout {
        user_data_words: vk_root.user_data_words,
        root_views: vk_root
            .root_views
            .iter()
            .map(|&(r, k)| {
                (
                    r,
                    match k {
                        RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                        RootViewKind::Srv => SpirvRootViewKind::Srv,
                        RootViewKind::Uav => SpirvRootViewKind::Uav,
                    },
                )
            })
            .collect(),
        push_base: 0,
        static_samplers: vk_root.static_samplers.clone(),
        bounded: vk_root.bounded,
        bda_rooms: vk_root.bda_rooms,
        image_binding: 2,
        texel_binding: 1,
        cbv_ssbo: true,
        root_cbv_a16: a16,
        cbv_vec4: vec4,
        view_heap_limit: 1_245_184,
    };
    (vk_root, layout)
}

/// Counts of a module worth comparing.
#[derive(Debug, Default, Clone, Copy)]
struct Shape {
    words: usize,
    labels: usize,
    selections: usize,
    cond_branches: usize,
    loads: usize,
    chains: usize,
}

fn shape(words: &[u32]) -> Shape {
    Shape {
        words: words.len(),
        labels: count_op(words, OP_LABEL),
        selections: count_op(words, OP_SELECTION_MERGE),
        cond_branches: count_op(words, OP_BRANCH_CONDITIONAL),
        loads: count_op(words, OP_LOAD),
        chains: count_op(words, OP_ACCESS_CHAIN),
    }
}

/// One translation: `(words, wave, best ms of 3)`, with H19 all off (`after` false) or on.
fn translate_timed(
    bytes: &[u8],
    host: &crate::emit::HostShader,
    after: bool,
) -> Result<(Vec<u32>, Option<u32>, f64), String> {
    let (_, layout) = real_layouts(host, after, after);
    super::options::TEST_SKIP_EDGES.set(Some(after));
    let mut best = f64::MAX;
    let mut out = None;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let r = super::translate_spirv(bytes, &layout);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(ms);
        match r {
            Ok(r) => out = Some(r),
            Err(e) => {
                super::options::TEST_SKIP_EDGES.set(None);
                return Err(e);
            }
        }
    }
    super::options::TEST_SKIP_EDGES.set(None);
    let (words, wave) = out.unwrap();
    Ok((words, wave, best))
}

/// The driver's compile of a compute program through the backend's compile pool (a fresh
/// pool and pipeline cache each time; NVIDIA's disk cache off with
/// `__GL_SHADER_DISK_CACHE=0`): `(ms, statistics)`, the statistics from
/// `VK_KHR_pipeline_executable_properties` (`VICTORY_VK_PIPE_STATS=1`,
/// `VICTORY_VK_PIPE_STATS_FILTER=*` in the environment; read back from the pool's CSV).
fn driver_compile(
    kit: &victory_vk::testkit::Kit,
    words: &[u32],
    wave: Option<u32>,
    root: &victory_vk::shader::layout::RootLayout,
    label: &str,
) -> Result<(f64, Vec<(String, String)>), String> {
    use std::sync::Arc;
    use victory_vk::desc::{Heap, SamplerHeap};
    use victory_vk::shader::cache::Cache;
    use victory_vk::shader::layout::Spirv;
    use victory_vk::shader::pipeline::{CompilePool, Layouts, stats};
    let dev = &kit.dev;
    let dir = std::env::temp_dir().join(format!("h19-pool-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let heap = Heap::new(dev, 1024).map_err(|e| e.to_string())?;
    let samplers = SamplerHeap::new(dev, 64, &dir).map_err(|e| e.to_string())?;
    let layouts = Arc::new(Layouts::new(
        dev,
        heap.set_layout,
        samplers.set_layout,
        heap.root_views.set_layout,
    ));
    let cache = Arc::new(Cache::open(&dir).map_err(|e| e.to_string())?);
    let pool = CompilePool::new(dev, layouts.clone(), cache, 1).map_err(|e| e.to_string())?;
    let spirv = Arc::new(Spirv {
        words: words.to_vec(),
        wave_size: wave.unwrap_or(0),
    });
    stats::note_program(&spirv, Some(label), label);
    let t = std::time::Instant::now();
    let ticket = pool.compute(spirv, root.clone());
    let r = pool.wait(ticket);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    pool.destroy(dev);
    if let Some(l) = Arc::into_inner(layouts) {
        l.destroy(dev);
    }
    heap.destroy(dev);
    samplers.destroy(dev);
    let _ = std::fs::remove_dir_all(&dir);
    r.map_err(|e| e.to_string())?;
    // The pool's CSV: `program,kind,executable,subgroup,statistic,value`.
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let csv = std::env::temp_dir()
        .join("victory-pipe-stats")
        .join(format!("{exe}.csv"));
    let text = std::fs::read_to_string(csv).unwrap_or_default();
    let want = format!("{label} {label},");
    let stats = text
        .lines()
        .filter(|l| l.starts_with(&want))
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (f.len() >= 6).then(|| (f[4].to_string(), f[5].to_string()))
        })
        .collect();
    Ok((ms, stats))
}

/// The statistic named like `name` (case and spaces ignored).
fn stat<'a>(stats: &'a [(String, String)], name: &str) -> &'a str {
    let norm = |s: &str| s.to_ascii_lowercase().replace(['_', ' '], "");
    stats
        .iter()
        .find(|(k, _)| norm(k).contains(&norm(name)))
        .map_or("-", |(_, v)| v.as_str())
}

/// H19 before/after on real programs: `VICTORY_HOT_CONTAINERS=<a>;<b>;<dir>` (console
/// containers; a directory: every file in it, the first 200 by name). For each: words,
/// blocks, selections, loads and access chains, translation ms (best of 3), with H19 off
/// (root `Aligned 4`, heap `u32[]`, no edge skipping) and on; the structure check, VVL's
/// check of the module (with a card and `VICTORY_VK_VVL=1`), and for the named files (not a
/// directory's) of a compute stage the driver's compile ms and its statistics (registers).
/// `VICTORY_HOT_OUT=<dir>` writes `<name>.{before,after}.spv` (for `spirv-val`).
#[test]
#[ignore]
fn h19_hot_shader_report() {
    let Ok(list) = std::env::var("VICTORY_HOT_CONTAINERS") else {
        return;
    };
    let out_dir = std::env::var_os("VICTORY_HOT_OUT").map(std::path::PathBuf::from);
    if let Some(d) = &out_dir {
        let _ = std::fs::create_dir_all(d);
        // The test program's four forms too (`h19-test.<a16><vec4>.spv`), for `spirv-val`.
        for (a16, vec4) in [(false, false), (true, false), (false, true), (true, true)] {
            let w = h19_program(&layout(a16, vec4));
            let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let name = format!("h19-test.{}{}.spv", u8::from(a16), u8::from(vec4));
            let _ = std::fs::write(d.join(name), b);
        }
    }
    let kit = victory_vk::testkit::Kit::for_test();
    crate::emit::set_host_max_wave(32);
    let mut files: Vec<(std::path::PathBuf, bool)> = Vec::new();
    for p in list.split(';').filter(|s| !s.is_empty()) {
        let p = std::path::PathBuf::from(p);
        if p.is_dir() {
            let mut all: Vec<_> = std::fs::read_dir(&p)
                .expect("read dir")
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file())
                .collect();
            all.sort();
            files.extend(all.into_iter().take(200).map(|p| (p, false)));
        } else {
            files.push((p, true));
        }
    }
    let (mut n, mut failed, mut vvl_bad) = (0usize, 0usize, 0usize);
    let mut sum = [Shape::default(); 2];
    let mut ms_sum = [0f64; 2];
    let add = |a: &mut Shape, s: Shape| {
        a.words += s.words;
        a.labels += s.labels;
        a.selections += s.selections;
        a.cond_branches += s.cond_branches;
        a.loads += s.loads;
        a.chains += s.chains;
    };
    eprintln!(
        "h19: program | words before -> after | labels | selections | loads | chains | translate ms before -> after"
    );
    for (path, named) in &files {
        let bytes = std::fs::read(path).expect("read container");
        let short = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("x")
            .to_string();
        let Ok(host) = crate::emit::translate(&bytes) else {
            continue;
        };
        let before = translate_timed(&bytes, &host, false);
        let after = translate_timed(&bytes, &host, true);
        let (Ok((wb, wave_b, mb)), Ok((wa, wave_a, ma))) = (before, after) else {
            failed += 1;
            eprintln!("h19: {short}: a translation failed");
            continue;
        };
        assert_eq!(wave_b, wave_a, "{short}: the wave form");
        for (w, tag) in [(&wb, "before"), (&wa, "after")] {
            if let Err(e) = super::tests::validate_spirv_structure(w) {
                panic!("{short} {tag}: invalid SPIR-V: {e}");
            }
            if let Some(d) = &out_dir {
                let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(d.join(format!("{short}.{tag}.spv")), b);
            }
            if let Some(k) = kit
                && let Err(e) = k.validate_spirv_module(w)
            {
                vvl_bad += 1;
                eprintln!("h19: {short} {tag}: VVL: {e}");
            }
        }
        let (sb, sa) = (shape(&wb), shape(&wa));
        add(&mut sum[0], sb);
        add(&mut sum[1], sa);
        ms_sum[0] += mb;
        ms_sum[1] += ma;
        n += 1;
        eprintln!(
            "h19: {short} | {} -> {} | {} -> {} | {} -> {} | {} -> {} | {} -> {} | {mb:.2} -> {ma:.2}",
            sb.words,
            sa.words,
            sb.labels,
            sa.labels,
            sb.selections,
            sa.selections,
            sb.loads,
            sa.loads,
            sb.chains,
            sa.chains
        );
        let compute = super::tests::entry_model(&wb) == Some(5);
        if *named && let Some(k) = kit {
            if !compute {
                eprintln!("h19: {short}: not a compute stage, no driver compile measured");
                continue;
            }
            for (w, wave, tag, after) in
                [(&wb, wave_b, "before", false), (&wa, wave_a, "after", true)]
            {
                let (root, _) = real_layouts(&host, after, after);
                let mut times = Vec::new();
                let mut last = Vec::new();
                for rep in 0..3 {
                    match driver_compile(k, w, wave, &root, &format!("{short}-{tag}-{rep}")) {
                        Ok((ms, st)) => {
                            times.push(ms);
                            last = st;
                        }
                        Err(e) => eprintln!("h19: {short} {tag}: compile: {e}"),
                    }
                }
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "h19: {short} {tag}: driver compile ms {:?} (median {:.1}) registers={} spills={} stats={last:?}",
                    times.iter().map(|t| format!("{t:.1}")).collect::<Vec<_>>(),
                    times.get(times.len() / 2).copied().unwrap_or(f64::NAN),
                    stat(&last, "register"),
                    stat(&last, "spill"),
                );
            }
        }
    }
    eprintln!(
        "h19 total over {n} programs ({failed} failed, {vvl_bad} VVL errors): words {} -> {} ({:+.2}%), labels {} -> {}, selections {} -> {}, cond branches {} -> {}, loads {} -> {}, chains {} -> {}, translate ms {:.1} -> {:.1}",
        sum[0].words,
        sum[1].words,
        (sum[1].words as f64 / sum[0].words.max(1) as f64 - 1.0) * 100.0,
        sum[0].labels,
        sum[1].labels,
        sum[0].selections,
        sum[1].selections,
        sum[0].cond_branches,
        sum[1].cond_branches,
        sum[0].loads,
        sum[1].loads,
        sum[0].chains,
        sum[1].chains,
        ms_sum[0],
        ms_sum[1],
    );
}
