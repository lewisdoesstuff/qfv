//! `VICTORY_VK_BINDLESS_VIEWS` / `VICTORY_VK_BINDLESS_VERIFY` (`lower/bindless.rs`): the ABI
//! against the vk host's heap, the rules in Rust (`shader.rs`), the lowering's arithmetic run
//! on the CPU against those rules, and programs lowered with the switches off, on and
//! verifying.

use std::collections::HashMap;

use super::{TEST_VERIFY, TEST_VIEWS, emit_index, emit_table_byte};
use crate::emit::bitcode::{Attr, Bin, Cast, Const, Op, Term, TypeDef, V, pred};
use crate::emit::shader::{
    BINDLESS_VERIFY_AT, BINDLESS_VERIFY_CLASSES, BINDLESS_VERIFY_COPIES, BindlessRoute,
    BindlessVerify, GEN_MASK, RECORD_KIND_SHIFT, SLOT_ADDRESSES_AT, SLOT_RECORDS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, Shader, VT_BANK_SHIFT, VT_CAP, VT_DESC_BASE, VT_DESC_END, VT_REC_ADDR,
    VT_REC_AT, VT_REC_BYTES, VT_REC_STRIDE, VT_STRIDES_BYTES, bindless_index, bindless_route,
    bindless_table_byte, bindless_verify, view_index_clamp, vt_record,
};
use crate::emit::{RECORD_VERIFY_DWORDS, RECORD_VIEW_TAG, SLOT_RECORD_VERIFY};

/// The vk host's null slot (`victory_vk::desc::NULL_VIEW_SLOT`).
const NULL: u32 = 1_245_184;
const TAG: u32 = RECORD_VIEW_TAG;

/// The switches in this thread while it lives (off again after, a failing test too).
struct Switches;

impl Switches {
    fn set(views: bool, verify: bool) -> Self {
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

// ---- The ABI ----

#[test]
fn the_view_table_lies_past_the_vk_hosts_slots_and_tables() {
    use victory_vk::desc::{HOST_VIEW_SLOTS, NULL_VIEW_SLOT, TITLE_SLOTS};
    assert_eq!(NULL, NULL_VIEW_SLOT);
    // W3 12-08: the plan's 1,245,440 lay inside the memory path's run of copy views.
    assert_eq!(VT_DESC_BASE, HOST_VIEW_SLOTS);
    assert_eq!(VT_DESC_BASE, TITLE_SLOTS + victory_vk::mempath::RUN);
    assert_eq!(VT_DESC_BASE, 1_249_280);
    assert_eq!(VT_CAP, 786_432);
    assert_eq!(VT_DESC_END, 2_822_144);
    assert_eq!(VT_REC_AT, 25_165_824);
    assert_eq!(u64::from(VT_REC_AT), victory_vk::desc::heap::STRIDES_BYTES);
    assert_eq!(VT_REC_AT, SLOT_ADDRESSES_AT + 8 * SLOT_STRIDES_COUNT);
    assert_eq!(VT_STRIDES_BYTES, 36 << 20);
    assert_eq!((VT_REC_BYTES, VT_REC_STRIDE, VT_REC_ADDR), (16, 4, 8));
    assert_eq!(GEN_MASK, (1 << RECORD_KIND_SHIFT) - 1);
    assert_eq!((RECORD_KIND_SHIFT, VT_BANK_SHIFT), (30, 31));
    assert_eq!(
        (SLOT_RECORDS, SLOT_STRIDES, SLOT_RECORD_VERIFY),
        (251, 255, 249)
    );
    // The counters fit the verify buffer, past `VICTORY_RECORD_VIEWS_VERIFY`'s five.
    let end = BINDLESS_VERIFY_AT + BINDLESS_VERIFY_CLASSES * BINDLESS_VERIFY_COPIES;
    assert!(end <= RECORD_VERIFY_DWORDS, "{end}");
    const {
        assert!(BINDLESS_VERIFY_AT >= 5);
    }
    assert_eq!(
        BindlessVerify::Unchecked as u32,
        BINDLESS_VERIFY_CLASSES - 1
    );
    // A view table descriptor index never reaches the tag bits a slot could.
    const {
        assert!(VT_DESC_END < 1 << 27);
    }
}

#[test]
fn the_clamp_rises_to_the_view_tables_end_only_when_live() {
    assert_eq!(view_index_clamp(NULL, false), NULL);
    assert_eq!(view_index_clamp(NULL, true), VT_DESC_END - 1);
    // No limit set (tests, a host that sets none): none either way.
    assert_eq!(view_index_clamp(0, false), 0);
    assert_eq!(view_index_clamp(0, true), 0);
}

#[test]
fn the_switches_are_in_the_translation_key() {
    for name in ["VICTORY_VK_BINDLESS_VIEWS", "VICTORY_VK_BINDLESS_VERIFY"] {
        assert!(
            crate::emit::TRANSLATION_SWITCHES.contains(&name),
            "{name} changes what is emitted: it must be in TRANSLATION_SWITCHES"
        );
    }
}

#[test]
fn verify_needs_views_and_live_excludes_verify() {
    use super::{live, verify, views};
    for (v, f, want) in [
        (false, false, (false, false, false)),
        (false, true, (false, false, false)),
        (true, false, (true, false, true)),
        (true, true, (true, true, false)),
    ] {
        let _s = Switches::set(v, f);
        assert_eq!((views(), verify(), live()), want, "views {v} verify {f}");
        assert_eq!(crate::emit::bindless_views_on(), want.0);
        assert_eq!(crate::emit::bindless_verify_on(), want.1);
    }
}

// ---- The rules in Rust ----

/// A record of a table entry: our tag, entry `i`, generation `g` (kind 0).
fn rec(i: u32, g: u32) -> [u32; 3] {
    [TAG, i, g]
}

#[test]
fn routes_follow_the_tag_the_kind_the_entry_and_the_generation() {
    let g = 77;
    let table = |entry, bank| BindlessRoute::Table { entry, bank };
    let cases: &[(&str, u32, [u32; 3], u32, BindlessRoute)] = &[
        ("live, bank 0", 9, rec(5, g), g, table(5, 0)),
        ("live, bank 1", 9, rec(5, g), g | 1 << 31, table(5, 1)),
        (
            "the last entry",
            9,
            rec(VT_CAP - 1, g),
            g,
            table(VT_CAP - 1, 0),
        ),
        (
            "the largest generation",
            9,
            rec(5, GEN_MASK),
            GEN_MASK,
            table(5, 0),
        ),
        (
            "another generation",
            9,
            rec(5, g),
            g + 1,
            BindlessRoute::Null,
        ),
        ("a free entry", 9, rec(5, g), 0, BindlessRoute::Null),
        (
            "a free entry, bank 1",
            9,
            rec(5, g),
            1 << 31,
            BindlessRoute::Null,
        ),
        (
            "an entry past VT_CAP",
            9,
            rec(VT_CAP, g),
            g,
            BindlessRoute::Slot,
        ),
        ("generation 0", 9, rec(5, 0), 1 << 31, BindlessRoute::Slot),
        ("CONSTANT", 9, rec(5, 1 << 30 | g), g, BindlessRoute::Slot),
        ("PLACED", 9, rec(5, 2 << 30 | g), g, BindlessRoute::Slot),
        ("kind 3", 9, rec(5, 3 << 30 | g), g, BindlessRoute::Slot),
        ("not ours", 9, [0x1234_5678, 5, g], g, BindlessRoute::Slot),
        ("the last title slot", NULL - 1, rec(5, g), g, table(5, 0)),
        ("the null slot", NULL, rec(5, g), g, BindlessRoute::Slot),
        (
            "past the heap",
            u32::MAX >> 5,
            rec(5, g),
            g,
            BindlessRoute::Slot,
        ),
    ];
    for &(what, slot, r, genbank, want) in cases {
        assert_eq!(bindless_route(slot, r, genbank, NULL), want, "{what}");
        let index = bindless_index(slot, r, genbank, NULL);
        match want {
            BindlessRoute::Table { entry, bank } => {
                assert_eq!(index, VT_DESC_BASE + 2 * entry + bank, "{what}");
                assert!((VT_DESC_BASE..VT_DESC_END).contains(&index), "{what}");
            }
            BindlessRoute::Null => assert_eq!(index, NULL, "{what}"),
            BindlessRoute::Slot => assert_eq!(index, slot.min(NULL), "{what}"),
        }
        assert_eq!(
            vt_record(r),
            r[0] == TAG && r[2] >> RECORD_KIND_SHIFT == 0 && r[2] != 0 && r[1] < VT_CAP,
            "{what}"
        );
    }
}

#[test]
fn table_bytes_pick_the_view_table_record_for_its_descriptors() {
    let slot_byte = 0xABC0;
    for field in [VT_REC_STRIDE, VT_REC_ADDR] {
        for (index, want) in [
            (0, slot_byte),
            (NULL, slot_byte),
            (VT_DESC_BASE - 1, slot_byte),
            (VT_DESC_BASE, VT_REC_AT + field),
            (VT_DESC_BASE + 1, VT_REC_AT + field),
            (VT_DESC_BASE + 2 * 7 + 1, VT_REC_AT + 7 * 16 + field),
            (VT_DESC_END - 1, VT_REC_AT + (VT_CAP - 1) * 16 + field),
            // (Not an index the lowering gives: kept inside the records.)
            (u32::MAX, VT_REC_AT + (VT_CAP - 1) * 16 + field),
        ] {
            assert_eq!(
                bindless_table_byte(index, slot_byte, field),
                want,
                "{index}"
            );
        }
    }
    const {
        assert!(VT_REC_AT + (VT_CAP - 1) * 16 + VT_REC_ADDR + 8 <= VT_STRIDES_BYTES);
    }
}

#[test]
fn verify_classes_each_read() {
    use BindlessVerify as C;
    let g = 5;
    let live = |stride: u32, lo: u32, hi: u32| [g, stride, lo, hi];
    let cases: &[(&str, u32, [u32; 3], [u32; 4], u32, [u32; 2], C)] = &[
        (
            "same buffer",
            3,
            rec(1, g),
            live(16, 0x1000, 2),
            16,
            [0x1000, 2],
            C::Ok,
        ),
        (
            "same, bank 1",
            3,
            rec(1, g),
            [g | 1 << 31, 16, 0x1000, 2],
            16,
            [0x1000, 2],
            C::Ok,
        ),
        (
            "another address",
            3,
            rec(1, g),
            live(16, 0x1000, 2),
            16,
            [0x2000, 2],
            C::Wrong,
        ),
        (
            "another stride",
            3,
            rec(1, g),
            live(16, 0x1000, 2),
            8,
            [0x1000, 2],
            C::Wrong,
        ),
        (
            "the slot null",
            3,
            rec(1, g),
            live(16, 0x1000, 2),
            0,
            [0, 0],
            C::Wrong,
        ),
        (
            "a texture",
            3,
            rec(1, g),
            live(0, 0, 0),
            0,
            [0, 0],
            C::Unchecked,
        ),
        (
            "free, slot a buffer",
            3,
            rec(1, g),
            [0; 4],
            16,
            [0x1000, 2],
            C::Missed,
        ),
        (
            "reused, slot a buffer",
            3,
            rec(1, g),
            live(4, 9, 0).map(|w| w + 1),
            16,
            [0x1000, 2],
            C::Missed,
        ),
        (
            "reused, slot null",
            3,
            rec(1, g),
            [g + 1, 0, 0, 0],
            0,
            [0, 0],
            C::Stale,
        ),
        (
            "free, slot null",
            3,
            rec(1, g),
            [1 << 31, 0, 0, 0],
            0,
            [0, 0],
            C::Dead,
        ),
        (
            "CONSTANT",
            3,
            rec(1, 1 << 30 | g),
            live(0, 0, 0),
            0,
            [0, 0],
            C::Other,
        ),
        ("not ours", 3, [0, 1, g], live(0, 0, 0), 0, [0, 0], C::Other),
        ("generation 0", 3, rec(1, 0), [0; 4], 0, [0, 0], C::Other),
        (
            "past the heap",
            NULL,
            rec(1, g),
            live(0, 0, 0),
            0,
            [0, 0],
            C::Other,
        ),
        (
            "past VT_CAP",
            3,
            rec(VT_CAP, g),
            live(0, 0, 0),
            0,
            [0, 0],
            C::Over,
        ),
    ];
    for &(what, slot, r, vt, stride, addr, want) in cases {
        assert_eq!(
            bindless_verify(slot, r, vt, stride, addr, NULL),
            want,
            "{what}"
        );
    }
}

// ---- The lowering's arithmetic on the CPU ----

/// What [`eval`] reads: dword `byte / 4` of root SRV `slot` (none: the read was not expected).
type Mem<'a> = &'a dyn Fn(u8, u32) -> Option<u32>;

/// Bits of an integer type (0 for others).
fn bits(s: &Shader, ty: crate::emit::bitcode::Ty) -> u32 {
    match s.m.types[ty.0 as usize] {
        TypeDef::Int(b) => b,
        _ => 32,
    }
}

/// The value of `v` in a lane whose `threadId` is `input`: the instructions the lowering
/// emits here (integer arithmetic, compares, selects, bitcasts, UMin, raw loads of root SRVs).
fn eval(s: &Shader, v: V, input: u32, mem: Mem, memo: &mut HashMap<V, u32>) -> u32 {
    if let Some(&x) = memo.get(&v) {
        return x;
    }
    let mask = |b: u32| if b >= 32 { u32::MAX } else { (1 << b) - 1 };
    let x = match v {
        V::Const(c) => {
            let (ty, k) = &s.m.consts[c as usize];
            match k {
                Const::Int(x) => (*x as u32) & mask(bits(s, *ty)),
                Const::Undef => 0,
                k => panic!("constant {k:?}"),
            }
        }
        V::Inst(i) => {
            let inst = &s.m.insts[i as usize];
            let b = bits(s, inst.ty);
            let mut e = |v| eval(s, v, input, mem, memo);
            let x = match &inst.op {
                Op::Bin(op, a, c) => {
                    let (a, c) = (e(*a), e(*c));
                    match op {
                        Bin::Add => a.wrapping_add(c),
                        Bin::Sub => a.wrapping_sub(c),
                        Bin::Mul => a.wrapping_mul(c),
                        Bin::Shl => a << (c & 31),
                        Bin::LShr => a >> (c & 31),
                        Bin::And => a & c,
                        Bin::Or => a | c,
                        Bin::Xor => a ^ c,
                        op => panic!("binary {op:?}"),
                    }
                }
                Op::Cmp(p, a, c) => {
                    let (a, c) = (e(*a), e(*c));
                    u32::from(match *p {
                        pred::EQ => a == c,
                        pred::NE => a != c,
                        pred::IUGT => a > c,
                        pred::IUGE => a >= c,
                        pred::IULT => a < c,
                        pred::IULE => a <= c,
                        p => panic!("predicate {p}"),
                    })
                }
                Op::Select(c, t, f) => {
                    if e(*c) & 1 != 0 {
                        e(*t)
                    } else {
                        e(*f)
                    }
                }
                Op::Cast(Cast::Bitcast, a) => e(*a),
                Op::Extract(call, k) => {
                    let V::Inst(ci) = *call else {
                        panic!("extract of {call:?}")
                    };
                    let Op::Call(f, args) = &s.m.insts[ci as usize].op else {
                        panic!("extract of a non-call")
                    };
                    assert_eq!(s.m.funcs[*f as usize].name, "dx.op.rawBufferLoad.f32");
                    let root = s
                        .root_srvs
                        .iter()
                        .find(|r| r.1 == args[1])
                        .map(|r| r.0)
                        .expect("a load from a root SRV");
                    let byte = e(args[2]);
                    let at = byte.wrapping_add(4 * k);
                    mem(root, at).unwrap_or_else(|| panic!("t{root}: an unexpected read at {at}"))
                }
                Op::Call(f, args) => match s.m.funcs[*f as usize].name.as_str() {
                    "dx.op.binary.i32" => {
                        assert_eq!(e(args[0]), 40, "UMin");
                        e(args[1]).min(e(args[2]))
                    }
                    "dx.op.threadId.i32" => input,
                    name => panic!("call {name}"),
                },
                op => panic!("{op:?}"),
            };
            x & mask(b)
        }
        v => panic!("{v:?}"),
    };
    memo.insert(v, x);
    x
}

/// A compute shader whose lane's `threadId` x is the title slot.
fn shader() -> (Shader, usize, V) {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let e = s.entry;
    let zero = s.m.i32(0);
    let i32t = s.t.i32;
    let slot = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    (s, e, slot)
}

/// The `dx.op` calls of `s` named `name`, with their arguments.
fn calls<'a>(s: &'a Shader, name: &str) -> Vec<&'a [V]> {
    s.m.insts
        .iter()
        .filter_map(|i| match &i.op {
            Op::Call(f, args) if s.m.funcs[*f as usize].name == name => Some(&args[..]),
            _ => None,
        })
        .collect()
}

/// The raw loads of `s` from root SRV `slot`.
fn loads_from(s: &Shader, slot: u8) -> usize {
    let h = s.root_srvs.iter().find(|r| r.0 == slot).map(|r| r.1);
    calls(s, "dx.op.rawBufferLoad.f32")
        .iter()
        .filter(|a| Some(a[1]) == h)
        .count()
}

/// A small generator for the cases (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn pick(&mut self, from: &[u32]) -> u32 {
        from[self.next() as usize % from.len()]
    }
}

/// One read's inputs: its slot, the record there, its view table record, the slot's stride
/// and address.
#[derive(Debug, Clone, Copy)]
struct Case {
    slot: u32,
    rec: [u32; 3],
    vt: [u32; 4],
    stride: u32,
    addr: [u32; 2],
}

/// Cases that reach every rule and edge: hand-picked kinds, entries, generations, banks and
/// slots, mixed.
fn cases(n: usize) -> Vec<Case> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let slots = [
        0,
        1,
        5,
        4097,
        NULL - 1,
        NULL,
        NULL + 1,
        VT_DESC_BASE,
        u32::MAX >> 5,
    ];
    let tags = [TAG, TAG, TAG, 0, TAG ^ 1];
    let entries = [0, 1, 1234, VT_CAP - 1, VT_CAP, VT_CAP + 7, u32::MAX];
    let gens = [1, 2, 77, GEN_MASK, 0];
    let kinds = [0, 0, 0, 1, 2, 3];
    (0..n)
        .map(|_| {
            let g = r.pick(&gens);
            let rec = [
                r.pick(&tags),
                r.pick(&entries),
                r.pick(&kinds) << RECORD_KIND_SHIFT | g,
            ];
            // The view table's generation: the record's, another, or free; either bank.
            let vg = match r.next() % 4 {
                0 | 1 => g,
                2 => (g + 1) & GEN_MASK,
                _ => 0,
            };
            let bank = r.next() & 1;
            let fields = [r.pick(&[0, 4, 16]), r.pick(&[0, 0x1000]), r.pick(&[0, 2])];
            let same = r.next() % 3 != 0;
            let (stride, addr) = if same {
                (fields[0], [fields[1], fields[2]])
            } else {
                (r.pick(&[0, 8, 16]), [r.pick(&[0, 0x2000]), r.pick(&[0, 2])])
            };
            Case {
                slot: r.pick(&slots),
                rec,
                vt: [vg | bank << 31, fields[0], fields[1], fields[2]],
                stride,
                addr,
            }
        })
        .collect()
}

/// The memory a case's reads see; any other read is unexpected.
fn memory(c: Case) -> impl Fn(u8, u32) -> Option<u32> {
    move |root, at| {
        let rslot = c.slot.min(NULL - 1);
        let entry = c.rec[1].min(VT_CAP - 1);
        let vt_at = VT_REC_AT + VT_REC_BYTES * entry;
        let sl = c.slot.min(SLOT_STRIDES_COUNT - 1);
        let addr_at = SLOT_ADDRESSES_AT + 8 * sl;
        match root {
            r if r == SLOT_RECORDS && (rslot * 32..rslot * 32 + 12).contains(&at) => {
                Some(c.rec[((at - rslot * 32) / 4) as usize])
            }
            r if r == SLOT_STRIDES && (vt_at..vt_at + 16).contains(&at) => {
                Some(c.vt[((at - vt_at) / 4) as usize])
            }
            r if r == SLOT_STRIDES && at == 4 * sl => Some(c.stride),
            r if r == SLOT_STRIDES && (addr_at..addr_at + 8).contains(&at) => {
                Some(c.addr[((at - addr_at) / 4) as usize])
            }
            _ => None,
        }
    }
}

#[test]
fn the_lowering_gives_the_routes_index() {
    let (mut s, e, slot) = shader();
    let index = emit_index(&mut s, e, slot, false, NULL);
    s.m.terminate(e, Term::Ret);
    // One record and one view table read a site; no counters.
    assert_eq!(loads_from(&s, SLOT_RECORDS), 1);
    assert_eq!(loads_from(&s, SLOT_STRIDES), 1);
    assert!(s.root_uavs.is_empty());
    assert!(calls(&s, "dx.op.atomicBinOp.i32").is_empty());
    let mut routes = HashMap::new();
    for c in cases(4000) {
        let mem = memory(c);
        let got = eval(&s, index, c.slot, &mem, &mut HashMap::new());
        let want = bindless_index(c.slot, c.rec, c.vt[0], NULL);
        assert_eq!(got, want, "{c:x?}");
        assert!(
            got <= NULL || (VT_DESC_BASE..VT_DESC_END).contains(&got),
            "{c:x?}"
        );
        let route = bindless_route(c.slot, c.rec, c.vt[0], NULL);
        *routes.entry(std::mem::discriminant(&route)).or_insert(0u32) += 1;
    }
    assert_eq!(routes.len(), 3, "every route taken: {routes:?}");
}

#[test]
fn verifying_reads_the_slot_and_counts_the_class() {
    let (mut s, e, slot) = shader();
    let index = emit_index(&mut s, e, slot, true, NULL);
    s.m.terminate(e, Term::Ret);
    // The slot as it is (the picture as without the switch).
    assert_eq!(index, slot);
    // The record, then the view table record and the slot's stride and address.
    assert_eq!(loads_from(&s, SLOT_RECORDS), 1);
    assert_eq!(loads_from(&s, SLOT_STRIDES), 3);
    let atomics = calls(&s, "dx.op.atomicBinOp.i32");
    assert_eq!(atomics.len(), 1);
    let uav = s.root_uavs.iter().find(|r| r.0 == SLOT_RECORD_VERIFY);
    let a = atomics[0];
    assert_eq!(Some(a[1]), uav.map(|r| r.1), "into the verify UAV");
    let mut seen = [0u32; BINDLESS_VERIFY_CLASSES as usize];
    for c in cases(4000) {
        let mem = memory(c);
        let mut memo = HashMap::new();
        assert_eq!(eval(&s, a[2], c.slot, &mem, &mut memo), 0, "an add");
        assert_eq!(eval(&s, a[6], c.slot, &mem, &mut memo), 1, "of one");
        let byte = eval(&s, a[3], c.slot, &mem, &mut memo);
        assert_eq!(byte % 4, 0);
        let d = byte / 4 - BINDLESS_VERIFY_AT;
        let want = bindless_verify(c.slot, c.rec, c.vt, c.stride, c.addr, NULL);
        assert_eq!(d % BINDLESS_VERIFY_CLASSES, want as u32, "{c:x?}");
        assert_eq!(d / BINDLESS_VERIFY_CLASSES, c.slot % BINDLESS_VERIFY_COPIES);
        seen[want as usize] += 1;
    }
    assert!(seen.iter().all(|&n| n > 0), "every class reached: {seen:?}");
}

#[test]
fn table_bytes_lower_to_the_view_table_record_when_live() {
    for field in [VT_REC_STRIDE, VT_REC_ADDR] {
        let (mut s, e, index) = shader();
        let slot_byte = s.m.i32(0xABC0);
        let off = emit_table_byte(&mut s, e, index, slot_byte, field);
        assert_eq!(off, slot_byte, "off: nothing emitted");
        let verifying = {
            let _s = Switches::set(true, true);
            emit_table_byte(&mut s, e, index, slot_byte, field)
        };
        assert_eq!(verifying, slot_byte, "verifying: the slot's");
        let byte = {
            let _s = Switches::set(true, false);
            emit_table_byte(&mut s, e, index, slot_byte, field)
        };
        s.m.terminate(e, Term::Ret);
        let none = |_: u8, _: u32| None;
        for i in [
            0,
            NULL,
            VT_DESC_BASE - 1,
            VT_DESC_BASE,
            VT_DESC_BASE + 1,
            VT_DESC_BASE + 2 * 4321 + 1,
            VT_DESC_END - 1,
        ] {
            let got = eval(&s, byte, i, &none, &mut HashMap::new());
            assert_eq!(got, bindless_table_byte(i, 0xABC0, field), "{i}");
        }
    }
}

// ---- Programs lowered ----

mod programs {
    use super::super::super::{Lowered, Parts, lower};
    use super::Switches;
    use crate::emit::shader::{SLOT_RECORDS, SLOT_STRIDES};
    use crate::emit::test_host::valid_spirv;
    use crate::emit::{HostShader, SLOT_RECORD_VERIFY, lower::record_views::LOOKUPS};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    /// A buffer descriptor loaded from the heap (or a table) at s0, loaded through by index
    /// (its stride read by heap index) and stored to LDS so the load is needed.
    const WORDS: [u32; 9] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xE030_2000,
        0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        0xBF81_0000, // s_endpgm
    ];

    fn lowered(root: RootType, views: bool, verify: bool) -> Lowered {
        let _s = Switches::set(views, verify);
        let layout = vec![RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let used = if root == RootType::Table {
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }]
        } else {
            vec![]
        };
        let code: Vec<u8> = WORDS.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15 | 2 << 1,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            geometry: None,
        })
        .unwrap()
    }

    #[test]
    fn heap_and_table_views_read_their_records_and_the_view_table() {
        for root in [RootType::ResourceHeap, RootType::Table] {
            let off = lowered(root, false, false);
            let on = lowered(root, true, false);
            let verify = lowered(root, true, true);
            // The translation changes with each switch (the caches key on it).
            assert_ne!(off.dxil, on.dxil, "{root:?}");
            assert_ne!(on.dxil, verify.dxil, "{root:?}");
            assert_ne!(off.dxil, verify.dxil, "{root:?}");
            // VERIFY alone is nothing.
            assert_eq!(off.dxil, lowered(root, false, true).dxil, "{root:?}");
            assert!(!off.root_srvs.contains(&SLOT_RECORDS), "{root:?}");
            for s in [&on, &verify] {
                for slot in [SLOT_RECORDS, SLOT_STRIDES] {
                    assert!(s.root_srvs.contains(&slot), "{root:?}: {:?}", s.root_srvs);
                }
            }
            assert!(!on.root_uavs.contains(&SLOT_RECORD_VERIFY), "{root:?}");
            assert!(verify.root_uavs.contains(&SLOT_RECORD_VERIFY), "{root:?}");
        }
    }

    #[test]
    fn the_lowerings_have_valid_spirv() {
        for root in [RootType::ResourceHeap, RootType::Table] {
            for (views, verify) in [(false, false), (true, false), (true, true)] {
                let l = lowered(root, views, verify);
                valid_spirv(&HostShader {
                    stage: HwStage::Cs,
                    dxil: l.dxil,
                    user_data: l.user_data,
                    samplers: l.samplers,
                    static_samplers: Vec::new(),
                    root_cbvs: l.root_cbvs,
                    root_srvs: l.root_srvs,
                    root_uavs: l.root_uavs,
                    root_indexed_views: Vec::new(),
                    record_srvs: Vec::new(),
                    half_views: l.half_views,
                })
                .unwrap_or_else(|e| panic!("{root:?} views {views} verify {verify}: {e}"));
            }
        }
    }

    #[test]
    fn a_descriptor_load_is_decoded_once() {
        // The view's handle and its stride (read by its heap index) share one decode, made
        // where the load is (the heap-picked lookup count of `record_views`).
        LOOKUPS.with(|n| n.set([0; 3]));
        let _ = lowered(RootType::ResourceHeap, true, false);
        assert_eq!(LOOKUPS.with(std::cell::Cell::get), [0, 0, 1]);
        LOOKUPS.with(|n| n.set([0; 3]));
        let _ = lowered(RootType::ResourceHeap, false, false);
        assert_eq!(
            LOOKUPS.with(std::cell::Cell::get),
            [0, 0, 0],
            "off: as before"
        );
    }
}
