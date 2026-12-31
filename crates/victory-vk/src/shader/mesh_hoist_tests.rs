//! Tests of [`super::place`]: small mesh modules written in a SPIR-V
//! assembly subset, checked by structure (where the stores went) and by a
//! one-invocation interpreter (every output the original writes ends with
//! the same value, nothing is written before `OpSetMeshOutputsEXT` or out of
//! bounds, the counts are set once with the same values).

use std::collections::HashMap;

use super::{KEY_SALT, Stats, place, place_with_multi, switch_on};

// ------------------------------------------------------------ assembler

/// Opcodes of the subset: (name, opcode, result without a type).
const OPS: &[(&str, u16, bool)] = &[
    ("OpCapability", 17, false),
    ("OpExtension", 10, false),
    ("OpExtInstImport", 11, true),
    ("OpMemoryModel", 14, false),
    ("OpEntryPoint", 15, false),
    ("OpExecutionMode", 16, false),
    ("OpDecorate", 71, false),
    ("OpTypeVoid", 19, true),
    ("OpTypeBool", 20, true),
    ("OpTypeInt", 21, true),
    ("OpTypeFloat", 22, true),
    ("OpTypeVector", 23, true),
    ("OpTypeArray", 28, true),
    ("OpTypePointer", 32, true),
    ("OpTypeFunction", 33, true),
    ("OpConstant", 43, false),
    ("OpVariable", 59, false),
    ("OpFunction", 54, false),
    ("OpFunctionEnd", 56, false),
    ("OpLabel", 248, true),
    ("OpLoad", 61, false),
    ("OpStore", 62, false),
    ("OpAccessChain", 65, false),
    ("OpIAdd", 128, false),
    ("OpIMul", 132, false),
    ("OpULessThan", 176, false),
    ("OpBitwiseAnd", 199, false),
    ("OpBitcast", 124, false),
    ("OpPhi", 245, false),
    ("OpSelectionMerge", 247, false),
    ("OpLoopMerge", 246, false),
    ("OpBranch", 249, false),
    ("OpBranchConditional", 250, false),
    ("OpReturn", 253, false),
    ("OpControlBarrier", 224, false),
    ("OpSetMeshOutputsEXT", 5295, false),
    ("OpGroupNonUniformBroadcastFirst", 338, false),
];

/// Named enumerants of the subset.
const NAMES: &[(&str, u32)] = &[
    ("Shader", 1),
    ("MeshShadingEXT", 5283),
    ("GroupNonUniform", 61),
    ("Logical", 0),
    ("GLSL450", 1),
    ("MeshEXT", 5365),
    ("GLCompute", 5),
    ("LocalSize", 17),
    ("OutputVertices", 26),
    ("OutputPrimitivesEXT", 5270),
    ("OutputTrianglesEXT", 5298),
    ("BuiltIn", 11),
    ("Location", 30),
    ("Position", 0),
    ("ClipDistance", 3),
    ("LocalInvocationIndex", 29),
    ("Input", 1),
    ("Output", 3),
    ("Private", 6),
    ("None", 0),
];

fn asm(src: &str) -> Vec<u32> {
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut body = Vec::new();
    let mut id = |n: &str| -> u32 {
        let next = ids.len() as u32 + 1;
        *ids.entry(n.to_owned()).or_insert(next)
    };
    for line in src.lines() {
        let line = line.split(';').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let (res, rest) = match line.split_once(" = ") {
            Some((r, rest)) => (Some(r.trim()), rest.trim()),
            None => (None, line),
        };
        let mut toks: Vec<String> = Vec::new();
        let mut rest = rest;
        while !rest.is_empty() {
            rest = rest.trim_start();
            if let Some(s) = rest.strip_prefix('"') {
                let end = s.find('"').unwrap();
                toks.push(format!("\"{}", &s[..end]));
                rest = &s[end + 1..];
            } else {
                let end = rest.find(' ').unwrap_or(rest.len());
                toks.push(rest[..end].to_owned());
                rest = &rest[end..];
            }
        }
        let &(_, opcode, typeless) = OPS
            .iter()
            .find(|o| o.0 == toks[0])
            .unwrap_or_else(|| panic!("op {}", toks[0]));
        let mut args = Vec::new();
        for t in &toks[1..] {
            if let Some(s) = t.strip_prefix('"') {
                let mut bytes = s.as_bytes().to_vec();
                bytes.push(0);
                while bytes.len() % 4 != 0 {
                    bytes.push(0);
                }
                args.extend(
                    bytes
                        .chunks(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
                );
            } else if t.starts_with('%') {
                args.push(id(t));
            } else if let Some(&(_, v)) = NAMES.iter().find(|n| n.0 == t) {
                args.push(v);
            } else {
                args.push(t.parse().unwrap_or_else(|_| panic!("operand {t}")));
            }
        }
        let words = match res {
            Some(r) if typeless => [vec![id(r)], args].concat(),
            Some(r) => {
                let mut w = vec![args[0], id(r)];
                w.extend_from_slice(&args[1..]);
                w
            }
            None => args,
        };
        body.push(((words.len() as u32 + 1) << 16) | u32::from(opcode));
        body.extend(words);
    }
    let bound = ids.len() as u32 + 1;
    [vec![0x0723_0203, 0x0001_0600, 0, bound, 0], body].concat()
}

/// A mesh module with `local` invocations and `verts` vertex slots around
/// `body` (the function's blocks). `%in` is an input word (`Input`, so its
/// loads are pure), `%mem` stands for memory (`Private`: its loads are not).
fn mesh(local: u32, verts: u32, body: &str) -> Vec<u32> {
    let src = format!(
        r#"
OpCapability Shader
OpCapability MeshShadingEXT
OpCapability GroupNonUniform
OpExtension "SPV_EXT_mesh_shader"
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint MeshEXT %main "main" %lii %in %mem %pos %attr %clip
OpExecutionMode %main LocalSize {local} 1 1
OpExecutionMode %main OutputVertices {verts}
OpExecutionMode %main OutputPrimitivesEXT {verts}
OpExecutionMode %main OutputTrianglesEXT
OpDecorate %lii BuiltIn LocalInvocationIndex
OpDecorate %pos BuiltIn Position
OpDecorate %clip BuiltIn ClipDistance
OpDecorate %attr Location 0
OpDecorate %in Location 5
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%fn = OpTypeFunction %void
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%c3 = OpConstant %uint 3
%c7 = OpConstant %uint 7
%c63 = OpConstant %uint 63
%c64 = OpConstant %uint 64
%c264 = OpConstant %uint 264
%cv = OpConstant %uint {verts}
%arr_v4 = OpTypeArray %v4float %cv
%arr_u = OpTypeArray %uint %cv
%arr1 = OpTypeArray %float %c1
%arr_clip = OpTypeArray %arr1 %cv
%p_in_uint = OpTypePointer Input %uint
%p_priv_uint = OpTypePointer Private %uint
%p_out_arr_v4 = OpTypePointer Output %arr_v4
%p_out_arr_u = OpTypePointer Output %arr_u
%p_out_arr_clip = OpTypePointer Output %arr_clip
%p_out_float = OpTypePointer Output %float
%p_out_uint = OpTypePointer Output %uint
%lii = OpVariable %p_in_uint Input
%in = OpVariable %p_in_uint Input
%mem = OpVariable %p_priv_uint Private
%pos = OpVariable %p_out_arr_v4 Output
%attr = OpVariable %p_out_arr_u Output
%clip = OpVariable %p_out_arr_clip Output
%main = OpFunction %void None %fn
{body}
OpFunctionEnd
"#
    );
    asm(&src)
}

// ---------------------------------------------------------- interpreter

struct Insts {
    globals: Vec<Vec<u32>>,
    blocks: Vec<(u32, Vec<Vec<u32>>)>,
}

fn split(words: &[u32]) -> Insts {
    let mut all = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        all.push(words[at..at + n].to_vec());
        at += n;
    }
    let f = all.iter().position(|i| i[0] & 0xffff == 54).unwrap();
    let mut blocks: Vec<(u32, Vec<Vec<u32>>)> = Vec::new();
    for i in &all[f + 1..] {
        match i[0] & 0xffff {
            248 => blocks.push((i[1], Vec::new())),
            56 => break,
            _ => blocks.last_mut().unwrap().1.push(i.clone()),
        }
    }
    Insts {
        globals: all[..f].to_vec(),
        blocks,
    }
}

#[derive(Debug, Default)]
struct Run {
    /// (variable, indices) -> last value written.
    outputs: HashMap<(u32, Vec<u32>), u32>,
    counts: Vec<(u32, u32)>,
    before_counts: bool,
    out_of_bounds: bool,
}

/// One invocation (`lane`, with `%in` = `input`) of a module from [`mesh`].
fn run(words: &[u32], lane: u32, input: u32) -> Run {
    let m = split(words);
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut storage: HashMap<u32, u32> = HashMap::new();
    let mut builtin: HashMap<u32, u32> = HashMap::new();
    let mut located: HashMap<u32, u32> = HashMap::new();
    let mut array_len: HashMap<u32, u32> = HashMap::new();
    let mut pointee: HashMap<u32, u32> = HashMap::new();
    let mut var_ptr: HashMap<u32, u32> = HashMap::new();
    for i in &m.globals {
        match i[0] & 0xffff {
            43 => {
                consts.insert(i[2], i[3]);
            }
            59 => {
                storage.insert(i[2], i[3]);
                var_ptr.insert(i[2], i[1]);
            }
            71 if i[2] == 11 => {
                builtin.insert(i[1], i[3]);
            }
            71 if i[2] == 30 => {
                located.insert(i[1], i[3]);
            }
            28 => {
                array_len.insert(i[1], consts[&i[3]]);
            }
            32 => {
                pointee.insert(i[1], i[3]);
            }
            _ => {}
        }
    }
    let label: HashMap<u32, usize> = m.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut vals: HashMap<u32, u32> = HashMap::new();
    let mut ptrs: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut r = Run::default();
    let (mut b, mut prev) = (0usize, 0u32);
    for _step in 0..100_000 {
        let (lbl, insts) = &m.blocks[b];
        let v = |vals: &HashMap<u32, u32>, id: u32| -> u32 {
            *vals
                .get(&id)
                .or_else(|| consts.get(&id))
                .unwrap_or_else(|| panic!("%{id} used before it is made"))
        };
        // Phis at once, from the edge taken.
        let phis: Vec<(u32, u32)> = insts
            .iter()
            .filter(|i| i[0] & 0xffff == 245)
            .map(|i| {
                let k = i[3..]
                    .chunks(2)
                    .find(|c| c[1] == prev)
                    .unwrap_or_else(|| panic!("phi %{} has no edge from %{prev}", i[2]));
                (i[2], v(&vals, k[0]))
            })
            .collect();
        vals.extend(phis);
        let mut next = None;
        for i in insts {
            let o = i[0] & 0xffff;
            let x = |k: usize| v(&vals, i[k]);
            let res = match o {
                245 | 246 | 247 | 224 => None,
                61 => {
                    let p = i[3];
                    Some(if builtin.get(&p) == Some(&29) {
                        lane
                    } else if located.get(&p) == Some(&5) {
                        input
                    } else if storage.get(&p) == Some(&6) {
                        input ^ 0x5a5a
                    } else {
                        panic!("load of %{p}")
                    })
                }
                65 => {
                    let idx: Vec<u32> = i[4..].iter().map(|&a| v(&vals, a)).collect();
                    ptrs.insert(i[2], (i[3], idx));
                    None
                }
                62 => {
                    let (var, idx) = ptrs[&i[1]].clone();
                    if storage.get(&var) == Some(&3) {
                        if r.counts.is_empty() {
                            r.before_counts = true;
                        }
                        let len = array_len[&pointee[&var_ptr[&var]]];
                        if idx[0] >= len {
                            r.out_of_bounds = true;
                        }
                        r.outputs.insert((var, idx), x(2));
                    }
                    None
                }
                5295 => {
                    r.counts.push((x(1), x(2)));
                    None
                }
                128 => Some(x(3).wrapping_add(x(4))),
                132 => Some(x(3).wrapping_mul(x(4))),
                176 => Some(u32::from(x(3) < x(4))),
                199 => Some(x(3) & x(4)),
                124 => Some(x(3)),
                338 => Some(x(4)),
                249 => {
                    next = Some(i[1]);
                    None
                }
                250 => {
                    next = Some(if x(1) != 0 { i[2] } else { i[3] });
                    None
                }
                253 => return r,
                _ => panic!("op {o} not interpreted"),
            };
            if let Some(val) = res {
                vals.insert(i[2], val);
            }
        }
        prev = *lbl;
        b = label[&next.expect("a block ends in a branch")];
    }
    panic!("the invocation did not finish")
}

/// The pass on `words` keeps every invocation's outputs: checked for each
/// lane of `local` with each of `inputs`.
fn same_outputs(before: &[u32], after: &[u32], local: u32, inputs: &[u32]) {
    for &input in inputs {
        for lane in 0..local {
            let a = run(before, lane, input);
            let b = run(after, lane, input);
            assert!(
                !a.before_counts && !a.out_of_bounds,
                "the test module itself"
            );
            assert_eq!(a.counts, b.counts, "lane {lane} input {input}: counts");
            assert_eq!(b.counts.len(), 1, "counts set once");
            assert!(
                !b.before_counts,
                "lane {lane} input {input}: written before the counts"
            );
            assert!(!b.out_of_bounds, "lane {lane} input {input}: out of bounds");
            for (slot, val) in &a.outputs {
                assert_eq!(
                    b.outputs.get(slot),
                    Some(val),
                    "lane {lane} input {input}: slot {slot:?}"
                );
            }
            for slot in b.outputs.keys() {
                // Extra writes only to the invocation's own slot (it was
                // undefined in the original).
                assert_eq!(slot.1[0], lane, "lane {lane} wrote another lane's slot");
            }
        }
    }
}

/// Word offsets of every instruction with opcode `op`, in module order.
fn find(words: &[u32], op: u16) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        if words[at] & 0xffff == u32::from(op) {
            out.push(at);
        }
        at += (words[at] >> 16) as usize;
    }
    out
}

/// The function's first block.
fn entry_label(words: &[u32]) -> u32 {
    words[find(words, 248)[0] + 1]
}

/// The label of the block holding the word at `at`.
fn block_of(words: &[u32], at: usize) -> u32 {
    let mut label = 0;
    let mut k = 5;
    while k <= at {
        if words[k] & 0xffff == 248 {
            label = words[k + 1];
        }
        k += (words[k] >> 16) as usize;
    }
    label
}

/// Word offsets of the stores to output variables.
fn output_stores(words: &[u32]) -> Vec<usize> {
    let m = split(words);
    let outs: Vec<u32> = m
        .globals
        .iter()
        .filter(|i| i[0] & 0xffff == 59 && i[3] == 3)
        .map(|i| i[2])
        .collect();
    let chains: Vec<u32> = m
        .blocks
        .iter()
        .flat_map(|b| &b.1)
        .filter(|i| i[0] & 0xffff == 65 && outs.contains(&i[3]))
        .map(|i| i[2])
        .collect();
    find(words, 62)
        .into_iter()
        .filter(|&at| chains.contains(&words[at + 1]))
        .collect()
}

const INPUTS: &[u32] = &[0, 3, 63, 64, 70, 200];

// --------------------------------------------------------------- tests

/// The console's shape: values made before a barrier, exported after it
/// under the lane guard, one of them zero on the "no vertex" edge. 128
/// invocations, 64 slots: the copies keep a `lane < 64` guard.
#[test]
fn stores_move_above_the_barrier_with_their_zero_edge_and_lane_guard() {
    let before = mesh(
        128,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
%w = OpIAdd %uint %v %x
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %w %then
%q = OpPhi %uint %c7 %entry %v %then
OpControlBarrier %c2 %c2 %c264
%g = OpULessThan %bool %l %c64
OpSelectionMerge %e None
OpBranchConditional %g %st %e
%st = OpLabel
%f = OpBitcast %float %p
%a0 = OpAccessChain %p_out_float %pos %l %c0
OpStore %a0 %f
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %q
OpBranch %e
%e = OpLabel
OpReturn
"#,
    );
    let (after, stats) = place(&before).expect("placed");
    assert_eq!(
        stats,
        Stats {
            stores: 2,
            placements: 4,
            guarded: 4,
            kept: 0,
            set_moved: true,
        }
    );
    let barrier = find(&after, 224)[0];
    let stores = output_stores(&after);
    assert_eq!(stores.len(), 4);
    assert!(
        stores.iter().all(|&s| s < barrier),
        "every output store above the barrier"
    );
    // Each copy sits behind `lane < 64` (the arrays' length): two new
    // compares with 64 (one a block of copies: entry's zero edges, then's).
    let lt64 = |w: &[u32]| {
        let c64: Vec<u32> = find(w, 43)
            .into_iter()
            .filter(|&k| w[k + 3] == 64)
            .map(|k| w[k + 2])
            .collect();
        find(w, 176)
            .into_iter()
            .filter(|&k| c64.contains(&w[k + 4]))
            .count()
    };
    let guards = lt64(&after) - lt64(&before);
    assert_eq!(
        guards, 2,
        "one guard per block of copies (entry's zero edge, then)"
    );
    same_outputs(&before, &after, 128, INPUTS);
}

/// Title shape: `OpSetMeshOutputsEXT` late, its counts a subgroup broadcast
/// of a value made early. It moves up with its computation, and the stores
/// follow it above the barrier.
#[test]
fn the_counts_move_up_with_their_broadcast_and_the_stores_follow() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
%x = OpLoad %uint %in
%n = OpBitwiseAnd %uint %x %c63
%ok = OpULessThan %bool %l %n
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
%k = OpLoad %uint %mem
%w = OpIAdd %uint %v %k
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %w %then
OpControlBarrier %c2 %c2 %c264
%nb = OpGroupNonUniformBroadcastFirst %uint %c3 %n
%nv = OpIAdd %uint %nb %c1
OpSetMeshOutputsEXT %nv %nb
%g = OpULessThan %bool %l %nv
OpSelectionMerge %e None
OpBranchConditional %g %st %e
%st = OpLabel
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %p
OpBranch %e
%e = OpLabel
OpReturn
"#,
    );
    let (after, stats) = place(&before).expect("placed");
    assert!(stats.set_moved);
    assert_eq!((stats.stores, stats.placements, stats.guarded), (1, 2, 0));
    let barrier = find(&after, 224)[0];
    let set = find(&after, 5295)[0];
    let broadcast = find(&after, 338)[0];
    let stores = output_stores(&after);
    assert!(
        broadcast < set && set < barrier,
        "the counts and their broadcast moved up"
    );
    assert!(stores.iter().all(|&s| set < s && s < barrier));
    // In the entry block, which every invocation runs.
    assert_eq!(block_of(&after, set), entry_label(&after));
    same_outputs(&before, &after, 64, INPUTS);
}

/// Counts made from a phi can go no higher than that phi's block, which is
/// below every place the stored value could be written: nothing moves.
#[test]
fn nothing_goes_above_counts_that_cannot_move() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
%x = OpLoad %uint %in
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %v %then
%k = OpPhi %uint %c1 %entry %c64 %then
OpControlBarrier %c2 %c2 %c264
%kb = OpGroupNonUniformBroadcastFirst %uint %c3 %k
OpSetMeshOutputsEXT %kb %kb
%g = OpULessThan %bool %l %kb
OpSelectionMerge %e None
OpBranchConditional %g %st %e
%st = OpLabel
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %p
OpBranch %e
%e = OpLabel
OpReturn
"#,
    );
    assert!(place(&before).is_none());
}

/// A value made before a loop is written before it; a value carried by the
/// loop (its header's phi) stays where it was. No copy goes into the loop.
#[test]
fn no_store_goes_into_a_loop() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%v = OpLoad %uint %mem
OpBranch %h
%h = OpLabel
%i = OpPhi %uint %c0 %entry %i2 %body
%acc = OpPhi %uint %c1 %entry %acc2 %body
%c = OpULessThan %bool %i %x
OpLoopMerge %exit %body None
OpBranchConditional %c %body %exit
%body = OpLabel
%acc2 = OpIAdd %uint %acc %l
%i2 = OpIAdd %uint %i %c1
OpBranch %h
%exit = OpLabel
OpControlBarrier %c2 %c2 %c264
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %v
%f = OpBitcast %float %acc
%a0 = OpAccessChain %p_out_float %pos %l %c0
OpStore %a0 %f
OpReturn
"#,
    );
    let (after, stats) = place(&before).expect("placed");
    assert_eq!((stats.stores, stats.placements, stats.kept), (1, 1, 1));
    let entry = entry_label(&after);
    let stores = output_stores(&after);
    let barrier = find(&after, 224)[0];
    let placed: Vec<usize> = stores.iter().copied().filter(|&s| s < barrier).collect();
    assert_eq!(placed.len(), 1);
    assert_eq!(
        block_of(&after, placed[0]),
        entry,
        "before the loop, not in it"
    );
    same_outputs(&before, &after, 64, &[0, 1, 5]);
}

/// Two incoming values made in the same block: their copies there would
/// clash (the later one would win on both edges), so each goes to the end of
/// its own predecessor.
#[test]
fn clashing_edges_fall_back_to_their_predecessors() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%v1 = OpIMul %uint %l %c3
%v2 = OpIAdd %uint %l %x
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %a %b
%a = OpLabel
OpBranch %m
%b = OpLabel
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %v1 %a %v2 %b
OpControlBarrier %c2 %c2 %c264
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %p
OpReturn
"#,
    );
    let (after, stats) = place(&before).expect("placed");
    assert_eq!((stats.stores, stats.placements), (1, 2));
    let entry = entry_label(&after);
    let blocks: Vec<u32> = output_stores(&after)
        .into_iter()
        .map(|s| block_of(&after, s))
        .collect();
    assert_eq!(blocks.len(), 2);
    assert!(!blocks.contains(&entry));
    assert_ne!(blocks[0], blocks[1]);
    same_outputs(&before, &after, 64, INPUTS);
}

/// Outputs another store or a load also touches are left alone: a read back,
/// a second writer of the slot, an index other than the invocation's own.
#[test]
fn shared_or_read_outputs_stay() {
    let shape = |extra_entry: &str, extra_store: &str, index: &str| {
        mesh(
            64,
            64,
            &format!(
                r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%j = OpIAdd %uint %l %c1
%ok = OpULessThan %bool %l %x
{extra_entry}
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %v %then
OpControlBarrier %c2 %c2 %c264
%a1 = OpAccessChain %p_out_uint %attr {index}
OpStore %a1 %p
{extra_store}
OpReturn
"#
            ),
        )
    };
    // The plain shape moves.
    assert!(place(&shape("", "", "%l")).is_some());
    // A second writer of the same slot (an early zero).
    let zero = "%z = OpAccessChain %p_out_uint %attr %l\nOpStore %z %c0";
    assert!(place(&shape(zero, "", "%l")).is_none());
    // The output read back.
    assert!(place(&shape("", "%r = OpLoad %uint %a1", "%l")).is_none());
    // Not the invocation's own slot.
    assert!(place(&shape("", "", "%j")).is_none());
}

/// The emitter writes `ClipDistance` twice in a row: the copies count as one
/// store and both go.
#[test]
fn identical_duplicate_stores_count_once() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %v %then
OpControlBarrier %c2 %c2 %c264
%f = OpBitcast %float %p
%a0 = OpAccessChain %p_out_float %clip %l %c0
OpStore %a0 %f
%a1 = OpAccessChain %p_out_float %clip %l %c0
OpStore %a1 %f
OpReturn
"#,
    );
    let (after, stats) = place(&before).expect("placed");
    assert_eq!((stats.stores, stats.placements), (1, 2));
    assert_eq!(output_stores(&after).len(), 2);
    same_outputs(&before, &after, 64, INPUTS);
}

/// Once placed, a slot has several writers, so a second pass leaves it.
#[test]
fn a_second_pass_changes_nothing() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %v %then
OpControlBarrier %c2 %c2 %c264
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %p
OpReturn
"#,
    );
    let (after, _) = place(&before).expect("placed");
    assert!(place(&after).is_none());
}

/// Only mesh modules: a compute module with the same body is left alone.
#[test]
fn other_stages_are_untouched() {
    let module = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%x = OpLoad %uint %in
%ok = OpULessThan %bool %l %x
OpSelectionMerge %m None
OpBranchConditional %ok %then %m
%then = OpLabel
%v = OpIMul %uint %l %c3
OpBranch %m
%m = OpLabel
%p = OpPhi %uint %c0 %entry %v %then
%a1 = OpAccessChain %p_out_uint %attr %l
OpStore %a1 %p
OpReturn
"#,
    );
    assert!(place(&module).is_some());
    // The same words with the execution model made GLCompute.
    let mut compute = module.clone();
    let ep = find(&compute, 15)[0];
    compute[ep + 1] = 5;
    assert!(place(&compute).is_none());
    // Not SPIR-V.
    assert!(place(&[1, 2, 3]).is_none());
}

/// `VICTORY_SHADER_MESH_HOIST`: on unless `0`; the key salt marks the pass.
#[test]
fn the_switch_and_its_key() {
    assert!(switch_on(None));
    assert!(switch_on(Some("1")));
    assert!(switch_on(Some("")));
    assert!(!switch_on(Some("0")));
    assert!(!switch_on(Some(" 0 ")));
    assert!(KEY_SALT.starts_with(' ') && KEY_SALT.len() > 1);
    assert_eq!(KEY_SALT, " mesh-hoist-v2");
}

/// Multi-leaf pure SSA trees (2-leaf add and 3-leaf mul+add across blocks)
/// hoist above a barrier when `multi = true` and stay pinned when `multi = false`.
#[test]
fn multi_leaf_two_and_three_leaf_trees_hoist_above_barrier() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%a = OpLoad %uint %in
%b = OpLoad %uint %mem
%sum2 = OpIAdd %uint %a %b
%prod = OpIMul %uint %sum2 %l
%sum3 = OpIAdd %uint %prod %c7
OpBranch %mid
%mid = OpLabel
OpControlBarrier %c2 %c2 %c264
OpBranch %tail
%tail = OpLabel
%ac = OpAccessChain %p_out_uint %attr %l
OpStore %ac %sum3
OpReturn
"#,
    );
    // Single-leaf mode refuses the 3-leaf tree.
    assert!(place_with_multi(&before, false).is_none());
    // Multi-leaf mode hoists it before the barrier (into %entry).
    let (after, stats) = place_with_multi(&before, true).expect("multi-leaf hoisted");
    assert_eq!((stats.stores, stats.placements), (1, 1));
    let bar = find(&after, 224)[0];
    let store = output_stores(&after)[0];
    assert!(
        store < bar,
        "store ({store}) should precede barrier ({bar})"
    );
    same_outputs(&before, &after, 64, INPUTS);
}

/// Diamond DAG sharing a sub-expression `%s = OpIAdd %a %b` clones `%s` once,
/// without duplicating instructions.
#[test]
fn multi_leaf_dag_diamond_deduplicates_shared_nodes() {
    let before = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%a = OpLoad %uint %in
%s = OpIAdd %uint %a %l
%r = OpIMul %uint %s %s
OpBranch %tail
%tail = OpLabel
OpControlBarrier %c2 %c2 %c264
%ac = OpAccessChain %p_out_uint %attr %l
OpStore %ac %r
OpReturn
"#,
    );
    assert!(place_with_multi(&before, false).is_none());
    let (after, stats) = place_with_multi(&before, true).expect("diamond hoisted");
    assert_eq!((stats.stores, stats.placements), (1, 1));
    // Original OpIAdd stays + 1 cloned OpIAdd in hoisted copy = 2 total (not 3).
    assert_eq!(
        find(&after, 128).len(),
        2,
        "diamond OpIAdd must not be duplicated"
    );
    let bar = find(&after, 224)[0];
    let store = output_stores(&after)[0];
    assert!(store < bar, "store should precede barrier");
    same_outputs(&before, &after, 64, INPUTS);
}

/// A multi-leaf store places after the deepest leaf (by dominator depth) and
/// respects `OpSetMeshOutputsEXT` ordering.
#[test]
fn multi_leaf_clamps_to_deepest_leaf_and_after_set_mesh_outputs() {
    // Leaf 1 (%a) in %entry (depth 0), leaf 2 (%b) in %b1 (depth 1),
    // barrier in %b2 (depth 2), store in %b3 (depth 3): must hoist to %b1
    // (after %b, before %b2's barrier).
    let hoist_to_b1 = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
OpSetMeshOutputsEXT %c64 %c64
%a = OpLoad %uint %in
OpBranch %b1
%b1 = OpLabel
%b = OpLoad %uint %mem
%v = OpIAdd %uint %a %b
OpBranch %b2
%b2 = OpLabel
OpControlBarrier %c2 %c2 %c264
OpBranch %b3
%b3 = OpLabel
%ac = OpAccessChain %p_out_uint %attr %l
OpStore %ac %v
OpReturn
"#,
    );
    let (after, stats) = place_with_multi(&hoist_to_b1, true).expect("hoisted to b1");
    assert_eq!((stats.stores, stats.placements), (1, 1));
    let m = split(&after);
    assert!(
        m.blocks[1].1.iter().any(|i| i[0] & 0xffff == 62),
        "store must land in deepest leaf block %b1"
    );
    assert!(
        !m.blocks[0].1.iter().any(|i| i[0] & 0xffff == 62),
        "store must not hoist above %b1 where leaf %b is defined"
    );
    same_outputs(&hoist_to_b1, &after, 64, INPUTS);

    // `OpSetMeshOutputsEXT` uses `%b` (made in %b1): `move_set` hoists it to
    // %b1 right after `%b`, and the multi-leaf store clamps to %b1 after it
    // (never into %entry above `%b` or before `OpSetMeshOutputsEXT`).
    let pinned_by_set = mesh(
        64,
        64,
        r#"
%entry = OpLabel
%l = OpLoad %uint %lii
%a = OpLoad %uint %in
OpBranch %b1
%b1 = OpLabel
%b = OpLoad %uint %mem
%v = OpIAdd %uint %a %b
OpBranch %b2
%b2 = OpLabel
OpSetMeshOutputsEXT %b %c64
%ac = OpAccessChain %p_out_uint %attr %l
OpStore %ac %v
OpReturn
"#,
    );
    let (after, stats) = place_with_multi(&pinned_by_set, true).expect("hoisted after moved set");
    assert!(stats.set_moved);
    assert_eq!((stats.stores, stats.placements), (1, 1));
    let set_pos = find(&after, 5295)[0];
    let store_pos = output_stores(&after)[0];
    assert!(
        store_pos > set_pos,
        "store ({store_pos}) must remain after OpSetMeshOutputsEXT ({set_pos})"
    );
    let m = split(&after);
    assert!(
        !m.blocks[0].1.iter().any(|i| i[0] & 0xffff == 62),
        "store must not hoist above %b1"
    );
    same_outputs(&pinned_by_set, &after, 64, INPUTS);
}
