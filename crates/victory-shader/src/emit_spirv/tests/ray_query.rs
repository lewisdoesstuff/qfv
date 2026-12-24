//! Ray queries (`SPV_KHR_ray_query`): what the emitter declares and calls for them.

use super::*;

// ---- Ray queries (SPV_KHR_ray_query) ----

fn has_extension(words: &[u32], name: &str) -> bool {
    insts_of(words)
        .iter()
        .any(|i| i.op == OP_EXTENSION && string_of(&i.words[1..]) == name)
}

fn fconst(s: &mut Shader, v: f32) -> V {
    s.m.f32(v.to_bits())
}

/// `dst[byte / 4] = value` through a root UAV (`float`: as `f32`, else `i32`).
fn store_word(s: &mut Shader, dst: V, byte: u32, value: V, float: bool) {
    let e = s.entry;
    let (void, i32t, f32t) = (s.t.void, s.t.i32, s.t.f32);
    let byte = s.m.i32(byte);
    let (undef_i, undef_f) = (s.m.undef(i32t), s.m.undef(f32t));
    let (mask, align) = (s.m.i8(1), s.m.i32(4));
    if float {
        s.op(
            e,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void,
            140,
            &[
                dst, byte, undef_i, value, undef_f, undef_f, undef_f, mask, align,
            ],
        );
    } else {
        s.op(
            e,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[
                dst, byte, undef_i, value, undef_i, undef_i, undef_i, mask, align,
            ],
        );
    }
}

/// A compute shader that traces one inline ray (`RayQuery<template_flags>`, ray flags 0x20,
/// mask 0xff) and stores what the query reports to the root UAV `u1`: its status, the
/// instance index and ID, the hit distance, one matrix element, one barycentric, the front
/// face, and the candidate's type and distance.
///
/// The TLAS is the view-heap slot 7 (resource kind 16, `NonUniform`) when `heap`, else the
/// address in the root SRV `t0`.
fn ray_query_compute(heap: bool, template_flags: u32) -> Vec<u32> {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (i32t, f32t, i1t, void) = (s.t.i32, s.t.f32, s.t.i1, s.t.void);

    let tlas = if heap {
        let slot = s.m.i32(7);
        s.heap_handle(e, slot, false, true, (16, 0))
    } else {
        s.root_srv_handle(0)
    };
    let dst = s.root_uav_handle(1);

    let flags = s.m.i32(template_flags);
    let q = s.op(e, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
    let (ray_flags, mask) = (s.m.i32(0x20), s.m.i32(0xff));
    let o = [
        fconst(&mut s, 1.0),
        fconst(&mut s, 2.0),
        fconst(&mut s, 3.0),
    ];
    let d = [
        fconst(&mut s, 0.0),
        fconst(&mut s, 0.0),
        fconst(&mut s, 1.0),
    ];
    let (tmin, tmax) = (fconst(&mut s, 0.25), fconst(&mut s, 100.0));
    s.op(
        e,
        "rayQuery_TraceRayInline",
        Attr::NoUnwind,
        void,
        179,
        &[
            q, tlas, ray_flags, mask, o[0], o[1], o[2], tmin, d[0], d[1], d[2], tmax,
        ],
    );
    let more = s.op(e, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, 180, &[q]);
    let (one, zero) = (s.m.i32(1), s.m.i32(0));
    let more = s.m.select(e, more, one, zero);

    let cand_type = s.op(
        e,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32t,
        185,
        &[q],
    );
    let cand_t = s.op(
        e,
        "rayQuery_StateScalar.f32",
        Attr::ReadOnly,
        f32t,
        199,
        &[q],
    );
    s.op(
        e,
        "rayQuery_CommitNonOpaqueTriangleHit",
        Attr::NoUnwind,
        void,
        182,
        &[q],
    );
    s.op(e, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[q]);

    let status = s.op(
        e,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32t,
        184,
        &[q],
    );
    let inst_index = s.op(
        e,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32t,
        207,
        &[q],
    );
    let inst_id = s.op(
        e,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32t,
        208,
        &[q],
    );
    let t_hit = s.op(
        e,
        "rayQuery_StateScalar.f32",
        Attr::ReadOnly,
        f32t,
        200,
        &[q],
    );
    // `CommittedObjectToWorld3x4()[1][2]`: row 1, column 2.
    let (row, col) = (s.m.i32(1), s.m.i8(2));
    let m12 = s.op(
        e,
        "rayQuery_StateMatrix.f32",
        Attr::ReadOnly,
        f32t,
        188,
        &[q, row, col],
    );
    let comp = s.m.i8(1);
    let bary_y = s.op(
        e,
        "rayQuery_StateVector.f32",
        Attr::ReadOnly,
        f32t,
        194,
        &[q, comp],
    );
    let front = s.op(e, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, 192, &[q]);
    let front = s.m.select(e, front, one, zero);

    store_word(&mut s, dst, 0, more, false);
    store_word(&mut s, dst, 4, status, false);
    store_word(&mut s, dst, 8, inst_index, false);
    store_word(&mut s, dst, 12, inst_id, false);
    store_word(&mut s, dst, 16, t_hit, true);
    store_word(&mut s, dst, 20, m12, true);
    store_word(&mut s, dst, 24, bary_y, true);
    store_word(&mut s, dst, 28, front, false);
    store_word(&mut s, dst, 32, cand_type, false);
    store_word(&mut s, dst, 36, cand_t, true);
    s.m.terminate(e, Term::Ret);

    let layout = SpirvLayout {
        root_views: if heap {
            vec![(1, SpirvRootViewKind::Uav)]
        } else {
            vec![(0, SpirvRootViewKind::Srv), (1, SpirvRootViewKind::Uav)]
        },
        ..SpirvLayout::default()
    };
    compile(&mut s, &layout)
}

/// What both TLAS sources share: one query, its lowering, and the declarations it needs.
fn assert_ray_query_lowering(words: &[u32]) {
    assert_eq!(entry_model(words), Some(EXEC_GL_COMPUTE));
    assert!(
        has_capability(words, CAP_RAY_QUERY_KHR),
        "RayQueryKHR capability"
    );
    assert!(
        has_extension(words, EXT_SPV_KHR_RAY_QUERY),
        "SPV_KHR_ray_query extension"
    );
    assert_eq!(count_op(words, OP_TYPE_RAY_QUERY_KHR), 1);
    assert_eq!(count_op(words, OP_TYPE_ACCELERATION_STRUCTURE_KHR), 1);
    // One query variable, in the entry block (the validator checks the placement).
    let vars = insts_of(words)
        .iter()
        .filter(|i| i.op == OP_VARIABLE && i.words.get(3) == Some(&SC_FUNCTION))
        .count();
    assert_eq!(vars, 1, "one Function-scope ray query variable");
    assert_eq!(count_op(words, OP_RAY_QUERY_INITIALIZE_KHR), 1);
    assert_eq!(count_op(words, OP_RAY_QUERY_PROCEED_KHR), 1);
    assert_eq!(count_op(words, OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR), 1);
    assert_eq!(count_op(words, OP_RAY_QUERY_TERMINATE_KHR), 1);
    // CommittedStatus and CandidateType; CandidateTriangleRayT and CommittedRayT.
    assert_eq!(count_op(words, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR), 2);
    assert_eq!(count_op(words, OP_RAY_QUERY_GET_INTERSECTION_T_KHR), 2);
    // DXIL InstanceIndex is SPIR-V's InstanceId, DXIL InstanceID its custom index.
    assert_eq!(
        count_op(words, OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR),
        1
    );
    assert_eq!(
        count_op(
            words,
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
        ),
        1
    );
    assert_eq!(
        count_op(words, OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
        1
    );

    // The 3x4 element [row 1][col 2] is `mat4x3[2][1]`: column first.
    let insts = insts_of(words);
    let mat = insts
        .iter()
        .find(|i| i.op == OP_TYPE_MATRIX)
        .expect("OpTypeMatrix for the transform");
    assert_eq!(mat.words[3], 4, "4 columns");
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_COMPOSITE_EXTRACT && i.words.len() == 6 && i.words[4..] == [2, 1]),
        "OpCompositeExtract of the matrix with literals [column 2, row 1]"
    );
    // The bool results are converted back to DXIL's i1 by the program's own select.
    assert!(count_op(words, OP_SELECT) >= 2);
}

#[test]
fn emit_ray_query_with_root_srv_tlas() {
    let words = ray_query_compute(false, 0);
    assert_ray_query_lowering(&words);
    // The TLAS is the address in the push block, converted.
    assert_eq!(
        count_op(&words, OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR),
        1
    );
    assert!(has_capability(&words, CAP_INT64), "the address is a u64");
    assert_eq!(
        count_op(&words, OP_TYPE_RUNTIME_ARRAY),
        0,
        "no descriptor array"
    );
    assert!(
        !has_decoration(&words, DEC_DESCRIPTOR_SET, HEAP_SET),
        "a root SRV TLAS binds no descriptor"
    );
    assert!(!has_const_bits(&words, 0x200), "no template flags to OR in");
}

#[test]
fn emit_ray_query_with_heap_tlas() {
    // RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES in the template: ORed into the trace's ray flags.
    let words = ray_query_compute(true, 0x200);
    assert_ray_query_lowering(&words);
    assert_eq!(
        count_op(&words, OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR),
        0
    );
    assert!(
        has_const_bits(&words, 0x200),
        "the template's flags are ORed in"
    );
    // A runtime array of acceleration structures at set 0 binding 0.
    let insts = insts_of(&words);
    let accel = insts
        .iter()
        .find(|i| i.op == OP_TYPE_ACCELERATION_STRUCTURE_KHR)
        .map(|i| i.words[1])
        .unwrap();
    assert!(
        insts
            .iter()
            .any(|i| i.op == OP_TYPE_RUNTIME_ARRAY && i.words.get(2) == Some(&accel)),
        "OpTypeRuntimeArray of OpTypeAccelerationStructureKHR"
    );
    assert!(has_decoration(&words, DEC_DESCRIPTOR_SET, HEAP_SET));
    assert!(has_decoration(&words, DEC_BINDING, 0));
    assert!(has_capability(&words, CAP_RUNTIME_DESCRIPTOR_ARRAY));
    // The index is non-uniform: the capability, the access chain and the loaded value.
    assert!(has_capability(&words, CAP_SHADER_NON_UNIFORM));
    let nu = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE && i.words.get(2) == Some(&DEC_NON_UNIFORM))
        .count();
    assert!(
        nu >= 2,
        "NonUniform on the access chain and the load, got {nu}"
    );
}

#[test]
fn emit_without_a_ray_query_has_no_ray_query_declarations() {
    let words = compute_add_buffer(false);
    assert!(!has_capability(&words, CAP_RAY_QUERY_KHR));
    assert!(!has_extension(&words, EXT_SPV_KHR_RAY_QUERY));
    assert_eq!(count_op(&words, OP_TYPE_RAY_QUERY_KHR), 0);
    assert_eq!(count_op(&words, OP_TYPE_ACCELERATION_STRUCTURE_KHR), 0);
}

#[test]
fn validator_requires_ray_query_capability_and_extension() {
    let build = |cap: bool, ext: bool| {
        let mut parts = vec![op_words(OP_CAPABILITY, &[CAP_SHADER])];
        if cap {
            parts.push(op_words(OP_CAPABILITY, &[CAP_RAY_QUERY_KHR]));
        }
        if ext {
            parts.push(op_words(OP_EXTENSION, &name_words(EXT_SPV_KHR_RAY_QUERY)));
        }
        parts.extend([
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 1, 1, 1]),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_TYPE_RAY_QUERY_KHR, &[5]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ]);
        module(6, &parts)
    };
    assert_invalid(&build(false, true), "RayQueryKHR capability");
    assert_invalid(&build(true, false), "SPV_KHR_ray_query");
    validate_spirv_structure(&build(true, true)).unwrap();
}
