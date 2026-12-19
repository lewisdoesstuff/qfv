//! Unit & structural SPIR-V validation tests for `emit_spirv`.
//!
//! [`validate_spirv_structure`] checks what the SPIR-V 1.6 spec makes a module
//! valid without a type checker: the header, instruction framing, section
//! order, SSA result IDs, function and block shape, `OpVariable` placement,
//! `OpPhi` predecessors, branch targets and the capabilities the module's
//! types and addressing model need.
//!
//! Its opcode and enum table is written out from the SPIR-V registry and does
//! not share constants with `writer.rs`, so a wrong constant in the writer
//! fails validation rather than passing unnoticed.
//!
//! Not checked: operand types, and whether an ID operand is defined before
//! its use. Both need a type checker.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::{
    HEAP_SET, ROOT_VIEW_SET, SAMPLER_HEAP_SET, SpirvLayout, SpirvRootViewKind, emit_shader,
};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, Ty, V, pred};
use crate::emit::container::SigElement;
use crate::emit::shader::Shader;

/// SPIR-V 1.6 registry values, independent of `writer.rs`.
mod reg {
    pub const MAGIC: u32 = 0x0723_0203;
    pub const VERSION_1_6: u32 = 0x0001_0600;

    pub const OP_NOP: u16 = 0;
    pub const OP_UNDEF: u16 = 1;
    pub const OP_SOURCE_CONTINUED: u16 = 2;
    pub const OP_SOURCE: u16 = 3;
    pub const OP_SOURCE_EXTENSION: u16 = 4;
    pub const OP_NAME: u16 = 5;
    pub const OP_MEMBER_NAME: u16 = 6;
    pub const OP_STRING: u16 = 7;
    pub const OP_LINE: u16 = 8;
    pub const OP_EXTENSION: u16 = 10;
    pub const OP_EXT_INST_IMPORT: u16 = 11;
    pub const OP_EXT_INST: u16 = 12;
    pub const OP_MEMORY_MODEL: u16 = 14;
    pub const OP_ENTRY_POINT: u16 = 15;
    pub const OP_EXECUTION_MODE: u16 = 16;
    pub const OP_CAPABILITY: u16 = 17;
    pub const OP_TYPE_VOID: u16 = 19;
    pub const OP_TYPE_BOOL: u16 = 20;
    pub const OP_TYPE_INT: u16 = 21;
    pub const OP_TYPE_FLOAT: u16 = 22;
    pub const OP_TYPE_IMAGE: u16 = 25;
    pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const OP_TYPE_POINTER: u16 = 32;
    pub const OP_TYPE_FUNCTION: u16 = 33;
    pub const OP_TYPE_FORWARD_POINTER: u16 = 39;
    pub const OP_CONSTANT_TRUE: u16 = 41;
    pub const OP_CONSTANT: u16 = 43;
    pub const OP_FUNCTION: u16 = 54;
    pub const OP_FUNCTION_PARAMETER: u16 = 55;
    pub const OP_FUNCTION_END: u16 = 56;
    pub const OP_VARIABLE: u16 = 59;
    pub const OP_IMAGE_TEXEL_POINTER: u16 = 60;
    pub const OP_LOAD: u16 = 61;
    pub const OP_STORE: u16 = 62;
    pub const OP_ACCESS_CHAIN: u16 = 65;
    pub const OP_DECORATE: u16 = 71;
    pub const OP_MEMBER_DECORATE: u16 = 72;
    pub const OP_DECORATION_GROUP: u16 = 73;
    pub const OP_GROUP_DECORATE: u16 = 74;
    pub const OP_GROUP_MEMBER_DECORATE: u16 = 75;
    pub const OP_VECTOR_SHUFFLE: u16 = 79;
    pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    pub const OP_COMPOSITE_EXTRACT: u16 = 81;
    pub const OP_COPY_OBJECT: u16 = 83;
    pub const OP_SAMPLED_IMAGE: u16 = 86;
    pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const OP_IMAGE_FETCH: u16 = 95;
    pub const OP_IMAGE_WRITE: u16 = 99;
    pub const OP_CONVERT_F_TO_U: u16 = 109;
    pub const OP_CONVERT_S_TO_F: u16 = 111;
    pub const OP_U_CONVERT: u16 = 113;
    pub const OP_CONVERT_U_TO_PTR: u16 = 120;
    pub const OP_BITCAST: u16 = 124;
    pub const OP_S_NEGATE: u16 = 126;
    pub const OP_F_NEGATE: u16 = 127;
    pub const OP_I_ADD: u16 = 128;
    pub const OP_F_ADD: u16 = 129;
    pub const OP_I_SUB: u16 = 130;
    pub const OP_F_SUB: u16 = 131;
    pub const OP_I_MUL: u16 = 132;
    pub const OP_F_MUL: u16 = 133;
    pub const OP_F_DIV: u16 = 136;
    pub const OP_DOT: u16 = 148;
    pub const OP_LOGICAL_AND: u16 = 167;
    pub const OP_LOGICAL_NOT: u16 = 168;
    pub const OP_SELECT: u16 = 169;
    pub const OP_I_EQUAL: u16 = 170;
    pub const OP_U_LESS_THAN: u16 = 176;
    pub const OP_F_ORD_GREATER_THAN: u16 = 186;
    pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const OP_BITWISE_AND: u16 = 199;
    pub const OP_DPDX: u16 = 207;
    pub const OP_DPDY: u16 = 208;
    pub const OP_FWIDTH: u16 = 209;
    pub const OP_EMIT_VERTEX: u16 = 218;
    pub const OP_END_PRIMITIVE: u16 = 219;
    pub const OP_CONTROL_BARRIER: u16 = 224;
    pub const OP_MEMORY_BARRIER: u16 = 225;
    pub const OP_ATOMIC_LOAD: u16 = 227;
    pub const OP_ATOMIC_STORE: u16 = 228;
    pub const OP_ATOMIC_I_ADD: u16 = 234;
    pub const OP_PHI: u16 = 245;
    pub const OP_LOOP_MERGE: u16 = 246;
    pub const OP_SELECTION_MERGE: u16 = 247;
    pub const OP_LABEL: u16 = 248;
    pub const OP_BRANCH: u16 = 249;
    pub const OP_BRANCH_CONDITIONAL: u16 = 250;
    pub const OP_SWITCH: u16 = 251;
    pub const OP_KILL: u16 = 252;
    pub const OP_RETURN: u16 = 253;
    pub const OP_RETURN_VALUE: u16 = 254;
    pub const OP_UNREACHABLE: u16 = 255;
    pub const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const OP_EXECUTION_MODE_ID: u16 = 331;
    pub const OP_DECORATE_ID: u16 = 332;
    pub const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
    pub const OP_DECORATE_STRING: u16 = 5632;
    pub const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
    pub const OP_TYPE_MATRIX: u16 = 24;
    pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;

    // SPV_KHR_ray_query (SPIR-V registry; not shared with `writer.rs`).
    pub const OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR: u16 = 4447;
    pub const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
    pub const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
    pub const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
    pub const OP_RAY_QUERY_GENERATE_INTERSECTION_KHR: u16 = 4475;
    pub const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
    pub const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
    pub const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
    pub const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
    pub const OP_RAY_QUERY_GET_RAY_T_MIN_KHR: u16 = 6016;
    pub const OP_RAY_QUERY_GET_RAY_FLAGS_KHR: u16 = 6017;
    pub const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
    pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
    pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR: u16 = 6020;
    pub const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;

    pub const CAP_SHADER: u32 = 1;
    pub const CAP_RAY_QUERY_KHR: u32 = 4472;
    pub const CAP_SHADER_NON_UNIFORM: u32 = 5301;
    pub const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const EXT_SPV_KHR_RAY_QUERY: &str = "SPV_KHR_ray_query";
    pub const DEC_NON_UNIFORM: u32 = 5300;
    pub const DEC_BINDING: u32 = 33;
    pub const CAP_DRAW_PARAMETERS: u32 = 4427;
    pub const CAP_FLOAT64: u32 = 10;
    pub const CAP_FLOAT16: u32 = 9;
    pub const CAP_INT64: u32 = 11;
    pub const CAP_INT16: u32 = 22;
    pub const CAP_INT8: u32 = 39;
    pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
    pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

    pub const ADDR_LOGICAL: u32 = 0;
    pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
    pub const MEM_GLSL450: u32 = 1;

    pub const EXEC_VERTEX: u32 = 0;
    pub const EXEC_FRAGMENT: u32 = 4;
    pub const EXEC_GL_COMPUTE: u32 = 5;

    pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    pub const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const MODE_DEPTH_REPLACING: u32 = 12;
    pub const MODE_LOCAL_SIZE: u32 = 17;
    pub const MODE_SUBGROUP_SIZE: u32 = 35;

    pub const SC_FUNCTION: u32 = 7;

    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_INVARIANT: u32 = 18;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;

    pub const BI_POSITION: u32 = 0;
    pub const BI_VERTEX_ID: u32 = 5;
    pub const BI_FRAG_COORD: u32 = 15;
    pub const BI_VERTEX_INDEX: u32 = 42;
    pub const BI_INSTANCE_INDEX: u32 = 43;
    pub const BI_BASE_VERTEX: u32 = 4424;
    pub const BI_BASE_INSTANCE: u32 = 4425;
}
use reg::*;

/// SPIR-V section order (the spec's logical layout of a module).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Capability,
    Extension,
    ExtInstImport,
    MemoryModel,
    EntryPoint,
    ExecutionMode,
    Debug,
    Annotation,
    TypesGlobals,
    Function,
}

/// Module-scope section of an opcode that only appears at module scope.
/// `OpUndef`, `OpVariable`, `OpNop` and `OpLine` are handled by the caller.
fn module_section(opcode: u16) -> Option<Section> {
    use Section::*;
    Some(match opcode {
        OP_CAPABILITY => Capability,
        OP_EXTENSION => Extension,
        OP_EXT_INST_IMPORT => ExtInstImport,
        OP_MEMORY_MODEL => MemoryModel,
        OP_ENTRY_POINT => EntryPoint,
        OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => ExecutionMode,
        OP_SOURCE_CONTINUED | OP_SOURCE | OP_SOURCE_EXTENSION | OP_NAME | OP_MEMBER_NAME
        | OP_STRING => Debug,
        OP_DECORATE
        | OP_MEMBER_DECORATE
        | OP_DECORATION_GROUP
        | OP_GROUP_DECORATE
        | OP_GROUP_MEMBER_DECORATE
        | OP_DECORATE_ID
        | OP_DECORATE_STRING => Annotation,
        19..=39 | 41..=52 | OP_TYPE_RAY_QUERY_KHR | OP_TYPE_ACCELERATION_STRUCTURE_KHR => {
            TypesGlobals
        }
        _ => return None,
    })
}

/// What an opcode does with its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Res {
    /// No result ID.
    NoResult,
    /// `Result <id>` only (types, labels, `OpString`, `OpExtInstImport`).
    IdOnly,
    /// `Result Type <id>, Result <id>`.
    Typed,
    /// Not in this table: the validator refuses it rather than guess its layout.
    Unknown,
}

fn result_kind(opcode: u16) -> Res {
    match opcode {
        OP_NOP
        | OP_SOURCE_CONTINUED
        | OP_SOURCE
        | OP_SOURCE_EXTENSION
        | OP_NAME
        | OP_MEMBER_NAME
        | OP_LINE
        | OP_EXTENSION
        | OP_MEMORY_MODEL
        | OP_ENTRY_POINT
        | OP_EXECUTION_MODE
        | OP_CAPABILITY
        | OP_TYPE_FORWARD_POINTER
        | OP_FUNCTION_END
        | OP_STORE
        | 63
        | 64
        | OP_DECORATE
        | OP_MEMBER_DECORATE
        | OP_GROUP_DECORATE
        | OP_GROUP_MEMBER_DECORATE
        | OP_IMAGE_WRITE
        | OP_EMIT_VERTEX
        | OP_END_PRIMITIVE
        | 220
        | 221
        | OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER
        | OP_ATOMIC_STORE
        | OP_LOOP_MERGE
        | OP_SELECTION_MERGE
        | OP_BRANCH
        | OP_BRANCH_CONDITIONAL
        | OP_SWITCH
        | OP_KILL
        | OP_RETURN
        | OP_RETURN_VALUE
        | OP_UNREACHABLE
        | OP_EXECUTION_MODE_ID
        | OP_DECORATE_ID
        | OP_DECORATE_STRING
        | OP_SET_MESH_OUTPUTS_EXT
        | OP_DEMOTE_TO_HELPER_INVOCATION
        | OP_RAY_QUERY_INITIALIZE_KHR
        | OP_RAY_QUERY_TERMINATE_KHR
        | OP_RAY_QUERY_GENERATE_INTERSECTION_KHR
        | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR => Res::NoResult,
        OP_STRING
        | OP_EXT_INST_IMPORT
        | 19..=38
        | OP_DECORATION_GROUP
        | OP_LABEL
        | OP_TYPE_RAY_QUERY_KHR
        | OP_TYPE_ACCELERATION_STRUCTURE_KHR => Res::IdOnly,
        OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR
        | OP_RAY_QUERY_PROCEED_KHR
        | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
        | 6016..=6032 => Res::Typed,
        OP_UNDEF
        | OP_EXT_INST
        | 41..=46
        | 48..=52
        | OP_FUNCTION
        | OP_FUNCTION_PARAMETER
        | 57
        | 59..=61
        | 65..=70
        | 77..=84
        | 86..=98
        | 100..=107
        | 109..=124
        | 126..=152
        | 154..=157
        | 164..=215
        | 227
        | 229..=242
        | OP_PHI
        | 333..=368
        | OP_IS_HELPER_INVOCATION_EXT => Res::Typed,
        _ => Res::Unknown,
    }
}

fn is_terminator(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
    )
}

/// One decoded instruction: its offset in words, opcode, and all its words.
struct Inst<'a> {
    at: usize,
    op: u16,
    words: &'a [u32],
}

fn word(ins: &Inst, i: usize) -> Result<u32, String> {
    ins.words
        .get(i)
        .copied()
        .ok_or_else(|| format!("word {}: opcode {} has no operand {i}", ins.at, ins.op))
}

/// Splits the stream after the header into instructions, checking that each
/// has a word count of at least 1 and fits in the stream.
fn decode(words: &[u32]) -> Result<Vec<Inst<'_>>, String> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let first = words[at];
        let count = (first >> 16) as usize;
        let opcode = (first & 0xFFFF) as u16;
        if count == 0 {
            return Err(format!("word {at}: instruction with word_count 0"));
        }
        if at + count > words.len() {
            return Err(format!(
                "word {at}: opcode {opcode} claims {count} words but only {} remain",
                words.len() - at
            ));
        }
        out.push(Inst {
            at,
            op: opcode,
            words: &words[at..at + count],
        });
        at += count;
    }
    Ok(out)
}

/// Records the result ID of `ins` (its second word if `typed` is false, its
/// third if true) and checks it is non-zero, below `bound`, and new.
fn define(ids: &mut HashSet<u32>, ins: &Inst, typed: bool, bound: u32) -> Result<(), String> {
    let id = word(ins, if typed { 2 } else { 1 })?;
    if id == 0 || id >= bound {
        return Err(format!(
            "word {}: result id {id} is outside 1..{bound}",
            ins.at
        ));
    }
    if !ids.insert(id) {
        return Err(format!(
            "word {}: result id {id} defined twice (SSA)",
            ins.at
        ));
    }
    Ok(())
}

/// Checks the shape of one function: `OpFunction`, optional parameters, blocks
/// each opening with `OpLabel` and ending with one terminator, `OpPhi` and
/// `OpVariable` placement, merge placement, branch targets, and each `OpPhi`'s
/// parents against the block's predecessors. `body` runs from `OpFunction` to
/// `OpFunctionEnd`, both included.
fn validate_function(body: &[Inst]) -> Result<(), String> {
    let fn_id = word(&body[0], 2)?;
    let params = body[1..body.len() - 1]
        .iter()
        .take_while(|i| i.op == OP_FUNCTION_PARAMETER)
        .count();
    let rest = &body[1 + params..body.len() - 1];
    if rest.first().map(|i| i.op) != Some(OP_LABEL) {
        return Err(format!(
            "function %{fn_id}: body does not start with OpLabel"
        ));
    }

    let mut blocks: Vec<(u32, Vec<&Inst>)> = Vec::new();
    for ins in rest {
        match ins.op {
            OP_LABEL => blocks.push((word(ins, 1)?, Vec::new())),
            OP_FUNCTION_PARAMETER => {
                return Err(format!(
                    "word {}: OpFunctionParameter inside a block",
                    ins.at
                ));
            }
            _ => {
                let Some(cur) = blocks.last_mut() else {
                    return Err(format!(
                        "word {}: instruction before the first OpLabel",
                        ins.at
                    ));
                };
                cur.1.push(ins);
            }
        }
    }

    let labels: BTreeSet<u32> = blocks.iter().map(|(l, _)| *l).collect();
    let entry = blocks[0].0;
    let mut preds: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();

    for (label, insts) in &blocks {
        let Some(term) = insts.last() else {
            return Err(format!(
                "block %{label} has no instructions, so no terminator"
            ));
        };
        if !is_terminator(term.op) {
            return Err(format!(
                "block %{label}: word {} ends with opcode {}, not a terminator",
                term.at, term.op
            ));
        }
        for ins in &insts[..insts.len() - 1] {
            if is_terminator(ins.op) {
                return Err(format!(
                    "word {}: terminator {} is not the last instruction of block %{label}",
                    ins.at, ins.op
                ));
            }
        }
        for (j, ins) in insts.iter().enumerate() {
            if matches!(ins.op, OP_LOOP_MERGE | OP_SELECTION_MERGE) && j + 2 != insts.len() {
                return Err(format!(
                    "word {}: merge instruction must immediately precede the terminator of %{label}",
                    ins.at
                ));
            }
        }

        let mut body_started = false;
        for ins in insts.iter() {
            if ins.op == OP_PHI {
                if body_started {
                    return Err(format!(
                        "word {}: OpPhi after a non-phi instruction in %{label}",
                        ins.at
                    ));
                }
            } else {
                body_started = true;
            }
        }

        if *label == entry {
            let mut seen_other = false;
            for ins in insts.iter() {
                if ins.op == OP_VARIABLE {
                    let sc = word(ins, 3)?;
                    if sc != SC_FUNCTION {
                        return Err(format!(
                            "word {}: OpVariable with storage class {sc} inside function %{fn_id}; only Function is allowed",
                            ins.at
                        ));
                    }
                    if seen_other {
                        return Err(format!(
                            "word {}: Function-scope OpVariable after a non-variable instruction in the entry block",
                            ins.at
                        ));
                    }
                } else {
                    seen_other = true;
                }
            }
        } else if let Some(var) = insts.iter().find(|i| i.op == OP_VARIABLE) {
            return Err(format!(
                "word {}: OpVariable in %{label}; Function variables belong at the top of the entry block %{entry}",
                var.at
            ));
        }

        let targets: Vec<u32> = match term.op {
            OP_BRANCH => vec![word(term, 1)?],
            OP_BRANCH_CONDITIONAL => vec![word(term, 2)?, word(term, 3)?],
            OP_SWITCH => {
                let mut t = vec![word(term, 2)?];
                let pairs = term.words.len() - 3;
                if pairs % 2 != 0 {
                    return Err(format!(
                        "word {}: OpSwitch literal without a target",
                        term.at
                    ));
                }
                let mut j = 4;
                while j < term.words.len() {
                    t.push(term.words[j]);
                    j += 2;
                }
                t
            }
            _ => Vec::new(),
        };
        for t in targets {
            if !labels.contains(&t) {
                return Err(format!(
                    "word {}: branch from %{label} to %{t}, which is not a label of function %{fn_id}",
                    term.at
                ));
            }
            if t == entry {
                return Err(format!(
                    "word {}: the entry block %{entry} is a branch target",
                    term.at
                ));
            }
            preds.entry(t).or_default().insert(*label);
        }
    }

    // Every OpPhi names exactly its block's predecessors, each once.
    for (label, insts) in &blocks {
        let expected = preds.get(label).cloned().unwrap_or_default();
        for ins in insts.iter().filter(|i| i.op == OP_PHI) {
            let n = ins.words.len();
            if n < 5 || (n - 3) % 2 != 0 {
                return Err(format!(
                    "word {}: OpPhi needs one or more (value, parent) pairs",
                    ins.at
                ));
            }
            let mut parents = BTreeSet::new();
            let mut j = 4;
            while j < n {
                let p = ins.words[j];
                if !labels.contains(&p) {
                    return Err(format!(
                        "word {}: OpPhi parent %{p} is not a label of this function",
                        ins.at
                    ));
                }
                if !parents.insert(p) {
                    return Err(format!("word {}: OpPhi lists parent %{p} twice", ins.at));
                }
                j += 2;
            }
            if parents != expected {
                return Err(format!(
                    "word {}: OpPhi in %{label} has parents {parents:?}, but its predecessors are {expected:?}",
                    ins.at
                ));
            }
        }
    }
    Ok(())
}

/// A NUL-terminated UTF-8 literal string packed little-endian into `words`.
fn string_of(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    'words: for w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                break 'words;
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Ray query rules a module must meet: its types and instructions need `RayQueryKHR` and
/// `SPV_KHR_ray_query`; an array of acceleration structures needs `RuntimeDescriptorArray`;
/// a `NonUniform` decoration needs `ShaderNonUniform`.
fn validate_ray_query(insts: &[Inst], caps: &BTreeSet<u32>) -> Result<(), String> {
    let is_ray = |op: u16| {
        matches!(
            op,
            OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR
                | OP_TYPE_RAY_QUERY_KHR
                | 4473..=4479
                | OP_TYPE_ACCELERATION_STRUCTURE_KHR
                | 6016..=6032
        )
    };
    let Some(first) = insts.iter().find(|i| is_ray(i.op)) else {
        return Ok(());
    };
    if !caps.contains(&CAP_RAY_QUERY_KHR) {
        return Err(format!(
            "word {}: ray query opcode {} without the RayQueryKHR capability (4472)",
            first.at, first.op
        ));
    }
    let declared = insts
        .iter()
        .filter(|i| i.op == OP_EXTENSION)
        .any(|i| string_of(&i.words[1..]) == EXT_SPV_KHR_RAY_QUERY);
    if !declared {
        return Err(format!(
            "word {}: ray query opcode {} without OpExtension \"{EXT_SPV_KHR_RAY_QUERY}\"",
            first.at, first.op
        ));
    }
    let accel: HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == OP_TYPE_ACCELERATION_STRUCTURE_KHR)
        .filter_map(|i| i.words.get(1).copied())
        .collect();
    for ins in insts.iter().filter(|i| i.op == OP_TYPE_RUNTIME_ARRAY) {
        if accel.contains(&word(ins, 2)?) && !caps.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY) {
            return Err(format!(
                "word {}: a runtime array of acceleration structures needs RuntimeDescriptorArray (5302)",
                ins.at
            ));
        }
    }
    let non_uniform = insts
        .iter()
        .any(|i| i.op == OP_DECORATE && i.words.get(2) == Some(&DEC_NON_UNIFORM));
    if non_uniform && !caps.contains(&CAP_SHADER_NON_UNIFORM) {
        return Err("NonUniform decoration without the ShaderNonUniform capability (5301)".into());
    }
    Ok(())
}

/// Validates the structure of a SPIR-V module. `Ok(())` means it has no
/// structural error; `Err` names the first one found, with its word offset.
pub(crate) fn validate_spirv_structure(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err(format!(
            "module is {} words; the header alone is 5",
            words.len()
        ));
    }
    let (magic, version, bound, schema) = (words[0], words[1], words[3], words[4]);
    if magic != MAGIC {
        return Err(format!("bad magic 0x{magic:08x}, want 0x{MAGIC:08x}"));
    }
    if version != VERSION_1_6 {
        return Err(format!(
            "version 0x{version:08x}, want SPIR-V 1.6 (0x{VERSION_1_6:08x})"
        ));
    }
    if bound == 0 {
        return Err("bound is 0: result IDs run from 1".into());
    }
    if schema != 0 {
        return Err(format!("schema is {schema}, must be 0"));
    }

    let insts = decode(words)?;
    let mut ids = HashSet::new();
    let mut functions = HashSet::new();
    let mut caps = BTreeSet::new();
    let mut ext_sets = HashSet::new();
    let mut ext_refs: Vec<(usize, u32)> = Vec::new();
    let mut addressing = Vec::new();
    let mut entry_points: Vec<(usize, u32)> = Vec::new();
    let mut int_types: Vec<(usize, u32)> = Vec::new();
    let mut float_types: Vec<(usize, u32)> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut section: Option<Section> = None;
    let mut open: Option<usize> = None;

    for (k, ins) in insts.iter().enumerate() {
        match result_kind(ins.op) {
            Res::Unknown => {
                return Err(format!(
                    "word {}: opcode {} is not in the validator's SPIR-V 1.6 table",
                    ins.at, ins.op
                ));
            }
            Res::NoResult => {}
            Res::IdOnly => define(&mut ids, ins, false, bound)?,
            Res::Typed => define(&mut ids, ins, true, bound)?,
        }

        match ins.op {
            OP_NOP | OP_LINE => continue,
            OP_FUNCTION => {
                if let Some(start) = open {
                    return Err(format!(
                        "word {}: OpFunction inside the function at word {}",
                        ins.at, insts[start].at
                    ));
                }
                if ins.words.len() != 5 {
                    return Err(format!(
                        "word {}: OpFunction has {} words, want 5",
                        ins.at,
                        ins.words.len()
                    ));
                }
                functions.insert(word(ins, 2)?);
                open = Some(k);
                section = Some(Section::Function);
                continue;
            }
            OP_FUNCTION_END => {
                let Some(start) = open.take() else {
                    return Err(format!("word {}: OpFunctionEnd outside a function", ins.at));
                };
                spans.push((start, k));
                continue;
            }
            OP_EXT_INST => ext_refs.push((ins.at, word(ins, 3)?)),
            _ => {}
        }

        if open.is_some() {
            if module_section(ins.op).is_some() {
                return Err(format!(
                    "word {}: module-scope opcode {} inside a function",
                    ins.at, ins.op
                ));
            }
            continue;
        }

        let sec = match ins.op {
            OP_UNDEF => Section::TypesGlobals,
            OP_VARIABLE => {
                if word(ins, 3)? == SC_FUNCTION {
                    return Err(format!(
                        "word {}: Function-scope OpVariable outside any function",
                        ins.at
                    ));
                }
                Section::TypesGlobals
            }
            other => module_section(other)
                .ok_or_else(|| format!("word {}: opcode {other} outside any function", ins.at))?,
        };
        if let Some(prev) = section {
            if sec < prev {
                return Err(format!(
                    "word {}: {sec:?} instruction after {prev:?}; section order is \
                     Capabilities, Extensions, ExtInstImport, MemoryModel, EntryPoint, \
                     ExecutionMode, Debug, Annotations, Types/Constants/Globals, Functions",
                    ins.at
                ));
            }
        }
        section = Some(sec);

        match ins.op {
            OP_CAPABILITY => {
                caps.insert(word(ins, 1)?);
            }
            OP_MEMORY_MODEL => addressing.push(word(ins, 1)?),
            OP_ENTRY_POINT => entry_points.push((ins.at, word(ins, 2)?)),
            OP_EXT_INST_IMPORT => {
                ext_sets.insert(word(ins, 1)?);
            }
            OP_TYPE_INT => int_types.push((ins.at, word(ins, 2)?)),
            OP_TYPE_FLOAT => float_types.push((ins.at, word(ins, 2)?)),
            _ => {}
        }
    }
    if let Some(start) = open {
        return Err(format!(
            "OpFunction at word {} has no OpFunctionEnd",
            insts[start].at
        ));
    }

    // Module-wide requirements.
    if addressing.len() != 1 {
        return Err(format!(
            "{} OpMemoryModel instructions, want exactly 1",
            addressing.len()
        ));
    }
    if !caps.contains(&CAP_SHADER) {
        return Err("no Shader capability".into());
    }
    if addressing[0] == ADDR_PHYSICAL_STORAGE_BUFFER_64
        && !caps.contains(&CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES)
    {
        return Err(
            "PhysicalStorageBuffer64 addressing without the PhysicalStorageBufferAddresses capability (5347)"
                .into(),
        );
    }
    for &(at, width) in &int_types {
        let need = match width {
            8 => CAP_INT8,
            16 => CAP_INT16,
            64 => CAP_INT64,
            _ => continue,
        };
        if !caps.contains(&need) {
            return Err(format!(
                "word {at}: OpTypeInt {width} needs capability {need}"
            ));
        }
    }
    for &(at, width) in &float_types {
        let need = match width {
            16 => CAP_FLOAT16,
            64 => CAP_FLOAT64,
            _ => continue,
        };
        if !caps.contains(&need) {
            return Err(format!(
                "word {at}: OpTypeFloat {width} needs capability {need}"
            ));
        }
    }
    validate_ray_query(&insts, &caps)?;
    for &(at, set) in &ext_refs {
        if !ext_sets.contains(&set) {
            return Err(format!(
                "word {at}: OpExtInst uses set id {set}, which no OpExtInstImport defines"
            ));
        }
    }
    if entry_points.is_empty() {
        return Err("no OpEntryPoint".into());
    }
    for &(at, func) in &entry_points {
        if !functions.contains(&func) {
            return Err(format!(
                "word {at}: OpEntryPoint names %{func}, which is not an OpFunction"
            ));
        }
    }

    for (start, end) in spans {
        validate_function(&insts[start..=end])?;
    }
    Ok(())
}

// ---- Builders for hand-written modules (validator self-tests) ----

fn op_words(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(1 + operands.len());
    v.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
    v.extend_from_slice(operands);
    v
}

/// A NUL-terminated UTF-8 string packed little-endian into words.
fn name_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn entry_point(model: u32, func: u32, name: &str) -> Vec<u32> {
    let mut operands = vec![model, func];
    operands.extend(name_words(name));
    op_words(OP_ENTRY_POINT, &operands)
}

fn module(bound: u32, parts: &[Vec<u32>]) -> Vec<u32> {
    let mut w = vec![MAGIC, VERSION_1_6, 0, bound, 0];
    for p in parts {
        w.extend_from_slice(p);
    }
    w
}

/// `void main() { return; }` in one block, with the capability, memory model,
/// entry point and local size a compute module needs.
fn minimal_module() -> Vec<u32> {
    module(
        5,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 1, 1, 1]),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    )
}

/// A fragment-shader diamond: the entry block branches on a constant to %5
/// or %6, both branch to the merge block %7, which holds `%10 = OpPhi`
/// with `phi_operands` as its (value, parent) pairs.
fn diamond_module(phi_operands: &[u32]) -> Vec<u32> {
    let mut phi = vec![2, 10];
    phi.extend_from_slice(phi_operands);
    module(
        11,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_FRAGMENT, 1, "main"),
            op_words(OP_EXECUTION_MODE, &[1, MODE_ORIGIN_UPPER_LEFT]),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_TYPE_BOOL, &[8]),
            op_words(OP_CONSTANT_TRUE, &[8, 9]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_SELECTION_MERGE, &[7, 0]),
            op_words(OP_BRANCH_CONDITIONAL, &[9, 5, 6]),
            op_words(OP_LABEL, &[5]),
            op_words(OP_BRANCH, &[7]),
            op_words(OP_LABEL, &[6]),
            op_words(OP_BRANCH, &[7]),
            op_words(OP_LABEL, &[7]),
            op_words(OP_PHI, &phi),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    )
}

// ---- Validator self-tests ----

fn assert_invalid(words: &[u32], needle: &str) {
    match validate_spirv_structure(words) {
        Ok(()) => panic!("accepted an invalid module; expected an error mentioning {needle:?}"),
        Err(e) => assert!(
            e.contains(needle),
            "error {e:?} does not mention {needle:?}"
        ),
    }
}

#[test]
fn validator_accepts_minimal_module() {
    validate_spirv_structure(&minimal_module()).unwrap();
}

#[test]
fn validator_accepts_diamond_with_complete_phi() {
    validate_spirv_structure(&diamond_module(&[9, 5, 9, 6])).unwrap();
}

#[test]
fn validator_rejects_bad_header() {
    let mut w = minimal_module();
    w[0] ^= 1;
    assert_invalid(&w, "bad magic");

    let mut w = minimal_module();
    w[1] = 0x0001_0500;
    assert_invalid(&w, "version");

    let mut w = minimal_module();
    w[3] = 0;
    assert_invalid(&w, "bound is 0");

    let mut w = minimal_module();
    w[4] = 1;
    assert_invalid(&w, "schema");
}

#[test]
fn validator_rejects_bad_instruction_framing() {
    let mut w = minimal_module();
    w.push(0);
    assert_invalid(&w, "word_count 0");

    let mut w = minimal_module();
    w.push((4 << 16) | u32::from(OP_BRANCH));
    assert_invalid(&w, "claims 4 words");
}

#[test]
fn validator_rejects_section_out_of_order() {
    let w = module(
        5,
        &[
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "section order");
}

#[test]
fn validator_rejects_duplicate_result_id() {
    let w = module(
        5,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "defined twice");
}

#[test]
fn validator_rejects_result_id_at_or_above_bound() {
    let mut w = minimal_module();
    w[3] = 4; // label %4 is now outside 1..4
    assert_invalid(&w, "outside 1..4");
}

#[test]
fn validator_rejects_block_without_terminator() {
    let w = module(
        5,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "no terminator");
}

#[test]
fn validator_rejects_terminator_in_the_middle_of_a_block() {
    let w = module(
        5,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "not the last instruction");
}

#[test]
fn validator_rejects_missing_function_end() {
    let mut w = minimal_module();
    w.pop();
    assert_invalid(&w, "OpFunctionEnd");
}

#[test]
fn validator_rejects_branch_to_undefined_label() {
    let w = module(
        6,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_BRANCH, &[5]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "not a label");
}

#[test]
fn validator_rejects_function_variable_outside_entry_block() {
    // %6 = pointer to void, %7 = Function-scope variable, in block %5 (not the entry).
    let w = module(
        8,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_TYPE_POINTER, &[6, SC_FUNCTION, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_BRANCH, &[5]),
            op_words(OP_LABEL, &[5]),
            op_words(OP_VARIABLE, &[6, 7, SC_FUNCTION]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "top of the entry block");
}

#[test]
fn validator_rejects_function_variable_after_body_instruction() {
    let w = module(
        9,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_TYPE_POINTER, &[6, SC_FUNCTION, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_UNDEF, &[2, 7]),
            op_words(OP_VARIABLE, &[6, 8, SC_FUNCTION]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "after a non-variable instruction");
}

#[test]
fn validator_rejects_phi_missing_a_predecessor() {
    assert_invalid(&diamond_module(&[9, 5]), "predecessors");
}

#[test]
fn validator_rejects_missing_shader_capability() {
    let w = module(
        5,
        &[
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&w, "Shader capability");
}

#[test]
fn validator_checks_declared_capabilities() {
    let psb = module(
        5,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(
                OP_MEMORY_MODEL,
                &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_GLSL450],
            ),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&psb, "PhysicalStorageBufferAddresses");

    let int64 = module(
        7,
        &[
            op_words(OP_CAPABILITY, &[CAP_SHADER]),
            op_words(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]),
            entry_point(EXEC_GL_COMPUTE, 1, "main"),
            op_words(OP_TYPE_INT, &[6, 64, 0]),
            op_words(OP_TYPE_VOID, &[2]),
            op_words(OP_TYPE_FUNCTION, &[3, 2]),
            op_words(OP_FUNCTION, &[2, 1, 0, 3]),
            op_words(OP_LABEL, &[4]),
            op_words(OP_RETURN, &[]),
            op_words(OP_FUNCTION_END, &[]),
        ],
    );
    assert_invalid(&int64, "needs capability 11");
}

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
    let words = emit_shader(s, layout).unwrap_or_else(|e| panic!("emit_shader failed: {e}"));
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

#[test]
#[ignore]
fn corpus_check_eaaf3a4f() {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::Kit;

    let hashes = [
        "5f534ee8ed14f12f",
        "01cceb8d45b52bf8",
        "9873da147d397d5d",
        "899f64092bf8442a",
        "c2000f6516dcdc3f",
        "726205f726e842e7",
    ];
    let kit = Kit::for_test();
    for h in hashes {
        let path = format!("D:/victory-data/cache/pipelines/containers/{h}.cdxil");
        let bytes = std::fs::read(&path).expect("read cdxil");
        let host = crate::emit::translate(&bytes).expect("DXIL translate failed");
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            false,
        );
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
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        let (words, wave) = match super::translate_spirv(&bytes, &layout) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FALLBACK {h}: {e}");
                continue;
            }
        };
        validate_spirv_structure(&words)
            .unwrap_or_else(|e| panic!("{h}: validate_spirv_structure failed: {e}"));
        if let Some(kit) = kit {
            let _ = kit.compute_spirv(&words, &vk_root);
            if let Err(e) = kit.vvl_check() {
                panic!("{h} (words={} wave={wave:?}): VVL error:\n{e}", words.len());
            }
            eprintln!("OK {h}: words={} wave={wave:?}", words.len());
        }
    }
}

#[test]
#[ignore]
fn corpus_sweep_200() {
    use std::collections::BTreeMap;
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::Kit;

    let kit = Kit::for_test();
    let dir = "D:/victory-data/cache/pipelines/containers";
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("read containers dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cdxil"))
        .collect();
    entries.sort();
    let limit = entries.len().min(300);
    let mut ok = 0usize;
    let mut translate_skip = 0usize;
    let mut emit_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut val_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut vvl_errs: BTreeMap<String, usize> = BTreeMap::new();

    for path in entries.into_iter().take(limit) {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(host) = crate::emit::translate(&bytes) else {
            translate_skip += 1;
            continue;
        };
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            true,
        );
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
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        match super::translate_spirv(&bytes, &layout) {
            Ok((words, _)) => match validate_spirv_structure(&words) {
                Ok(()) => {
                    if let Some(kit) = kit {
                        if let Err(e) = kit.validate_spirv_module(&words) {
                            let msg = e
                                .lines()
                                .find(|l| {
                                    !l.contains("validation error")
                                        && !l.contains("vkCreateShaderModule")
                                        && !l.trim().is_empty()
                                })
                                .unwrap_or(&e)
                                .chars()
                                .take(100)
                                .collect::<String>();
                            *vvl_errs
                                .entry(format!("{:?}: {msg}", host.stage))
                                .or_default() += 1;
                            continue;
                        }
                    }
                    ok += 1;
                }
                Err(e) => {
                    let key = e.chars().take(80).collect::<String>();
                    *val_errs.entry(key).or_default() += 1;
                }
            },
            Err(e) => {
                let key = e.chars().take(80).collect::<String>();
                *emit_errs.entry(key).or_default() += 1;
            }
        }
    }
    for (k, v) in emit_errs.iter().take(10) {
        eprintln!("  EMIT ERR x{v}: {k}");
    }
    for (k, v) in val_errs.iter().take(10) {
        eprintln!("  VAL  ERR x{v}: {k}");
    }
    for (k, v) in vvl_errs.iter().take(25) {
        eprintln!("  VVL  ERR x{v}: {k}");
    }
    eprintln!(
        "CORPUS VVL SWEEP ({limit} shaders): ok={ok} skip={translate_skip} emit_err={} val_err={} vvl_err={}",
        emit_errs.values().sum::<usize>(),
        val_errs.values().sum::<usize>(),
        vvl_errs.values().sum::<usize>()
    );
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

/// T2.6b: `VICTORY_HOT_CONTAINERS=<a.cdxil>;<b.cdxil>` (console containers):
/// each translated to SPIR-V on a 32-lane host, with the wave form the
/// translation took (`VICTORY_WAVE_WHY=1` says why), the word count and an
/// opcode histogram (barriers, subgroup ops, loops, workgroup memory);
/// `VICTORY_HOT_OUT=<dir>` writes `<name>.spv` there. Nothing runs on a card.
#[test]
#[ignore]
fn hot_shader_report() {
    use std::collections::BTreeMap;
    use victory_vk::shader::layout::{RootLayout, RootViewKind};

    let Ok(list) = std::env::var("VICTORY_HOT_CONTAINERS") else {
        return;
    };
    crate::emit::set_host_max_wave(32);
    for path in list.split(';').filter(|s| !s.is_empty()) {
        let bytes = std::fs::read(path).expect("read container");
        let host = match crate::emit::translate(&bytes) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("{path}: translate failed: {e}");
                continue;
            }
        };
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            true,
        );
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
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        let (words, wave) = match super::translate_spirv(&bytes, &layout) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{path}: SPIR-V failed: {e}");
                continue;
            }
        };
        let mut ops: BTreeMap<u32, usize> = BTreeMap::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16).max(1) as usize;
            *ops.entry(words[i] & 0xffff).or_default() += 1;
            i += n;
        }
        // Names of the opcodes worth a look (SPIR-V 1.6 unified spec).
        let name = |op: u32| match op {
            59 => "OpVariable",
            61 => "OpLoad",
            62 => "OpStore",
            65 => "OpAccessChain",
            224 => "OpControlBarrier",
            225 => "OpMemoryBarrier",
            246 => "OpLoopMerge",
            247 => "OpSelectionMerge",
            249 => "OpBranch",
            250 => "OpBranchConditional",
            251 => "OpSwitch",
            252 => "OpKill",
            245 => "OpPhi",
            166 => "OpLogicalOr",
            167 => "OpLogicalAnd",
            168 => "OpLogicalNot",
            169 => "OpSelect",
            229..=242 => "OpAtomic*",
            333..=366 => "OpGroupNonUniform*",
            4421 => "OpSubgroupBallotKHR",
            4422 => "OpSubgroupFirstInvocationKHR",
            87 | 88 | 89 | 90 | 95 | 96 | 97 | 98 | 99 | 100 | 104 => "OpImage*",
            _ => "",
        };
        let short = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("x")
            .to_string();
        eprintln!("== {short}: words={} wave={wave:?} histogram:", words.len());
        // (T3.4: the structure checked; float16, narrowed stages)
        if let Err(e) = validate_spirv_structure(&words) {
            eprintln!("   INVALID: {e}");
        }
        eprintln!(
            "   Float16: {} narrow-marker: {}",
            has_capability(&words, CAP_FLOAT16),
            source_extensions(&words)
                .iter()
                .any(|s| s == super::options::NARROW_MARKER)
        );
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (&op, &n) in &ops {
            let nm = name(op);
            if !nm.is_empty() {
                *by_name.entry(nm).or_default() += n;
            }
            if (333..=366).contains(&op) {
                eprintln!("   GroupNonUniform op {op}: {n}");
            }
        }
        for (nm, n) in by_name {
            eprintln!("   {nm}: {n}");
        }
        eprintln!("   total instructions: {}", ops.values().sum::<usize>());
        if let Some(dir) = std::env::var_os("VICTORY_HOT_OUT") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{short}.spv")), b);
        }
    }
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
