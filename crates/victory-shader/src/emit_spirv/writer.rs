//! Minimal, zero-dependency SPIR-V 1.6 binary encoder for `victory-shader`.
//!
//! Maintains strict SPIR-V section ordering:
//! 1. Capabilities
//! 2. Extensions
//! 3. Extended instruction imports (`GLSL.std.450`)
//! 4. Memory model (`PhysicalStorageBuffer64` + `GLSL450`)
//! 5. Entry point + Execution modes
//! 6. Debug names (optional)
//! 7. Annotations (`OpDecorate` / `OpMemberDecorate`)
//! 8. Types, constants, and module-scope `OpVariable`s (in dependency order)
//! 9. Entry function (`main`), with `Function`-scope `OpVariable`s hoisted to
//!    the top of the entry block as required by SPIR-V.

use std::collections::{BTreeSet, HashMap};

/// Standard SPIR-V 1.6 constants (opcodes, capabilities, decorations, etc.).
#[allow(dead_code)]
pub mod spv {
    pub const MAGIC: u32 = 0x0723_0203;
    pub const VERSION_1_6: u32 = 0x0001_0600;
    pub const GENERATOR: u32 = 0x5649_4354; // "VICT"

    // Capabilities
    pub const CAP_SHADER: u32 = 1;
    pub const CAP_GEOMETRY: u32 = 2;
    pub const CAP_FLOAT64: u32 = 10;
    pub const CAP_INT64: u32 = 11;
    pub const CAP_INT64_ATOMICS: u32 = 12;
    pub const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const CAP_STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
    pub const CAP_CLIP_DISTANCE: u32 = 32;
    pub const CAP_CULL_DISTANCE: u32 = 33;
    pub const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
    pub const CAP_SAMPLE_RATE_SHADING: u32 = 35;
    pub const CAP_SAMPLED_RECT: u32 = 37;
    pub const CAP_MIN_LOD: u32 = 42;
    pub const CAP_SAMPLED_BUFFER: u32 = 46;
    pub const CAP_IMAGE_BUFFER: u32 = 47;
    pub const CAP_IMAGE_MS_ARRAY: u32 = 48;
    pub const CAP_STORAGE_IMAGE_EXTENDED_FORMATS: u32 = 49;
    pub const CAP_IMAGE_QUERY: u32 = 50;
    pub const CAP_DERIVATIVE_CONTROL: u32 = 51;
    pub const CAP_INTERPOLATION_FUNCTION: u32 = 52;
    pub const CAP_GEOMETRY_STREAMS: u32 = 54;
    pub const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const CAP_MULTI_VIEWPORT: u32 = 57;
    pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
    pub const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
    pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
    pub const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
    pub const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
    pub const CAP_SHADER_LAYER: u32 = 69;
    pub const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
    /// `DrawParameters` (core in SPIR-V 1.3): `BaseInstance` / `BaseVertex` / `DrawIndex`.
    pub const CAP_DRAW_PARAMETERS: u32 = 4427;
    pub const CAP_SUBGROUP_SIZE_CONTROL: u32 = 4421; // Vulkan 1.3 / SPIR-V 1.6 (no cap needed, ExecutionMode)
    /// Float controls (core in SPIR-V 1.4, Vulkan 1.2): with
    /// [`MODE_SIGNED_ZERO_INF_NAN_PRESERVE`], the driver keeps signed zeros, infinities and NaNs.
    pub const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
    /// Float controls: with [`MODE_DENORM_FLUSH_TO_ZERO`], denormals flush to zero.
    pub const CAP_DENORM_FLUSH_TO_ZERO: u32 = 4465;
    pub const CAP_INT16: u32 = 22;
    pub const CAP_INT8: u32 = 39;
    pub const CAP_FLOAT16: u32 = 9;
    pub const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
    pub const CAP_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
    pub const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
    pub const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5304;
    pub const CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5305;
    pub const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
    pub const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
    pub const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
    pub const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
    pub const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
    pub const CAP_SHADER_NON_UNIFORM: u32 = 5301;
    pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const CAP_MESH_SHADING_EXT: u32 = 5283;
    pub const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    pub const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
    /// `SPV_EXT_shader_image_int64`: 64-bit integer sampled type / `R64ui`.
    pub const CAP_INT64_IMAGE_EXT: u32 = 5016;
    pub const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_NV: u32 = 5288;
    pub const CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_NV: u32 = 5350;
    /// `SPV_KHR_ray_query` (`Capability::RayQueryKHR`).
    pub const CAP_RAY_QUERY_KHR: u32 = 4472;
    /// The extension `CAP_RAY_QUERY_KHR` needs ([`OP_TYPE_RAY_QUERY_KHR`] and every
    /// `OP_RAY_QUERY_*`).
    pub const EXT_RAY_QUERY: &str = "SPV_KHR_ray_query";

    // Addressing & Memory Models
    pub const ADDR_LOGICAL: u32 = 0;
    pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
    pub const MEM_GLSL450: u32 = 1;

    // Execution Models
    pub const EXEC_VERTEX: u32 = 0;
    pub const EXEC_GEOMETRY: u32 = 3;
    pub const EXEC_FRAGMENT: u32 = 4;
    pub const EXEC_GL_COMPUTE: u32 = 5;
    pub const EXEC_TASK_EXT: u32 = 5364;
    pub const EXEC_MESH_EXT: u32 = 5365;

    // Execution Modes
    pub const MODE_INVOCATIONS: u32 = 0;
    pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    /// DXIL's ForceEarlyDepthStencil (`flags::EARLY_DEPTH_STENCIL`); never with
    /// `DepthReplacing`.
    pub const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const MODE_DEPTH_REPLACING: u32 = 12;
    pub const MODE_DEPTH_GREATER: u32 = 14;
    pub const MODE_DEPTH_LESS: u32 = 15;
    pub const MODE_LOCAL_SIZE: u32 = 17;
    pub const MODE_INPUT_POINTS: u32 = 19;
    pub const MODE_INPUT_LINES: u32 = 20;
    pub const MODE_INPUT_LINES_ADJACENCY: u32 = 21;
    pub const MODE_TRIANGLES: u32 = 22;
    pub const MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
    pub const MODE_OUTPUT_VERTICES: u32 = 26;
    pub const MODE_OUTPUT_POINTS: u32 = 27;
    pub const MODE_OUTPUT_LINE_STRIP: u32 = 28;
    pub const MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
    pub const MODE_SUBGROUP_SIZE: u32 = 35;
    /// Operand: the float width (32).
    pub const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
    /// Operand: the float width (32).
    pub const MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
    /// Invocations that part come together again where the program's structure says, and helper
    /// invocations take part in subgroup operations (`SPV_KHR_maximal_reconvergence`).
    pub const MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
    pub const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    pub const MODE_OUTPUT_LINES_EXT: u32 = 5269;
    pub const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
    pub const MODE_DERIVATIVE_GROUP_QUADS_NV: u32 = 5289;
    pub const MODE_DERIVATIVE_GROUP_LINEAR_NV: u32 = 5290;

    // Storage Classes
    pub const SC_UNIFORM_CONSTANT: u32 = 0;
    pub const SC_INPUT: u32 = 1;
    pub const SC_UNIFORM: u32 = 2;
    pub const SC_OUTPUT: u32 = 3;
    pub const SC_WORKGROUP: u32 = 4;
    pub const SC_PRIVATE: u32 = 6;
    pub const SC_FUNCTION: u32 = 7;
    pub const SC_PUSH_CONSTANT: u32 = 9;
    pub const SC_IMAGE: u32 = 11;
    pub const SC_STORAGE_BUFFER: u32 = 12;
    pub const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    // Dimensions
    pub const DIM_1D: u32 = 0;
    pub const DIM_2D: u32 = 1;
    pub const DIM_3D: u32 = 2;
    pub const DIM_CUBE: u32 = 3;
    pub const DIM_BUFFER: u32 = 5;

    // Image Formats
    pub const FMT_UNKNOWN: u32 = 0;
    pub const FMT_RGBA32F: u32 = 1;
    pub const FMT_RGBA16F: u32 = 2;
    pub const FMT_R32F: u32 = 3;
    pub const FMT_RGBA8: u32 = 4;
    pub const FMT_RGBA32I: u32 = 21;
    pub const FMT_R32I: u32 = 24;
    pub const FMT_RGBA32UI: u32 = 30;
    pub const FMT_R32UI: u32 = 33;
    pub const FMT_R64UI: u32 = 40;

    // Decorations
    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_BUFFER_BLOCK: u32 = 3;
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_NO_PERSPECTIVE: u32 = 13;
    pub const DEC_FLAT: u32 = 14;
    pub const DEC_INVARIANT: u32 = 18;
    pub const DEC_CENTROID: u32 = 16;
    pub const DEC_SAMPLE: u32 = 17;
    pub const DEC_NON_WRITABLE: u32 = 24;
    pub const DEC_NON_READABLE: u32 = 25;
    pub const DEC_LOCATION: u32 = 30;
    pub const DEC_COMPONENT: u32 = 31;
    pub const DEC_INDEX: u32 = 32;
    pub const DEC_BINDING: u32 = 33;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    pub const DEC_OFFSET: u32 = 35;
    pub const DEC_NON_UNIFORM: u32 = 5300;
    pub const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
    /// `SPV_KHR_fragment_shader_barycentric`: the input is an array of the
    /// primitive's vertices' values (no `Flat` / interpolation decorations).
    pub const DEC_PER_VERTEX_KHR: u32 = 5285;

    // BuiltIns
    pub const BI_POSITION: u32 = 0;
    pub const BI_CLIP_DISTANCE: u32 = 3;
    pub const BI_CULL_DISTANCE: u32 = 4;
    pub const BI_VERTEX_ID: u32 = 5;
    pub const BI_INSTANCE_ID: u32 = 6;
    pub const BI_PRIMITIVE_ID: u32 = 7;
    pub const BI_INVOCATION_ID: u32 = 8;
    pub const BI_LAYER: u32 = 9;
    pub const BI_VIEWPORT_INDEX: u32 = 10;
    pub const BI_FRAG_COORD: u32 = 15;
    pub const BI_FRONT_FACING: u32 = 17;
    pub const BI_SAMPLE_ID: u32 = 18;
    pub const BI_SAMPLE_MASK: u32 = 20;
    pub const BI_FRAG_DEPTH: u32 = 22;
    pub const BI_HELPER_INVOCATION: u32 = 23;
    pub const BI_WORKGROUP_ID: u32 = 26;
    pub const BI_LOCAL_INVOCATION_ID: u32 = 27;
    pub const BI_GLOBAL_INVOCATION_ID: u32 = 28;
    pub const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const BI_SUBGROUP_SIZE: u32 = 36;
    pub const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const BI_VERTEX_INDEX: u32 = 42;
    pub const BI_INSTANCE_INDEX: u32 = 43;
    pub const BI_BASE_VERTEX: u32 = 4424;
    pub const BI_BASE_INSTANCE: u32 = 4425;
    pub const BI_FRAG_STENCIL_REF_EXT: u32 = 5014;
    pub const BI_BARY_COORD_KHR: u32 = 5286;
    pub const BI_BARY_COORD_NO_PERSP_KHR: u32 = 5287;
    pub const BI_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
    pub const BI_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
    pub const BI_CULL_PRIMITIVE_EXT: u32 = 5299;

    // Scopes & Memory Semantics
    pub const SCOPE_DEVICE: u32 = 1;
    pub const SCOPE_WORKGROUP: u32 = 2;
    pub const SCOPE_SUBGROUP: u32 = 3;
    pub const SCOPE_INVOCATION: u32 = 4;

    pub const MEM_SEM_NONE: u32 = 0x0;
    pub const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x8;
    pub const MEM_SEM_UNIFORM_MEMORY: u32 = 0x40;
    pub const MEM_SEM_WORKGROUP_MEMORY: u32 = 0x100;
    pub const MEM_SEM_IMAGE_MEMORY: u32 = 0x800;

    // Memory Operands
    pub const MEM_OP_ALIGNED: u32 = 0x2;

    // Group Operations
    pub const GROUP_OP_REDUCE: u32 = 0;
    pub const GROUP_OP_INCLUSIVE_SCAN: u32 = 1;
    pub const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;

    // Image Operands
    pub const IMG_OP_BIAS: u32 = 0x1;
    pub const IMG_OP_LOD: u32 = 0x2;
    pub const IMG_OP_GRAD: u32 = 0x4;
    pub const IMG_OP_CONST_OFFSET: u32 = 0x8;
    pub const IMG_OP_OFFSET: u32 = 0x10;
    pub const IMG_OP_SAMPLE: u32 = 0x40;
    pub const IMG_OP_MIN_LOD: u32 = 0x80;

    // Opcodes
    pub const OP_NOP: u16 = 0;
    pub const OP_UNDEF: u16 = 1;
    pub const OP_NAME: u16 = 5;
    pub const OP_MEMBER_NAME: u16 = 6;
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
    pub const OP_TYPE_VECTOR: u16 = 23;
    pub const OP_TYPE_MATRIX: u16 = 24;
    pub const OP_TYPE_IMAGE: u16 = 25;
    pub const OP_TYPE_SAMPLER: u16 = 26;
    pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const OP_TYPE_ARRAY: u16 = 28;
    pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const OP_TYPE_STRUCT: u16 = 30;
    pub const OP_TYPE_POINTER: u16 = 32;
    pub const OP_TYPE_FUNCTION: u16 = 33;
    pub const OP_CONSTANT_TRUE: u16 = 41;
    pub const OP_CONSTANT_FALSE: u16 = 42;
    pub const OP_CONSTANT: u16 = 43;
    pub const OP_CONSTANT_COMPOSITE: u16 = 44;
    pub const OP_CONSTANT_NULL: u16 = 46;
    pub const OP_FUNCTION: u16 = 54;
    pub const OP_FUNCTION_END: u16 = 56;
    pub const OP_VARIABLE: u16 = 59;
    pub const OP_LOAD: u16 = 61;
    pub const OP_STORE: u16 = 62;
    pub const OP_ACCESS_CHAIN: u16 = 65;
    pub const OP_DECORATE: u16 = 71;
    pub const OP_MEMBER_DECORATE: u16 = 72;
    pub const OP_VECTOR_SHUFFLE: u16 = 79;
    pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    pub const OP_COMPOSITE_EXTRACT: u16 = 81;
    pub const OP_COMPOSITE_INSERT: u16 = 82;
    pub const OP_COPY_OBJECT: u16 = 83;
    pub const OP_SAMPLED_IMAGE: u16 = 86;
    pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const OP_IMAGE_FETCH: u16 = 95;
    pub const OP_IMAGE_GATHER: u16 = 96;
    pub const OP_IMAGE_DREF_GATHER: u16 = 97;
    pub const OP_IMAGE_READ: u16 = 98;
    pub const OP_IMAGE_WRITE: u16 = 99;
    pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const OP_IMAGE_QUERY_SIZE: u16 = 104;
    pub const OP_IMAGE_QUERY_LOD: u16 = 105;
    pub const OP_IMAGE_QUERY_LEVELS: u16 = 106;
    pub const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
    pub const OP_CONVERT_F_TO_U: u16 = 109;
    pub const OP_CONVERT_F_TO_S: u16 = 110;
    pub const OP_CONVERT_S_TO_F: u16 = 111;
    pub const OP_CONVERT_U_TO_F: u16 = 112;
    pub const OP_U_CONVERT: u16 = 113;
    pub const OP_S_CONVERT: u16 = 114;
    pub const OP_F_CONVERT: u16 = 115;
    pub const OP_CONVERT_PTR_TO_U: u16 = 117;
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
    pub const OP_U_DIV: u16 = 134;
    pub const OP_S_DIV: u16 = 135;
    pub const OP_F_DIV: u16 = 136;
    pub const OP_U_MOD: u16 = 137;
    pub const OP_S_REM: u16 = 138;
    pub const OP_F_REM: u16 = 140;
    pub const OP_DOT: u16 = 148;
    pub const OP_U_MUL_EXTENDED: u16 = 151;
    pub const OP_S_MUL_EXTENDED: u16 = 152;
    pub const OP_IS_NAN: u16 = 156;
    pub const OP_IS_INF: u16 = 157;
    pub const OP_LOGICAL_EQUAL: u16 = 164;
    pub const OP_LOGICAL_NOT_EQUAL: u16 = 165;
    pub const OP_LOGICAL_OR: u16 = 166;
    pub const OP_LOGICAL_AND: u16 = 167;
    pub const OP_LOGICAL_NOT: u16 = 168;
    pub const OP_SELECT: u16 = 169;
    pub const OP_I_EQUAL: u16 = 170;
    pub const OP_I_NOT_EQUAL: u16 = 171;
    pub const OP_U_GREATER_THAN: u16 = 172;
    pub const OP_S_GREATER_THAN: u16 = 173;
    pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
    pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
    pub const OP_U_LESS_THAN: u16 = 176;
    pub const OP_S_LESS_THAN: u16 = 177;
    pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
    pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
    pub const OP_F_ORD_EQUAL: u16 = 180;
    pub const OP_F_UNORD_EQUAL: u16 = 181;
    pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
    pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
    pub const OP_F_ORD_LESS_THAN: u16 = 184;
    pub const OP_F_UNORD_LESS_THAN: u16 = 185;
    pub const OP_F_ORD_GREATER_THAN: u16 = 186;
    pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
    pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const OP_BITWISE_OR: u16 = 197;
    pub const OP_BITWISE_XOR: u16 = 198;
    pub const OP_BITWISE_AND: u16 = 199;
    pub const OP_NOT: u16 = 200;
    pub const OP_BIT_FIELD_INSERT: u16 = 201;
    pub const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const OP_BIT_REVERSE: u16 = 204;
    pub const OP_BIT_COUNT: u16 = 205;
    pub const OP_DPDX: u16 = 207;
    pub const OP_DPDY: u16 = 208;
    pub const OP_DPDX_FINE: u16 = 210;
    pub const OP_DPDY_FINE: u16 = 211;
    pub const OP_DPDX_COARSE: u16 = 213;
    pub const OP_DPDY_COARSE: u16 = 214;
    pub const OP_EMIT_VERTEX: u16 = 218;
    pub const OP_END_PRIMITIVE: u16 = 219;
    pub const OP_EMIT_STREAM_VERTEX: u16 = 220;
    pub const OP_END_STREAM_PRIMITIVE: u16 = 221;
    pub const OP_CONTROL_BARRIER: u16 = 224;
    pub const OP_MEMORY_BARRIER: u16 = 225;
    pub const OP_ATOMIC_LOAD: u16 = 227;
    pub const OP_ATOMIC_STORE: u16 = 228;
    pub const OP_ATOMIC_EXCHANGE: u16 = 229;
    pub const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const OP_ATOMIC_I_ADD: u16 = 234;
    pub const OP_ATOMIC_I_SUB: u16 = 235;
    pub const OP_ATOMIC_S_MIN: u16 = 236;
    pub const OP_ATOMIC_U_MIN: u16 = 237;
    pub const OP_ATOMIC_S_MAX: u16 = 238;
    pub const OP_ATOMIC_U_MAX: u16 = 239;
    pub const OP_ATOMIC_AND: u16 = 240;
    pub const OP_ATOMIC_OR: u16 = 241;
    pub const OP_ATOMIC_XOR: u16 = 242;
    pub const OP_PHI: u16 = 245;
    pub const OP_LOOP_MERGE: u16 = 246;
    pub const OP_SELECTION_MERGE: u16 = 247;
    pub const OP_LABEL: u16 = 248;
    pub const OP_BRANCH: u16 = 249;
    pub const OP_BRANCH_CONDITIONAL: u16 = 250;
    pub const OP_SWITCH: u16 = 251;
    pub const OP_KILL: u16 = 252;
    pub const OP_RETURN: u16 = 253;
    pub const OP_UNREACHABLE: u16 = 255;
    pub const OP_IMAGE_TEXEL_POINTER: u16 = 60;
    pub const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
    pub const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
    pub const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
    pub const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
    pub const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
    pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
    pub const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
    pub const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP_HORIZONTAL: u16 = 366;
    pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP_VERTICAL: u16 = 367;
    pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP_DIAGONAL: u16 = 368;

    // SPV_KHR_ray_query (values from the `spirv` crate's autogen tables).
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
    pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR: u16 = 6021;
    pub const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
    pub const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
    pub const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
    pub const OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;
    pub const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR: u16 = 6027;
    pub const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR: u16 = 6028;
    pub const OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR: u16 = 6029;
    pub const OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR: u16 = 6030;
    pub const OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR: u16 = 6031;
    pub const OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR: u16 = 6032;

    // GLSL.std.450 extended instructions
    pub const GLSL_ROUND: u32 = 1;
    pub const GLSL_ROUND_EVEN: u32 = 2;
    pub const GLSL_TRUNC: u32 = 3;
    pub const GLSL_F_ABS: u32 = 4;
    pub const GLSL_S_ABS: u32 = 5;
    pub const GLSL_F_SIGN: u32 = 6;
    pub const GLSL_FLOOR: u32 = 8;
    pub const GLSL_CEIL: u32 = 9;
    pub const GLSL_FRACT: u32 = 10;
    pub const GLSL_SIN: u32 = 13;
    pub const GLSL_COS: u32 = 14;
    pub const GLSL_TAN: u32 = 15;
    pub const GLSL_ASIN: u32 = 16;
    pub const GLSL_ACOS: u32 = 17;
    pub const GLSL_ATAN: u32 = 18;
    pub const GLSL_EXP2: u32 = 29;
    pub const GLSL_LOG2: u32 = 30;
    pub const GLSL_SQRT: u32 = 31;
    pub const GLSL_INVERSE_SQRT: u32 = 32;
    pub const GLSL_F_MIN: u32 = 37;
    pub const GLSL_U_MIN: u32 = 38;
    pub const GLSL_S_MIN: u32 = 39;
    pub const GLSL_F_MAX: u32 = 40;
    pub const GLSL_U_MAX: u32 = 41;
    pub const GLSL_S_MAX: u32 = 42;
    pub const GLSL_F_CLAMP: u32 = 43;
    pub const GLSL_FMA: u32 = 50;
    pub const GLSL_PACK_HALF_2X16: u32 = 58;
    pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
    pub const GLSL_FIND_I_LSB: u32 = 73;
    pub const GLSL_FIND_S_MSB: u32 = 74;
    pub const GLSL_FIND_U_MSB: u32 = 75;
    pub const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
    pub const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
    pub const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;
    pub const GLSL_N_MIN: u32 = 79;
    pub const GLSL_N_MAX: u32 = 80;
    pub const GLSL_N_CLAMP: u32 = 81;
}

/// Image type key for deduplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageTypeKey {
    pub sampled_ty: u32,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: u32,
    pub ms: u32,
    pub sampled: u32,
    pub format: u32,
}

/// Binary SPIR-V 1.6 builder.
pub struct SpirvWriter {
    next_id: u32,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<String>,
    glsl_ext_id: Option<u32>,
    addressing_model: u32,
    entry_model: u32,
    entry_func_id: u32,
    entry_interfaces: Vec<u32>,
    exec_modes: Vec<u32>,
    /// `OpSourceExtension`s (debug section 7a, before the names).
    source_exts: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_globals: Vec<u32>,
    /// Entry block's `Function`-scoped `OpVariable`s (hoisted after first `OpLabel`).
    fn_vars: Vec<u32>,
    /// Entry-block prologue instructions (hoisted right after `fn_vars`;
    /// dominates every block in the shader).
    fn_prologue: Vec<u32>,
    /// True while `fn_body` is temporarily swapped with `fn_prologue`.
    in_prologue: bool,
    /// Function body instructions (starting with the entry block's `OpLabel`).
    fn_body: Vec<u32>,
    /// Where in `fn_body` the instructions made for a console instruction begin.
    marks: Vec<(usize, u32)>,

    // Deduplication caches
    ty_void: Option<u32>,
    ty_bool: Option<u32>,
    ty_int: HashMap<(u32, u32), u32>,
    ty_float: HashMap<u32, u32>,
    ty_vec: HashMap<(u32, u32), u32>,
    ty_array: HashMap<(u32, u32), u32>,
    ty_runtime_array: HashMap<u32, u32>,
    ty_ptr: HashMap<(u32, u32), u32>,
    ty_fn: HashMap<(u32, Vec<u32>), u32>,
    ty_image: HashMap<ImageTypeKey, u32>,
    ty_sampler: Option<u32>,
    ty_sampled_image: HashMap<u32, u32>,
    ty_matrix: HashMap<(u32, u32), u32>,
    ty_ray_query: Option<u32>,
    ty_accel: Option<u32>,

    const_true: Option<u32>,
    const_false: Option<u32>,
    const_u32: HashMap<(u32, u32), u32>,
    const_u64: HashMap<(u32, u64), u32>,
    const_f32: HashMap<u32, u32>,
    const_f64: HashMap<u64, u32>,
    const_null: HashMap<u32, u32>,
    undefs: HashMap<u32, u32>,
}

impl SpirvWriter {
    pub fn new(entry_model: u32) -> Self {
        let mut w = Self {
            next_id: 1,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            glsl_ext_id: None,
            addressing_model: spv::ADDR_LOGICAL,
            entry_model,
            entry_func_id: 0,
            entry_interfaces: Vec::new(),
            exec_modes: Vec::new(),
            source_exts: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_globals: Vec::new(),
            fn_vars: Vec::new(),
            fn_prologue: Vec::new(),
            in_prologue: false,
            fn_body: Vec::new(),
            marks: Vec::new(),
            ty_void: None,
            ty_bool: None,
            ty_int: HashMap::new(),
            ty_float: HashMap::new(),
            ty_vec: HashMap::new(),
            ty_array: HashMap::new(),
            ty_runtime_array: HashMap::new(),
            ty_ptr: HashMap::new(),
            ty_fn: HashMap::new(),
            ty_image: HashMap::new(),
            ty_sampler: None,
            ty_sampled_image: HashMap::new(),
            ty_matrix: HashMap::new(),
            ty_ray_query: None,
            ty_accel: None,
            const_true: None,
            const_false: None,
            const_u32: HashMap::new(),
            const_u64: HashMap::new(),
            const_f32: HashMap::new(),
            const_f64: HashMap::new(),
            const_null: HashMap::new(),
            undefs: HashMap::new(),
        };
        w.capability(spv::CAP_SHADER);
        w.entry_func_id = w.alloc_id();
        w
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn entry_func_id(&self) -> u32 {
        self.entry_func_id
    }

    pub fn capability(&mut self, cap: u32) {
        self.capabilities.insert(cap);
    }

    pub fn extension(&mut self, ext: &str) {
        self.extensions.insert(ext.to_string());
    }

    pub fn enable_physical_storage_buffer(&mut self) {
        self.addressing_model = spv::ADDR_PHYSICAL_STORAGE_BUFFER_64;
        self.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        self.capability(spv::CAP_INT64);
    }

    pub fn glsl_ext(&mut self) -> u32 {
        if let Some(id) = self.glsl_ext_id {
            return id;
        }
        let id = self.alloc_id();
        self.glsl_ext_id = Some(id);
        id
    }

    pub fn add_interface(&mut self, var_id: u32) {
        if !self.entry_interfaces.contains(&var_id) {
            self.entry_interfaces.push(var_id);
        }
    }

    pub fn exec_mode(&mut self, mode: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(2 + literals.len());
        ops.push(self.entry_func_id);
        ops.push(mode);
        ops.extend_from_slice(literals);
        emit_raw(&mut self.exec_modes, spv::OP_EXECUTION_MODE, &ops);
    }

    /// `OpSourceExtension "text"` (a note the host can read; no meaning to the driver).
    pub fn source_extension(&mut self, text: &str) {
        let mut ops = Vec::new();
        encode_string(&mut ops, text);
        emit_raw(&mut self.source_exts, 4, &ops);
    }

    pub fn name(&mut self, id: u32, name: &str) {
        let mut ops = vec![id];
        encode_string(&mut ops, name);
        emit_raw(&mut self.names, spv::OP_NAME, &ops);
    }

    pub fn decorate(&mut self, target: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(2 + literals.len());
        ops.push(target);
        ops.push(dec);
        ops.extend_from_slice(literals);
        emit_raw(&mut self.decorations, spv::OP_DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(3 + literals.len());
        ops.push(struct_ty);
        ops.push(member);
        ops.push(dec);
        ops.extend_from_slice(literals);
        emit_raw(&mut self.decorations, spv::OP_MEMBER_DECORATE, &ops);
    }

    // ---- Types ----

    pub fn ty_void(&mut self) -> u32 {
        if let Some(id) = self.ty_void {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_TYPE_VOID, &[id]);
        self.ty_void = Some(id);
        id
    }

    pub fn ty_bool(&mut self) -> u32 {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_TYPE_BOOL, &[id]);
        self.ty_bool = Some(id);
        id
    }

    pub fn ty_int(&mut self, width: u32, signed: u32) -> u32 {
        if width == 64 {
            self.capability(spv::CAP_INT64);
        } else if width == 16 {
            self.capability(spv::CAP_INT16);
        } else if width == 8 {
            self.capability(spv::CAP_INT8);
        }
        if let Some(&id) = self.ty_int.get(&(width, signed)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_INT,
            &[id, width, signed],
        );
        self.ty_int.insert((width, signed), id);
        id
    }

    pub fn ty_u32(&mut self) -> u32 {
        self.ty_int(32, 0)
    }

    pub fn ty_i32(&mut self) -> u32 {
        self.ty_int(32, 1)
    }

    pub fn ty_u64(&mut self) -> u32 {
        self.ty_int(64, 0)
    }

    pub fn ty_float(&mut self, width: u32) -> u32 {
        if width == 64 {
            self.capability(spv::CAP_FLOAT64);
        } else if width == 16 {
            self.capability(spv::CAP_FLOAT16);
        }
        if let Some(&id) = self.ty_float.get(&width) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_TYPE_FLOAT, &[id, width]);
        self.ty_float.insert(width, id);
        id
    }

    pub fn ty_f32(&mut self) -> u32 {
        self.ty_float(32)
    }

    pub fn ty_vec(&mut self, elem: u32, count: u32) -> u32 {
        if let Some(&id) = self.ty_vec.get(&(elem, count)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_VECTOR,
            &[id, elem, count],
        );
        self.ty_vec.insert((elem, count), id);
        id
    }

    /// `OpTypeMatrix` of `cols` columns of the vector type `col_ty`.
    pub fn ty_matrix(&mut self, col_ty: u32, cols: u32) -> u32 {
        if let Some(&id) = self.ty_matrix.get(&(col_ty, cols)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_MATRIX,
            &[id, col_ty, cols],
        );
        self.ty_matrix.insert((col_ty, cols), id);
        id
    }

    /// `OpTypeRayQueryKHR`; declares the capability and extension it needs.
    pub fn ty_ray_query(&mut self) -> u32 {
        self.capability(spv::CAP_RAY_QUERY_KHR);
        self.extension(spv::EXT_RAY_QUERY);
        if let Some(id) = self.ty_ray_query {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_TYPE_RAY_QUERY_KHR, &[id]);
        self.ty_ray_query = Some(id);
        id
    }

    /// `OpTypeAccelerationStructureKHR`; declares the capability and extension it needs.
    pub fn ty_accel_struct(&mut self) -> u32 {
        self.capability(spv::CAP_RAY_QUERY_KHR);
        self.extension(spv::EXT_RAY_QUERY);
        if let Some(id) = self.ty_accel {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_ACCELERATION_STRUCTURE_KHR,
            &[id],
        );
        self.ty_accel = Some(id);
        id
    }

    pub fn ty_array(&mut self, elem: u32, len: u32) -> u32 {
        let len_id = self.const_u32(len);
        if let Some(&id) = self.ty_array.get(&(elem, len_id)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_ARRAY,
            &[id, elem, len_id],
        );
        self.ty_array.insert((elem, len_id), id);
        id
    }

    pub fn ty_runtime_array(&mut self, elem: u32) -> u32 {
        if let Some(&id) = self.ty_runtime_array.get(&elem) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_RUNTIME_ARRAY,
            &[id, elem],
        );
        self.ty_runtime_array.insert(elem, id);
        id
    }

    /// Always creates a fresh struct type (structs may have distinct decorations/layouts).
    pub fn ty_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(1 + members.len());
        ops.push(id);
        ops.extend_from_slice(members);
        emit_raw(&mut self.types_globals, spv::OP_TYPE_STRUCT, &ops);
        id
    }

    pub fn ty_ptr(&mut self, storage_class: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ty_ptr.get(&(storage_class, pointee)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_POINTER,
            &[id, storage_class, pointee],
        );
        self.ty_ptr.insert((storage_class, pointee), id);
        id
    }

    pub fn ty_fn(&mut self, ret: u32, params: &[u32]) -> u32 {
        let key = (ret, params.to_vec());
        if let Some(&id) = self.ty_fn.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + params.len());
        ops.push(id);
        ops.push(ret);
        ops.extend_from_slice(params);
        emit_raw(&mut self.types_globals, spv::OP_TYPE_FUNCTION, &ops);
        self.ty_fn.insert(key, id);
        id
    }

    pub fn ty_image(&mut self, key: ImageTypeKey) -> u32 {
        if let Some(&id) = self.ty_image.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_IMAGE,
            &[
                id,
                key.sampled_ty,
                key.dim,
                key.depth,
                key.arrayed,
                key.ms,
                key.sampled,
                key.format,
            ],
        );
        self.ty_image.insert(key, id);
        id
    }

    pub fn ty_sampler(&mut self) -> u32 {
        if let Some(id) = self.ty_sampler {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_TYPE_SAMPLER, &[id]);
        self.ty_sampler = Some(id);
        id
    }

    pub fn ty_sampled_image(&mut self, image_ty: u32) -> u32 {
        if let Some(&id) = self.ty_sampled_image.get(&image_ty) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_TYPE_SAMPLED_IMAGE,
            &[id, image_ty],
        );
        self.ty_sampled_image.insert(image_ty, id);
        id
    }

    // ---- Constants & Globals ----

    pub fn const_bool(&mut self, v: bool) -> u32 {
        let ty = self.ty_bool();
        if v {
            if let Some(id) = self.const_true {
                return id;
            }
            let id = self.alloc_id();
            emit_raw(&mut self.types_globals, spv::OP_CONSTANT_TRUE, &[ty, id]);
            self.const_true = Some(id);
            id
        } else {
            if let Some(id) = self.const_false {
                return id;
            }
            let id = self.alloc_id();
            emit_raw(&mut self.types_globals, spv::OP_CONSTANT_FALSE, &[ty, id]);
            self.const_false = Some(id);
            id
        }
    }

    pub fn const_int32(&mut self, ty: u32, bits: u32) -> u32 {
        if let Some(&id) = self.const_u32.get(&(ty, bits)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_CONSTANT, &[ty, id, bits]);
        self.const_u32.insert((ty, bits), id);
        id
    }

    pub fn const_u32(&mut self, v: u32) -> u32 {
        let ty = self.ty_u32();
        self.const_int32(ty, v)
    }

    pub fn const_i32(&mut self, v: i32) -> u32 {
        let ty = self.ty_i32();
        self.const_int32(ty, v as u32)
    }

    pub fn const_u64(&mut self, v: u64) -> u32 {
        let ty = self.ty_u64();
        if let Some(&id) = self.const_u64.get(&(ty, v)) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_CONSTANT,
            &[ty, id, v as u32, (v >> 32) as u32],
        );
        self.const_u64.insert((ty, v), id);
        id
    }

    pub fn const_f32(&mut self, bits: u32) -> u32 {
        let ty = self.ty_f32();
        if let Some(&id) = self.const_f32.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_CONSTANT, &[ty, id, bits]);
        self.const_f32.insert(bits, id);
        id
    }

    pub fn const_f64(&mut self, bits: u64) -> u32 {
        let ty = self.ty_float(64);
        if let Some(&id) = self.const_f64.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(
            &mut self.types_globals,
            spv::OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.const_f64.insert(bits, id);
        id
    }

    pub fn const_composite(&mut self, ty: u32, elems: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + elems.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(elems);
        emit_raw(&mut self.types_globals, spv::OP_CONSTANT_COMPOSITE, &ops);
        id
    }

    pub fn const_null(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.const_null.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_CONSTANT_NULL, &[ty, id]);
        self.const_null.insert(ty, id);
        id
    }

    pub fn undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        emit_raw(&mut self.types_globals, spv::OP_UNDEF, &[ty, id]);
        self.undefs.insert(ty, id);
        id
    }

    pub fn global_var(&mut self, ptr_ty: u32, storage_class: u32, init: Option<u32>) -> u32 {
        let id = self.alloc_id();
        if let Some(init_id) = init {
            emit_raw(
                &mut self.types_globals,
                spv::OP_VARIABLE,
                &[ptr_ty, id, storage_class, init_id],
            );
        } else {
            emit_raw(
                &mut self.types_globals,
                spv::OP_VARIABLE,
                &[ptr_ty, id, storage_class],
            );
        }
        // SPIR-V 1.4+ requires every statically referenced module-scope OpVariable
        // (Input, Output, Uniform, UniformConstant, StorageBuffer, PushConstant,
        // Workgroup, Private) to be listed in OpEntryPoint's interface.
        self.add_interface(id);
        id
    }

    /// Declares a `Function`-scope local variable (automatically hoisted to the
    /// top of `main`'s entry block).
    pub fn local_var(&mut self, pointee_ty: u32) -> u32 {
        let ptr_ty = self.ty_ptr(spv::SC_FUNCTION, pointee_ty);
        let id = self.alloc_id();
        emit_raw(
            &mut self.fn_vars,
            spv::OP_VARIABLE,
            &[ptr_ty, id, spv::SC_FUNCTION],
        );
        id
    }

    // ---- Function Body Instructions ----

    /// Redirects body emission into the entry-block prologue (`fn_prologue`),
    /// which is spliced right after `fn_vars` in [`Self::finish`] and dominates
    /// every block in `main`. Re-entrant.
    pub fn enter_prologue(&mut self) -> bool {
        if self.in_prologue {
            return false;
        }
        self.in_prologue = true;
        std::mem::swap(&mut self.fn_body, &mut self.fn_prologue);
        true
    }

    pub fn leave_prologue(&mut self, entered: bool) {
        if entered {
            std::mem::swap(&mut self.fn_body, &mut self.fn_prologue);
            self.in_prologue = false;
        }
    }

    /// Emits an instruction with no result ID into `main`'s body.
    pub fn emit_void(&mut self, opcode: u16, operands: &[u32]) {
        emit_raw(&mut self.fn_body, opcode, operands);
    }

    /// Emits an instruction producing a typed result ID into `main`'s body.
    pub fn emit_res(&mut self, opcode: u16, result_ty: u32, operands: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(result_ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        emit_raw(&mut self.fn_body, opcode, &ops);
        id
    }

    /// Emits an instruction producing a pre-allocated result ID (used for `OpPhi` / SSA).
    pub fn emit_res_id(&mut self, opcode: u16, result_ty: u32, result_id: u32, operands: &[u32]) {
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(result_ty);
        ops.push(result_id);
        ops.extend_from_slice(operands);
        emit_raw(&mut self.fn_body, opcode, &ops);
    }

    /// Emits `OpExtInst` for `GLSL.std.450`.
    pub fn glsl_op(&mut self, result_ty: u32, ext_op: u32, operands: &[u32]) -> u32 {
        let ext = self.glsl_ext();
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(4 + operands.len());
        ops.push(result_ty);
        ops.push(id);
        ops.push(ext);
        ops.push(ext_op);
        ops.extend_from_slice(operands);
        emit_raw(&mut self.fn_body, spv::OP_EXT_INST, &ops);
        id
    }

    pub fn label(&mut self, label_id: u32) {
        emit_raw(&mut self.fn_body, spv::OP_LABEL, &[label_id]);
    }

    /// What the instructions that follow are made for (`ssa::Origin`), until told otherwise.
    pub fn made_for(&mut self, origin: u32) {
        if self.marks.last().map_or(0, |m| m.1) != origin {
            self.marks.push((self.fn_body.len(), origin));
        }
    }

    /// Current word length of `fn_body`, for two-pass `OpPhi` operand patching.
    pub fn fn_body_len(&self) -> usize {
        self.fn_body.len()
    }

    /// Patches a single word in `fn_body` after all blocks have been emitted.
    pub fn patch_fn_body_word(&mut self, index: usize, word: u32) {
        self.fn_body[index] = word;
    }

    /// Assembles the complete SPIR-V 1.6 word stream.
    pub fn finish(self) -> Vec<u32> {
        self.finish_marked().0
    }

    /// [`SpirvWriter::finish`], and where in the words what was made for what begins
    /// ([`SpirvWriter::made_for`]).
    pub fn finish_marked(mut self) -> (Vec<u32>, Vec<(usize, u32)>) {
        let void_ty = self.ty_void();
        let fn_ty = self.ty_fn(void_ty, &[]);

        let mut out = Vec::with_capacity(128 + self.types_globals.len() + self.fn_body.len());
        // Header
        out.push(spv::MAGIC);
        out.push(spv::VERSION_1_6);
        out.push(spv::GENERATOR);
        out.push(self.next_id);
        out.push(0);

        // 1. Capabilities
        for &cap in &self.capabilities {
            emit_raw(&mut out, spv::OP_CAPABILITY, &[cap]);
        }

        // 2. Extensions
        for ext in &self.extensions {
            let mut ops = Vec::new();
            encode_string(&mut ops, ext);
            emit_raw(&mut out, spv::OP_EXTENSION, &ops);
        }

        // 3. ExtInstImport
        if let Some(ext_id) = self.glsl_ext_id {
            let mut ops = vec![ext_id];
            encode_string(&mut ops, "GLSL.std.450");
            emit_raw(&mut out, spv::OP_EXT_INST_IMPORT, &ops);
        }

        // 4. MemoryModel
        emit_raw(
            &mut out,
            spv::OP_MEMORY_MODEL,
            &[self.addressing_model, spv::MEM_GLSL450],
        );

        // 5. EntryPoint
        {
            let mut ops = vec![self.entry_model, self.entry_func_id];
            encode_string(&mut ops, "main");
            ops.extend_from_slice(&self.entry_interfaces);
            emit_raw(&mut out, spv::OP_ENTRY_POINT, &ops);
        }

        // 6. ExecutionModes
        out.extend_from_slice(&self.exec_modes);

        // 7. Debug: source extensions, then names
        out.extend_from_slice(&self.source_exts);
        out.extend_from_slice(&self.names);

        // 8. Decorations
        out.extend_from_slice(&self.decorations);

        // 9. Types, Constants, Global Variables
        out.extend_from_slice(&self.types_globals);

        // 10. Entry function `main`
        emit_raw(
            &mut out,
            spv::OP_FUNCTION,
            &[void_ty, self.entry_func_id, 0, fn_ty],
        );

        // Splice `fn_vars` + `fn_prologue` right after the first `OpLabel`
        // (2 words: [word_count<<16 | 248, label_id]).
        if self.fn_body.len() >= 2 && (self.fn_body[0] & 0xFFFF) == spv::OP_LABEL as u32 {
            out.extend_from_slice(&self.fn_body[..2]);
            out.extend_from_slice(&self.fn_vars);
            out.extend_from_slice(&self.fn_prologue);
            for m in &mut self.marks {
                m.0 = out.len() + m.0.saturating_sub(2);
            }
            out.extend_from_slice(&self.fn_body[2..]);
        } else {
            let entry_label = self.next_id;
            out[3] = entry_label + 1;
            emit_raw(&mut out, spv::OP_LABEL, &[entry_label]);
            out.extend_from_slice(&self.fn_vars);
            out.extend_from_slice(&self.fn_prologue);
            for m in &mut self.marks {
                m.0 += out.len();
            }
            out.extend_from_slice(&self.fn_body);
        }

        emit_raw(&mut out, spv::OP_FUNCTION_END, &[]);
        (out, self.marks)
    }
}

#[inline]
fn emit_raw(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    buf.push((word_count << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

fn encode_string(out: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut word = 0u32;
        for b in 0..4 {
            if i + b < bytes.len() {
                word |= (bytes[i + b] as u32) << (b * 8);
            }
        }
        out.push(word);
        i += 4;
    }
    if bytes.len() % 4 == 0 {
        out.push(0);
    }
}
