//! The operations of the SSA form ([`super`]) and what is known about each.
//!
//! One row of the table below per operation: its SPIR-V opcode, the layout of
//! its operands ([`Shape`]), and its [`Class`] (what it does besides making a
//! value). The class is what every pass asks before it moves, merges or drops
//! an instruction, so a new operation is safe as soon as its row is right.
//!
//! An opcode without a row is refused by the reader ([`super::read`]): the
//! module is then used as the emitter made it.

/// What an operation does besides making its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// A module-scope constant, variable or undefined value; or a `Function` variable.
    Declaration,
    /// A function of its operands alone. May be moved, repeated and dropped.
    Pure,
    /// As [`Class::Pure`], but the value depends on which invocations run it together (subgroup
    /// operations, derivatives, `IsHelperInvocation`). May be dropped, and merged with an equal
    /// one that the same invocations run; never moved to another block.
    Convergent,
    /// Reads memory: through the pointer in operand 0, or through an image. May be dropped.
    Read,
    /// Writes memory, or reads and writes it (atomics).
    Write,
    /// Orders memory accesses, or makes invocations wait for each other.
    Barrier,
    /// Changes something else outside the values: demotes the invocation, emits a vertex, steps a
    /// ray query.
    Effect,
    /// Ends a block, or says how it is structured.
    Control,
}

/// How an instruction's operands are laid out in SPIR-V, one character each, after the result
/// type and id:
/// - `v`: one value; `V`: values up to the end;
/// - `l`: one literal word; `L`: literals up to the end;
/// - `I`: image operands: nothing, or a literal mask and then values;
/// - `M`: memory operands: nothing, or a literal mask and then literals.
pub type Shape = &'static str;

macro_rules! ops {
    ($( $name:ident = $code:literal, $result:literal, $shape:literal, $class:ident; )*) => {
        /// An operation. Named and numbered as in SPIR-V; `GLSL.std.450` instructions are
        /// [`Op::Ext`] with their number as the first literal.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u16)]
        pub enum Op { $( $name = $code, )* }

        impl Op {
            /// Every operation of the table.
            pub const ALL: &'static [Op] = &[ $( Op::$name, )* ];

            /// The operation of a SPIR-V opcode, if the table has it.
            pub fn from_code(code: u16) -> Option<Op> {
                Some(match code { $( $code => Op::$name, )* _ => return None })
            }

            /// Whether it makes a value (has a result type and id).
            pub fn has_result(self) -> bool {
                match self { $( Op::$name => $result == 1, )* }
            }

            pub fn shape(self) -> Shape {
                match self { $( Op::$name => $shape, )* }
            }

            pub fn class(self) -> Class {
                match self { $( Op::$name => Class::$class, )* }
            }
        }
    };
}

ops! {
    // Module scope.
    Undef = 1, 1, "", Declaration;
    ConstantTrue = 41, 1, "", Declaration;
    ConstantFalse = 42, 1, "", Declaration;
    Constant = 43, 1, "L", Declaration;
    ConstantComposite = 44, 1, "V", Declaration;
    ConstantNull = 46, 1, "", Declaration;
    // (the storage class, then an initialiser)
    Variable = 59, 1, "lV", Declaration;

    // `GLSL.std.450` (the instruction's number is the first literal; the reader drops the
    // import's id and the writer puts it back).
    Ext = 12, 1, "lV", Pure;

    // Pointers and memory.
    ImageTexelPointer = 60, 1, "vvv", Pure;
    Load = 61, 1, "vM", Read;
    Store = 62, 0, "vvM", Write;
    AccessChain = 65, 1, "vV", Pure;
    ArrayLength = 68, 1, "vl", Pure;
    ConvertUToPtr = 120, 1, "v", Pure;
    AtomicLoad = 227, 1, "vvv", Write;
    AtomicStore = 228, 0, "vvvv", Write;
    AtomicExchange = 229, 1, "vvvv", Write;
    AtomicCompareExchange = 230, 1, "vvvvvv", Write;
    AtomicIAdd = 234, 1, "vvvv", Write;
    AtomicISub = 235, 1, "vvvv", Write;
    AtomicSMin = 236, 1, "vvvv", Write;
    AtomicUMin = 237, 1, "vvvv", Write;
    AtomicSMax = 238, 1, "vvvv", Write;
    AtomicUMax = 239, 1, "vvvv", Write;
    AtomicAnd = 240, 1, "vvvv", Write;
    AtomicOr = 241, 1, "vvvv", Write;
    AtomicXor = 242, 1, "vvvv", Write;

    // Vectors and structs.
    VectorExtractDynamic = 77, 1, "vv", Pure;
    VectorShuffle = 79, 1, "vvL", Pure;
    CompositeConstruct = 80, 1, "V", Pure;
    CompositeExtract = 81, 1, "vL", Pure;
    CompositeInsert = 82, 1, "vvL", Pure;
    CopyObject = 83, 1, "v", Pure;

    // Images.
    SampledImage = 86, 1, "vv", Pure;
    ImageSampleImplicitLod = 87, 1, "vvI", Read;
    ImageSampleExplicitLod = 88, 1, "vvI", Read;
    ImageSampleDrefImplicitLod = 89, 1, "vvvI", Read;
    ImageSampleDrefExplicitLod = 90, 1, "vvvI", Read;
    ImageFetch = 95, 1, "vvI", Read;
    ImageGather = 96, 1, "vvvI", Read;
    ImageDrefGather = 97, 1, "vvvI", Read;
    ImageRead = 98, 1, "vvI", Read;
    ImageWrite = 99, 0, "vvvI", Write;
    ImageQuerySizeLod = 103, 1, "vv", Pure;
    ImageQuerySize = 104, 1, "v", Pure;
    ImageQueryLod = 105, 1, "vv", Convergent;
    ImageQueryLevels = 106, 1, "v", Pure;
    ImageQuerySamples = 107, 1, "v", Pure;

    // Conversions.
    ConvertFToU = 109, 1, "v", Pure;
    ConvertFToS = 110, 1, "v", Pure;
    ConvertSToF = 111, 1, "v", Pure;
    ConvertUToF = 112, 1, "v", Pure;
    UConvert = 113, 1, "v", Pure;
    SConvert = 114, 1, "v", Pure;
    FConvert = 115, 1, "v", Pure;
    Bitcast = 124, 1, "v", Pure;

    // Arithmetic.
    SNegate = 126, 1, "v", Pure;
    FNegate = 127, 1, "v", Pure;
    IAdd = 128, 1, "vv", Pure;
    FAdd = 129, 1, "vv", Pure;
    ISub = 130, 1, "vv", Pure;
    FSub = 131, 1, "vv", Pure;
    IMul = 132, 1, "vv", Pure;
    FMul = 133, 1, "vv", Pure;
    UDiv = 134, 1, "vv", Pure;
    SDiv = 135, 1, "vv", Pure;
    FDiv = 136, 1, "vv", Pure;
    UMod = 137, 1, "vv", Pure;
    SRem = 138, 1, "vv", Pure;
    FRem = 140, 1, "vv", Pure;
    Dot = 148, 1, "vv", Pure;
    UMulExtended = 151, 1, "vv", Pure;
    SMulExtended = 152, 1, "vv", Pure;

    // Comparison and logic.
    Any = 154, 1, "v", Pure;
    All = 155, 1, "v", Pure;
    IsNan = 156, 1, "v", Pure;
    IsInf = 157, 1, "v", Pure;
    LogicalEqual = 164, 1, "vv", Pure;
    LogicalNotEqual = 165, 1, "vv", Pure;
    LogicalOr = 166, 1, "vv", Pure;
    LogicalAnd = 167, 1, "vv", Pure;
    LogicalNot = 168, 1, "v", Pure;
    Select = 169, 1, "vvv", Pure;
    IEqual = 170, 1, "vv", Pure;
    INotEqual = 171, 1, "vv", Pure;
    UGreaterThan = 172, 1, "vv", Pure;
    SGreaterThan = 173, 1, "vv", Pure;
    UGreaterThanEqual = 174, 1, "vv", Pure;
    SGreaterThanEqual = 175, 1, "vv", Pure;
    ULessThan = 176, 1, "vv", Pure;
    SLessThan = 177, 1, "vv", Pure;
    ULessThanEqual = 178, 1, "vv", Pure;
    SLessThanEqual = 179, 1, "vv", Pure;
    FOrdEqual = 180, 1, "vv", Pure;
    FUnordEqual = 181, 1, "vv", Pure;
    FOrdNotEqual = 182, 1, "vv", Pure;
    FUnordNotEqual = 183, 1, "vv", Pure;
    FOrdLessThan = 184, 1, "vv", Pure;
    FUnordLessThan = 185, 1, "vv", Pure;
    FOrdGreaterThan = 186, 1, "vv", Pure;
    FUnordGreaterThan = 187, 1, "vv", Pure;
    FOrdLessThanEqual = 188, 1, "vv", Pure;
    FUnordLessThanEqual = 189, 1, "vv", Pure;
    FOrdGreaterThanEqual = 190, 1, "vv", Pure;
    FUnordGreaterThanEqual = 191, 1, "vv", Pure;

    // Bits.
    ShiftRightLogical = 194, 1, "vv", Pure;
    ShiftRightArithmetic = 195, 1, "vv", Pure;
    ShiftLeftLogical = 196, 1, "vv", Pure;
    BitwiseOr = 197, 1, "vv", Pure;
    BitwiseXor = 198, 1, "vv", Pure;
    BitwiseAnd = 199, 1, "vv", Pure;
    Not = 200, 1, "v", Pure;
    BitFieldInsert = 201, 1, "vvvv", Pure;
    BitFieldSExtract = 202, 1, "vvv", Pure;
    BitFieldUExtract = 203, 1, "vvv", Pure;
    BitReverse = 204, 1, "v", Pure;
    BitCount = 205, 1, "v", Pure;

    // Derivatives.
    DPdx = 207, 1, "v", Convergent;
    DPdy = 208, 1, "v", Convergent;
    DPdxFine = 210, 1, "v", Convergent;
    DPdyFine = 211, 1, "v", Convergent;
    DPdxCoarse = 213, 1, "v", Convergent;
    DPdyCoarse = 214, 1, "v", Convergent;

    // Stage effects.
    EmitVertex = 218, 0, "", Effect;
    EndPrimitive = 219, 0, "", Effect;
    EmitStreamVertex = 220, 0, "v", Effect;
    EndStreamPrimitive = 221, 0, "v", Effect;
    SetMeshOutputsExt = 5295, 0, "vv", Effect;
    DemoteToHelperInvocation = 5380, 0, "", Effect;
    IsHelperInvocation = 5381, 1, "", Convergent;

    // Barriers.
    ControlBarrier = 224, 0, "vvv", Barrier;
    MemoryBarrier = 225, 0, "vv", Barrier;

    // Subgroups. (operand 0 is the scope; `l` the group operation: 0 reduce, 1 inclusive and
    // 2 exclusive scan)
    WaveElect = 333, 1, "v", Convergent;
    WaveAll = 334, 1, "vv", Convergent;
    WaveAny = 335, 1, "vv", Convergent;
    WaveAllEqual = 336, 1, "vv", Convergent;
    WaveBroadcast = 337, 1, "vvv", Convergent;
    WaveBroadcastFirst = 338, 1, "vv", Convergent;
    WaveBallot = 339, 1, "vv", Convergent;
    WaveInverseBallot = 340, 1, "vv", Convergent;
    WaveBallotBitExtract = 341, 1, "vvv", Convergent;
    WaveBallotBitCount = 342, 1, "vlv", Convergent;
    WaveBallotFindLsb = 343, 1, "vv", Convergent;
    WaveBallotFindMsb = 344, 1, "vv", Convergent;
    WaveShuffle = 345, 1, "vvv", Convergent;
    WaveShuffleXor = 346, 1, "vvv", Convergent;
    WaveShuffleUp = 347, 1, "vvv", Convergent;
    WaveShuffleDown = 348, 1, "vvv", Convergent;
    WaveIAdd = 349, 1, "vlvV", Convergent;
    WaveFAdd = 350, 1, "vlvV", Convergent;
    WaveIMul = 351, 1, "vlvV", Convergent;
    WaveFMul = 352, 1, "vlvV", Convergent;
    WaveSMin = 353, 1, "vlvV", Convergent;
    WaveUMin = 354, 1, "vlvV", Convergent;
    WaveFMin = 355, 1, "vlvV", Convergent;
    WaveSMax = 356, 1, "vlvV", Convergent;
    WaveUMax = 357, 1, "vlvV", Convergent;
    WaveFMax = 358, 1, "vlvV", Convergent;
    WaveBitwiseAnd = 359, 1, "vlvV", Convergent;
    WaveBitwiseOr = 360, 1, "vlvV", Convergent;
    WaveBitwiseXor = 361, 1, "vlvV", Convergent;
    WaveQuadBroadcast = 365, 1, "vvv", Convergent;
    WaveQuadSwap = 366, 1, "vvv", Convergent;

    // Ray queries (`SPV_KHR_ray_query`): the query is a `Function` variable, operand 0.
    ConvertUToAccel = 4447, 1, "v", Pure;
    RayInitialize = 4473, 0, "vvvvvvvv", Effect;
    RayTerminate = 4474, 0, "v", Effect;
    RayGenerateIntersection = 4475, 0, "vv", Effect;
    RayConfirmIntersection = 4476, 0, "v", Effect;
    RayProceed = 4477, 1, "v", Effect;
    RayIntersectionType = 4479, 1, "vv", Read;
    RayTMin = 6016, 1, "v", Read;
    RayFlags = 6017, 1, "v", Read;
    RayIntersectionT = 6018, 1, "vv", Read;
    RayInstanceCustomIndex = 6019, 1, "vv", Read;
    RayInstanceId = 6020, 1, "vv", Read;
    RaySbtOffset = 6021, 1, "vv", Read;
    RayGeometryIndex = 6022, 1, "vv", Read;
    RayPrimitiveIndex = 6023, 1, "vv", Read;
    RayBarycentrics = 6024, 1, "vv", Read;
    RayFrontFace = 6025, 1, "vv", Read;
    RayObjectDirection = 6027, 1, "vv", Read;
    RayObjectOrigin = 6028, 1, "vv", Read;
    RayWorldDirection = 6029, 1, "v", Read;
    RayWorldOrigin = 6030, 1, "v", Read;
    RayObjectToWorld = 6031, 1, "vv", Read;
    RayWorldToObject = 6032, 1, "vv", Read;

    // Joins. (their predecessors are the block's, in order; the reader and the writer pair
    // them up)
    Phi = 245, 1, "V", Control;
}

impl Op {
    /// The SPIR-V opcode.
    pub fn code(self) -> u16 {
        self as u16
    }

    /// Whether a card may fuse it with another (a product with a sum), unless it is told not to.
    pub fn may_fuse(self) -> bool {
        matches!(self, Op::FAdd | Op::FSub | Op::FMul | Op::FDiv)
    }

    /// Whether the two operands may change places without changing the value. Float sums and
    /// products are: which NaN they give is not specified, and nothing else depends on the order.
    pub fn commutes(self) -> bool {
        use Op::*;
        matches!(
            self,
            IAdd | IMul
                | FAdd
                | FMul
                | BitwiseAnd
                | BitwiseOr
                | BitwiseXor
                | LogicalAnd
                | LogicalOr
                | LogicalEqual
                | LogicalNotEqual
                | IEqual
                | INotEqual
                | FOrdEqual
                | FUnordEqual
                | FOrdNotEqual
                | FUnordNotEqual
                | Dot
        )
    }

    /// The comparison that gives the same value with its operands the other way round.
    pub fn swapped(self) -> Option<Op> {
        use Op::*;
        Some(match self {
            UGreaterThan => ULessThan,
            ULessThan => UGreaterThan,
            UGreaterThanEqual => ULessThanEqual,
            ULessThanEqual => UGreaterThanEqual,
            SGreaterThan => SLessThan,
            SLessThan => SGreaterThan,
            SGreaterThanEqual => SLessThanEqual,
            SLessThanEqual => SGreaterThanEqual,
            FOrdGreaterThan => FOrdLessThan,
            FOrdLessThan => FOrdGreaterThan,
            FOrdGreaterThanEqual => FOrdLessThanEqual,
            FOrdLessThanEqual => FOrdGreaterThanEqual,
            FUnordGreaterThan => FUnordLessThan,
            FUnordLessThan => FUnordGreaterThan,
            FUnordGreaterThanEqual => FUnordLessThanEqual,
            FUnordLessThanEqual => FUnordGreaterThanEqual,
            op if op.commutes() => op,
            _ => return None,
        })
    }

    /// The comparison that holds exactly where this one does not (ordered and unordered float
    /// comparisons are each other's, so NaN is right too).
    pub fn opposite(self) -> Option<Op> {
        use Op::*;
        Some(match self {
            LogicalEqual => LogicalNotEqual,
            LogicalNotEqual => LogicalEqual,
            IEqual => INotEqual,
            INotEqual => IEqual,
            UGreaterThan => ULessThanEqual,
            ULessThanEqual => UGreaterThan,
            ULessThan => UGreaterThanEqual,
            UGreaterThanEqual => ULessThan,
            SGreaterThan => SLessThanEqual,
            SLessThanEqual => SGreaterThan,
            SLessThan => SGreaterThanEqual,
            SGreaterThanEqual => SLessThan,
            FOrdEqual => FUnordNotEqual,
            FUnordNotEqual => FOrdEqual,
            FUnordEqual => FOrdNotEqual,
            FOrdNotEqual => FUnordEqual,
            FOrdLessThan => FUnordGreaterThanEqual,
            FUnordGreaterThanEqual => FOrdLessThan,
            FOrdGreaterThan => FUnordLessThanEqual,
            FUnordLessThanEqual => FOrdGreaterThan,
            FOrdLessThanEqual => FUnordGreaterThan,
            FUnordGreaterThan => FOrdLessThanEqual,
            FOrdGreaterThanEqual => FUnordLessThan,
            FUnordLessThan => FOrdGreaterThanEqual,
            _ => return None,
        })
    }

    /// An integer comparison (operands of an integer type).
    pub fn is_int_compare(self) -> bool {
        (Op::IEqual..=Op::SLessThanEqual).contains(&self)
    }

    /// A float comparison.
    pub fn is_float_compare(self) -> bool {
        (Op::FOrdEqual..=Op::FUnordGreaterThanEqual).contains(&self)
    }

    /// An atomic read-modify-write, load or store through the pointer in operand 0.
    pub fn is_atomic(self) -> bool {
        (Op::AtomicLoad..=Op::AtomicXor).contains(&self)
    }

    /// Reads or samples an image (operand 0 is the image or sampled image).
    pub fn is_image_read(self) -> bool {
        (Op::ImageSampleImplicitLod..=Op::ImageRead).contains(&self)
    }

    /// A ray query's getter (reads the state of the query variable in operand 0).
    pub fn is_ray_getter(self) -> bool {
        self == Op::RayIntersectionType || (Op::RayTMin..=Op::RayWorldToObject).contains(&self)
    }

    /// Changes the state of the query variable in operand 0.
    pub fn is_ray_step(self) -> bool {
        (Op::RayInitialize..=Op::RayProceed).contains(&self)
    }

    /// An operation over the invocations of the subgroup or quad.
    pub fn is_wave(self) -> bool {
        (Op::WaveElect..=Op::WaveQuadSwap).contains(&self)
    }

    /// Takes the sampling rate from the neighbours in the quad, not from an operand.
    pub fn is_implicit_lod(self) -> bool {
        matches!(
            self,
            Op::ImageSampleImplicitLod | Op::ImageSampleDrefImplicitLod | Op::ImageQueryLod
        )
    }
}

/// `GLSL.std.450` instruction numbers.
#[allow(missing_docs)]
pub mod glsl {
    pub const ROUND: u32 = 1;
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const F_SIGN: u32 = 6;
    pub const S_SIGN: u32 = 7;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const TAN: u32 = 15;
    pub const ASIN: u32 = 16;
    pub const ACOS: u32 = 17;
    pub const ATAN: u32 = 18;
    pub const SINH: u32 = 19;
    pub const COSH: u32 = 20;
    pub const TANH: u32 = 21;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const FMA: u32 = 50;
    pub const PACK_HALF: u32 = 58;
    pub const UNPACK_HALF: u32 = 62;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const INTERPOLATE_AT_CENTROID: u32 = 76;
    pub const INTERPOLATE_AT_SAMPLE: u32 = 77;
    pub const INTERPOLATE_AT_OFFSET: u32 = 78;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;

    /// How many operands a known instruction takes; `None` for one the passes do not know
    /// (the reader refuses it).
    pub fn arity(n: u32) -> Option<usize> {
        Some(match n {
            ROUND..=FRACT | SIN..=TANH | EXP2..=INVERSE_SQRT => 1,
            F_MIN..=S_MAX | N_MIN | N_MAX => 2,
            F_CLAMP | FMA | N_CLAMP => 3,
            PACK_HALF | UNPACK_HALF | FIND_I_LSB..=INTERPOLATE_AT_CENTROID => 1,
            INTERPOLATE_AT_SAMPLE | INTERPOLATE_AT_OFFSET => 2,
            _ => return None,
        })
    }

    /// Evaluates an input at another place of the pixel: operand 0 is the input's pointer.
    pub fn is_interpolate(n: u32) -> bool {
        (INTERPOLATE_AT_CENTROID..=INTERPOLATE_AT_OFFSET).contains(&n)
    }

    /// Whether operands 0 and 1 may change places.
    pub fn commutes(n: u32) -> bool {
        // (`FMin`/`FMax` with a NaN operand may give either one)
        matches!(
            n,
            U_MIN | S_MIN | U_MAX | S_MAX | N_MIN | N_MAX | F_MIN | F_MAX | FMA
        )
    }
}

/// Storage classes.
#[allow(missing_docs)]
pub mod class {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const TASK_PAYLOAD: u32 = 5402;
    pub const PHYSICAL: u32 = 5349;
}

/// Decorations the passes ask about.
#[allow(missing_docs)]
pub mod deco {
    pub const NON_WRITABLE: u32 = 24;
    pub const NO_CONTRACTION: u32 = 42;
    pub const NON_UNIFORM: u32 = 5300;
    pub const BUILTIN: u32 = 11;
    pub const FLAT: u32 = 14;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_operation_has_one_row() {
        let mut seen = std::collections::HashSet::new();
        for &op in Op::ALL {
            assert!(seen.insert(op.code()), "{op:?} twice");
            assert_eq!(Op::from_code(op.code()), Some(op));
        }
    }

    #[test]
    fn opposites_and_swaps_go_both_ways() {
        for &op in Op::ALL {
            if let Some(o) = op.opposite() {
                assert_eq!(o.opposite(), Some(op), "{op:?}");
                assert_ne!(o, op);
            }
            if let Some(s) = op.swapped() {
                assert_eq!(s.swapped(), Some(op), "{op:?}");
            }
        }
    }

    #[test]
    fn shapes_end_with_their_open_part() {
        for &op in Op::ALL {
            let s = op.shape();
            for (i, c) in s.chars().enumerate() {
                assert!("vVlLIM".contains(c), "{op:?}");
                if "VLIM".contains(c) {
                    assert_eq!(i + 1, s.len(), "{op:?}: nothing may follow `{c}`");
                }
            }
        }
    }
}
