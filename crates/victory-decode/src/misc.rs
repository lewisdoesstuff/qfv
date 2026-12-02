//! E9: command signatures to indirect kinds, query kind codes and what each
//! resolves to, and the value-wait compare.

/// Query kind: occlusion (8-byte counts).
pub const OCCLUSION: u32 = 0;
/// Query kind: binary occlusion (8-byte flags).
pub const BINARY: u32 = 1;
/// Query kind: timestamp (8-byte GPU ticks).
pub const TIMESTAMP: u32 = 2;
/// Query kind: pipeline statistics (88 bytes).
const PIPELINE_STATISTICS: u32 = 3;

/// What a query resolves to: a constant the title reads, or the GPU's
/// timestamp of the query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolved {
    /// A value written as is (the first 8 bytes; the rest of a wider result is 0).
    Value(u64),
    /// The GPU timestamp the query recorded.
    GpuTimestamp,
}

/// The value a query of `kind` resolves to and the bytes each result takes:
/// occlusion 1 << 20, binary 1, timestamp the GPU's, pipeline statistics 0 in
/// 88 bytes; any other kind 0 in 16.
pub fn resolved(kind: u32) -> (Resolved, u64) {
    match kind {
        OCCLUSION => (Resolved::Value(1 << 20), 8),
        BINARY => (Resolved::Value(1), 8),
        TIMESTAMP => (Resolved::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Resolved::Value(0), 88),
        _ => (Resolved::Value(0), 16),
    }
}

/// Whether a value wait is met: `value` (the memory at its address) against
/// `reference` under `compare` (1 never, 2 `<`, 3 `==`, 4 `<=`, 5 `>`, 6 `!=`,
/// 7 `>=`, anything else always). A 32-bit wait (`wide` false) compares the
/// low halves. Same table as victory-vk's `submit::holds`.
pub fn holds(compare: u32, reference: u64, value: u64, wide: bool) -> bool {
    let (value, reference) = if wide {
        (value, reference)
    } else {
        (value & 0xFFFF_FFFF, reference & 0xFFFF_FFFF)
    };
    match compare {
        1 => false,
        2 => value < reference,
        3 => value == reference,
        4 => value <= reference,
        5 => value > reference,
        6 => value != reference,
        7 => value >= reference,
        _ => true,
    }
}

/// The kind a `ExecuteIndirect` runs as on the D3D12 path: the console's
/// single-pass dispatch (105) runs as a plain dispatch (2); others pass.
pub fn fold_single_dispatch(kind: u32) -> u32 {
    const DISPATCH: u32 = 2;
    const DISPATCH_SINGLE: u32 = 105;
    if kind == DISPATCH_SINGLE {
        DISPATCH
    } else {
        kind
    }
}

/// The D3D12 name of an indirect argument type; `None` for one D3D12 has
/// not (a console-only kind, such as 105).
pub fn indirect_kind_name(kind: u32) -> Option<&'static str> {
    Some(match kind {
        0 => "draw",
        1 => "draw indexed",
        2 => "dispatch",
        3 => "vertex buffer view",
        4 => "index buffer view",
        5 => "constants",
        6 => "constant buffer view",
        7 => "shader resource view",
        8 => "unordered access view",
        9 => "dispatch rays",
        10 => "dispatch mesh",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// list.rs `resolve_queries`: what each query kind writes, and its bytes.
    #[test]
    fn vk_cpu_query_kinds_resolve_to_their_values() {
        assert_eq!(
            (OCCLUSION, BINARY, TIMESTAMP, PIPELINE_STATISTICS),
            (0, 1, 2, 3)
        );
        assert_eq!(resolved(OCCLUSION), (Resolved::Value(1 << 20), 8));
        assert_eq!(resolved(BINARY), (Resolved::Value(1), 8));
        assert_eq!(resolved(TIMESTAMP), (Resolved::GpuTimestamp, 8));
        assert_eq!(resolved(PIPELINE_STATISTICS), (Resolved::Value(0), 88));
        assert_eq!(resolved(9), (Resolved::Value(0), 16), "unknown kind");
    }

    /// victory-vk `submit::holds` (submit.rs, codes 1 to 7 and the rest),
    /// ported: value 4 against reference 5.
    #[test]
    fn vk_cpu_value_wait_compares() {
        let table = [
            (0, true),
            (1, false),
            (2, true),
            (3, false),
            (4, true),
            (5, false),
            (6, true),
            (7, false),
            (9, true),
        ];
        for (compare, want) in table {
            assert_eq!(holds(compare, 5, 4, true), want, "compare {compare}");
        }
        // A 32-bit wait compares the low halves: 0x1_0000_0005 is 5 there,
        // and not 5 in a 64-bit wait.
        assert!(holds(3, 5, 0x1_0000_0005, false));
        assert!(!holds(3, 5, 0x1_0000_0005, true));
        // The reference's high half is dropped too: 5 < 0x1_0000_0006.
        assert!(holds(2, 0x1_0000_0006, 5, false));
    }

    /// signature.rs `kind_name` (its table) and list.rs `execute_indirect`
    /// (the single dispatch runs as a dispatch).
    #[test]
    fn vk_cpu_indirect_kinds() {
        assert_eq!(indirect_kind_name(0), Some("draw"));
        assert_eq!(indirect_kind_name(2), Some("dispatch"));
        assert_eq!(indirect_kind_name(10), Some("dispatch mesh"));
        assert_eq!(
            indirect_kind_name(105),
            None,
            "console-only single dispatch"
        );
        assert_eq!(fold_single_dispatch(105), 2);
        assert_eq!(fold_single_dispatch(10), 10);
    }
}
