//! ExecuteIndirect and its clamp (L34; review C3). Contract and clamp
//! shader: vk-lead. The five signatures: WP-10 (Haiku).
//!
//! Every title ExecuteIndirect is one `vkCmd*Indirect[Count]` (the console's
//! single-dispatch signature `0x69` included). Arguments the card wrote can
//! be garbage (a 101,456-group dispatch hung run 521), so counts and group
//! sizes are clamped on the card into a per-submission clamp ring:
//! - **hoisted**: no earlier command in the submission writes the arguments
//!   or the count → one batched clamp pass at the submission's start;
//! - **inline**: an earlier dispatch or copy in the submission may write them
//!   (run 732 hung when hoisting crossed a writer) → a clamp dispatch plus a
//!   compute → indirect barrier right before the call (`HOIST_RANGES`).
//!
//! Before WP-10: read `victory-gpu/src/indirect/` for the title's argument
//! strides and any per-draw root constants in its signatures (triage U6).

use ash::vk;

/// The console's ExecuteIndirect signatures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indirect {
    Draw,
    DrawIndexed,
    Dispatch,
    /// The console's single-dispatch signature `0x69`.
    DispatchSingle,
    DispatchMesh,
}

/// Where a clamp may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClampAt {
    /// In the submission's batched prelude.
    Hoisted,
    /// Right before the call, after the writers before it.
    Inline,
}

/// One indirect call's arguments to clamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClampEntry {
    pub kind: Indirect,
    pub args: vk::DeviceAddress,
    /// Bytes between two commands' arguments.
    pub stride: u32,
    pub max_count: u32,
    pub count_at: Option<vk::DeviceAddress>,
    pub at: ClampAt,
    /// Where the clamped copy goes in the clamp ring (the call reads that).
    pub ring: vk::DeviceAddress,
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-10: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_indirect_dispatch_single_0x69_and_inline_clamp() {
        // A dispatch writes an oversized group count, then DispatchSingle reads it:
        // the inline clamp limits it; the same arguments written a submission
        // earlier are clamped by the hoisted pass.
        todo!("WP-10")
    }
}
