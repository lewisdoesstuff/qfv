//! What victory-gpu and `victory dxilq` still ask about the removed D3D12 record switches
//! (`VICTORY_RECORD_INDEX`, `_ROOTS`, `_BUFFERS`): it goes when they stop asking.

use super::{HostShader, ShaderError, translate};

/// Never: the switch is gone.
pub const fn record_index_on() -> bool {
    false
}

/// Never: the switch is gone.
pub const fn record_roots_on() -> bool {
    false
}

/// Never: the switch is gone.
pub const fn record_buffers_on() -> bool {
    false
}

/// A record's check dword; asked only where [`record_buffers_on`] says so, which is never.
pub const fn record_buffer_check(_: u32, _: u32, _: u32) -> u32 {
    0
}

/// [`translate`]: no program has record buffers to leave out.
pub fn translate_without_record_buffers(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate(container)
}

/// The first of the 16 root CBVs a table's constant buffers became: no program has them.
pub const ROOT_CBV0: u8 = 224;
/// The first of the 16 root SRVs a table's buffers became: no program has them.
pub const ROOT_SRV0: u8 = 224;
