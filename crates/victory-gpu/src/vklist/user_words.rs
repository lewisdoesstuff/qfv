//! A stage's user-data words as its translation reads them, from the title's
//! root array, and which root views it binds besides.

use super::*;

// ---- user data (pure) -------------------------------------------------

/// The user-data words of a stage and what was not as the title should have
/// set it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Words {
    pub words: UserWords,
    /// Arguments the shader reads that the title did not set (as 0).
    pub unset: u32,
    /// Tables outside every bound heap (as 0).
    pub outside: u32,
    /// Buffer-view addresses asked for and not there (as 0).
    pub no_address: u32,
    /// Host values this build does not know (as 0).
    pub unknown: u32,
}

/// The most user-data words [`UserWords`] holds without the heap: the
/// recorder's push block takes at most 64 a stage (`victory_vk` `MAX_WORDS`).
const INLINE_USER_WORDS: usize = 64;

/// A stage's user-data words: on the stack up to [`INLINE_USER_WORDS`], in
/// a `Vec` past that (WPR 1736 / uProf 1737: the `vec![0; len]` per stage
/// per bind was most of the render workers' `mi_zalloc_aligned`).
#[derive(Clone)]
pub(crate) struct UserWords {
    pub(super) len: usize,
    pub(super) inline: [u32; INLINE_USER_WORDS],
    pub(super) heap: Vec<u32>,
}

impl UserWords {
    /// `len` words of 0.
    pub(crate) fn zeroed(len: usize) -> Self {
        UserWords {
            len,
            inline: [0; INLINE_USER_WORDS],
            heap: if len > INLINE_USER_WORDS {
                vec![0; len]
            } else {
                Vec::new()
            },
        }
    }
}

impl Default for UserWords {
    fn default() -> Self {
        Self::zeroed(0)
    }
}

impl std::ops::Deref for UserWords {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        if self.len > INLINE_USER_WORDS {
            &self.heap
        } else {
            &self.inline[..self.len]
        }
    }
}

impl std::ops::DerefMut for UserWords {
    fn deref_mut(&mut self) -> &mut [u32] {
        if self.len > INLINE_USER_WORDS {
            &mut self.heap
        } else {
            &mut self.inline[..self.len]
        }
    }
}

impl std::fmt::Debug for UserWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for UserWords {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for UserWords {}

impl<const N: usize> PartialEq<[u32; N]> for UserWords {
    fn eq(&self, other: &[u32; N]) -> bool {
        **self == other[..]
    }
}

/// The words of `len` dwords of user data a translated stage reads
/// (`draw::State::user_value` and `host_word`, without the D3D12 host):
/// `roots` is the title's root array of the stage's bind point,
/// `heap_start` gives the start of the bound heap that holds a table's
/// handle, `buffer_address` the title address of the buffer view at a table
/// entry's handle. `memory_base`: the memory path's base slot
/// (`USER_MEMORY_BASE`, `vk_mempath::Ready::base`); `Err` for a shader that
/// asks for it when there is none.
pub(crate) fn user_words(
    user_data: &[UserData],
    len: usize,
    roots: &[Root],
    heap_start: impl Fn(u64) -> Option<u64>,
    buffer_address: impl Fn(u64) -> Option<u64>,
    memory_base: Option<u32>,
) -> Result<Words, Skip> {
    let mut out = Words {
        words: UserWords::zeroed(len),
        unset: 0,
        outside: 0,
        no_address: 0,
        unknown: 0,
    };
    for u in user_data {
        let root = roots.get(usize::from(u.slot));
        let value = match u.root {
            RootType::Other(kind) => {
                let which = match kind {
                    USER_MEMORY_BASE => {
                        let base = memory_base.ok_or(Skip::MemoryPath)?;
                        if let Some(word) = out.words.get_mut(u.index as usize) {
                            *word = base;
                        }
                        continue;
                    }
                    USER_VIEW_BIAS => HostWord::ViewBias,
                    USER_VIEW_ADDRESS => HostWord::ViewAddressLow,
                    k if k == USER_VIEW_ADDRESS + 1 => HostWord::ViewAddressHigh,
                    _ => {
                        out.unknown += 1;
                        continue;
                    }
                };
                let found = host_word(which, root, u.dword, || 0, view_bias, &buffer_address);
                out.no_address += u32::from(found.no_address);
                found.word
            }
            other => {
                let wants = match other {
                    RootType::Table => Wants::Table,
                    RootType::Constants => Wants::Constants,
                    _ => Wants::Neither,
                };
                match user_value(root, wants, u.dword, &heap_start) {
                    UserValue::Word(w) => w,
                    UserValue::OutsideHeaps(_) => {
                        out.outside += 1;
                        0
                    }
                    UserValue::NotSet => {
                        out.unset += 1;
                        0
                    }
                }
            }
        };
        if let Some(word) = out.words.get_mut(u.index as usize) {
            *word = value;
        }
    }
    Ok(out)
}

/// The index of the title's root slot `slot` of `kind` among the stage's
/// root views (`RootLayout::root_views` order), which is what the recorder
/// names a root view by.
pub(crate) fn view_index(root: &RootLayout, slot: u8, kind: RootViewKind) -> Option<u32> {
    root.root_views
        .iter()
        .position(|&(r, k)| r == u32::from(slot) && k == kind)
        .map(|i| i as u32)
}

/// What a stage binds besides user data: its root views, by kind.
pub(super) fn view_slots(host: &HostShader) -> [(RootViewKind, &[u8]); 3] {
    [
        (RootViewKind::Cbv, &host.root_cbvs),
        (RootViewKind::Srv, &host.root_srvs),
        (RootViewKind::Uav, &host.root_uavs),
    ]
}

/// Whether the stage reads a host-owned root view this build cannot give:
/// the memory directory is the unsupported path, the others (records, rows,
/// verification) are options of the D3D12 host that are off. The strides
/// table (`SLOT_STRIDES`) is ours to give, and with the bindless view table
/// (`VICTORY_VK_BINDLESS_VIEWS=1`, T3.1) the records (`t251`) and the verify
/// counters (`u249`).
pub(crate) fn host_views(host: &HostShader, memory: bool) -> Result<(), Skip> {
    for (_, slots) in view_slots(host) {
        for &slot in slots {
            if slot < HOST_SLOTS || slot == SLOT_STRIDES {
                continue;
            }
            if crate::vkdesc::bindless::binds(slot) {
                continue;
            }
            // `VICTORY_VK_HW_RT=1`: a lifted traversal loop's top-level
            // structure (`bind_stage` gives it).
            if crate::vkrt::is_tlas_slot(slot) && crate::vkrt::requested() {
                continue;
            }
            // vk-lead 12-03: the memory path's directory and faults, when
            // `vk_mempath` gives them.
            if memory
                && (slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS)
            {
                continue;
            }
            return Err(
                if slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS
                {
                    Skip::MemoryPath
                } else {
                    Skip::HostView
                },
            );
        }
    }
    Ok(())
}

/// Whether the stage reads or writes title memory by address (the memory
/// path: its directory, its faults or its base word).
pub(crate) fn uses_memory(host: &HostShader) -> bool {
    host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
        || host.root_uavs.contains(&victory_shader::emit::SLOT_FAULTS)
        || host
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_MEMORY_BASE))
}
