//! E7: the title's barriers. The legacy resource barrier (type, flags, a
//! resource and either a subresource and two states or a second resource),
//! and the enhanced barrier groups (buffer, texture and global barriers
//! with layouts instead of states).

/// The legacy barrier type: a state transition.
pub const TRANSITION: u32 = 0;
/// The legacy barrier type: aliasing.
pub const ALIASING: u32 = 1;
/// The legacy barrier type: unordered access.
pub const UNORDERED: u32 = 2;
/// The flag of a split barrier's first half.
pub const BEGIN_ONLY: u32 = 1;
/// The flag of a split barrier's second half.
pub const END_ONLY: u32 = 2;
/// A transition of every subresource.
pub const ALL_SUBRESOURCES: u32 = 0xffff_ffff;

/// A resource barrier as titles pass it, with the resource as its address:
/// type, flags, then a resource and either a subresource and two states
/// (transition) or a second resource (aliasing). The layout of
/// D3D12_RESOURCE_BARRIER: `second` holds the subresource (low half) and
/// the state before (high half) of a transition, `last` its state after.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Barrier {
    /// The barrier type.
    pub kind: u32,
    /// The flags (split barriers).
    pub flags: u32,
    /// The resource (the one before, for aliasing).
    pub first: u64,
    /// The subresource and state before of a transition; the resource after
    /// of aliasing.
    pub second: u64,
    /// The state after of a transition.
    pub last: u64,
}

/// What a legacy barrier says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decoded {
    /// A state transition of a subresource of a resource.
    Transition {
        /// The resource.
        resource: u64,
        /// The subresource ([`ALL_SUBRESOURCES`]: every one).
        subresource: u32,
        /// The state before.
        before: u32,
        /// The state after.
        after: u32,
        /// The first half of a split barrier: its second half transitions.
        begin_only: bool,
        /// The second half of a split barrier.
        end_only: bool,
    },
    /// The resource memory is reused: `before` stops, `after` starts (0:
    /// any).
    Aliasing {
        /// The resource that was there.
        before: u64,
        /// The resource that comes.
        after: u64,
    },
    /// Earlier shader writes to the resource (0: every resource) finish
    /// before later work.
    Unordered {
        /// The resource.
        resource: u64,
    },
    /// A type this does not know.
    Unknown(u32),
}

impl Barrier {
    /// The barrier as its type says.
    pub fn decode(&self) -> Decoded {
        match self.kind {
            TRANSITION => Decoded::Transition {
                resource: self.first,
                subresource: self.second as u32,
                before: (self.second >> 32) as u32,
                after: self.last as u32,
                begin_only: self.flags & BEGIN_ONLY != 0,
                end_only: self.flags & END_ONLY != 0,
            },
            ALIASING => Decoded::Aliasing {
                before: self.first,
                after: self.second,
            },
            UNORDERED => Decoded::Unordered {
                resource: self.first,
            },
            other => Decoded::Unknown(other),
        }
    }

    /// The resource the barrier waits for shader writes to, if it names
    /// one: every barrier but aliasing does, and a title's buffer barriers
    /// order compute passes (the host's buffers are copies, not resources a
    /// barrier can name).
    pub fn orders_writes_to(&self) -> Option<u64> {
        (self.kind != ALIASING && self.first != 0).then_some(self.first)
    }
}

/// The `second` and `last` words of a transition on the host: the
/// subresource and state before, and the state after.
pub fn transition_words(subresource: u32, before: u32, after: u32) -> (u64, u64) {
    (
        u64::from(subresource) | u64::from(before) << 32,
        u64::from(after),
    )
}

/// The size in bytes of a barrier group.
pub const GROUP_SIZE: usize = 16;
/// The size in bytes of a global barrier.
pub const GLOBAL_SIZE: usize = 16;
/// The size in bytes of a texture barrier.
pub const TEXTURE_SIZE: usize = 64;
/// The size in bytes of a buffer barrier.
pub const BUFFER_SIZE: usize = 40;

/// What the barriers of a group are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// D3D12_BARRIER_TYPE_GLOBAL.
    Global,
    /// D3D12_BARRIER_TYPE_TEXTURE.
    Texture,
    /// D3D12_BARRIER_TYPE_BUFFER.
    Buffer,
    /// A type this does not know.
    Unknown(u32),
}

/// A group of enhanced barriers: how many, of what kind, and where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Group {
    /// What the barriers are.
    pub kind: GroupKind,
    /// How many.
    pub count: u32,
    /// Where they are (title memory): [`global`], [`texture`] or [`buffer`]
    /// parse `count` of them from the bytes there.
    pub address: u64,
}

/// The enhanced barrier groups of the array the title passes
/// (`NumBarrierGroups`, `pBarrierGroups`): D3D12_BARRIER_GROUP, 16 bytes
/// each, little endian: the type (4), the number of barriers (4), the
/// pointer to them (8). A last partial group is left out.
///
/// New code, not a move: the layout is the GDK's `d3d12_xs.h`
/// (`gen9/d3d12_xs.h`, GDK 261000: `D3D12_BARRIER_GROUP` and
/// `D3D12_BARRIER_TYPE` at lines 25760-25826); the title's own call (list
/// method 0x490) builds 16-byte groups.
pub fn groups(bytes: &[u8]) -> Vec<Group> {
    bytes
        .chunks_exact(GROUP_SIZE)
        .map(|g| Group {
            kind: match word(g, 0) {
                0 => GroupKind::Global,
                1 => GroupKind::Texture,
                2 => GroupKind::Buffer,
                other => GroupKind::Unknown(other),
            },
            count: word(g, 4),
            address: wide(g, 8),
        })
        .collect()
}

/// A global enhanced barrier (D3D12_GLOBAL_BARRIER, `d3d12_xs.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Global {
    /// D3D12_BARRIER_SYNC before.
    pub sync_before: u32,
    /// D3D12_BARRIER_SYNC after.
    pub sync_after: u32,
    /// D3D12_BARRIER_ACCESS before.
    pub access_before: u32,
    /// D3D12_BARRIER_ACCESS after.
    pub access_after: u32,
}

/// A texture enhanced barrier (D3D12_TEXTURE_BARRIER, `d3d12_xs.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureBarrier {
    /// D3D12_BARRIER_SYNC before.
    pub sync_before: u32,
    /// D3D12_BARRIER_SYNC after.
    pub sync_after: u32,
    /// D3D12_BARRIER_ACCESS before.
    pub access_before: u32,
    /// D3D12_BARRIER_ACCESS after.
    pub access_after: u32,
    /// D3D12_BARRIER_LAYOUT before.
    pub layout_before: u32,
    /// D3D12_BARRIER_LAYOUT after.
    pub layout_after: u32,
    /// The texture.
    pub resource: u64,
    /// D3D12_BARRIER_SUBRESOURCE_RANGE: the first mip level or the
    /// subresource index, the mip levels, the first array slice, the array
    /// slices, the first plane and the planes.
    pub subresources: [u32; 6],
    /// The previous contents may be discarded
    /// (D3D12_TEXTURE_BARRIER_FLAG_DISCARD).
    pub discard: bool,
}

/// A buffer enhanced barrier (D3D12_BUFFER_BARRIER, `d3d12_xs.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferBarrier {
    /// D3D12_BARRIER_SYNC before.
    pub sync_before: u32,
    /// D3D12_BARRIER_SYNC after.
    pub sync_after: u32,
    /// D3D12_BARRIER_ACCESS before.
    pub access_before: u32,
    /// D3D12_BARRIER_ACCESS after.
    pub access_after: u32,
    /// The buffer.
    pub resource: u64,
    /// The first byte the barrier covers.
    pub offset: u64,
    /// The bytes it covers.
    pub size: u64,
}

/// The global barriers of `bytes` ([`GLOBAL_SIZE`] each; a last partial one
/// is left out).
pub fn global(bytes: &[u8]) -> Vec<Global> {
    bytes
        .chunks_exact(GLOBAL_SIZE)
        .map(|b| Global {
            sync_before: word(b, 0),
            sync_after: word(b, 4),
            access_before: word(b, 8),
            access_after: word(b, 12),
        })
        .collect()
}

/// The texture barriers of `bytes` ([`TEXTURE_SIZE`] each: six words, the
/// resource pointer, the six words of the subresource range, the flags and
/// four bytes of padding; a last partial one is left out).
pub fn texture(bytes: &[u8]) -> Vec<TextureBarrier> {
    bytes
        .chunks_exact(TEXTURE_SIZE)
        .map(|b| TextureBarrier {
            sync_before: word(b, 0),
            sync_after: word(b, 4),
            access_before: word(b, 8),
            access_after: word(b, 12),
            layout_before: word(b, 16),
            layout_after: word(b, 20),
            resource: wide(b, 24),
            subresources: std::array::from_fn(|i| word(b, 32 + i * 4)),
            discard: word(b, 56) & 1 != 0,
        })
        .collect()
}

/// The buffer barriers of `bytes` ([`BUFFER_SIZE`] each: four words, the
/// resource pointer, the offset and the size; a last partial one is left
/// out).
pub fn buffer(bytes: &[u8]) -> Vec<BufferBarrier> {
    bytes
        .chunks_exact(BUFFER_SIZE)
        .map(|b| BufferBarrier {
            sync_before: word(b, 0),
            sync_after: word(b, 4),
            access_before: word(b, 8),
            access_after: word(b, 12),
            resource: wide(b, 16),
            offset: wide(b, 24),
            size: wide(b, 32),
        })
        .collect()
}

/// The little-endian word at byte `at` (the chunk is long enough).
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The little-endian 64-bit word at byte `at`.
fn wide(b: &[u8], at: usize) -> u64 {
    u64::from(word(b, at)) | u64::from(word(b, at + 4)) << 32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// victory-gpu list.rs `host_barrier`, kind 0: a transition names a
    /// resource, a subresource, the state before (in the high half of
    /// `second`) and the state after; a split barrier's first half is told
    /// apart.
    #[test]
    fn vk_cpu_transition_barrier_decodes() {
        let (second, last) = transition_words(ALL_SUBRESOURCES, 0x80, 0x400);
        assert_eq!(second, 0x80_ffff_ffff);
        let b = Barrier {
            kind: TRANSITION,
            flags: 0,
            first: 0x7000,
            second,
            last,
        };
        assert_eq!(
            b.decode(),
            Decoded::Transition {
                resource: 0x7000,
                subresource: ALL_SUBRESOURCES,
                before: 0x80,
                after: 0x400,
                begin_only: false,
                end_only: false,
            }
        );
        let begin = Barrier {
            flags: BEGIN_ONLY,
            ..b
        };
        assert!(matches!(
            begin.decode(),
            Decoded::Transition {
                begin_only: true,
                end_only: false,
                ..
            }
        ));
        let end = Barrier {
            flags: END_ONLY,
            ..b
        };
        assert!(matches!(
            end.decode(),
            Decoded::Transition {
                begin_only: false,
                end_only: true,
                ..
            }
        ));
    }

    /// victory-gpu list.rs `host_barrier`, kinds 1 and 2, and a type the
    /// host leaves out.
    #[test]
    fn vk_cpu_aliasing_and_unordered_barriers_decode() {
        let alias = Barrier {
            kind: ALIASING,
            flags: 0,
            first: 0x10,
            second: 0x20,
            last: 0,
        };
        assert_eq!(
            alias.decode(),
            Decoded::Aliasing {
                before: 0x10,
                after: 0x20
            }
        );
        let uav = Barrier {
            kind: UNORDERED,
            first: 0x30,
            ..Barrier::default()
        };
        assert_eq!(uav.decode(), Decoded::Unordered { resource: 0x30 });
        // The UAV barrier on every resource (list.rs `UAV_BARRIER`).
        let every = Barrier {
            kind: UNORDERED,
            ..Barrier::default()
        };
        assert_eq!(every.decode(), Decoded::Unordered { resource: 0 });
        assert_eq!(
            Barrier {
                kind: 7,
                ..Barrier::default()
            }
            .decode(),
            Decoded::Unknown(7)
        );
    }

    /// victory-gpu list.rs `barrier`: a barrier of any type but aliasing
    /// that names a resource waits for shader writes to it; aliasing and
    /// the one on every resource do not.
    #[test]
    fn vk_cpu_barriers_say_which_resource_they_order() {
        let of = |kind, first| Barrier {
            kind,
            first,
            ..Barrier::default()
        };
        assert_eq!(of(TRANSITION, 0x100).orders_writes_to(), Some(0x100));
        assert_eq!(of(UNORDERED, 0x100).orders_writes_to(), Some(0x100));
        assert_eq!(of(7, 0x100).orders_writes_to(), Some(0x100));
        assert_eq!(of(ALIASING, 0x100).orders_writes_to(), None);
        assert_eq!(of(TRANSITION, 0).orders_writes_to(), None);
        assert_eq!(of(UNORDERED, 0).orders_writes_to(), None);
    }

    /// The host form of a transition, as list.rs `host_barrier` builds it.
    #[test]
    fn vk_cpu_transition_words_pack_before_over_subresource() {
        assert_eq!(transition_words(3, 1, 2), (1 << 32 | 3, 2));
        assert_eq!(transition_words(0, 0, 0), (0, 0));
        assert_eq!(
            transition_words(u32::MAX, u32::MAX, u32::MAX),
            (u64::MAX, u64::from(u32::MAX))
        );
    }

    fn put(bytes: &mut Vec<u8>, words: &[u32]) {
        for w in words {
            bytes.extend(w.to_le_bytes());
        }
    }

    fn put64(bytes: &mut Vec<u8>, v: u64) {
        put(bytes, &[v as u32, (v >> 32) as u32]);
    }

    /// Source: the GDK's `gen9/d3d12_xs.h` (GDK 261000, lines 25760-25826):
    /// `D3D12_BARRIER_GROUP { D3D12_BARRIER_TYPE Type; UINT32 NumBarriers;
    /// union { pGlobalBarriers; pTextureBarriers; pBufferBarriers } }`, with
    /// `D3D12_BARRIER_TYPE_GLOBAL`, `_TEXTURE` and `_BUFFER` = 0, 1, 2; and
    /// victory-gpu list.rs's note on method 0x490 (16-byte groups
    /// `(type, count, barriers)`). Hand-built: one group of each kind and
    /// one of a type the header does not name.
    #[test]
    fn vk_cpu_groups_parse_type_count_and_pointer() {
        let mut bytes = Vec::new();
        put(&mut bytes, &[2, 3]);
        put64(&mut bytes, 0x0000_0001_2345_6780);
        put(&mut bytes, &[1, 1]);
        put64(&mut bytes, 0x4000);
        put(&mut bytes, &[0, 0]);
        put64(&mut bytes, 0);
        put(&mut bytes, &[9, 5]);
        put64(&mut bytes, 0x10);
        assert_eq!(bytes.len(), 4 * GROUP_SIZE);
        assert_eq!(
            groups(&bytes),
            [
                Group {
                    kind: GroupKind::Buffer,
                    count: 3,
                    address: 0x1_2345_6780,
                },
                Group {
                    kind: GroupKind::Texture,
                    count: 1,
                    address: 0x4000,
                },
                Group {
                    kind: GroupKind::Global,
                    count: 0,
                    address: 0,
                },
                Group {
                    kind: GroupKind::Unknown(9),
                    count: 5,
                    address: 0x10,
                },
            ]
        );
        // A last partial group, and no bytes at all.
        let mut partial = bytes.clone();
        partial.extend([0xff; 15]);
        assert_eq!(groups(&partial).len(), 4);
        assert!(groups(&[]).is_empty());
    }

    /// Source: `D3D12_BUFFER_BARRIER` (`gen9/d3d12_xs.h` line 25805: four
    /// words, `pResource`, `Offset`, `Size`; 40 bytes, as list.rs's note on
    /// method 0x490 says). Hand-built: two barriers.
    #[test]
    fn vk_cpu_buffer_barriers_parse() {
        let mut bytes = Vec::new();
        put(&mut bytes, &[0x1, 0x2, 0x4, 0x8]);
        put64(&mut bytes, 0xabc0);
        put64(&mut bytes, 256);
        put64(&mut bytes, u64::MAX);
        put(&mut bytes, &[0, 0, 0, 0]);
        put64(&mut bytes, 0);
        put64(&mut bytes, 0);
        put64(&mut bytes, 0);
        assert_eq!(bytes.len(), 2 * BUFFER_SIZE);
        assert_eq!(
            buffer(&bytes),
            [
                BufferBarrier {
                    sync_before: 1,
                    sync_after: 2,
                    access_before: 4,
                    access_after: 8,
                    resource: 0xabc0,
                    offset: 256,
                    size: u64::MAX,
                },
                BufferBarrier {
                    sync_before: 0,
                    sync_after: 0,
                    access_before: 0,
                    access_after: 0,
                    resource: 0,
                    offset: 0,
                    size: 0,
                },
            ]
        );
        assert_eq!(buffer(&bytes[..BUFFER_SIZE + 39]).len(), 1);
    }

    /// Source: `D3D12_TEXTURE_BARRIER` and `D3D12_BARRIER_SUBRESOURCE_RANGE`
    /// (`gen9/d3d12_xs.h` lines 25774-25803): six words, `pResource`, the
    /// six-word range, `Flags` (discard 0x1); 64 bytes with the padding.
    /// Hand-built.
    #[test]
    fn vk_cpu_texture_barriers_parse() {
        let mut bytes = Vec::new();
        put(&mut bytes, &[0x10, 0x20, 0x40, 0x80, 7, 9]);
        put64(&mut bytes, 0x5000);
        put(&mut bytes, &[2, 1, 0, 6, 0, 1]);
        put(&mut bytes, &[1, 0]);
        assert_eq!(bytes.len(), TEXTURE_SIZE);
        let t = texture(&bytes);
        assert_eq!(
            t,
            [TextureBarrier {
                sync_before: 0x10,
                sync_after: 0x20,
                access_before: 0x40,
                access_after: 0x80,
                layout_before: 7,
                layout_after: 9,
                resource: 0x5000,
                subresources: [2, 1, 0, 6, 0, 1],
                discard: true,
            }]
        );
        // The flag clear (and padding noise is ignored).
        bytes[56] = 0;
        bytes[60] = 0xff;
        assert!(!texture(&bytes)[0].discard);
        assert!(texture(&bytes[..TEXTURE_SIZE - 1]).is_empty());
    }

    /// `D3D12_GLOBAL_BARRIER` (`gen9/d3d12_xs.h` line 25784): four words.
    #[test]
    fn vk_cpu_global_barriers_parse() {
        let mut bytes = Vec::new();
        put(&mut bytes, &[1, 2, 3, 0x8000_0000]);
        assert_eq!(
            global(&bytes),
            [Global {
                sync_before: 1,
                sync_after: 2,
                access_before: 3,
                access_after: 0x8000_0000,
            }]
        );
        assert!(global(&bytes[..15]).is_empty());
    }
}
