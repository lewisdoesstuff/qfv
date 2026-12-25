//! WP-M20a: the memory a texture's source bytes live in, by class (the key of
//! vk_tex's per-class counters and logs; design:
//! `victory-notes/vk/mem-M20a-class-a-harvest.md`).
//!
//! Under vk a texture is uploaded again only when the engine marks it. The CPU
//! writes the engine learns of are DirectStorage, the copy-back, and what
//! `Heap::harvest_writes` reads from the write watch. Run 1120's intro movie
//! (Bink 2) stayed green; run 1122 put its planes' sources at 0x1bd8c0000
//! and up, in [4 GiB, 16 GiB): class C or class A, not class B. So the class
//! of every texture's source is counted, and for class A whether the kernel
//! watches the reservation (xmem sets `MEM_WRITE_WATCH` only for a
//! reservation it places itself, base null; one at a fixed address is not).

/// The write watch's granularity, and ours.
pub(crate) const GRAIN: u64 = 4096;

/// Where a texture's source bytes are, by the memory's owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SourceClass {
    /// A reservation the title made through xmem, class A (committed, ordinary
    /// host memory), which the kernel write-watches.
    TitleWatched,
    /// The same, not write-watched (a fixed-address reservation): the CPU's
    /// writes need guards (VirtualProtect), not built.
    TitleUnwatched,
    /// The same, in 2 MiB pages of the host's (`VICTORY_TITLE_LARGE_PAGES`):
    /// write-watched 2 MiB at a time, so the harvest finds which of a written
    /// page's textures changed by content (`prints.rs`).
    TitleLarge,
    /// The title heap's `Other` region (`vk_heap`): write-watched.
    HeapOther,
    /// The title heap's `Buffer` region: not write-watched.
    HeapBuffer,
    /// A class B placeholder (the pool): the guards see the CPU's writes.
    ClassB,
    /// A class C arena (the card's BAR, mapped write-combined at the title's
    /// address): a CPU read of it is very slow, and it cannot be guarded
    /// (`VirtualProtect` is refused there) or harvested ([`watched`] is
    /// `None`). T3.2's refresh (`VICTORY_VK_CLASS_C_TEX=copy`,
    /// `vk_tex/class_c.rs`) re-uploads such a texture on the card whenever a
    /// submission names it.
    ///
    /// [`watched`]: SourceClass::watched
    ClassC,
    /// A source address no recorded reservation and no heap region covers
    /// (the Rust heap, or memory the glue was never told of).
    Unhomed,
    /// The texture has no source (a render target, depth, a layout we cannot
    /// detile): nothing to upload.
    NoSource,
}

impl SourceClass {
    pub(crate) const COUNT: usize = 9;
    pub(crate) const ALL: [SourceClass; SourceClass::COUNT] = [
        SourceClass::TitleWatched,
        SourceClass::TitleUnwatched,
        SourceClass::TitleLarge,
        SourceClass::HeapOther,
        SourceClass::HeapBuffer,
        SourceClass::ClassB,
        SourceClass::ClassC,
        SourceClass::Unhomed,
        SourceClass::NoSource,
    ];

    /// Index into the counters' per-class arrays (the order of [`SourceClass::ALL`]).
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// A short name for the logs.
    pub(crate) fn name(self) -> &'static str {
        match self {
            SourceClass::TitleWatched => "class A (write-watched)",
            SourceClass::TitleUnwatched => "class A (not write-watched)",
            SourceClass::TitleLarge => "class A (2 MiB pages, by content)",
            SourceClass::HeapOther => "vk heap Other",
            SourceClass::HeapBuffer => "vk heap Buffer",
            SourceClass::ClassB => "class B",
            SourceClass::ClassC => "class C",
            SourceClass::Unhomed => "unhomed",
            SourceClass::NoSource => "no source",
        }
    }

    /// The slot of the classes whose CPU writes the harvest reads.
    pub(crate) fn watched(self) -> Option<usize> {
        match self {
            SourceClass::TitleWatched => Some(0),
            SourceClass::HeapOther => Some(1),
            SourceClass::TitleLarge => Some(2),
            _ => None,
        }
    }
}

/// The classes the harvest reads, in slot order.
pub(crate) const WATCHED: [SourceClass; 3] = [
    SourceClass::TitleWatched,
    SourceClass::HeapOther,
    SourceClass::TitleLarge,
];

/// Those whose written 4 KiB pages the kernel names itself.
pub(super) const BY_PAGE: [SourceClass; 2] = [SourceClass::TitleWatched, SourceClass::HeapOther];
