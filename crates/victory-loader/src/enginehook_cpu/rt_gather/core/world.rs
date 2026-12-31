//! What the walk reads outside the scene and its entities: the title's
//! per-frame values and a few constants of its image. The seam reads them
//! once at the walk's entry, so the look touches no global afterwards.

use crate::enginehook_cpu::rt_gather::core::sse::v4::V4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct World {
    /// The frame's number: an entity is of this frame when it carries it.
    pub frame: u32,
    /// The camera's place. The scene's grid is centred on its first two.
    pub camera: V4,
    /// The camera's place in the packed form positions are stored in: three
    /// floats inside a cell and, in the last four bytes, cell numbers.
    pub camera_cell: [u8; 16],
    /// Fade near, fade far, bias, and the value the bias is taken from.
    pub fade: [f32; 4],
    /// A switch and the mode that goes with it.
    pub switches: [u8; 2],
    /// Address of the table of scale factors, four bytes an entry.
    pub scales: u64,
    /// The size of a cell, the weight of each packed cell number, and the
    /// value added back per cell (the image's constants).
    pub cell: f32,
    /// The image's own 1.0.
    pub one: f32,
    pub cell_weights: V4,
    pub cell_back: f32,
    /// The factor that turns a height into the title's steps.
    pub height_step: f32,
    /// The title's switch for the pieces' bit 5 mask (0 or 1).
    pub piece_switch: u8,
    /// Addresses of the title's table of heights and of the count of its
    /// entries (read when a call needs them, not at the walk's entry).
    pub heights: u64,
    pub heights_count: u64,
    /// The axis the title builds a merged body's frame around (read at
    /// the walk's entry).
    pub body_axis: V4,
    /// Addresses of the title's counts of strands in merged bodies and of
    /// marked strands, of the switch of the marked list, and of the pointer
    /// to the table of entity records (read at the title's calls).
    pub strand_count: u64,
    pub marked_count: u64,
    pub marked_on: u64,
    pub entity_records: u64,
    /// The address of the title's word that the "near" function moves
    /// when it begins a new record of its own (read at its calls).
    pub build_word: u64,
    /// For the commit, addresses of the title's: the owner and the
    /// sixteen bytes the head's requests carry, the list and the base its
    /// fifth argument is taken from, the pointer to the build records,
    /// the word a cleared instance gets, the pointer to the heights'
    /// halves, the two geometry tables and the number of the current one.
    pub head_owner: u64,
    pub head_words: u64,
    pub head_list: u64,
    pub head_base: u64,
    pub build_records: u64,
    pub cleared_word: u64,
    pub heights_halves: u64,
    pub geometry_tables: u64,
    pub geometry_current: u64,
    /// Where the title's heap of kept build records begins (read at the
    /// walk's entry), 0 without one: a list record's offset at +14h
    /// counts from here. Only asked for, never read through.
    pub kept_records: u64,
    /// For the commit of merged bodies: the address of the image's
    /// geometry of a body, of the pointer to the list of marked strands,
    /// of the title's row of entities with marked strands (capacity,
    /// count, pointer), and the factor of a body's mark (the image's).
    pub body_geometry: u64,
    pub marked_list: u64,
    pub marked_rows: u64,
    pub mark_scale: f32,
    /// The address of the image's geometry of the scene's own instance.
    pub scene_geometry: u64,
    /// The image's second and third rows of an identity, as it stores them.
    pub row1: [f32; 2],
    pub row2: [i32; 2],
}

#[cfg(test)]
impl World {
    /// A world for tests: cells of 4096, weights that only count the two
    /// middle words, camera at the origin of cell 0.
    pub(crate) fn test() -> Self {
        Self {
            frame: 77,
            camera: [10.0, 0.0, 0.0, 99.0],
            camera_cell: [0; 16],
            fade: [10.0, 30.0, 1.5, 4.0],
            switches: [0, 0],
            scales: 0x9000,
            cell: 4096.0,
            one: 1.0,
            height_step: 4.0,
            piece_switch: 1,
            heights: 0xC_0000,
            heights_count: 0xC_1000,
            cell_weights: [4096.0, 4096.0, 0.0, 0.0],
            cell_back: -4096.0,
            row1: [0.0, 1.0],
            body_axis: [0.0, 0.0, 1.0, 0.0],
            strand_count: 0xC_2000,
            marked_count: 0xC_2002,
            marked_on: 0xC_2004,
            entity_records: 0xC_2008,
            build_word: 0xC_2010,
            head_owner: 0xC_2018,
            head_words: 0xC_2020,
            head_list: 0xC_2030,
            head_base: 0xC_2038,
            build_records: 0xC_2040,
            cleared_word: 0xC_2048,
            heights_halves: 0xC_2050,
            geometry_tables: 0xC_2060,
            geometry_current: 0xC_2080,
            kept_records: 0xE00_0000,
            body_geometry: 0xC_2100,
            marked_list: 0xC_2088,
            marked_rows: 0xC_2090,
            mark_scale: 2.0,
            scene_geometry: 0xC_3000,
            row2: [0, 0x3F80_0000],
        }
    }
}
