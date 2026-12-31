//! What the walk still asks the title for: pure questions about an entity
//! or a model that have not been written again here.
//!
//! Each is a function of the title that only reads. The seam answers them by calling the title on
//! the recording thread; before the look leaves that thread each one is
//! either written again here or proven free of thread state.

use crate::enginehook_cpu::rt_gather::core::sse::v4::V4;

pub trait Title: crate::enginehook_cpu::rt_gather::core::head::Tangent {
    /// The entity's centre (its class's getter at slot C0h).
    fn centre(&self, entity: u64) -> V4;
    /// The entity's four rows: three of its frame, and its place (slot A0h).
    fn matrix(&self, entity: u64) -> [V4; 4];
    /// The entity's bounding frame: four rows (slot B0h).
    fn bounds(&self, entity: u64) -> [V4; 4];
    /// The entity's shape record, 0 when it has none (slot F8h).
    fn shape(&self, entity: u64) -> u64;
    /// Whether the entity's shape is asked at slot F8h first (slot E0h).
    fn shape_switch(&self, entity: u64) -> bool;
    /// The entity's other shape record (slot 100h).
    fn shape_other(&self, entity: u64) -> u64;
    /// For strands: the four numbers of the entity's fade (slot 178h): the
    /// two ends of the fade by distance, then the offset and the factor of
    /// the fade by height. Answers by the thread's kind.
    fn fade(&self, entity: u64) -> V4;
    /// The answer [`Title::fade`] has on a thread of `kind`, worked out
    /// without the asking thread's own (`fade::fade`); `None` when the
    /// entity's class has a getter that is not written again.
    fn fade_of(&self, _entity: u64, _kind: u32) -> Option<V4> {
        None
    }
    /// For strands taken as a merged body: the record of the body's picture, 0
    /// without one (a search of the title's tables that writes nothing).
    fn body_picture(&self, id: u32) -> u64;
    /// The rows of a strand inside the body's reach: from the strand's four rows,
    /// the title's axis, the body's place, five numbers (the body's size, the
    /// picture's two sides, the strand's two sizes), the body's long axis and its
    /// number.
    fn body_frame(
        &self,
        rows: &[V4; 4],
        axis: V4,
        place: V4,
        numbers: [f32; 5],
        turn: u32,
        number: u32,
    ) -> [V4; 4];
    /// How many strands the title's list of marked strands takes (a constant of
    /// the process).
    fn strand_room(&self) -> u32;
    /// For kind 9: the title's record of the entity's id (its `100h`), 0
    /// without one. Answers by the thread's kind.
    fn kind9_record(&self, id: u32) -> u64;
    /// The model's two tests against a byte of the scene. Only asked when
    /// the byte's bit 0 is set and the model has entries.
    fn model_test_a(&self, model: u64, flag: u8) -> bool;
    fn model_test_b(&self, model: u64, flag: u8) -> u8;
    /// The answer of the title's test on an entity's `E4h` handle (only
    /// asked when the handle is not 0). The whole 32-bit answer.
    fn handle_flag(&self, handle: u32) -> u32;
    /// The level of the model at `levels` that has a piece for `mask`, when
    /// the entity asks for "any" (level 7); `u32::MAX` when none has.
    fn level_for(&self, mask: u32, levels: u64) -> u32;
    /// Whether the class of a composite's part has it drawn (slot 60h).
    fn part_drawn(&self, part: u64) -> bool;
    /// The part's type, by its class (slot 68h).
    fn part_type(&self, part: u64) -> u32;
    /// For a part of type 0, what holds its model, when that is loaded;
    /// 0 when it is not. `far`: the one of level 3, not of the levels
    /// before it.
    fn part_model(&self, part: u64, far: bool) -> u64;
    /// For a look made on a thread that is not the walk's: which of
    /// the questions that answer by the thread's kind it was asked
    /// since the last clearing and could not answer ([`unanswered`]'s
    /// bits; it answered zeros). On the walk's thread, always none.
    fn unanswered(&self, _clear: bool) -> u8 {
        0
    }
}

/// The questions a helper cannot answer, by their bit, and their names.
pub mod unanswered {
    pub const HANDLE: u8 = 1;
    pub const FADE: u8 = 2;
    pub const KIND_9: u8 = 4;
    pub const ROOM: u8 = 8;
    pub const NAMES: [&str; 4] = [
        "handle-test",
        "strands-fade",
        "kind-9-record",
        "room-for-marked-strands",
    ];
}

/// The title for a look on a thread that is not the walk's: it passes
/// on the questions that are answered from their arguments, the entity
/// and constants, and does not ask the four that answer by the thread's
/// kind: the strands' fade is worked out for the walk thread's kind,
/// given here; the others, and a fade without an answer, it notes and
/// answers with zeros, and the look so made is void (`Held::late`).
pub struct Elsewhere<'a, T> {
    title: &'a T,
    /// The walk thread's kind.
    kind: u32,
    unanswered: std::cell::Cell<u8>,
}

impl<'a, T> Elsewhere<'a, T> {
    pub fn new(title: &'a T, kind: u32) -> Self {
        Self {
            title,
            kind,
            unanswered: std::cell::Cell::new(0),
        }
    }

    fn note(&self, question: u8) {
        self.unanswered.set(self.unanswered.get() | question);
    }
}

impl<T: Title> crate::enginehook_cpu::rt_gather::core::head::Tangent for Elsewhere<'_, T> {
    fn tan(&self, radians: f32) -> f32 {
        self.title.tan(radians)
    }
}

impl<T: Title> Title for Elsewhere<'_, T> {
    fn centre(&self, entity: u64) -> V4 {
        self.title.centre(entity)
    }
    fn matrix(&self, entity: u64) -> [V4; 4] {
        self.title.matrix(entity)
    }
    fn bounds(&self, entity: u64) -> [V4; 4] {
        self.title.bounds(entity)
    }
    fn shape(&self, entity: u64) -> u64 {
        self.title.shape(entity)
    }
    fn shape_switch(&self, entity: u64) -> bool {
        self.title.shape_switch(entity)
    }
    fn shape_other(&self, entity: u64) -> u64 {
        self.title.shape_other(entity)
    }
    fn fade(&self, entity: u64) -> V4 {
        self.title.fade_of(entity, self.kind).unwrap_or_else(|| {
            self.note(unanswered::FADE);
            [0.0; 4]
        })
    }
    fn body_picture(&self, id: u32) -> u64 {
        self.title.body_picture(id)
    }
    fn body_frame(
        &self,
        rows: &[V4; 4],
        axis: V4,
        place: V4,
        numbers: [f32; 5],
        turn: u32,
        number: u32,
    ) -> [V4; 4] {
        self.title
            .body_frame(rows, axis, place, numbers, turn, number)
    }
    fn strand_room(&self) -> u32 {
        self.note(unanswered::ROOM);
        0
    }
    fn kind9_record(&self, _: u32) -> u64 {
        self.note(unanswered::KIND_9);
        0
    }
    fn model_test_a(&self, model: u64, flag: u8) -> bool {
        self.title.model_test_a(model, flag)
    }
    fn model_test_b(&self, model: u64, flag: u8) -> u8 {
        self.title.model_test_b(model, flag)
    }
    fn handle_flag(&self, _: u32) -> u32 {
        self.note(unanswered::HANDLE);
        0
    }
    fn level_for(&self, mask: u32, levels: u64) -> u32 {
        self.title.level_for(mask, levels)
    }
    fn part_drawn(&self, part: u64) -> bool {
        self.title.part_drawn(part)
    }
    fn part_type(&self, part: u64) -> u32 {
        self.title.part_type(part)
    }
    fn part_model(&self, part: u64, far: bool) -> u64 {
        self.title.part_model(part, far)
    }
    fn unanswered(&self, clear: bool) -> u8 {
        let asked = self.unanswered.get();
        if clear {
            self.unanswered.set(0);
        }
        asked
    }
}
