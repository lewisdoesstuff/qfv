//! Scaleform GFx movies: the `GFX` container around a SWF tag stream.
//!
//! Reads an uncompressed movie's shapes, sprites, placements and class names,
//! writes solid vector shapes, builds single-style copies with replaced shapes,
//! and builds combined 3-variant movies (Xbox + PlayStation + Key Caps) with
//! patched `DoABC2` live visibility switching ([`Movie::combine_variants`]).
//!
//! Base Shape3 reader/writer ported from Darner (GPL-3.0-or-later).
//! The ActionScript patcher and the three-variant combine are ported from "mythical - larp"
//! (radicle rad:z2tadPKSM3uTodtWFW6Fxwco7aksS, commit 2951139, GPL-3.0-or-later).

use std::collections::HashMap;
use std::ops::Range;

use crate::abc::{VARIANT_MARKER_NAME, patch_do_abc2_body};

/// Tag codes of the SWF tag stream.
const END: u16 = 0;
const SHOW_FRAME: u16 = 1;
const DEFINE_SHAPE: u16 = 2;
const PLACE_OBJECT: u16 = 4;
const REMOVE_OBJECT: u16 = 5;
const DEFINE_BUTTON: u16 = 7;
const DEFINE_SHAPE_2: u16 = 22;
const PLACE_OBJECT_2: u16 = 26;
const REMOVE_OBJECT_2: u16 = 28;
const DEFINE_SHAPE_3: u16 = 32;
const DEFINE_BUTTON_2: u16 = 34;
const DEFINE_SPRITE: u16 = 39;
const PLACE_OBJECT_3: u16 = 70;
const SYMBOL_CLASS: u16 = 76;
const DO_ABC_2: u16 = 82;
const DEFINE_SHAPE_4: u16 = 83;

/// A tag header's length field when the real length follows as a `u32`.
const LONG_TAG: u16 = 0x3F;
/// `PlaceObject2` / `PlaceObject3` flags.
const PLACE_MOVES: u8 = 0x01;
const PLACE_NAMES_CHARACTER: u8 = 0x02;
const PLACE_HAS_NAME: u8 = 0x20;
const PLACE_CLIPS: u8 = 0x40;
/// `PlaceObject3` second flags byte: `PlaceFlagHasVisible`.
const PLACE3_HAS_VISIBLE: u8 = 0x20;
/// Style change flags of a shape record.
const MOVE_TO: u32 = 0b00001;
const FILL_STYLE_0: u32 = 0b00010;
/// The bytes of a movie's header: `GFX`, a version and the movie's length.
pub const HEADER_BYTES: usize = 8;
/// The widest signed field a shape's bounds or a move can have, bits.
const WIDEST_FIELD_BITS: u32 = 31;
/// The widest signed delta an edge can have, bits (a 4-bit count plus 2).
const WIDEST_EDGE_BITS: u32 = 17;

/// A position in twips (a twentieth of a pixel), y down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// One edge of a contour, from where the previous one ended, in points of
/// some kind `P` (twips for a shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge<P = Point> {
    Line(P),
    /// A quadratic curve.
    Curve {
        control: P,
        to: P,
    },
}

impl<P: Copy> Edge<P> {
    /// The edge's control and end; a line's control is its end.
    pub fn points(self) -> [P; 2] {
        match self {
            Self::Line(to) => [to, to],
            Self::Curve { control, to } => [control, to],
        }
    }

    /// The same edge with every point moved by `place`.
    pub fn map<Q>(self, place: impl Fn(P) -> Q) -> Edge<Q> {
        match self {
            Self::Line(to) => Edge::Line(place(to)),
            Self::Curve { control, to } => Edge::Curve {
                control: place(control),
                to: place(to),
            },
        }
    }
}

/// One closed outline, in points of some kind `P` (twips for a shape).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contour<P = Point> {
    pub start: P,
    pub edges: Vec<Edge<P>>,
}

impl<P: Copy> Contour<P> {
    /// Its start, then each edge's control and end.
    pub fn points(&self) -> impl Iterator<Item = P> + '_ {
        std::iter::once(self.start).chain(self.edges.iter().flat_map(|edge| edge.points()))
    }

    /// The same outline with every point moved by `place`.
    pub fn map<Q>(&self, place: impl Fn(P) -> Q) -> Contour<Q> {
        Contour {
            start: place(self.start),
            edges: self.edges.iter().map(|edge| edge.map(&place)).collect(),
        }
    }

    /// Whether its last edge ends where it starts.
    fn closed(&self) -> bool
    where
        P: PartialEq,
    {
        self.edges
            .last()
            .is_some_and(|edge| edge.points()[1] == self.start)
    }
}

/// The body of a `DefineShape3` tag, made by [`shape`]. It carries the id
/// of the shape it defines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeBody {
    id: u16,
    bytes: Vec<u8>,
}

/// Source for the PlayStation variant inside [`Movie::combine_variants`].
pub enum VariantSource<'a> {
    /// Embed the exact sprites and shapes from a separate GFx movie (e.g.
    /// `platform_ps5.input_icons.gfx`), matched by exported `SymbolClass` name.
    Movie(&'a Movie<'a>),
    /// Embed procedural shape replacements for the Xbox movie's sprites.
    Shapes(&'a [ShapeBody]),
}

/// What one placement tag does at its depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// A character placed at a free depth.
    Place(u16),
    /// A character placed at a free depth as a mask over deeper ones.
    Mask(u16),
    /// The character at the depth replaced by this one.
    Replace(u16),
    /// The character at the depth moved or recoloured.
    Modify,
    /// The character at the depth removed.
    Remove,
    /// A placement this module does not read (`PlaceObject3`).
    Unread,
}

/// A depth of a timeline: deeper characters are drawn first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Depth(pub u16);

/// One placement tag of a timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The frame it is in, counted from 0.
    pub frame: u16,
    pub depth: Depth,
    pub change: Change,
}

/// A sprite and its own timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sprite {
    pub id: u16,
    pub placements: Vec<Placement>,
}

/// One tag of a tag stream: its code, where its header starts and its body.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Tag {
    code: u16,
    start: usize,
    body: Range<usize>,
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

fn push_tag(out: &mut Vec<u8>, code: u16, body: &[u8]) -> Option<()> {
    if body.len() < usize::from(LONG_TAG) {
        let head = (code << 6) | (body.len() as u16);
        out.extend(head.to_le_bytes());
    } else {
        let head = (code << 6) | LONG_TAG;
        out.extend(head.to_le_bytes());
        out.extend(u32::try_from(body.len()).ok()?.to_le_bytes());
    }
    out.extend(body);
    Some(())
}

fn push_long_tag(out: &mut Vec<u8>, code: u16, body: &[u8]) -> Option<()> {
    out.extend(((code << 6) | LONG_TAG).to_le_bytes());
    out.extend(u32::try_from(body.len()).ok()?.to_le_bytes());
    out.extend(body);
    Some(())
}

/// The tags in `range` of `bytes`, up to and including the first end tag.
/// `None` when a tag runs past the range.
fn tags(bytes: &[u8], range: Range<usize>) -> Option<Vec<Tag>> {
    let mut found = Vec::new();
    let mut at = range.start;
    while at < range.end {
        let head = u16_at(bytes, at)?;
        let code = head >> 6;
        let (body, len) = match head & LONG_TAG {
            LONG_TAG => (
                at.checked_add(6)?,
                usize::try_from(u32_at(bytes, at.checked_add(2)?)?).ok()?,
            ),
            short => (at.checked_add(2)?, usize::from(short)),
        };
        let end = body.checked_add(len).filter(|&end| end <= range.end)?;
        found.push(Tag {
            code,
            start: at,
            body: body..end,
        });
        if code == END {
            break;
        }
        at = end;
    }
    Some(found)
}

/// The placements among `tags` of `bytes`, frame by frame. `None` when a
/// placement's body is too short for its fields.
fn placements(bytes: &[u8], tags: &[Tag]) -> Option<Vec<Placement>> {
    let mut found = Vec::new();
    let mut frame = 0u16;
    for tag in tags {
        let body = bytes.get(tag.body.clone())?;
        let (depth, change) = match tag.code {
            SHOW_FRAME => {
                frame = frame.saturating_add(1);
                continue;
            }
            // A character, then a depth.
            PLACE_OBJECT => (u16_at(body, 2)?, Change::Place(u16_at(body, 0)?)),
            // Flags, a depth, then the character when the flags name one.
            PLACE_OBJECT_2 => {
                let flags = *body.first()?;
                let moves = flags & PLACE_MOVES != 0;
                let change = match (moves, flags & PLACE_NAMES_CHARACTER != 0) {
                    (false, true) if flags & PLACE_CLIPS != 0 => Change::Mask(u16_at(body, 3)?),
                    (false, true) => Change::Place(u16_at(body, 3)?),
                    (true, true) => Change::Replace(u16_at(body, 3)?),
                    (_, false) => Change::Modify,
                };
                (u16_at(body, 1)?, change)
            }
            // Two bytes of flags, then a depth.
            PLACE_OBJECT_3 => (u16_at(body, 2)?, Change::Unread),
            // A character, then a depth; or the depth alone.
            REMOVE_OBJECT => (u16_at(body, 2)?, Change::Remove),
            REMOVE_OBJECT_2 => (u16_at(body, 0)?, Change::Remove),
            _ => continue,
        };
        found.push(Placement {
            frame,
            depth: Depth(depth),
            change,
        });
    }
    Some(found)
}

/// Rewrites a `DefineSprite` body with a fresh sprite id and remapped placed
/// character ids, preserving every `PlaceObject*` matrix and modifier verbatim.
fn remap_sprite_body(
    raw_body: &[u8],
    new_sprite_id: u16,
    char_remap: &HashMap<u16, u16>,
) -> Option<Vec<u8>> {
    if raw_body.len() < 4 {
        return None;
    }
    let inner = tags(raw_body, 4..raw_body.len())?;
    let mut out = Vec::with_capacity(raw_body.len());
    out.extend(new_sprite_id.to_le_bytes());
    out.extend(&raw_body[2..4]); // frame count
    for tag in &inner {
        let body = raw_body.get(tag.body.clone())?;
        match tag.code {
            PLACE_OBJECT if body.len() >= 2 => {
                let old_id = u16_at(body, 0)?;
                if let Some(&new_id) = char_remap.get(&old_id) {
                    let mut rewritten = body.to_vec();
                    rewritten[0..2].copy_from_slice(&new_id.to_le_bytes());
                    push_tag(&mut out, tag.code, &rewritten)?;
                } else {
                    out.extend(raw_body.get(tag.start..tag.body.end)?);
                }
            }
            PLACE_OBJECT_2 if !body.is_empty() && (body[0] & PLACE_NAMES_CHARACTER != 0) => {
                let old_id = u16_at(body, 3)?;
                if let Some(&new_id) = char_remap.get(&old_id) {
                    let mut rewritten = body.to_vec();
                    rewritten[3..5].copy_from_slice(&new_id.to_le_bytes());
                    push_tag(&mut out, tag.code, &rewritten)?;
                } else {
                    out.extend(raw_body.get(tag.start..tag.body.end)?);
                }
            }
            PLACE_OBJECT_3 => return None,
            _ => out.extend(raw_body.get(tag.start..tag.body.end)?),
        }
    }
    Some(out)
}

/// Builds a parent `DefineSprite` body placing its variant child sprites:
/// depth 1 `"_lx"` Xbox, visible, and from depth 2 the `hidden` ones
/// (PlayStation, then each set of key caps), initially hidden.
///
/// Starting the others hidden via `PlaceObject3` `HasVisible = 0` ensures
/// fail-safe rendering (only stock Xbox shows instead of stacked icons) if
/// `_larpSync` is ever prevented from executing.
fn build_parent_sprite_body(
    parent_id: u16,
    orig_body: &[u8],
    child_xbox: u16,
    hidden: &[u16],
) -> Option<Vec<u8>> {
    if orig_body.len() < 4 || u16_at(orig_body, 2)? > 1 {
        return None;
    }
    let inner = tags(orig_body, 4..orig_body.len())?;
    let has_show_frame = inner.iter().any(|t| t.code == SHOW_FRAME);

    let mut out = Vec::with_capacity(56);
    out.extend(parent_id.to_le_bytes());
    out.extend(&orig_body[2..4]); // preserve frame_count (0 or 1)

    // Depth 1: Xbox child with instance name "_lx" (visible by default).
    let mut p0 = Vec::with_capacity(5 + VARIANT_MARKER_NAME.len() + 1);
    p0.push(PLACE_NAMES_CHARACTER | PLACE_HAS_NAME);
    p0.extend(1u16.to_le_bytes());
    p0.extend(child_xbox.to_le_bytes());
    p0.extend_from_slice(VARIANT_MARKER_NAME.as_bytes());
    p0.push(0);
    push_tag(&mut out, PLACE_OBJECT_2, &p0)?;

    // The others (initially hidden via PlaceObject3 HasVisible=0).
    for (depth, child) in (2u16..).zip(hidden) {
        let mut placed = Vec::with_capacity(7);
        placed.push(PLACE_NAMES_CHARACTER);
        placed.push(PLACE3_HAS_VISIBLE);
        placed.extend(depth.to_le_bytes());
        placed.extend(child.to_le_bytes());
        placed.push(0); // visible = false
        push_tag(&mut out, PLACE_OBJECT_3, &placed)?;
    }

    if has_show_frame {
        push_tag(&mut out, SHOW_FRAME, &[])?;
    }
    push_tag(&mut out, END, &[])?;
    Some(out)
}

/// Whether `header` starts an uncompressed movie `len` bytes long.
#[must_use]
pub fn names_movie(header: &[u8; HEADER_BYTES], len: usize) -> bool {
    let [b'G', b'F', b'X', _, length @ ..] = *header else {
        return false;
    };
    usize::try_from(u32::from_le_bytes(length)).is_ok_and(|length| length == len)
}

/// An uncompressed movie with its top-level tags listed.
pub struct Movie<'a> {
    bytes: &'a [u8],
    /// Where the first tag starts, after the header.
    first: usize,
    tags: Vec<Tag>,
    /// How many `DefineShape3` tags define each shape id.
    shape_counts: HashMap<u16, usize>,
}

impl<'a> Movie<'a> {
    /// Lists the tags of `bytes`. `None` when they are not an uncompressed
    /// movie, the length in the header is not theirs, or a tag runs past
    /// the end.
    #[must_use]
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        if !names_movie(bytes.first_chunk()?, bytes.len()) {
            return None;
        }
        // The frame rectangle: a 5-bit field width, then four fields; the
        // frame rate and the frame count follow it.
        let field_bits = usize::from(bytes.get(8)? >> 3);
        let first = 8 + (5 + 4 * field_bits).div_ceil(8) + 4;
        let tags = tags(bytes, first..bytes.len())?;
        let mut shape_counts = HashMap::new();
        let shapes = tags.iter().filter(|tag| tag.code == DEFINE_SHAPE_3);
        for id in shapes.filter_map(|tag| u16_at(bytes.get(tag.body.clone())?, 0)) {
            *shape_counts.entry(id).or_insert(0) += 1;
        }
        Some(Self {
            bytes,
            first,
            tags,
            shape_counts,
        })
    }

    fn bodies(&self, code: u16) -> impl Iterator<Item = &'a [u8]> {
        let bytes = self.bytes;
        self.tags
            .iter()
            .filter(move |tag| tag.code == code)
            .filter_map(move |tag| bytes.get(tag.body.clone()))
    }

    /// How many `DefineShape3` tags define each shape id.
    #[must_use]
    pub fn shape_counts(&self) -> &HashMap<u16, usize> {
        &self.shape_counts
    }

    /// The bounds and the first fill of the shape `id`, when one
    /// `DefineShape3` defines it and its fields can be read.
    #[must_use]
    pub fn shape_look(&self, id: u16) -> Option<ShapeLook> {
        if self.shape_counts.get(&id) != Some(&1) {
            return None;
        }
        let body = self
            .bodies(DEFINE_SHAPE_3)
            .find(|body| u16_at(body, 0) == Some(id))?;
        look(body.get(2..)?)
    }

    /// Whether the movie defines buttons, whose records place characters
    /// this module does not read.
    #[must_use]
    pub fn defines_buttons(&self) -> bool {
        self.tags
            .iter()
            .any(|tag| matches!(tag.code, DEFINE_BUTTON | DEFINE_BUTTON_2))
    }

    /// The placements of the movie's own timeline. `None` when one is too
    /// short for its fields.
    #[must_use]
    pub fn timeline(&self) -> Option<Vec<Placement>> {
        placements(self.bytes, &self.tags)
    }

    /// The movie's sprites: an id, a frame count, then tags of their own.
    /// `None` when a sprite's tags run past its body or a placement is too
    /// short.
    #[must_use]
    pub fn sprites(&self) -> Option<Vec<Sprite>> {
        self.bodies(DEFINE_SPRITE)
            .map(|body| {
                let own = tags(body, 4..body.len())?;
                Some(Sprite {
                    id: u16_at(body, 0)?,
                    placements: placements(body, &own)?,
                })
            })
            .collect()
    }

    /// The class name the movie gives each character it exports, without
    /// its NUL: a count, then a character id and a name each. `None` when a
    /// table is cut short.
    #[must_use]
    pub fn classes(&self) -> Option<Vec<(u16, &'a [u8])>> {
        let mut found = Vec::new();
        for body in self.bodies(SYMBOL_CLASS) {
            let mut rest = body.get(2..)?;
            for _ in 0..u16_at(body, 0)? {
                let id = u16_at(rest, 0)?;
                let named = rest.get(2..)?;
                let end = named.iter().position(|&byte| byte == 0)?;
                found.push((id, named.get(..end)?));
                rest = named.get(end + 1..)?;
            }
        }
        Some(found)
    }

    /// Highest character id defined or exported anywhere in this movie across
    /// all standard SWF character-defining tags.
    fn max_char_id(&self) -> u16 {
        let mut max_id = 0u16;
        for tag in &self.tags {
            if matches!(
                tag.code,
                DEFINE_SHAPE
                    | 6  // DefineBits
                    | DEFINE_BUTTON
                    | 10 // DefineFont
                    | 11 // DefineText
                    | 14 // DefineSound
                    | 20 // DefineBitsLossless
                    | 21 // DefineBitsJPEG2
                    | DEFINE_SHAPE_2
                    | DEFINE_SHAPE_3
                    | 33 // DefineText2
                    | DEFINE_BUTTON_2
                    | 35 // DefineBitsJPEG3
                    | 36 // DefineBitsLossless2
                    | 37 // DefineEditText
                    | DEFINE_SPRITE
                    | 46 // DefineMorphShape
                    | 48 // DefineFont2
                    | 60 // DefineVideoStream
                    | 75 // DefineFont3
                    | DEFINE_SHAPE_4
                    | 84 // DefineMorphShape2
                    | 90 // DefineBitsJPEG4
                    | 91 // DefineFont4
            ) && let Some(body) = self.bytes.get(tag.body.clone())
                && let Some(id) = u16_at(body, 0)
            {
                max_id = max_id.max(id);
            } else if matches!(tag.code, 57 | 71)
                && let Some(body) = self.bytes.get(tag.body.clone())
            {
                // ImportAssets (57) / ImportAssets2 (71): URL cstr [+2 reserved bytes for v2], u16 count, then (u16 id, name cstr)*
                if let Some(nul) = body.iter().position(|&b| b == 0) {
                    let count_at = nul + 1 + if tag.code == 71 { 2 } else { 0 };
                    if let Some(count) = u16_at(body, count_at)
                        && let Some(mut rest) = body.get(count_at + 2..)
                    {
                        for _ in 0..count {
                            let Some(id) = u16_at(rest, 0) else { break };
                            max_id = max_id.max(id);
                            let Some(named) = rest.get(2..) else { break };
                            let Some(end) = named.iter().position(|&b| b == 0) else {
                                break;
                            };
                            let Some(next) = named.get(end + 1..) else {
                                break;
                            };
                            rest = next;
                        }
                    }
                }
            }
        }
        if let Some(classes) = self.classes() {
            for (id, _) in classes {
                max_id = max_id.max(id);
            }
        }
        max_id
    }

    /// A copy of the movie in which each body replaces the shape it names,
    /// and every other tag is as it was. `None` when two bodies name one
    /// shape, or a body names no `DefineShape3` or more than one.
    #[must_use]
    pub fn replace_shapes(&self, bodies: &[ShapeBody]) -> Option<Vec<u8>> {
        let counts = &self.shape_counts;
        let mut by_id = HashMap::with_capacity(bodies.len());
        for body in bodies {
            if counts.get(&body.id) != Some(&1) || by_id.insert(body.id, body).is_some() {
                return None;
            }
        }
        let mut out = Vec::with_capacity(self.bytes.len());
        out.extend(self.bytes.get(..self.first)?);
        for tag in &self.tags {
            let id = (tag.code == DEFINE_SHAPE_3)
                .then(|| u16_at(self.bytes.get(tag.body.clone())?, 0))
                .flatten();
            match id.and_then(|id| by_id.get(&id)) {
                Some(body) => push_long_tag(&mut out, DEFINE_SHAPE_3, &body.bytes)?,
                None => out.extend(self.bytes.get(tag.start..tag.body.end)?),
            }
        }
        let len = u32::try_from(out.len()).ok()?.to_le_bytes();
        out.get_mut(4..8)?.copy_from_slice(&len);
        Some(out)
    }

    /// Builds a combined GFx movie (Xbox + PlayStation + one variant for each
    /// of `key_sets`' key caps) with live visibility switching patched into `mx.core:SpriteAsset`.
    ///
    /// Every exported `Main_Button_*` `DefineSprite` becomes a parent sprite
    /// (`_lx` Xbox at depth 1, PlayStation at depth 2, the key caps from
    /// depth 3). A shape a set leaves out keeps the title's picture. Returns `None` if `DoABC2` cannot be patched or character ids
    /// overflow.
    #[must_use]
    pub fn combine_variants(
        &self,
        ps_variant: VariantSource<'_>,
        key_sets: &[Vec<ShapeBody>],
    ) -> Option<Vec<u8>> {
        let mut next_id = self.max_char_id().checked_add(1)?;
        let mut alloc_id = || -> Option<u16> {
            let id = next_id;
            next_id = next_id.checked_add(1)?;
            Some(id)
        };

        // Identify all exported button sprites (`Main_Button_*`).
        let mut target_sprites: HashMap<u16, &[u8]> = HashMap::new();
        for (id, name) in self.classes()? {
            if name.windows(12).any(|w| w == b"Main_Button_") {
                target_sprites.insert(id, name);
            }
        }
        if target_sprites.is_empty() {
            return None;
        }

        // Extra DefineShape3 tags to inject before the first DefineSprite.
        let mut extra_shapes: Vec<Vec<u8>> = Vec::new();

        // Remap procedural Key-Cap shapes to fresh unique IDs.
        let mut key_remaps: Vec<HashMap<u16, u16>> = Vec::with_capacity(key_sets.len());
        for key_shapes in key_sets {
            let mut remap: HashMap<u16, u16> = HashMap::with_capacity(key_shapes.len());
            for body in key_shapes {
                if body.bytes.len() < 2 || remap.contains_key(&body.id) {
                    return None;
                }
                let new_id = alloc_id()?;
                remap.insert(body.id, new_id);
                let mut remapped = body.bytes.clone();
                remapped[0..2].copy_from_slice(&new_id.to_le_bytes());
                extra_shapes.push(remapped);
            }
            key_remaps.push(remap);
        }
        // Xbox, PlayStation, the key caps.
        let variants = u8::try_from(2 + key_sets.len()).ok()?;

        // Prepare PlayStation variant source (either real PS5 movie or procedural shapes).
        enum PreparedPs<'b> {
            FromMovie {
                sprite_by_class: HashMap<&'b [u8], &'b [u8]>,
                shape_remap: HashMap<u16, u16>,
            },
            FromShapes {
                shape_remap: HashMap<u16, u16>,
            },
        }

        let prepared_ps = match ps_variant {
            VariantSource::Movie(ps_movie) => {
                // Reject custom PS movies containing unsupported character types
                // (bitmaps, buttons, fonts, morph shapes) that aren't remapped.
                if ps_movie.tags.iter().any(|t| {
                    matches!(
                        t.code,
                        DEFINE_SHAPE
                            | 6
                            | DEFINE_BUTTON
                            | 10
                            | 11
                            | 20
                            | 21
                            | DEFINE_SHAPE_2
                            | 33
                            | DEFINE_BUTTON_2
                            | 35
                            | 36
                            | 37
                            | 46
                            | 48
                            | 75
                            | DEFINE_SHAPE_4
                            | 84
                            | 90
                            | 91
                            | 57
                            | 71
                    )
                }) {
                    return None;
                }
                let mut ps_shapes_raw: HashMap<u16, &[u8]> = HashMap::new();
                for body in ps_movie.bodies(DEFINE_SHAPE_3) {
                    if let Some(id) = u16_at(body, 0) {
                        ps_shapes_raw.insert(id, body);
                    }
                }
                let mut ps_sprites_raw: HashMap<u16, &[u8]> = HashMap::new();
                for body in ps_movie.bodies(DEFINE_SPRITE) {
                    if let Some(id) = u16_at(body, 0) {
                        ps_sprites_raw.insert(id, body);
                    }
                }
                let mut sprite_by_class: HashMap<&[u8], &[u8]> = HashMap::new();
                let mut shape_remap: HashMap<u16, u16> = HashMap::new();
                for (ps_id, class_name) in ps_movie.classes()? {
                    if !target_sprites.values().any(|&want| want == class_name) {
                        continue;
                    }
                    let ps_sprite_body = *ps_sprites_raw.get(&ps_id)?;
                    let inner = tags(ps_sprite_body, 4..ps_sprite_body.len())?;
                    let placed = placements(ps_sprite_body, &inner)?;
                    for p in placed {
                        let cid = match p.change {
                            Change::Place(c) | Change::Mask(c) | Change::Replace(c) => c,
                            Change::Modify | Change::Remove => continue,
                            // Reject unsupported PlaceObject3 in custom PS sprites.
                            Change::Unread => return None,
                        };
                        if let std::collections::hash_map::Entry::Vacant(e) = shape_remap.entry(cid)
                        {
                            let raw_shape = *ps_shapes_raw.get(&cid)?;
                            let new_id = alloc_id()?;
                            e.insert(new_id);
                            let mut remapped = raw_shape.to_vec();
                            remapped[0..2].copy_from_slice(&new_id.to_le_bytes());
                            extra_shapes.push(remapped);
                        }
                    }
                    sprite_by_class.insert(class_name, ps_sprite_body);
                }
                // Require complete coverage of every exported button class so we
                // never silently substitute Xbox art under a "PS5 asset loaded" label.
                if sprite_by_class.len() != target_sprites.len() {
                    return None;
                }
                PreparedPs::FromMovie {
                    sprite_by_class,
                    shape_remap,
                }
            }
            VariantSource::Shapes(ps_shapes) => {
                let mut shape_remap: HashMap<u16, u16> = HashMap::with_capacity(ps_shapes.len());
                for body in ps_shapes {
                    if body.bytes.len() < 2 || shape_remap.contains_key(&body.id) {
                        return None;
                    }
                    let new_id = alloc_id()?;
                    shape_remap.insert(body.id, new_id);
                    let mut remapped = body.bytes.clone();
                    remapped[0..2].copy_from_slice(&new_id.to_le_bytes());
                    extra_shapes.push(remapped);
                }
                PreparedPs::FromShapes { shape_remap }
            }
        };

        let empty_remap: HashMap<u16, u16> = HashMap::new();
        let mut out = Vec::with_capacity(self.bytes.len() * 3);
        out.extend(self.bytes.get(..self.first)?);

        let mut emitted_extra_shapes = false;
        let mut patched_abc = false;

        for tag in &self.tags {
            let body = self.bytes.get(tag.body.clone())?;
            if tag.code == DEFINE_SPRITE {
                if !emitted_extra_shapes {
                    for shape_bytes in &extra_shapes {
                        push_long_tag(&mut out, DEFINE_SHAPE_3, shape_bytes)?;
                    }
                    emitted_extra_shapes = true;
                }
                let sid = u16_at(body, 0)?;
                if let Some(&class_name) = target_sprites.get(&sid) {
                    let child_xbox = alloc_id()?;
                    let child_ps = alloc_id()?;

                    let xbox_body = remap_sprite_body(body, child_xbox, &empty_remap)?;
                    let ps_body = match &prepared_ps {
                        PreparedPs::FromMovie {
                            sprite_by_class,
                            shape_remap,
                        } => match sprite_by_class.get(class_name) {
                            Some(&ps_raw) => remap_sprite_body(ps_raw, child_ps, shape_remap)?,
                            None => remap_sprite_body(body, child_ps, &empty_remap)?,
                        },
                        PreparedPs::FromShapes { shape_remap } => {
                            remap_sprite_body(body, child_ps, shape_remap)?
                        }
                    };
                    let mut hidden = vec![child_ps];
                    let mut key_bodies = Vec::with_capacity(key_remaps.len());
                    for remap in &key_remaps {
                        let child = alloc_id()?;
                        hidden.push(child);
                        key_bodies.push(remap_sprite_body(body, child, remap)?);
                    }
                    let parent_body = build_parent_sprite_body(sid, body, child_xbox, &hidden)?;

                    push_long_tag(&mut out, DEFINE_SPRITE, &xbox_body)?;
                    push_long_tag(&mut out, DEFINE_SPRITE, &ps_body)?;
                    for key_body in &key_bodies {
                        push_long_tag(&mut out, DEFINE_SPRITE, key_body)?;
                    }
                    push_long_tag(&mut out, DEFINE_SPRITE, &parent_body)?;
                } else {
                    out.extend(self.bytes.get(tag.start..tag.body.end)?);
                }
            } else if tag.code == DO_ABC_2 && !patched_abc {
                let patched = patch_do_abc2_body(body, variants)?;
                push_long_tag(&mut out, DO_ABC_2, &patched)?;
                patched_abc = true;
            } else {
                out.extend(self.bytes.get(tag.start..tag.body.end)?);
            }
        }

        if !patched_abc {
            return None;
        }
        let len = u32::try_from(out.len()).ok()?.to_le_bytes();
        out.get_mut(4..8)?.copy_from_slice(&len);
        Some(out)
    }
}

/// A defined shape seen from outside: its bounds in twips, and the colour
/// of its first fill style when that fill is solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeLook {
    /// The left and top edges.
    pub low: Point,
    /// The right and bottom edges.
    pub high: Point,
    pub rgba: Option<[u8; 4]>,
}

/// A shape's look from the bytes after its id: the bounds (a 5-bit field
/// width, then x min, x max, y min, y max), then the fill styles (a count,
/// `0xFF` and a `u16` for a long one; a solid one is a type 0 and RGBA).
fn look(bytes: &[u8]) -> Option<ShapeLook> {
    let width = u32::from(*bytes.first()? >> 3);
    let field = |index: u32| -> Option<i32> {
        let start = 5 + index * width;
        let mut value = 0u32;
        for bit in start..start + width {
            let byte = *bytes.get(usize::try_from(bit / 8).ok()?)?;
            value = (value << 1) | u32::from((byte >> (7 - bit % 8)) & 1);
        }
        // Sign-extended from the field's top bit; a field of no bits is 0.
        let unused = 32 - width.max(1);
        Some((value << unused).cast_signed() >> unused)
    };
    let [left, right, top, bottom] = [field(0)?, field(1)?, field(2)?, field(3)?];
    let mut at = usize::try_from((5 + 4 * width).div_ceil(8)).ok()?;
    let count = match *bytes.get(at)? {
        0xFF => {
            at += 2;
            u16_at(bytes, at - 1)?
        }
        short => u16::from(short),
    };
    let rgba = match (count, bytes.get(at + 1)) {
        (1.., Some(0)) => Some(*bytes.get(at + 2..)?.first_chunk()?),
        _ => None,
    };
    Some(ShapeLook {
        low: Point { x: left, y: top },
        high: Point {
            x: right,
            y: bottom,
        },
        rgba,
    })
}

/// Bits written most significant first.
struct Bits {
    bytes: Vec<u8>,
    /// Bits still free in the last byte.
    free: u32,
}

impl Bits {
    fn put(&mut self, value: u32, count: u32) {
        for bit in (0..count).rev() {
            if self.free == 0 {
                self.bytes.push(0);
                self.free = 8;
            }
            self.free -= 1;
            if let Some(last) = self.bytes.last_mut() {
                *last |= u8::from((value >> bit) & 1 == 1) << self.free;
            }
        }
    }

    fn signed(&mut self, value: i32, count: u32) {
        self.put(value.cast_unsigned(), count);
    }
}

/// The bits a signed field needs to hold every value.
fn field_bits(values: &[i32]) -> u32 {
    values
        .iter()
        .map(|&value| 33 - (value ^ (value >> 31)).leading_zeros())
        .max()
        .unwrap_or(1)
}

fn delta(from: Point, to: Point) -> Option<[i32; 2]> {
    Some([to.x.checked_sub(from.x)?, to.y.checked_sub(from.y)?])
}

/// A `DefineShape3` body: `contours` filled with one solid colour, holes
/// running the other way to the outer contours. Every edge carries the
/// colour as fill style 0. `None` when a contour does not end where it
/// starts, or a coordinate does not fit the record's fields.
#[must_use]
pub fn shape(id: u16, rgba: [u8; 4], contours: &[Contour]) -> Option<ShapeBody> {
    if !contours.iter().all(Contour::closed) {
        return None;
    }
    let points = || contours.iter().flat_map(Contour::points);
    let bounds = [
        points().map(|p| p.x).min().unwrap_or(0),
        points().map(|p| p.x).max().unwrap_or(0),
        points().map(|p| p.y).min().unwrap_or(0),
        points().map(|p| p.y).max().unwrap_or(0),
    ];
    let mut bits = Bits {
        bytes: id.to_le_bytes().to_vec(),
        free: 0,
    };
    let count = field_bits(&bounds);
    if count > WIDEST_FIELD_BITS {
        return None;
    }
    bits.put(count, 5);
    for value in bounds {
        bits.signed(value, count);
    }
    // Byte-aligned from here: one solid fill style, no line styles, then
    // one fill-index bit and no line-index bits.
    bits.free = 0;
    bits.bytes.extend([1, 0]);
    bits.bytes.extend(rgba);
    bits.bytes.extend([0, 0x10]);
    for (index, contour) in contours.iter().enumerate() {
        let first = index == 0;
        bits.put(0, 1);
        bits.put(
            if first {
                FILL_STYLE_0 | MOVE_TO
            } else {
                MOVE_TO
            },
            5,
        );
        let count = field_bits(&[contour.start.x, contour.start.y]);
        bits.put(count, 5);
        bits.signed(contour.start.x, count);
        bits.signed(contour.start.y, count);
        if first {
            bits.put(1, 1);
        }
        let mut at = contour.start;
        for edge in &contour.edges {
            let (line, curve);
            let (straight, deltas, to): (bool, &[i32], Point) = match *edge {
                Edge::Line(to) => {
                    line = delta(at, to)?;
                    if line == [0, 0] {
                        continue;
                    }
                    (true, &line, to)
                }
                Edge::Curve { control, to } => {
                    let ([cx, cy], [x, y]) = (delta(at, control)?, delta(control, to)?);
                    curve = [cx, cy, x, y];
                    (false, &curve, to)
                }
            };
            let count = field_bits(deltas).max(2);
            if count > WIDEST_EDGE_BITS {
                return None;
            }
            bits.put(if straight { 0b11 } else { 0b10 }, 2);
            bits.put(count - 2, 4);
            if straight {
                bits.put(1, 1);
            }
            for &value in deltas {
                bits.signed(value, count);
            }
            at = to;
        }
    }
    bits.put(0, 6);
    Some(ShapeBody {
        id,
        bytes: bits.bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(code: u16, body: &[u8]) -> Vec<u8> {
        let mut bytes = ((code << 6) | u16::try_from(body.len()).unwrap())
            .to_le_bytes()
            .to_vec();
        bytes.extend(body);
        bytes
    }

    fn long_tag(code: u16, body: &[u8]) -> Vec<u8> {
        let mut bytes = ((code << 6) | 0x3F).to_le_bytes().to_vec();
        bytes.extend(u32::try_from(body.len()).unwrap().to_le_bytes());
        bytes.extend(body);
        bytes
    }

    fn movie(tags: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = b"GFX\x0b\0\0\0\0".to_vec();
        bytes.extend([11 << 3, 0, 0, 0, 0, 0, 0]);
        bytes.extend([0, 30, 1, 0]);
        bytes.extend(tags.concat());
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    fn body(id: u16, bytes: &[u8]) -> ShapeBody {
        ShapeBody {
            id,
            bytes: bytes.to_vec(),
        }
    }

    #[test]
    fn replacing_a_shape_keeps_every_other_tag_and_fixes_the_length() {
        let sprite = tag(DEFINE_SPRITE, &[1, 0, 1, 0]);
        let kept = tag(DEFINE_SHAPE_3, &[8, 0, 0xAA]);
        let original = movie(&[
            sprite.clone(),
            tag(DEFINE_SHAPE_3, &[7, 0, 0xAA]),
            kept.clone(),
            tag(END, &[]),
        ]);
        let new = [7, 0, 1, 2, 3, 4, 5];

        let replaced = Movie::parse(&original)
            .unwrap()
            .replace_shapes(&[body(7, &new)])
            .unwrap();

        let expected = movie(&[sprite, long_tag(DEFINE_SHAPE_3, &new), kept, tag(END, &[])]);
        assert_eq!(replaced, expected);
    }

    #[test]
    fn shape_round_trips_bounds_and_solid_color() {
        let p = |x, y| Point { x, y };
        let outline = Contour {
            start: p(-40, 10),
            edges: [p(300, 10), p(300, 700), p(-40, 10)]
                .map(Edge::Line)
                .to_vec(),
        };
        let written = shape(7, [1, 2, 3, 4], &[outline]).unwrap();
        let look = look(&written.bytes[2..]).unwrap();
        assert_eq!(look.low, p(-40, 10));
        assert_eq!(look.high, p(300, 700));
        assert_eq!(look.rgba, Some([1, 2, 3, 4]));
    }

    #[test]
    fn combine_variants_on_real_ps5_icons_if_present() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../data/dualsense-icons/platform_ps5.input_icons.gfx");
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let base = Movie::parse(&bytes).expect("parse base movie");
        let ps = Movie::parse(&bytes).expect("parse ps movie");

        // Build a synthetic key-cap shape replacing one existing shape id.
        let first_shape_id = *base.shape_counts().keys().next().unwrap();
        let p = |x, y| Point { x, y };
        let key_shape = shape(
            first_shape_id,
            [255, 255, 255, 255],
            &[Contour {
                start: p(0, 0),
                edges: vec![
                    Edge::Line(p(100, 0)),
                    Edge::Line(p(100, 100)),
                    Edge::Line(p(0, 0)),
                ],
            }],
        )
        .unwrap();

        let combined_bytes = base
            .combine_variants(
                VariantSource::Movie(&ps),
                &[vec![key_shape.clone()], Vec::new(), vec![key_shape]],
            )
            .expect("combine variants");
        let combined = Movie::parse(&combined_bytes).expect("reparse combined movie");

        // Every exported Main_Button_* sprite must now place a child for each variant (depths 1 to 5).
        let sprites = combined.sprites().expect("sprites");
        let classes = combined.classes().expect("classes");
        let button_ids: Vec<u16> = classes
            .iter()
            .filter(|(_, n)| n.windows(12).any(|w| w == b"Main_Button_"))
            .map(|&(id, _)| id)
            .collect();
        assert_eq!(button_ids.len(), 38);
        for id in button_ids {
            let sp = sprites.iter().find(|s| s.id == id).expect("button sprite");
            let depths: Vec<Depth> = sp.placements.iter().map(|p| p.depth).collect();
            assert_eq!(
                depths,
                [1, 2, 3, 4, 5].map(Depth),
                "sprite {id} must place 5 variant children"
            );
        }
        // Every shape ID in the combined movie must be unique (count == 1).
        assert!(combined.shape_counts().values().all(|&c| c == 1));
    }

    #[test]
    fn an_icon_places_the_title_s_picture_shown_and_the_others_hidden() {
        // One frame, no placements of its own.
        let mut original = vec![9, 0, 1, 0];
        push_tag(&mut original, SHOW_FRAME, &[]).unwrap();
        push_tag(&mut original, END, &[]).unwrap();
        let body =
            build_parent_sprite_body(9, &original, 100, &[101, 102, 103, 104]).expect("built");
        let inner = tags(&body, 4..body.len()).expect("tags");
        let bodies: Vec<(u16, &[u8])> = inner
            .iter()
            .map(|t| (t.code, &body[t.body.clone()]))
            .collect();
        assert_eq!(bodies[0].0, PLACE_OBJECT_2);
        assert_eq!(bodies[0].1[1..5], [1, 0, 100, 0]);
        for (i, depth) in (1..5usize).zip(2u8..) {
            assert_eq!(
                bodies[i],
                (
                    PLACE_OBJECT_3,
                    &[
                        PLACE_NAMES_CHARACTER,
                        PLACE3_HAS_VISIBLE,
                        depth,
                        0,
                        99 + depth,
                        0,
                        0
                    ][..]
                )
            );
        }
        assert_eq!(bodies[5].0, SHOW_FRAME);
        assert_eq!(placements(&body, &inner).expect("placements").len(), 5);
    }
}
