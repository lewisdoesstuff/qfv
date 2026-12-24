//! What a hook wants to change, worked out and checked before anything is
//! written: a [`Draft`] is filled by the hook's own `plan` function, and is
//! taken into the [`Plan`] whole or not at all.
//!
//! Every edit names the bytes it expects. Planning only reads the image, so
//! the dry run (`dry_run.rs`) plans against a file on any host and gets the
//! bytes that the loader would write.

use super::insn;

/// Why a hook was left out. Nothing of it was written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The image has other bytes there: another build, or another patch.
    Differs(&'static str, usize),
    /// Outside the image.
    Outside(&'static str, usize),
    /// An edit or a replacement is not whole instructions.
    Boundary(&'static str, usize),
    /// A `rel32` does not reach, or a displaced instruction cannot be moved.
    Reach(&'static str, usize),
    /// An earlier hook already changes these bytes.
    Overlaps(&'static str, usize),
    /// The switch's value makes no sense.
    Value(String),
    /// Nothing to do on this PC.
    NotNeeded(&'static str),
}

/// The title's image: `size` bytes at the address `base`, or a copy of it in
/// memory that stands for that address.
#[derive(Clone, Copy)]
pub struct Image<'a> {
    /// The address the code runs at.
    pub base: usize,
    source: Source<'a>,
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Mapped { size: usize },
    Copy(&'a [u8]),
}

impl<'a> Image<'a> {
    /// # Safety
    /// `size` bytes at `base` are mapped and readable for `'a`, and nothing
    /// writes them while a plan is made.
    pub unsafe fn mapped(base: usize, size: usize) -> Image<'a> {
        Image {
            base,
            source: Source::Mapped { size },
        }
    }

    /// `bytes`, laid out as the loader would lay the image out at `base`.
    pub fn copy(base: usize, bytes: &'a [u8]) -> Image<'a> {
        Image {
            base,
            source: Source::Copy(bytes),
        }
    }

    pub fn size(&self) -> usize {
        match self.source {
            Source::Mapped { size } => size,
            Source::Copy(b) => b.len(),
        }
    }

    /// `len` bytes at the image offset `at`.
    pub fn bytes(&self, at: usize, len: usize) -> Option<&'a [u8]> {
        if at.checked_add(len)? > self.size() {
            return None;
        }
        match self.source {
            // SAFETY: inside the image (checked), mapped for `'a`.
            Source::Mapped { .. } => {
                Some(unsafe { std::slice::from_raw_parts((self.base + at) as *const u8, len) })
            }
            Source::Copy(b) => Some(&b[at..at + len]),
        }
    }
}

/// Bytes to write at an image offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edit {
    pub what: &'static str,
    pub at: usize,
    pub old: Vec<u8>,
    pub new: Vec<u8>,
    /// Instructions, not data: both sides were checked to be whole ones.
    pub code: bool,
}

/// Every edit of the hooks that were taken in, and the code they jump to.
#[derive(Default, Debug)]
pub struct Plan {
    pub edits: Vec<Edit>,
    /// What goes at the arena's address.
    pub arena: Vec<u8>,
}

/// The size of a jump through memory: `jmp [rip+0]; dq target`.
const FAR_JUMP: usize = 14;

/// `jmp [rip+0]; dq target`: clobbers nothing.
pub fn far_jump(target: usize) -> [u8; FAR_JUMP] {
    let mut c = [0u8; FAR_JUMP];
    c[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    c[6..].copy_from_slice(&(target as u64).to_le_bytes());
    c
}

/// One hook's changes while its `plan` runs.
pub struct Draft<'a> {
    pub image: Image<'a>,
    arena_at: usize,
    /// The arena's bytes, those of earlier hooks first.
    arena: Vec<u8>,
    taken: &'a [Edit],
    edits: Vec<Edit>,
}

impl<'a> Draft<'a> {
    /// `plan`'s edits stay; the arena (at `arena_at`) goes on from its.
    pub fn new(image: Image<'a>, arena_at: usize, plan: &'a Plan) -> Draft<'a> {
        Draft {
            image,
            arena_at,
            arena: plan.arena.clone(),
            taken: &plan.edits,
            edits: Vec::new(),
        }
    }

    /// The edits and the whole arena, for the plan.
    pub fn done(self) -> (Vec<Edit>, Vec<u8>) {
        (self.edits, self.arena)
    }

    /// The hook depends on these bytes but leaves them: they must be there.
    pub fn relies_on(&self, what: &'static str, at: usize, bytes: &[u8]) -> Result<(), Refused> {
        match self.image.bytes(at, bytes.len()) {
            None => Err(Refused::Outside(what, at)),
            Some(there) if there == bytes => Ok(()),
            Some(_) => Err(Refused::Differs(what, at)),
        }
    }

    fn edit(
        &mut self,
        what: &'static str,
        at: usize,
        old: &[u8],
        new: Vec<u8>,
        code: bool,
    ) -> Result<(), Refused> {
        if old.len() != new.len() {
            return Err(Refused::Boundary(what, at));
        }
        self.relies_on(what, at, old)?;
        if code && !(insn::is_whole(old) && insn::is_whole(&new)) {
            return Err(Refused::Boundary(what, at));
        }
        let end = at + old.len();
        if self
            .taken
            .iter()
            .chain(&self.edits)
            .any(|e| at < e.at + e.old.len() && e.at < end)
        {
            return Err(Refused::Overlaps(what, at));
        }
        self.edits.push(Edit {
            what,
            at,
            old: old.to_vec(),
            new,
            code,
        });
        Ok(())
    }

    /// `old`, whole instructions, becomes `new`, padded with `int3` if the
    /// code before the padding never runs into it.
    pub fn code(
        &mut self,
        what: &'static str,
        at: usize,
        old: &[u8],
        new: &[u8],
    ) -> Result<(), Refused> {
        let mut new = new.to_vec();
        if new.len() < old.len() {
            if !ends(&new) {
                return Err(Refused::Boundary(what, at));
            }
            new.resize(old.len(), 0xCC);
        }
        self.edit(what, at, old, new, true)
    }

    /// `old`, data, becomes `new`.
    pub fn data(
        &mut self,
        what: &'static str,
        at: usize,
        old: &[u8],
        new: &[u8],
    ) -> Result<(), Refused> {
        self.edit(what, at, old, new.to_vec(), false)
    }

    /// Bytes for the arena, 16-aligned. Returns their address.
    pub fn place(&mut self, bytes: &[u8]) -> usize {
        self.arena
            .resize(self.arena.len().next_multiple_of(16), 0xCC);
        let at = self.arena_at + self.arena.len();
        self.arena.extend_from_slice(bytes);
        at
    }

    /// The address that the next [`Draft::place`] will give.
    pub fn next_place(&self) -> usize {
        self.arena_at + self.arena.len().next_multiple_of(16)
    }

    /// The `rel32` of an instruction that ends at the image offset `end` and
    /// names the address `to`.
    pub fn rel32(&self, what: &'static str, end: usize, to: usize) -> Result<[u8; 4], Refused> {
        i32::try_from(to as i64 - (self.image.base + end) as i64)
            .map(i32::to_le_bytes)
            .map_err(|_| Refused::Reach(what, end))
    }

    /// The direct call or jump at `at` (`E8`/`E9 rel32`) goes to `hook`
    /// instead, which has the signature of what was called there.
    pub fn retarget(
        &mut self,
        what: &'static str,
        at: usize,
        old: [u8; 5],
        hook: usize,
    ) -> Result<(), Refused> {
        if !matches!(old[0], 0xE8 | 0xE9) {
            return Err(Refused::Boundary(what, at));
        }
        self.relies_on(what, at, &old)?;
        let to = self.place(&far_jump(hook));
        let mut new = vec![old[0]];
        new.extend(self.rel32(what, at + 5, to)?);
        self.edit(what, at, &old, new, true)
    }

    /// `old`, the first instructions of a function (five bytes or more),
    /// becomes a jump to `hook`: the original never runs again.
    pub fn replace(
        &mut self,
        what: &'static str,
        at: usize,
        old: &[u8],
        hook: usize,
    ) -> Result<(), Refused> {
        if old.len() < 5 {
            return Err(Refused::Boundary(what, at));
        }
        let to = self.place(&far_jump(hook));
        let mut new = vec![0xE9];
        new.extend(self.rel32(what, at + 5, to)?);
        self.code(what, at, old, &new)
    }

    /// As [`Draft::replace`], and returns the address of a copy of the
    /// displaced instructions that goes on into the original: the hook calls
    /// it to run the title's function.
    pub fn detour(
        &mut self,
        what: &'static str,
        at: usize,
        old: &[u8],
        hook: usize,
    ) -> Result<usize, Refused> {
        self.relies_on(what, at, old)?;
        let from = self.image.base + at;
        let to = self.next_place();
        let mut original =
            insn::relocated(old, from as u64, to as u64).ok_or(Refused::Reach(what, at))?;
        original.extend(far_jump(from + old.len()));
        let original = self.place(&original);
        debug_assert_eq!(original, to);
        self.replace(what, at, old, hook)?;
        Ok(original)
    }
}

/// Whether control never runs off the end of `code`.
fn ends(code: &[u8]) -> bool {
    let mut at = 0;
    let mut last = false;
    while at < code.len() {
        let Some(i) = insn::decode(&code[at..]) else {
            return false;
        };
        last = i.ends;
        at += i.len;
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: usize = 0x1_4000_0000;
    const ARENA: usize = 0x1_3FFF_0000;

    fn image() -> Vec<u8> {
        let mut b = vec![0xCC; 0x200];
        // +0x10: sub rsp, 28h ; mov rax, [rip+0x40] ; add rsp, 28h ; ret
        b[0x10..0x1F].copy_from_slice(&[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 0x40, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28,
        ]);
        b[0x1F] = 0xC3;
        // +0x40: call +0x10
        b[0x40..0x45].copy_from_slice(&[0xE8, 0xCB, 0xFF, 0xFF, 0xFF]);
        b
    }

    fn rel(new: &[u8], end: usize) -> usize {
        let d = i32::from_le_bytes(new[1..5].try_into().unwrap());
        (BASE + end).wrapping_add_signed(d as isize)
    }

    #[test]
    fn plan_retargets_a_call_through_the_arena() {
        let bytes = image();
        let plan = Plan::default();
        let mut d = Draft::new(Image::copy(BASE, &bytes), ARENA, &plan);
        d.retarget("call", 0x40, [0xE8, 0xCB, 0xFF, 0xFF, 0xFF], 0x7777)
            .unwrap();
        let (edits, arena) = d.done();
        assert_eq!(edits[0].new[0], 0xE8);
        assert_eq!(rel(&edits[0].new, 0x45), ARENA);
        assert_eq!(arena, far_jump(0x7777));
    }

    #[test]
    fn plan_detour_runs_the_displaced_code_then_the_original() {
        let bytes = image();
        let plan = Plan::default();
        let mut d = Draft::new(Image::copy(BASE, &bytes), ARENA, &plan);
        let old = bytes[0x10..0x1B].to_vec();
        let original = d.detour("f", 0x10, &old, 0x7777).unwrap();
        let (edits, arena) = d.done();
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].new[0], 0xE9);
        assert_eq!(edits[0].new[5..], [0xCC; 6]);
        // The load still names BASE + 0x1B + 0x40 from its new place.
        let at = original - ARENA;
        assert_eq!(arena[at..at + 4], old[..4]);
        let disp = i32::from_le_bytes(arena[at + 7..at + 11].try_into().unwrap());
        assert_eq!(
            (original + 11).wrapping_add_signed(disp as isize),
            BASE + 0x1B + 0x40
        );
        assert_eq!(arena[at + 11..at + 25], far_jump(BASE + 0x1B));
        // The jump at the entry reaches the hook's far jump.
        let hook = rel(&edits[0].new, 0x15) - ARENA;
        assert_eq!(arena[hook..hook + 14], far_jump(0x7777));
    }

    #[test]
    fn plan_refuses_what_it_cannot_prove() {
        let bytes = image();
        let mut plan = Plan::default();
        plan.edits.push(Edit {
            what: "earlier",
            at: 0x14,
            old: vec![0; 7],
            new: vec![0; 7],
            code: true,
        });
        let image = Image::copy(BASE, &bytes);
        let mut d = Draft::new(image, ARENA, &plan);
        // Other bytes, outside, half an instruction, another hook's bytes.
        assert_eq!(
            d.code("x", 0x10, &[0x48, 0x83, 0xEC, 0x20], &[0x90; 4]),
            Err(Refused::Differs("x", 0x10))
        );
        assert_eq!(
            d.data("x", 0x1FF, &[0xCC, 0xCC], &[0, 0]),
            Err(Refused::Outside("x", 0x1FF))
        );
        assert_eq!(
            d.code("x", 0x10, &[0x48, 0x83, 0xEC], &[0x90; 3]),
            Err(Refused::Boundary("x", 0x10))
        );
        assert_eq!(
            d.code("x", 0x1B, &[0x48, 0x83, 0xC4, 0x28], &[0x48, 0x83, 0xC4]),
            Err(Refused::Boundary("x", 0x1B))
        );
        // A shorter replacement that would run into its padding.
        assert_eq!(
            d.code("x", 0x1B, &[0x48, 0x83, 0xC4, 0x28], &[0x90]),
            Err(Refused::Boundary("x", 0x1B))
        );
        let old = bytes[0x10..0x1B].to_vec();
        assert_eq!(
            d.replace("x", 0x10, &old, 1),
            Err(Refused::Overlaps("x", 0x10))
        );
        // An arena too far away.
        let none = Plan::default();
        let mut d = Draft::new(image, BASE + (1 << 33), &none);
        assert_eq!(
            d.replace("x", 0x10, &old, 1),
            Err(Refused::Reach("x", 0x15))
        );
        assert!(d.done().0.is_empty());
    }
}
