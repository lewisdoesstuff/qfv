//! Pixel programs that leave pixels of each quad out: the title's fades between levels of detail.
//!
//! The title gives a draw a mask of sixteen bits for each pixel of a 2x2 quad
//! (`OMSetSampleMask` as the console has it), and with it dissolves an object in or out, or one
//! level of detail into the next, one, two or three pixels of each quad at a time. Vulkan has a
//! sample mask for all pixels alike, so the program does it: it looks up its own pixel in four bits
//! of the push block and becomes a helper lane where its bit is clear ([`masked`]). As a helper it
//! still gives its neighbours their derivatives, and writes nothing: no colour, no depth, no memory.
//!
//! Depth is therefore tested late: a program that asks for the test before it runs
//! (`EarlyFragmentTests`) would write the depth of a pixel it then drops. That mode is left out,
//! which changes nothing else for a program that writes no memory. One that does would now write for
//! hidden pixels too, so it keeps the mode where the pipeline writes neither depth nor stencil, and
//! is refused where it does ([`Refused::WritesMemory`]).
//!
//! A pipeline without a pixel program gets one that does only this ([`mask_only`]).
//!
//! The passes work on the finished words and add to them: the program's own code is as it was, one
//! block later.

use super::pipeline::writes_storage;

/// Why a program has no form with a mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Not one fragment program, or not laid out as SPIR-V is.
    Unknown,
    /// It writes memory, wants its depth test first, and the pipeline writes depth.
    WritesMemory,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refused::Unknown => "a module that is not one pixel program",
            Refused::WritesMemory => "a program that writes memory after an early depth write",
        })
    }
}

mod spv {
    pub const NAME: u32 = 5;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const TYPE_FORWARD_POINTER: u32 = 39;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_U: u32 = 109;
    pub const I_EQUAL: u32 = 170;
    pub const SHIFT_RIGHT: u32 = 194;
    pub const SHIFT_LEFT: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_AND: u32 = 199;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const DEMOTE: u32 = 5380;

    pub const FRAGMENT: u32 = 4;
    pub const EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const SHADER: u32 = 1;
    pub const DEMOTE_CAPABILITY: u32 = 5379;
    pub const INPUT: u32 = 1;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const BLOCK: u32 = 2;
    pub const BUILT_IN: u32 = 11;
    pub const OFFSET: u32 = 35;
    pub const FRAG_COORD: u32 = 15;
}

/// Appends an instruction.
fn put(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push((operands.len() as u32 + 1) << 16 | op);
    out.extend_from_slice(operands);
}

/// New ids, and what the new code is made of.
struct Ids(u32);

impl Ids {
    fn next(&mut self) -> u32 {
        self.0 += 1;
        self.0 - 1
    }
}

/// The pixel program `words` with a mask: a pixel whose bit is clear in the dword at byte `at` of
/// the push block (bit 0 for even x and y, 1 for odd x, 2 for odd y, 3 for both) writes nothing.
/// `at` lies past what the program reads of the block. `writes_depth`: the pipeline writes depth or
/// stencil.
pub fn masked(words: &[u32], at: u32, writes_depth: bool) -> Result<Vec<u32>, Refused> {
    let unknown = Refused::Unknown;
    if words.len() < 5 || words[0] != 0x0723_0203 || !at.is_multiple_of(4) {
        return Err(unknown);
    }
    // The instructions: (opcode, operands), and where each begins.
    let mut list: Vec<(u32, &[u32])> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return Err(unknown);
        }
        list.push((words[i] & 0xFFFF, &words[i + 1..i + n]));
        i += n;
    }
    let find = |op: u32, test: &dyn Fn(&[u32]) -> bool| {
        list.iter()
            .find(|(o, w)| *o == op && test(w))
            .map(|(_, w)| *w)
    };
    let mut entries = list.iter().filter(|(op, _)| *op == spv::ENTRY_POINT);
    let (Some((_, entry)), None) = (entries.next(), entries.next()) else {
        return Err(unknown);
    };
    if entry.len() < 3 || entry[0] != spv::FRAGMENT {
        return Err(unknown);
    }
    let main = entry[1];
    let early = find(spv::EXECUTION_MODE, &|w| w[1] == spv::EARLY_FRAGMENT_TESTS).is_some();
    let keep_early = early && writes_storage(words);
    if keep_early && writes_depth {
        return Err(Refused::WritesMemory);
    }
    let first_type = list
        .iter()
        .position(|(op, _)| (spv::TYPE_VOID..=spv::TYPE_FORWARD_POINTER).contains(op))
        .ok_or(unknown)?;
    let first_function = list
        .iter()
        .position(|(op, _)| *op == spv::FUNCTION)
        .ok_or(unknown)?;
    let function = list
        .iter()
        .position(|(op, w)| *op == spv::FUNCTION && w.get(1) == Some(&main))
        .ok_or(unknown)?;
    let label = function
        + list[function..]
            .iter()
            .position(|(op, _)| *op == spv::LABEL)
            .ok_or(unknown)?;
    let body = label
        + 1
        + list[label + 1..]
            .iter()
            .position(|(op, _)| *op != spv::VARIABLE)
            .ok_or(unknown)?;

    let mut ids = Ids(words[3]);
    let (mut notes, mut types) = (Vec::new(), Vec::new());
    let mut interface = Vec::new();
    // A plain type may be there once only.
    let mut plain = |ids: &mut Ids, op: u32, rest: &[u32]| match find(op, &|w| w[1..] == *rest) {
        Some(w) => w[0],
        None => {
            let id = ids.next();
            put(&mut types, op, &[&[id], rest].concat());
            id
        }
    };
    let uint = plain(&mut ids, spv::TYPE_INT, &[32, 0]);
    let float = plain(&mut ids, spv::TYPE_FLOAT, &[32]);
    let boolean = plain(&mut ids, spv::TYPE_BOOL, &[]);
    let vec4 = plain(&mut ids, spv::TYPE_VECTOR, &[float, 4]);
    let number = |types: &mut Vec<u32>, ids: &mut Ids, k: u32| match find(spv::CONSTANT, &|w| {
        w[0] == uint && w[2..] == [k]
    }) {
        Some(w) => w[1],
        None => {
            let id = ids.next();
            put(types, spv::CONSTANT, &[uint, id, k]);
            id
        }
    };
    let (zero, one) = (
        number(&mut types, &mut ids, 0),
        number(&mut types, &mut ids, 1),
    );

    // Where the pixel is.
    let built_in = find(spv::DECORATE, &|w| {
        w[1..] == [spv::BUILT_IN, spv::FRAG_COORD]
    });
    let place = match built_in {
        Some(w) => {
            let var = find(spv::VARIABLE, &|v| v[1] == w[0]).ok_or(unknown)?;
            let ptr = find(spv::TYPE_POINTER, &|p| p[0] == var[0]).ok_or(unknown)?;
            if ptr[2] != vec4 {
                return Err(unknown);
            }
            w[0]
        }
        None => {
            let (ptr, var) = (ids.next(), ids.next());
            put(&mut types, spv::TYPE_POINTER, &[ptr, spv::INPUT, vec4]);
            put(&mut types, spv::VARIABLE, &[ptr, var, spv::INPUT]);
            let what = [var, spv::BUILT_IN, spv::FRAG_COORD];
            put(&mut notes, spv::DECORATE, &what);
            interface.push(var);
            var
        }
    };

    // The push block, one member longer: its variable keeps its id, and has a new type.
    let block = find(spv::VARIABLE, &|v| v[2] == spv::PUSH_CONSTANT);
    let members: &[u32] = match block {
        Some(var) => {
            let ptr = find(spv::TYPE_POINTER, &|p| p[0] == var[0]).ok_or(unknown)?;
            find(spv::TYPE_STRUCT, &|s| s[0] == ptr[2]).ok_or(unknown)?
        }
        None => &[0],
    };
    let (old, members) = (members[0], &members[1..]);
    let (st, ptr) = (ids.next(), ids.next());
    put(
        &mut types,
        spv::TYPE_STRUCT,
        &[&[st], members, &[uint]].concat(),
    );
    put(
        &mut types,
        spv::TYPE_POINTER,
        &[ptr, spv::PUSH_CONSTANT, st],
    );
    let push = match block {
        Some(var) => {
            for (op, w) in list.iter().filter(|(op, w)| {
                matches!(*op, spv::DECORATE | spv::MEMBER_DECORATE) && w[0] == old
            }) {
                put(&mut notes, *op, &[&[st], &w[1..]].concat());
            }
            var[1]
        }
        None => {
            put(&mut notes, spv::DECORATE, &[st, spv::BLOCK]);
            let var = ids.next();
            interface.push(var);
            var
        }
    };
    put(&mut types, spv::VARIABLE, &[ptr, push, spv::PUSH_CONSTANT]);
    let last = members.len() as u32;
    put(
        &mut notes,
        spv::MEMBER_DECORATE,
        &[st, last, spv::OFFSET, at],
    );
    let last = number(&mut types, &mut ids, last);
    let word_ptr = ids.next();
    put(
        &mut types,
        spv::TYPE_POINTER,
        &[word_ptr, spv::PUSH_CONSTANT, uint],
    );

    let mut out = words[..5].to_vec();
    let declared = find(spv::CAPABILITY, &|w| w == [spv::DEMOTE_CAPABILITY]).is_some();
    if !declared {
        put(&mut out, spv::CAPABILITY, &[spv::DEMOTE_CAPABILITY]);
    }
    for (k, &(op, w)) in list.iter().enumerate() {
        if k == first_type {
            out.append(&mut notes);
        }
        if k == first_function {
            out.append(&mut types);
        }
        match op {
            spv::ENTRY_POINT => {
                put(&mut out, op, &[w, &interface].concat());
                continue;
            }
            spv::EXECUTION_MODE if w[1] == spv::EARLY_FRAGMENT_TESTS && !keep_early => continue,
            spv::VARIABLE if k < first_function && w[1] == push => continue,
            _ => {}
        }
        if k == label {
            put(&mut out, op, &[ids.next()]);
            continue;
        }
        if k == body {
            // Its pixel's bit, and out if that is clear; then the program's first block.
            let mut code = |op: u32, ty: u32, rest: &[u32]| {
                let id = ids.next();
                put(&mut out, op, &[&[ty, id], rest].concat());
                id
            };
            let at = code(spv::LOAD, vec4, &[place]);
            let mut odd = |axis: u32| {
                let x = code(spv::COMPOSITE_EXTRACT, float, &[at, axis]);
                let x = code(spv::CONVERT_F_TO_U, uint, &[x]);
                code(spv::BITWISE_AND, uint, &[x, one])
            };
            let (x, y) = (odd(0), odd(1));
            let y = code(spv::SHIFT_LEFT, uint, &[y, one]);
            let pixel = code(spv::BITWISE_OR, uint, &[x, y]);
            let word = code(spv::ACCESS_CHAIN, word_ptr, &[push, last]);
            let word = code(spv::LOAD, uint, &[word]);
            let bit = code(spv::SHIFT_RIGHT, uint, &[word, pixel]);
            let bit = code(spv::BITWISE_AND, uint, &[bit, one]);
            let clear = code(spv::I_EQUAL, boolean, &[bit, zero]);
            let (out_block, first) = (ids.next(), list[label].1[0]);
            put(&mut out, spv::SELECTION_MERGE, &[first, 0]);
            put(
                &mut out,
                spv::BRANCH_CONDITIONAL,
                &[clear, out_block, first],
            );
            put(&mut out, spv::LABEL, &[out_block]);
            put(&mut out, spv::DEMOTE, &[]);
            put(&mut out, spv::BRANCH, &[first]);
            put(&mut out, spv::LABEL, &[first]);
        }
        put(&mut out, op, w);
    }
    out[3] = ids.0;
    Ok(out)
}

/// A pixel program that does nothing but leave pixels out, for a pipeline that has none.
pub fn mask_only(at: u32) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 5, 0];
    let name = u32::from_le_bytes(*b"main");
    let (main, void, function, label) = (1, 2, 3, 4);
    put(&mut words, spv::CAPABILITY, &[spv::SHADER]);
    put(&mut words, spv::MEMORY_MODEL, &[0, 1]);
    put(
        &mut words,
        spv::ENTRY_POINT,
        &[spv::FRAGMENT, main, name, 0],
    );
    put(
        &mut words,
        spv::EXECUTION_MODE,
        &[main, spv::ORIGIN_UPPER_LEFT],
    );
    put(&mut words, spv::NAME, &[main, name, 0]);
    put(&mut words, spv::TYPE_VOID, &[void]);
    put(&mut words, spv::TYPE_FUNCTION, &[function, void]);
    put(&mut words, spv::FUNCTION, &[void, main, 0, function]);
    put(&mut words, spv::LABEL, &[label]);
    put(&mut words, spv::RETURN, &[]);
    put(&mut words, spv::FUNCTION_END, &[]);
    masked(&words, at, true).expect("a pixel program")
}

/// The four bits [`masked`] looks at, of the title's mask: sixteen bits for each pixel of a quad,
/// from (0, 0) by x, then y. A pixel stays that has one of its `samples` samples left.
pub fn pixels(mask: u64, samples: u32) -> u32 {
    let samples = (1u64 << samples.clamp(1, 16)) - 1;
    (0..4)
        .filter(|k| mask >> (16 * k) & samples != 0)
        .fold(0, |bits, k| bits | 1 << k)
}

/// Every pixel of a quad ([`pixels`]).
pub const ALL_PIXELS: u32 = 0xF;

#[cfg(test)]
mod tests {
    use super::*;

    fn list(words: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            out.push((words[i] & 0xFFFF, words[i + 1..i + n].to_vec()));
            i += n;
        }
        out
    }

    #[test]
    fn vk_cpu_a_quads_pixels_are_those_with_a_sample_left() {
        assert_eq!(pixels(u64::MAX, 1), ALL_PIXELS);
        assert_eq!(pixels(0, 1), 0);
        // The console's words: sixteen bits a pixel, x first.
        assert_eq!(pixels(0xFFFF, 1), 0b0001);
        assert_eq!(pixels(0xFFFF << 16, 1), 0b0010);
        assert_eq!(pixels(0xFFFF << 32, 1), 0b0100);
        assert_eq!(pixels(0xFFFF << 48, 1), 0b1000);
        assert_eq!(pixels(!(0xFFFF << 16), 1), 0b1101);
        // Samples the target has not do not keep a pixel.
        assert_eq!(pixels(0xFFFE, 1), 0);
        assert_eq!(pixels(0xFFFE, 2), 1);
        assert_eq!(pixels(0xFFF0, 4), 0);
    }

    #[test]
    fn vk_cpu_a_program_with_a_mask_drops_pixels_before_its_own_code() {
        let words = mask_only(200);
        let l = list(&words);
        let count = |op: u32| l.iter().filter(|(o, _)| *o == op).count();
        assert_eq!((count(spv::DEMOTE), count(spv::LABEL)), (1, 3));
        let offset = [spv::OFFSET, 200];
        let word = |(op, w): &(u32, Vec<u32>)| *op == spv::MEMBER_DECORATE && w[2..] == offset;
        assert_eq!(l.iter().filter(|x| word(x)).count(), 1);
        // The variables it added are on the entry point's list.
        let entry = &l.iter().find(|(op, _)| *op == spv::ENTRY_POINT).unwrap().1;
        assert_eq!(entry.len(), 4 + 2);
        // Every id is below the bound, and given once.
        let mut given = std::collections::HashSet::new();
        for (op, w) in &l {
            let id = match *op {
                spv::TYPE_VOID..=spv::TYPE_FUNCTION | spv::LABEL => w[0],
                spv::CONSTANT | spv::FUNCTION | spv::VARIABLE..=spv::ACCESS_CHAIN => w[1],
                spv::COMPOSITE_EXTRACT..=spv::BITWISE_AND => w[1],
                _ => continue,
            };
            assert!(id < words[3] && given.insert(id), "{op}: {id}");
        }
        // Once more: the block is longer again, and the mask is asked twice.
        let twice = masked(&words, 204, false).unwrap();
        assert_eq!(
            list(&twice)
                .iter()
                .filter(|(op, _)| *op == spv::DEMOTE)
                .count(),
            2
        );
    }

    #[test]
    fn vk_cpu_other_modules_have_no_form_with_a_mask() {
        assert_eq!(masked(&[], 0, false), Err(Refused::Unknown));
        let mut compute = mask_only(0);
        let at = (5..compute.len())
            .find(|&i| compute[i] & 0xFFFF == spv::ENTRY_POINT)
            .unwrap();
        compute[at + 1] = 5;
        assert_eq!(masked(&compute, 0, false), Err(Refused::Unknown));
        assert_eq!(masked(&mask_only(0), 2, false), Err(Refused::Unknown));
    }
}
