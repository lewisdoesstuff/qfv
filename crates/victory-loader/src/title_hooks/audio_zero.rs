//! The title's audio mixer clears a buffer of 256 samples with streaming
//! stores (`vmovntps`), which leave the cache, and then mixes into it at once.
//! The same 32 stores as ordinary ones (`vmovaps`) write the same bytes with
//! the same alignment. Measured on a Zen CPU: clear and read back takes 82 ns
//! instead of 588 ns.

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "audio-zero",
    switch: "VICTORY_PATCH_AUDIO_ZERO",
    class: Class::Parity,
    what: "audio buffer clear: stores that stay in the cache",
    plan,
    live: None,
    report: None,
};

/// The first store of the function, and their number and size.
const AT: usize = 0x4D9_F6C4;
const STORES: usize = 32;
const EACH: usize = 0x20;

/// `vmovntps` / `vmovaps [rcx + EACH * k], ymm0` for every `k`: the two
/// differ in the opcode.
fn stores(opcode: u8) -> Vec<u8> {
    let mut c = Vec::new();
    for k in 0..STORES {
        let to = EACH * k;
        c.extend([0xC5, 0xFC, opcode]);
        match to {
            0 => c.push(0x01),
            1..=0x7F => c.extend([0x41, to as u8]),
            _ => {
                c.push(0x81);
                c.extend((to as u32).to_le_bytes());
            }
        }
    }
    c
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.code("audio buffer clear", AT, &stores(0x2B), &stores(0x29))?;
    Ok(format!("{STORES} stores"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_opcodes_change() {
        let (old, new) = (stores(0x2B), stores(0x29));
        assert_eq!(old.len(), new.len());
        let changed: Vec<_> = (0..old.len()).filter(|&i| old[i] != new[i]).collect();
        assert_eq!(changed.len(), STORES);
        assert!(changed.iter().all(|&i| (old[i], new[i]) == (0x2B, 0x29)));
    }
}
