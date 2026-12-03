//! Live card-memory bytes by allocator (main 12-03, run 1191: device use
//! 19.3 GB of a 16 GB budget with no breakdown). Diagnostics only: counts
//! what our allocators hold, not what the driver adds.

use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

/// Who made the memory.
#[derive(Clone, Copy, Debug)]
pub enum Site {
    /// `Device::buffer` with memory that is not host-visible.
    Buffer = 0,
    /// The host-visible card memory (`mem::bar`).
    Bar = 1,
    /// Image arenas' blocks (`mem::image_arena`).
    Images = 2,
    /// The memory path's sparse pool blocks (`mem::sparse`).
    Sparse = 3,
}

const NAMES: [&str; 4] = ["buffers", "bar", "images", "sparse"];
static LIVE: [AtomicI64; 4] = [const { AtomicI64::new(0) }; 4];

pub fn made(site: Site, bytes: u64) {
    LIVE[site as usize].fetch_add(bytes as i64, Relaxed);
}

pub fn freed(site: Site, bytes: u64) {
    LIVE[site as usize].fetch_sub(bytes as i64, Relaxed);
}

/// `buffers=… bar=… images=… sparse=…` in MB.
pub fn report() -> String {
    let mut s = String::new();
    for (i, n) in NAMES.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{n}={}MB", LIVE[i].load(Relaxed) >> 20));
    }
    s
}
