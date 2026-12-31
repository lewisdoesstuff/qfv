//! The memory the walk reads: the title's own records, by address.
//!
//! The look only reads. It goes through this trait so that the same code
//! runs over the title's memory in the seam and over made-up records in the
//! tests.

/// Read access to the records of the scene. Addresses are the title's.
pub trait Memory {
    /// `N` bytes at `at`.
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N];
    /// Says that the line at `at` will be read soon. Reads nothing and
    /// decides nothing; a memory may ignore it.
    #[inline(always)]
    fn ask(&self, _at: u64) {}

    fn u8(&self, at: u64) -> u8 {
        self.bytes::<1>(at)[0]
    }
    fn u16(&self, at: u64) -> u16 {
        u16::from_le_bytes(self.bytes(at))
    }
    fn u32(&self, at: u64) -> u32 {
        u32::from_le_bytes(self.bytes(at))
    }
    fn i32(&self, at: u64) -> i32 {
        i32::from_le_bytes(self.bytes(at))
    }
    fn u64(&self, at: u64) -> u64 {
        u64::from_le_bytes(self.bytes(at))
    }
    fn f32(&self, at: u64) -> f32 {
        f32::from_le_bytes(self.bytes(at))
    }
    /// Four floats, as one 16-byte vector load.
    fn v4(&self, at: u64) -> [f32; 4] {
        let b = self.bytes::<16>(at);
        std::array::from_fn(|i| {
            f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
        })
    }
}

/// The process's own memory: every address is read as it is.
///
/// # Safety of use
/// Made by [`Process::new`], whose caller promises that every address the
/// walk reads through it is readable for the read's length.
pub struct Process(());

impl Process {
    /// # Safety
    /// Every address later read through the value is readable memory of this
    /// process for the length of the read.
    pub unsafe fn new() -> Self {
        Self(())
    }
}

impl Memory for Process {
    #[inline(always)]
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        // SAFETY: the promise made to `Process::new`.
        unsafe { (at as *const [u8; N]).read_unaligned() }
    }
    #[inline(always)]
    fn ask(&self, at: u64) {
        // SAFETY: a prefetch reads nothing and faults on no address.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(at as *const i8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = at;
    }
}

/// Made-up records for tests: sparse bytes, zero where nothing was put.
#[derive(Default)]
pub struct Sparse {
    bytes: std::collections::HashMap<u64, u8>,
}

impl Sparse {
    pub fn put(&mut self, at: u64, bytes: &[u8]) -> &mut Self {
        for (i, b) in bytes.iter().enumerate() {
            self.bytes.insert(at + i as u64, *b);
        }
        self
    }
    pub fn put_u8(&mut self, at: u64, v: u8) -> &mut Self {
        self.put(at, &[v])
    }
    pub fn put_u16(&mut self, at: u64, v: u16) -> &mut Self {
        self.put(at, &v.to_le_bytes())
    }
    pub fn put_u32(&mut self, at: u64, v: u32) -> &mut Self {
        self.put(at, &v.to_le_bytes())
    }
    pub fn put_u64(&mut self, at: u64, v: u64) -> &mut Self {
        self.put(at, &v.to_le_bytes())
    }
    pub fn put_f32(&mut self, at: u64, v: f32) -> &mut Self {
        self.put(at, &v.to_le_bytes())
    }
    pub fn put_v4(&mut self, at: u64, v: [f32; 4]) -> &mut Self {
        for (i, x) in v.iter().enumerate() {
            self.put_f32(at + 4 * i as u64, *x);
        }
        self
    }
}

impl Memory for Sparse {
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        std::array::from_fn(|i| self.bytes.get(&(at + i as u64)).copied().unwrap_or(0))
    }
}
