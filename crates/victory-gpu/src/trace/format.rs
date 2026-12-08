//! The `.vtrace` file: a header, then chunks of records, each chunk
//! deflate-compressed on its own (so a writer can compress chunks on several
//! threads and a reader can stream them).
//!
//! ```text
//! file   = MAGIC (8 bytes) chunk*
//! chunk  = b"CHNK" raw_len:u32 comp_len:u32 crc:u32 deflate(raw)
//! raw    = record*
//! record = kind:u8 len:varint payload[len]
//! ```
//!
//! Payloads are built with [`Enc`] and read with [`Dec`]: little-endian fixed
//! widths and LEB128 varints. The record kinds are [`Kind`]; what each holds
//! is written down where it is made (`trace::capture`) and read
//! (`trace::replay`). Nothing here knows about the GPU: the format is
//! platform-neutral and tested on its own.

use std::io::{Read, Write};

/// The first eight bytes of every trace.
pub const MAGIC: [u8; 8] = *b"VTRACE\0\x02";
/// A chunk's tag.
const CHUNK: [u8; 4] = *b"CHNK";
/// A chunk is closed once its raw bytes pass this.
pub const CHUNK_BYTES: usize = 8 << 20;
/// Deflate level: speed over size (most of a trace is title memory).
const LEVEL: i32 = 1;

/// What a record is. The numbers are the file's; never reuse one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// `key=value` text.
    Meta = 1,
    /// An xmem event (victory-hle's encoding): history before the window,
    /// in seq order.
    Xmem = 2,
    /// A vk heap region or piece (`trace::capture::heap_*`).
    Heap = 3,
    /// A live object at the window's start: its creation call.
    Object = 4,
    /// A fence's value at the window's start.
    Fence = 5,
    /// A list's state at the window's start (open or closed).
    ListState = 6,
    /// Descriptor slots, as views (`trace::desc`).
    Desc = 7,
    /// Title memory at the window's start: address, bytes.
    Page = 8,
    /// A call: the prologue's (lists open at the window's start) and the
    /// window's.
    Call = 9,
    /// Title memory a frame of the window wrote: frame, address, bytes.
    Delta = 10,
    /// Descriptor slots a frame of the window wrote, as views.
    DescDelta = 11,
    /// A frame's end (its present call's seq).
    Frame = 12,
    /// A shader container, by its 16-digit hash (only those not in the
    /// shader cache's containers directory).
    Blob = 13,
    /// The end of the trace: counts.
    End = 14,
    /// xmem's views at the window's start (victory-hle's encoding).
    Views = 15,
    /// The VA ranges the replay must keep free from its start.
    Ranges = 16,
}

impl Kind {
    pub fn from_u8(v: u8) -> Option<Kind> {
        Some(match v {
            1 => Kind::Meta,
            2 => Kind::Xmem,
            3 => Kind::Heap,
            4 => Kind::Object,
            5 => Kind::Fence,
            6 => Kind::ListState,
            7 => Kind::Desc,
            8 => Kind::Page,
            9 => Kind::Call,
            10 => Kind::Delta,
            11 => Kind::DescDelta,
            12 => Kind::Frame,
            13 => Kind::Blob,
            14 => Kind::End,
            15 => Kind::Views,
            16 => Kind::Ranges,
            _ => return None,
        })
    }
}

/// A payload being built.
#[derive(Default, Clone, Debug)]
pub struct Enc(pub Vec<u8>);

impl Enc {
    pub fn new() -> Enc {
        Enc(Vec::new())
    }
    pub fn with_capacity(n: usize) -> Enc {
        Enc(Vec::with_capacity(n))
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.u32(v as u32)
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.u32(v.to_bits())
    }
    /// LEB128.
    pub fn var(&mut self, mut v: u64) -> &mut Self {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(b);
                return self;
            }
            self.0.push(b | 0x80);
        }
    }
    /// A length, then the bytes.
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.var(b.len() as u64);
        self.0.extend_from_slice(b);
        self
    }
    /// The bytes alone (the reader knows the length).
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
    /// `None` as 0, `Some` as 1 and the bytes.
    pub fn opt_bytes(&mut self, b: Option<&[u8]>) -> &mut Self {
        match b {
            None => self.u8(0),
            Some(b) => self.u8(1).bytes(b),
        }
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Why a payload could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Short;

impl std::fmt::Display for Short {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a trace record ended early")
    }
}

impl std::error::Error for Short {}

impl From<Short> for std::io::Error {
    fn from(s: Short) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, s)
    }
}

/// A payload being read.
#[derive(Clone, Debug)]
pub struct Dec<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Dec<'a> {
    pub fn new(b: &'a [u8]) -> Dec<'a> {
        Dec { b, at: 0 }
    }
    pub fn left(&self) -> usize {
        self.b.len() - self.at
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], Short> {
        let end = self.at.checked_add(n).ok_or(Short)?;
        let s = self.b.get(self.at..end).ok_or(Short)?;
        self.at = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], Short> {
        Ok(self.take(N)?.try_into().map_err(|_| Short)?)
    }
    pub fn u8(&mut self) -> Result<u8, Short> {
        Ok(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16, Short> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    pub fn u32(&mut self) -> Result<u32, Short> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    pub fn u64(&mut self) -> Result<u64, Short> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    pub fn i32(&mut self) -> Result<i32, Short> {
        Ok(self.u32()? as i32)
    }
    pub fn f32(&mut self) -> Result<f32, Short> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn var(&mut self) -> Result<u64, Short> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(Short)
    }
    pub fn bytes(&mut self) -> Result<&'a [u8], Short> {
        let n = usize::try_from(self.var()?).map_err(|_| Short)?;
        self.take(n)
    }
    pub fn str(&mut self) -> Result<&'a str, Short> {
        std::str::from_utf8(self.bytes()?).map_err(|_| Short)
    }
    pub fn opt_bytes(&mut self) -> Result<Option<&'a [u8]>, Short> {
        Ok(match self.u8()? {
            0 => None,
            _ => Some(self.bytes()?),
        })
    }
    /// The rest of the payload.
    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.at..];
        self.at = self.b.len();
        s
    }
}

/// Appends one record to a raw chunk buffer.
pub fn put_record(raw: &mut Vec<u8>, kind: Kind, payload: &[u8]) {
    raw.push(kind as u8);
    let mut len = Enc::new();
    len.var(payload.len() as u64);
    raw.extend_from_slice(&len.0);
    raw.extend_from_slice(payload);
}

/// One chunk as it goes into the file: compressed bytes and the raw length.
pub struct Packed {
    raw_len: u32,
    crc: u32,
    data: Vec<u8>,
}

impl Packed {
    pub fn len(&self) -> usize {
        self.data.len() + 16
    }
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// Compresses a raw chunk (any thread).
pub fn pack(raw: &[u8]) -> Packed {
    let mut out = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let config = zlib_rs::DeflateConfig {
        window_bits: -15,
        ..zlib_rs::DeflateConfig::new(LEVEL)
    };
    let (packed, rc) = zlib_rs::compress_slice(&mut out, raw, config);
    assert_eq!(rc, zlib_rs::ReturnCode::Ok, "deflate of a trace chunk");
    let n = packed.len();
    out.truncate(n);
    Packed {
        raw_len: raw.len() as u32,
        crc: zlib_rs::crc32::crc32(0, raw),
        data: out,
    }
}

/// Writes a packed chunk.
pub fn write_packed(w: &mut impl Write, p: &Packed) -> std::io::Result<()> {
    w.write_all(&CHUNK)?;
    w.write_all(&p.raw_len.to_le_bytes())?;
    w.write_all(&(p.data.len() as u32).to_le_bytes())?;
    w.write_all(&p.crc.to_le_bytes())?;
    w.write_all(&p.data)
}

/// Reads the next chunk's raw bytes; `None` at the end of the file.
pub fn read_chunk(r: &mut impl Read) -> std::io::Result<Option<Vec<u8>>> {
    let mut head = [0u8; 16];
    // A clean end of file before a chunk is the end of the trace.
    let mut got = 0;
    while got < head.len() {
        let n = r.read(&mut head[got..])?;
        if n == 0 {
            if got == 0 {
                return Ok(None);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "a trace chunk header ended early",
            ));
        }
        got += n;
    }
    if head[..4] != CHUNK {
        return Err(bad("not a trace chunk"));
    }
    let word = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().expect("4 bytes"));
    let (raw_len, comp_len, crc) = (word(4) as usize, word(8) as usize, word(12));
    let mut comp = vec![0u8; comp_len];
    r.read_exact(&mut comp)?;
    let mut raw = vec![0u8; raw_len];
    let config = zlib_rs::InflateConfig { window_bits: -15 };
    let (out, rc) = zlib_rs::decompress_slice(&mut raw, &comp, config);
    let done = matches!(rc, zlib_rs::ReturnCode::Ok | zlib_rs::ReturnCode::StreamEnd);
    if !done || out.len() != raw_len {
        return Err(bad("a trace chunk did not inflate"));
    }
    if zlib_rs::crc32::crc32(0, &raw) != crc {
        return Err(bad("a trace chunk's check failed"));
    }
    Ok(Some(raw))
}

fn bad(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, what.to_owned())
}

/// Reads the magic.
pub fn read_magic(r: &mut impl Read) -> std::io::Result<()> {
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if m != MAGIC {
        return Err(bad("not a .vtrace file (or another version)"));
    }
    Ok(())
}

/// The records of one raw chunk, in order.
pub fn records(raw: &[u8]) -> impl Iterator<Item = Result<(Kind, &[u8]), Short>> {
    let mut d = Dec::new(raw);
    std::iter::from_fn(move || {
        if d.left() == 0 {
            return None;
        }
        let rec = (|| {
            let k = d.u8()?;
            let kind = Kind::from_u8(k).ok_or(Short)?;
            let payload = d.bytes()?;
            Ok((kind, payload))
        })();
        if rec.is_err() {
            // Stop after a broken record.
            d.at = d.b.len();
        }
        Some(rec)
    })
}

/// A simple single-threaded writer (tests, small traces): records go into a
/// raw buffer, packed and written as chunks fill.
pub struct Writer<W: Write> {
    w: W,
    raw: Vec<u8>,
    pub written: u64,
}

impl<W: Write> Writer<W> {
    pub fn new(mut w: W) -> std::io::Result<Writer<W>> {
        w.write_all(&MAGIC)?;
        Ok(Writer {
            w,
            raw: Vec::new(),
            written: MAGIC.len() as u64,
        })
    }
    pub fn record(&mut self, kind: Kind, payload: &[u8]) -> std::io::Result<()> {
        put_record(&mut self.raw, kind, payload);
        if self.raw.len() >= CHUNK_BYTES {
            self.flush_chunk()?;
        }
        Ok(())
    }
    pub fn flush_chunk(&mut self) -> std::io::Result<()> {
        if self.raw.is_empty() {
            return Ok(());
        }
        let p = pack(&self.raw);
        self.raw.clear();
        write_packed(&mut self.w, &p)?;
        self.written += p.len() as u64;
        Ok(())
    }
    pub fn finish(mut self) -> std::io::Result<W> {
        self.flush_chunk()?;
        self.w.flush()?;
        Ok(self.w)
    }
}

/// Reads every record of a trace in file order, handing each to `f`
/// (stops at the first error `f` returns).
pub fn for_each_record<E: From<std::io::Error> + From<Short>>(
    r: &mut impl Read,
    mut f: impl FnMut(Kind, &[u8]) -> Result<(), E>,
) -> Result<(), E> {
    read_magic(r)?;
    while let Some(raw) = read_chunk(r)? {
        for rec in records(&raw) {
            let (kind, payload) = rec?;
            f(kind, payload)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_and_fixed_widths_round_trip() {
        let mut e = Enc::new();
        e.u8(7)
            .u16(0xbeef)
            .u32(0xdead_beef)
            .u64(u64::MAX - 3)
            .i32(-5)
            .f32(1.5);
        for v in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            e.var(v);
        }
        e.bytes(b"hello")
            .str("vtrace")
            .opt_bytes(None)
            .opt_bytes(Some(b"x"));
        let mut d = Dec::new(&e.0);
        assert_eq!(d.u8().unwrap(), 7);
        assert_eq!(d.u16().unwrap(), 0xbeef);
        assert_eq!(d.u32().unwrap(), 0xdead_beef);
        assert_eq!(d.u64().unwrap(), u64::MAX - 3);
        assert_eq!(d.i32().unwrap(), -5);
        assert_eq!(d.f32().unwrap(), 1.5);
        for v in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            assert_eq!(d.var().unwrap(), v);
        }
        assert_eq!(d.bytes().unwrap(), b"hello");
        assert_eq!(d.str().unwrap(), "vtrace");
        assert_eq!(d.opt_bytes().unwrap(), None);
        assert_eq!(d.opt_bytes().unwrap(), Some(&b"x"[..]));
        assert_eq!(d.left(), 0);
        assert_eq!(d.u8(), Err(Short));
    }

    #[test]
    fn a_short_payload_is_an_error_not_a_panic() {
        let mut d = Dec::new(&[0x80, 0x80]);
        assert_eq!(d.var(), Err(Short));
        let mut d = Dec::new(&[5, 1, 2]);
        assert_eq!(d.bytes(), Err(Short));
    }

    #[test]
    fn records_round_trip_through_chunks() {
        let mut w = Writer::new(Vec::new()).unwrap();
        let page = vec![0xabu8; 64 << 10];
        let mut expect = Vec::new();
        // Enough to fill several chunks.
        for i in 0..400u64 {
            let mut e = Enc::new();
            e.u64(i << 16).raw(&page[..(i as usize * 97) % page.len()]);
            w.record(Kind::Page, &e.0).unwrap();
            expect.push((Kind::Page, e.0));
            if i % 50 == 0 {
                let mut m = Enc::new();
                m.str(&format!("k{i}=v"));
                w.record(Kind::Meta, &m.0).unwrap();
                expect.push((Kind::Meta, m.0));
            }
        }
        w.record(Kind::End, &[]).unwrap();
        expect.push((Kind::End, Vec::new()));
        let file = w.finish().unwrap();
        assert!(file.len() < 400 * (64 << 10) / 4, "pages compress");
        let mut got = Vec::new();
        for_each_record::<std::io::Error>(&mut file.as_slice(), |k, p| {
            got.push((k, p.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), expect.len());
        assert!(got == expect);
    }

    #[test]
    fn a_damaged_chunk_is_refused() {
        let mut w = Writer::new(Vec::new()).unwrap();
        w.record(Kind::Meta, b"\x03a=b").unwrap();
        let mut file = w.finish().unwrap();
        let n = file.len();
        file[n - 1] ^= 0xff;
        let r = for_each_record::<std::io::Error>(&mut file.as_slice(), |_, _| Ok(()));
        assert!(r.is_err());
        let r = for_each_record::<std::io::Error>(&mut &b"NOTATRACE"[..], |_, _| Ok(()));
        assert!(r.is_err());
    }

    #[test]
    fn every_kind_number_reads_back() {
        for v in 0..=255u8 {
            if let Some(k) = Kind::from_u8(v) {
                assert_eq!(k as u8, v);
            }
        }
        assert_eq!(Kind::from_u8(16), Some(Kind::Ranges));
        assert_eq!(Kind::from_u8(0), None);
    }
}
