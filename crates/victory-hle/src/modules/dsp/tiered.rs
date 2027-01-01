//! Convolution with an impulse response cut in two lengths of partition.
//!
//! [`super::convolve::Convolver`] multiplies the last blocks' spectra with every
//! 1024-sample partition of the response, at every block. A reverb of 10 s has
//! 470 of them, 16 bytes a bin each: 7.5 MB read from memory for 21 ms of one
//! stream, and that, not the arithmetic, is its time.
//!
//! Here the first part of the response stays in such partitions, and the rest is
//! cut in ones `L` = 8 to 32 times as long, which are multiplied once in `L`
//! blocks: `P` partitions cost about `L + P / L` a block instead of `P`. A long
//! partition needs its `L` blocks of input whole, so it can only hold what comes
//! `L` blocks and more after its input: that is why the first `L` are short.
//! Nothing comes out later than before, and the block that does the long
//! partitions' work does no more of it than every block did before.
//!
//! **The same sound.** The console's response is no plain list of samples but
//! the spectra of windows of 2048 that overlap by half, without their Nyquist
//! bin. What [`super::convolve`] computes is, for window `k` with samples
//! `w_k`, the sum over `i` of `x[t - k][i] w_k[1024 + j - i]`. The missing bin
//! adds `c_k (-1)^n` to window `k`, a different `c_k` for each. So the samples
//! are `g[(k - 1) 1024 + n] = w_k[n] - c_k (-1)^n`, with the `c_k` found where
//! two windows overlap, and the bin's own part is put back as one sum a block
//! ([`Ir::alternating`]). If two windows disagree by more than their rounding,
//! the response is not one list of samples, and all of it stays in short
//! partitions ([`Ir::new`]).
//!
//! `VICTORY_DSP_TIERED` (on; `=0`: [`super::convolve::Convolver`]).

mod fft;

use std::sync::{Arc, Mutex, Weak};

use super::convolve::{self, B, CHUNK, CHUNK_PAIR, N, mac_chunk32_pairs};
use fft::Plan;

/// Whether streams use this (`VICTORY_DSP_TIERED`).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DSP_TIERED").map_or(true, |v| v.trim() != "0"))
}

/// How far two windows may disagree where they overlap, of the whole response's
/// size (both as root sums of squares): some way above what single precision
/// leaves, and 100 dB below the sound.
const AGREE: f64 = 1e-5;

/// Blocks a long partition holds, for a response of `parts` windows (0: no long
/// ones). Measured (`tests::speed`): below 40 the short ones cost less.
fn long_blocks(parts: usize) -> usize {
    match parts {
        0..40 => 0,
        40..250 => 8,
        250..400 => 16,
        _ => 32,
    }
}

/// 32 points: their real parts, then their imaginary parts.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Cell([f32; CHUNK_PAIR]);

const ZERO: Cell = Cell([0.0; CHUNK_PAIR]);

/// `len` spectra of `m` points each, by cell: all spectra's points `0..32`, then
/// all their points `32..64`, so a product over all of them reads straight on.
struct Spectra {
    len: usize,
    cells: Vec<Cell>,
}

impl Spectra {
    fn new(m: usize, len: usize) -> Spectra {
        Spectra {
            len,
            cells: vec![ZERO; m / CHUNK * len],
        }
    }

    fn put(&mut self, at: usize, re: &[f32], im: &[f32]) {
        if self.len == 0 {
            return;
        }
        let points = re
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .zip(im.as_chunks::<CHUNK>().0);
        for (row, (re, im)) in self.cells.chunks_exact_mut(self.len).zip(points) {
            let (a, b) = row[at].0.split_at_mut(CHUNK);
            a.copy_from_slice(re);
            b.copy_from_slice(im);
        }
    }

    /// The spectra's cells for points `c * 32..`.
    fn row(&self, c: usize) -> &[f32] {
        let row = &self.cells[c * self.len..(c + 1) * self.len];
        // SAFETY: a `Cell` is its floats and nothing else (its size is a whole
        // number of its alignment).
        unsafe { std::slice::from_raw_parts(row.as_ptr().cast(), row.len() * CHUNK_PAIR) }
    }
}

/// Partitions of one length: the delays (in partitions) that are not silent, and
/// their spectra.
struct Bank {
    m: usize,
    delays: Vec<usize>,
    spectra: Spectra,
}

impl Bank {
    /// Of `parts` partitions, each given by `part` as samples (all zeros: none).
    fn new<'a>(m: usize, parts: impl Iterator<Item = (usize, &'a [f32])>) -> Bank {
        let plan = Plan::of(m);
        let mut kept = Vec::new();
        for (delay, samples) in parts {
            if samples.iter().any(|&v| v != 0.0) {
                let (mut re, mut im) = (vec![0f32; m], vec![0f32; m]);
                plan.forward(samples, &mut re, &mut im);
                kept.push((delay, re, im));
            }
        }
        let mut spectra = Spectra::new(m, kept.len());
        for (i, (_, re, im)) in kept.iter().enumerate() {
            spectra.put(i, re, im);
        }
        Bank {
            m,
            delays: kept.iter().map(|k| k.0).collect(),
            spectra,
        }
    }

    /// Spectra of input this needs.
    fn depth(&self) -> usize {
        self.delays.last().map_or(0, |d| d + 1)
    }

    /// The sum of the products with the inputs in `ring`, in `re`, `im`; false
    /// (and nothing written) if every one of them is silent.
    fn multiply(&self, ring: &Ring, re: &mut [f32], im: &mut [f32]) -> bool {
        let len = ring.sounds.len();
        let head = ring.head;
        let mut stack_pairs = [(0u32, 0u32); 64];
        let mut heap_pairs = Vec::new();
        let pairs: &[(u32, u32)] = if self.delays.len() <= stack_pairs.len() {
            let mut n = 0usize;
            for (h_idx, &d) in self.delays.iter().enumerate() {
                let x_idx = if head >= d { head - d } else { head + len - d };
                if ring.sounds[x_idx] {
                    stack_pairs[n] = (x_idx as u32, h_idx as u32);
                    n += 1;
                }
            }
            if n == 0 {
                return false;
            }
            &stack_pairs[..n]
        } else {
            for (h_idx, &d) in self.delays.iter().enumerate() {
                let x_idx = if head >= d { head - d } else { head + len - d };
                if ring.sounds[x_idx] {
                    heap_pairs.push((x_idx as u32, h_idx as u32));
                }
            }
            if heap_pairs.is_empty() {
                return false;
            }
            &heap_pairs
        };
        for (c, (re, im)) in re
            .chunks_exact_mut(CHUNK)
            .zip(im.chunks_exact_mut(CHUNK))
            .enumerate()
        {
            mac_chunk32_pairs(re, im, ring.spectra.row(c), self.spectra.row(c), pairs);
        }
        true
    }
}

/// The last inputs' spectra.
struct Ring {
    spectra: Spectra,
    /// Which are not silent; a silent one's spectrum is not written.
    sounds: Vec<bool>,
    /// The newest.
    head: usize,
}

impl Ring {
    fn new(m: usize, depth: usize) -> Ring {
        Ring {
            spectra: Spectra::new(m, depth),
            sounds: vec![false; depth],
            head: 0,
        }
    }

    /// `samples` (`None`: silence) is the newest input.
    fn push(&mut self, m: usize, samples: Option<&[f32]>, re: &mut [f32], im: &mut [f32]) {
        if self.sounds.is_empty() {
            return;
        }
        self.head = (self.head + 1) % self.sounds.len();
        self.sounds[self.head] = samples.is_some();
        if let Some(samples) = samples {
            Plan::of(m).forward(samples, re, im);
            self.spectra.put(self.head, re, im);
        }
    }
}

/// One spectrum: real parts and imaginary parts.
type Points = [Vec<f32>; 2];

/// A response made ready, shared by the streams that have the same one.
struct Ir {
    /// Windows, less the silent ones at the end.
    parts: usize,
    /// By 1024 samples: the start, or all of it.
    short: Bank,
    /// Blocks of a long partition (0: there are none), and the partitions: the
    /// first holds what comes `long_blocks` blocks after its input.
    long_blocks: usize,
    long: Bank,
    /// The last window's second half, if the response is cut off there: what
    /// it adds is due from the input `parts - 1` blocks ago only.
    last: Option<Points>,
    /// `c_k` from window `.0` on (the module's notes).
    alternating: (usize, Vec<f32>),
}

/// `v` with a sign that alternates, from plus.
fn alternate(v: f64, n: usize) -> f64 {
    if n.is_multiple_of(2) { v } else { -v }
}

impl Ir {
    fn new(ir: &[f32]) -> Option<Ir> {
        Ir::with(ir, long_blocks)
    }

    fn with(ir: &[f32], long_blocks: impl Fn(usize) -> usize) -> Option<Ir> {
        let windows = convolve::windows(ir)?;
        let parts = windows.len().max(1);
        let short_only = || Ir {
            parts,
            short: Bank::new(B, windows.iter().map(|w| &w[..]).enumerate()),
            long_blocks: 0,
            long: Bank::new(B, std::iter::empty()),
            last: None,
            alternating: (0, Vec::new()),
        };
        let blocks = long_blocks(parts);
        let end = parts - 1;
        if blocks == 0 || end <= blocks {
            return Some(short_only());
        }

        // The bin each window lacks, from where it overlaps the one before.
        let mut lacks = vec![0f64; parts];
        lacks[0] = (1..B)
            .map(|n| alternate(f64::from(windows[0][n]), n))
            .sum::<f64>()
            / (B - 1) as f64;
        for k in 1..parts {
            let step = (1..B)
                .map(|n| {
                    alternate(
                        f64::from(windows[k - 1][B + n]) - f64::from(windows[k][n]),
                        n,
                    )
                })
                .sum::<f64>()
                / (B - 1) as f64;
            lacks[k] = lacks[k - 1] - step;
        }
        // The samples from `blocks` blocks on, and how far the windows agree.
        let mut samples = vec![0f32; ((end - blocks).next_multiple_of(blocks)) * B];
        let (mut size, mut off) = (0f64, 0f64);
        for (k, out) in (blocks..end).zip(samples.as_chunks_mut::<B>().0) {
            for (n, out) in out.iter_mut().enumerate() {
                let a = f64::from(windows[k][B + n]) - alternate(lacks[k], n);
                let b = if n == 0 {
                    // (No output takes this sample of a window.)
                    a
                } else {
                    f64::from(windows[k + 1][n]) - alternate(lacks[k + 1], n)
                };
                off += (a - b) * (a - b);
                *out = ((a + b) / 2.0) as f32;
            }
        }
        for w in &windows {
            size += w.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        }
        let agree = off.sqrt() <= AGREE * size.sqrt();
        tracing::info!(
            parts,
            blocks,
            off = off.sqrt() / size.sqrt(),
            agree,
            "audio DSP: a long impulse response (VICTORY_DSP_TIERED)"
        );
        if !agree {
            return Some(short_only());
        }

        // The window the long partitions begin in gives its first half, the
        // last one its second.
        let mut first = [0f32; N];
        for n in 0..B {
            first[n] = (f64::from(windows[blocks][n]) - alternate(lacks[blocks], n)) as f32;
        }
        let mut last = [0f32; N];
        let mut left = 0f64;
        for n in 0..B {
            let v = f64::from(windows[end][B + n]) - alternate(lacks[end], n);
            left += v * v;
            last[B + n] = v as f32;
        }
        let short = windows[..blocks]
            .iter()
            .map(|w| &w[..])
            .chain([&first[..]])
            .enumerate();
        Some(Ir {
            parts,
            short: Bank::new(B, short),
            long_blocks: blocks,
            long: Bank::new(blocks * B, samples.chunks(blocks * B).enumerate()),
            // (Rounding alone is left of a response that ends in time.)
            last: (left.sqrt() > AGREE / 10.0 * size.sqrt()).then(|| {
                let (mut re, mut im) = (vec![0f32; B], vec![0f32; B]);
                Plan::of(B).forward(&last, &mut re, &mut im);
                [re, im]
            }),
            alternating: (blocks, lacks[blocks..].iter().map(|&c| c as f32).collect()),
        })
    }

    /// The response `ir`, made now or for a stream that has it still.
    fn shared(ir: &[f32]) -> Option<Arc<Ir>> {
        type Known = Vec<((usize, u128), Weak<Ir>)>;
        static KNOWN: Mutex<Known> = Mutex::new(Vec::new());
        // SAFETY: floats have no padding, and any bytes are bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ir.as_ptr().cast(), size_of_val(ir)) };
        let key = (ir.len(), twox_hash::XxHash3_128::oneshot(bytes));
        // (Held while it is made: another stream's worker with the same one
        // waits for it instead of making it too.)
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        known.retain(|(_, ir)| ir.strong_count() > 0);
        if let Some(ir) = known
            .iter()
            .find(|k| k.0 == key)
            .and_then(|k| k.1.upgrade())
        {
            return Some(ir);
        }
        let made = Arc::new(Ir::new(ir)?);
        known.push((key, Arc::downgrade(&made)));
        Some(made)
    }
}

/// The input as samples, as far back as something needs it.
struct Past {
    /// Whole blocks, a ring.
    blocks: Vec<[f32; B]>,
    sounds: Vec<bool>,
}

impl Past {
    fn new(depth: usize) -> Past {
        Past {
            blocks: vec![[0.0; B]; depth],
            sounds: vec![false; depth],
        }
    }

    fn put(&mut self, t: usize, input: Option<&[f32; B]>) {
        if self.blocks.is_empty() {
            return;
        }
        let at = t % self.blocks.len();
        self.sounds[at] = input.is_some();
        if let Some(input) = input {
            self.blocks[at] = *input;
        }
    }

    /// The block put at `t`, `None` if it is silent.
    fn get(&self, t: usize) -> Option<&[f32; B]> {
        let at = t % self.blocks.len();
        self.sounds[at].then(|| &self.blocks[at])
    }
}

/// One mono stream of 1024-sample blocks.
pub(super) struct Convolver {
    ir: Arc<Ir>,
    /// Blocks so far; the first is a multiple of any partition's length.
    t: usize,
    /// Silent blocks since the last that was not.
    quiet: usize,
    short: Ring,
    long: Ring,
    /// The input two long partitions back, and as far as [`Ir::last`] needs.
    past: Past,
    /// What the long partitions add to these `long_blocks` blocks, once a
    /// block has asked for it.
    tail: Vec<f32>,
    tail_is: Tail,
    /// The inputs' own Nyquist bins, a ring of `parts`.
    alternating: Vec<f32>,
    /// Scratch, of the longest partition's points.
    re: Vec<f32>,
    im: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq)]
enum Tail {
    Unknown,
    Silent,
    Sounds,
}

impl Convolver {
    /// For the impulse response `ir` in the console's layout; `None` if it is
    /// not in it.
    pub(super) fn new(ir: &[f32]) -> Option<Convolver> {
        Some(Convolver::with(Ir::shared(ir)?))
    }

    fn with(ir: Arc<Ir>) -> Convolver {
        let blocks = ir.long_blocks;
        let points = blocks.max(1) * B;
        let past = if ir.last.is_some() { ir.parts } else { 0 };
        Convolver {
            t: 0,
            quiet: usize::MAX,
            short: Ring::new(B, ir.short.depth()),
            long: Ring::new(blocks * B, ir.long.depth()),
            past: Past::new(past.max(2 * blocks)),
            tail: vec![0.0; blocks * B],
            tail_is: Tail::Silent,
            alternating: vec![0.0; if blocks > 0 { ir.parts } else { 0 }],
            re: vec![0.0; points],
            im: vec![0.0; points],
            ir,
        }
    }

    /// Convolves one block, its gain going from `gains[0]` to `gains[1]`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let (Ok(input), Ok(output)) = (
            <&[f32; B]>::try_from(input),
            <&mut [f32; B]>::try_from(&mut *output),
        ) else {
            output.fill(0.0);
            return;
        };
        let t = self.t;
        self.t += 1;
        self.hear(t, input);
        let [g0, g1] = convolve::finite_gains(gains);
        if self.quiet >= self.ir.parts || (g0 == 0.0 && g1 == 0.0) {
            output.fill(0.0);
            return;
        }
        self.sum(t, output);
        convolve::ramp(output, g0, g1);
    }

    /// Takes block `t` in.
    fn hear(&mut self, t: usize, input: &[f32; B]) {
        let blocks = self.ir.long_blocks;
        if blocks > 0 && t.is_multiple_of(blocks) {
            // A long partition's input is whole: the one before it and it.
            let m = blocks * B;
            self.tail_is = Tail::Unknown;
            // (Silence is not what the past holds before the first block.)
            let sounds = (1..=2 * blocks).any(|d| d <= t && self.past.get(t - d).is_some());
            if sounds && !self.long.sounds.is_empty() {
                let mut both = vec![0f32; 2 * m];
                for (d, out) in (1..=2 * blocks).rev().zip(both.as_chunks_mut::<B>().0) {
                    if d <= t
                        && let Some(block) = self.past.get(t - d)
                    {
                        *out = *block;
                    }
                }
                self.long.push(m, Some(&both), &mut self.re, &mut self.im);
            } else {
                self.long.push(m, None, &mut self.re, &mut self.im);
            }
        }

        let mut clean = *input;
        let mut any = false;
        for v in &mut clean {
            *v = if v.is_finite() { *v } else { 0.0 };
            any |= *v != 0.0;
        }
        self.quiet = if any { 0 } else { self.quiet.saturating_add(1) };
        let heard = any.then_some(&clean);
        self.past.put(t, heard);
        self.short.push(
            B,
            heard.map(|h| &h[..]),
            &mut self.re[..B],
            &mut self.im[..B],
        );
        if !self.alternating.is_empty() {
            let at = t % self.alternating.len();
            self.alternating[at] = if any {
                let (even, odd) = clean
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .fold((0f64, 0f64), |(e, o), v| {
                        (e + f64::from(v[0]), o + f64::from(v[1]))
                    });
                (even - odd) as f32
            } else {
                0.0
            };
        }
    }

    /// The convolution at block `t`, in full.
    fn sum(&mut self, t: usize, output: &mut [f32; B]) {
        let Convolver { ir, re, im, .. } = self;
        let mut sounds = {
            let (re, im) = (&mut re[..B], &mut im[..B]);
            re.fill(0.0);
            im.fill(0.0);
            !ir.short.delays.is_empty() && ir.short.multiply(&self.short, re, im)
        };
        // The last window's half: one product with an input long past.
        if let Some([hr, hi]) = &ir.last
            && let Some(then) = t.checked_sub(ir.parts - 1)
            && let Some(input) = self.past.get(then)
        {
            let (mut xr, mut xi) = ([0f32; B], [0f32; B]);
            Plan::of(B).forward(input, &mut xr, &mut xi);
            for k in 0..B {
                re[k] += xr[k] * hr[k] - xi[k] * hi[k];
                im[k] += xr[k] * hi[k] + xi[k] * hr[k];
            }
            sounds = true;
        }
        if sounds {
            Plan::of(B).inverse_upper(&mut re[..B], &mut im[..B], output, 1.0 / B as f32);
        } else {
            output.fill(0.0);
        }

        let blocks = ir.long_blocks;
        if blocks == 0 {
            return;
        }
        if self.tail_is == Tail::Unknown {
            re.fill(0.0);
            im.fill(0.0);
            self.tail_is = if !ir.long.delays.is_empty() && ir.long.multiply(&self.long, re, im) {
                let m = ir.long.m;
                Plan::of(m).inverse_upper(re, im, &mut self.tail, 1.0 / m as f32);
                Tail::Sounds
            } else {
                Tail::Silent
            };
        }
        if self.tail_is == Tail::Sounds {
            for (o, v) in output.iter_mut().zip(&self.tail[t % blocks * B..][..B]) {
                *o += v;
            }
        }
        let (from, lacks) = &ir.alternating;
        let len = self.alternating.len();
        let nyquist: f32 = lacks
            .iter()
            .enumerate()
            .map(|(i, c)| c * self.alternating[(t + len - (from + i)) % len])
            .sum();
        for [even, odd] in output.as_chunks_mut::<2>().0 {
            *even += nyquist;
            *odd -= nyquist;
        }
    }
}

#[cfg(test)]
mod tests;
