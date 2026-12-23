//! Runs programs of the SSA form on the card, against the interpreter.
//!
//! [`Kind::Card`] programs are whole numbers through and through, so the interpreter
//! ([`super::interp`], with real buffers) says to the bit what the card must give: for a made-up
//! program as for what the passes made of it. That checks the passes, the interpreter and the
//! constant folding they share, and the writer, on the hardware the shaders are for.

use victory_vk::shader::layout::RootLayout;
use victory_vk::testkit::{BufferKind, Kit, TestView};

use super::build::{INPUT, LANES, OWN};
use super::interp::{self, Setup};
use super::module::*;
use super::op::{Op, class};
use super::random::{Kind, Rng, program};
use super::{Passes, passes, print, write};
use crate::emit_spirv::resources::without_read_only_heap;

const WORDS: u32 = LANES * OWN;

/// The words the invocations start from.
fn input(seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..INPUT)
        .map(|_| {
            let x = r.next() as u32;
            match r.below(4) {
                0 => x % 8,
                1 => x % 256,
                2 => r.pick(&[0, 1, !0, 0x8000_0000, 0x7fff_ffff, 0xffff]),
                _ => x,
            }
        })
        .collect()
}

/// What the card leaves in the two buffers `m` writes, for each input.
fn on_card(kit: &Kit, m: &Module, inputs: &[Vec<u32>]) -> Vec<Vec<Vec<u32>>> {
    run(kit, m, &without_read_only_heap(write::write(m)), inputs)
}

/// [`on_card`] of `m` written as `words`.
fn run(kit: &Kit, m: &Module, words: &[u32], inputs: &[Vec<u32>]) -> Vec<Vec<Vec<u32>>> {
    let run = kit
        .compute_waved(words, &RootLayout::default(), LANES)
        .unwrap_or_else(|e| panic!("{e}\n{}", print::program(m)));
    inputs
        .iter()
        .map(|input| {
            let views = [
                TestView::Buffer {
                    data: input,
                    kind: BufferKind::Raw,
                },
                TestView::RawUav(WORDS),
                TestView::RawUav(WORDS),
            ];
            kit.dispatch(&run, &views, &[], &[], [1, 1, 1])
                .unwrap_or_else(|e| panic!("{e}"))
        })
        .collect()
}

/// What it should leave there.
fn by_hand(m: &Module, input: &[u32]) -> Vec<Vec<u32>> {
    let empty = || vec![0; WORDS as usize];
    let setup = Setup {
        lanes: (0..LANES).collect(),
        steps: u64::MAX,
        buffers: vec![input.to_vec(), empty(), empty()],
        ..Setup::new(0, Some(LANES))
    };
    interp::run(m, &setup).buffers.split_off(1)
}

/// The first few words that differ: (buffer, invocation, word, in `a`, in `b`).
fn differing(a: &[Vec<u32>], b: &[Vec<u32>]) -> Vec<(usize, u32, u32, u32, u32)> {
    let mut out = Vec::new();
    for (n, (a, b)) in a.iter().zip(b).enumerate() {
        for (k, (&a, &b)) in (0..).zip(a.iter().zip(b)) {
            if a != b && out.len() < 6 {
                out.push((n, k / OWN, k % OWN, a, b));
            }
        }
    }
    out
}

/// `m`, with what `v` is when it is made (last) put in a word of the results nothing else uses.
fn probed(m: &Module, v: Value) -> Option<Module> {
    let mut m = m.clone();
    let Place::Block(b) = m.inst(v).place else {
        return None;
    };
    let ty = m.type_of(v);
    let (u32, f32) = (m.u32(), m.f32());
    let block = m.block(b);
    let at = block
        .insts
        .iter()
        .position(|&x| x == v)
        .map_or(0, |k| k + 1);
    let mut new = Vec::new();
    let mut op = |m: &mut Module, op, ty, args: &[Value]| {
        let v = m.make(op, ty, args, &[]);
        m.inst_mut(v).place = Place::Block(b);
        new.push(v);
        v
    };
    let word = if m.is_bool(ty) {
        let (a, b) = (m.u32_const(5), m.u32_const(6));
        op(&mut m, Op::Select, u32, &[v, a, b])
    } else if ty == f32 {
        op(&mut m, Op::Bitcast, u32, &[v])
    } else if ty == u32 {
        v
    } else {
        return None;
    };
    let &[_, results, index] = &m.interface[..] else {
        unreachable!("the builder's variables")
    };
    let lane = op(&mut m, Op::Load, u32, &[index]);
    let (own, to) = (m.u32_const(OWN), m.u32_const(PROBE));
    let own = op(&mut m, Op::IMul, u32, &[lane, own]);
    let to = op(&mut m, Op::IAdd, u32, &[own, to]);
    let p = m.intern(Type::Pointer(class::STORAGE_BUFFER, u32));
    let (two, zero) = (m.u32_const(2), m.u32_const(0));
    let p = op(&mut m, Op::AccessChain, p, &[results, two, zero, to]);
    let void = m.void();
    op(&mut m, Op::Store, void, &[p, word]);
    m.block_mut(b).insts.splice(at..at, new);
    Some(m)
}

/// The word of the results [`probed`] uses.
const PROBE: u32 = 0x2f;

mod tests {
    use super::super::random::seeds;
    use super::*;

    fn size(seed: u64) -> usize {
        20 + seed as usize % 60
    }

    fn kit() -> Option<&'static Kit> {
        let kit = Kit::for_test();
        if kit.is_none() {
            eprintln!("no Vulkan device (set VICTORY_GPU_LOCK=1); skipped");
        }
        kit
    }

    /// The card gives what the interpreter says, for a program and for what the passes made of it.
    #[test]
    fn vk_gpu_made_up_programs_do_the_same_on_the_card() {
        let Some(kit) = kit() else { return };
        let (mut changed, mut wrong) = (0, 0);
        for seed in seeds(150) {
            let old = program(seed, size(seed), Kind::Card);
            let mut new = old.clone();
            new.wave_size = Some(LANES);
            passes::run(&mut new, Passes::ALL, true).unwrap();
            changed += usize::from(new.size() < old.size());
            let inputs: Vec<_> = (0..3).map(|s| input(seed << 8 | s)).collect();
            let runs = [&old, &new].map(|m| on_card(kit, m, &inputs));
            for (s, input) in inputs.iter().enumerate() {
                let right = by_hand(&old, input);
                assert!(right[1].iter().any(|&x| x != 0), "nothing came out");
                let d = differing(&right, &by_hand(&new, input));
                assert!(
                    d.is_empty(),
                    "program {seed}, input {s}, interpreted: {d:x?}\nbefore:\n{}\nafter:\n{}",
                    print::program(&old),
                    print::program(&new)
                );
                for (run, name) in runs.iter().zip(["as it was", "optimized"]) {
                    let d = differing(&right, &run[s]);
                    if !d.is_empty() {
                        wrong += 1;
                        eprintln!("program {seed}, input {s}, {name}: {d:x?}");
                    }
                }
            }
        }
        assert!(changed > 0);
        kit.vvl_check().expect("Vulkan validation error");
        assert_eq!(wrong, 0);
    }

    /// How many programs a card's compiler gets wrong while the view of the buffer that is only
    /// read is `NonWritable` beside the one that is written: why
    /// [`without_read_only_heap`] is there (NVIDIA 595.99: 5 of 150).
    #[test]
    #[ignore = "a question to a driver"]
    fn vk_gpu_non_writable_beside_writes() {
        let Some(kit) = kit() else { return };
        let mut wrong = Vec::new();
        for seed in seeds(150) {
            let m = program(seed, size(seed), Kind::Card);
            let inputs = [input(seed << 8)];
            if run(kit, &m, &write::write(&m), &inputs)[0] != by_hand(&m, &inputs[0]) {
                wrong.push(seed);
            }
        }
        eprintln!("{} wrong: {wrong:?}", wrong.len());
    }

    /// Finds the first values of the programs `SSA_PROGRAMS` that the card has otherwise
    /// (`SSA_OLD=1`: of the programs as they were).
    #[test]
    #[ignore = "a tool"]
    fn vk_gpu_where_it_differs() {
        let Some(kit) = kit() else { return };
        for seed in seeds(1) {
            let mut m = program(seed, size(seed), Kind::Card);
            if std::env::var("SSA_OLD").is_err() {
                m.wave_size = Some(LANES);
                passes::run(&mut m, Passes::ALL, true).unwrap();
            }
            eprintln!("program {seed}:\n{}", print::program(&m));
            let inputs: Vec<_> = (0..3).map(|s| input(seed << 8 | s)).collect();
            let values: Vec<Value> = m.placed().collect();
            for v in values {
                let Some(p) = probed(&m, v) else { continue };
                let runs = on_card(kit, &p, &inputs);
                for (s, (input, run)) in inputs.iter().zip(&runs).enumerate() {
                    let mut d = differing(&by_hand(&p, input), run);
                    d.retain(|d| d.0 == 1 && d.2 == PROBE);
                    if !d.is_empty() {
                        eprintln!("input {s}: {}: {d:x?}", print::inst(&m, v));
                    }
                }
            }
        }
    }
}
