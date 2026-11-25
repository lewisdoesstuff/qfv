//! A sampler the code picks from immediate ones by control flow: the
//! title's textured and deferred programs choose clamp or wrap addressing on
//! a uniform branch (`s_movk_i32 s12, 0x92` on one arm, 0 on the other).
//! D3D12 takes no binding range over static samplers, so each choice is a
//! static sampler of its own, the join picks its register, and a sample
//! through it samples through each choice and keeps the picked result.

use super::{Lower, V, Why, pred};
use crate::resource::Source;

impl Lower<'_> {
    /// A sampler the code picks from immediate ones by control flow (wrap
    /// or clamp addressing, say). D3D12 takes no range of static samplers,
    /// so each choice is a static sampler of its own and the join picks its
    /// register: the handle is the first choice's, and a sample through it
    /// samples through each choice and keeps the result of the one picked
    /// (`sampler_choices`; the join is uniform, a scalar register's).
    pub(super) fn sampler_choice(
        &mut self,
        block: usize,
        args: &[Source],
        words: Vec<[u32; 4]>,
        props: (u32, u32),
    ) -> Result<V, Why> {
        let registers: Vec<u32> = words
            .iter()
            .map(|w| match self.samplers.iter().position(|s| s == w) {
                Some(n) => n as u32,
                None => {
                    self.samplers.push(*w);
                    self.samplers.len() as u32 - 1
                }
            })
            .collect();
        if props.0 & 0x8000 != 0 {
            // shortcut: as for one immediate sampler (`handle`).
            for &n in &registers {
                self.s.cmp_samplers |= 1 << n;
            }
        }
        let index = self.descriptor_phi(block, args, true, 8, Some((&words, &registers)))?;
        let choices: Vec<(u32, V)> = registers
            .iter()
            .map(|&n| (n, self.s.sampler_handle(self.cur, n)))
            .collect();
        let h = choices[0].1;
        self.sampler_choices.insert(h, (index, choices));
        Ok(h)
    }

    /// The result channels of `sample` (a call taking the first choice of
    /// `cs` as its sampler) through the sampler whose register the join
    /// picked (`index`): the same call through each other choice, selected.
    pub(super) fn picked_sample(
        &mut self,
        c: usize,
        index: V,
        cs: &[(u32, V)],
        sample: V,
    ) -> [V; 4] {
        let mut g = [sample; 4];
        for (ch, slot) in g.iter_mut().enumerate() {
            *slot = self.s.m.extract(c, sample, ch as u32);
        }
        for &(n, h) in &cs[1..] {
            let r = self.s.m.call_again(c, sample, cs[0].1, h);
            let want = self.s.m.i32(n);
            let picked = self.s.m.cmp(c, pred::EQ, index, want);
            for (ch, slot) in g.iter_mut().enumerate() {
                let x = self.s.m.extract(c, r, ch as u32);
                *slot = self.s.m.select(c, picked, x, *slot);
            }
        }
        g
    }
}

/// Whether every arm of a descriptor join (and of the joins it joins, at
/// most `depth` deep) is an immediate sampler; `words` gathers them, each
/// once, in the order met.
pub(super) fn constant_samplers(args: &[Source], depth: u32, words: &mut Vec<[u32; 4]>) -> bool {
    args.iter().all(|a| match a {
        Source::Constant(w) => match w.get(..4).and_then(|w| <[u32; 4]>::try_from(w).ok()) {
            Some(w) => {
                if !words.contains(&w) {
                    words.push(w);
                }
                true
            }
            None => false,
        },
        Source::Phi { args, .. } if depth > 0 => constant_samplers(args, depth - 1, words),
        _ => false,
    })
}
