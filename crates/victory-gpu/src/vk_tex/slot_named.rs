//! Textures a descriptor-heap slot names, for the residency policy
//! (`VICTORY_VK_SLOT_KEEP`, on; `=0` off).
//!
//! A use stamp says "just named" ([`super::use_stamps`]). A texture in a
//! permanent bindless slot is named once, when the slot is written, and
//! sampled from then on, so by its stamp alone it was cold for the rest of the
//! run: the first pressure shrink that ran short of others took its levels,
//! and it never got them back, because a grow wants a fresh stamp or pages the
//! title mapped lately, and neither comes. The depth pyramids the title culls
//! tree shadows with are such textures (see `class_c_refresh`).
//!
//! So the audit thread asks the reverse map, between its passes, which of the
//! textures a shrink could take or has taken a slot names:
//!
//! - one that holds fewer levels than it should is stamped as used now and
//!   joins the grow set: it grows as soon as there is room;
//! - while the title's streamed textures are served under handles
//!   ([`super::mips`]) no pressure shrink takes one. What the policy tracks is
//!   then little against the pressure, and the kept mips give the room.
//!   Without the handles the tracked textures are all the title streams, and
//!   nearly all have a slot: there a shrink still goes by age.

use super::*;

/// Without the handles, how often the question is asked at most: it is then
/// about every shrunk texture of the title's streaming.
const EVERY_MS: u64 = 2000;

impl Textures {
    /// [`Self::slot_named_ask`] when it is due (audit thread).
    pub(super) fn slot_named_tick(&self, card: &dyn TexCard) {
        static LAST_MS: AtomicU64 = AtomicU64::new(0);
        if !residency_on() {
            return;
        }
        if !crate::toggled!("VICTORY_VK_SLOT_KEEP", on) {
            card.policy().set_slotted(Vec::new());
            return;
        }
        let handles = mips::installed();
        let now = card.now_ms();
        if !handles && now.wrapping_sub(LAST_MS.load(Relaxed)) < EVERY_MS {
            return;
        }
        LAST_MS.store(now, Relaxed);
        self.slot_named_ask(card, handles);
    }

    /// Asks which textures a slot names; the module's doc says what follows
    /// (`keep`: they are not shrunk). A superseded texture is left out: the
    /// slot wants its successor. A card that does not know changes nothing.
    pub(super) fn slot_named_ask(&self, card: &dyn TexCard, keep: bool) {
        let policy = card.policy();
        let (textures, keys): (Vec<Arc<VkTexture>>, Vec<(TexKey, u64)>) = policy
            .slot_questions(keep)
            .into_iter()
            .filter_map(|id| self.by_id(id))
            .filter(|t| t.last().is_none() && !t.superseded())
            .map(|t| {
                let key = (t.key(), t.id());
                (t, key)
            })
            .unzip();
        let slots = if keys.is_empty() {
            Vec::new()
        } else {
            card.slots_naming(&keys)
        };
        if slots.len() != keys.len() {
            return;
        }
        let named = || {
            let all = textures.iter().zip(&slots);
            all.filter(|(_, n)| **n != 0).map(|(t, _)| t)
        };
        policy.set_slotted(if keep {
            named().map(|t| t.texture_id()).collect()
        } else {
            Vec::new()
        });
        let clock = policy.clock();
        for t in named().filter(|t| t.first_level() > 0) {
            policy.note_use(t.texture_id(), clock);
            self.note_use(t);
        }
    }
}
