//! Which object owns a card address (`VICTORY_VK_ADDR_REPORT=1`, r1k).
//!
//! Runs 1120-1125 lost the device at frames ~1200-1350 on card addresses that
//! no arena owns (1125: an IP fault plus a read at 0x5e2d6000; the arenas'
//! card ranges were logged and none held it). On this driver card addresses
//! are low too (an arena at 0x4370000), so an address in the title heap's
//! band says nothing about where it came from. `VK_EXT_device_address_binding_report`
//! has the driver report every bind and unbind of card address space (our
//! buffers, images and memory, and the driver's own objects) to a debug
//! messenger. This module keeps them: the live bindings, and the last
//! [`GONE_KEPT`] unbound ones. On a device fault the report names, per fault
//! address, the objects that hold it now and those that held it before (with
//! when), or says that nothing reported ever held it.
//!
//! Off by default: it enables an extension and a feature at device creation
//! (the driver's own shader cache may key on the feature set, so a run with
//! it may compile slower) and a messenger callback per bind.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ash::vk;

/// Unbound bindings kept for the fault report.
pub const GONE_KEPT: usize = 1 << 18;

/// Tests turn the report on without the environment.
pub(crate) static FORCE: AtomicBool = AtomicBool::new(false);

/// Whether devices made from now on report their bindings.
pub fn on() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    FORCE.load(Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("VICTORY_VK_ADDR_REPORT").is_ok_and(|v| v == "1"))
}

/// One reported binding of card address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub base: u64,
    pub size: u64,
    pub object: vk::ObjectType,
    pub handle: u64,
    /// The driver's own object (`VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT`).
    pub internal: bool,
    /// Milliseconds since the first report.
    pub bound_ms: u64,
    /// When it was unbound (`None`: live).
    pub unbound_ms: Option<u64>,
}

impl Binding {
    fn overlaps(&self, lo: u64, hi: u64) -> bool {
        self.base < hi && lo < self.base.saturating_add(self.size.max(1))
    }

    fn say(&self) -> String {
        let end = self.base.saturating_add(self.size);
        let when = match self.unbound_ms {
            Some(u) => format!(
                "bound at {:.3} s, unbound at {:.3} s",
                self.bound_ms as f64 / 1e3,
                u as f64 / 1e3
            ),
            None => format!("bound at {:.3} s, live", self.bound_ms as f64 / 1e3),
        };
        format!(
            "{:?} {:#x}{} {:#x}..{:#x} ({} KiB), {when}",
            self.object,
            self.handle,
            if self.internal {
                " (driver internal)"
            } else {
                ""
            },
            self.base,
            end,
            self.size >> 10
        )
    }
}

/// The live bindings (by base; several objects may share one) and the last
/// unbound ones.
#[derive(Default)]
pub struct History {
    live: BTreeMap<u64, Vec<Binding>>,
    gone: VecDeque<Binding>,
    binds: u64,
    unbinds: u64,
    /// Unbinds with no live binding at their base (reported before we
    /// listened, or a base the driver moved).
    unmatched: u64,
}

impl History {
    pub fn bind(&mut self, b: Binding) {
        self.binds += 1;
        self.live.entry(b.base).or_default().push(b);
    }

    pub fn unbind(&mut self, base: u64, object: vk::ObjectType, handle: u64, at_ms: u64) {
        self.unbinds += 1;
        let gone = self.live.get_mut(&base).and_then(|v| {
            let i = v
                .iter()
                .position(|b| b.handle == handle && b.object == object)
                .or_else(|| (v.len() == 1).then_some(0))?;
            Some(v.swap_remove(i))
        });
        if self.live.get(&base).is_some_and(|v| v.is_empty()) {
            self.live.remove(&base);
        }
        match gone {
            Some(mut b) => {
                b.unbound_ms = Some(at_ms);
                if self.gone.len() == GONE_KEPT {
                    self.gone.pop_front();
                }
                self.gone.push_back(b);
            }
            None => self.unmatched += 1,
        }
    }

    /// The bindings over `[lo, hi)`: live ones, then unbound ones newest
    /// first (at most `most` of each).
    pub fn over(&self, lo: u64, hi: u64, most: usize) -> (Vec<Binding>, Vec<Binding>) {
        let live: Vec<Binding> = self
            .live
            .range(..hi)
            .rev()
            .flat_map(|(_, v)| v.iter())
            .filter(|b| b.overlaps(lo, hi))
            .take(most)
            .copied()
            .collect();
        let gone: Vec<Binding> = self
            .gone
            .iter()
            .rev()
            .filter(|b| b.overlaps(lo, hi))
            .take(most)
            .copied()
            .collect();
        (live, gone)
    }

    /// The report for one fault range.
    pub fn describe(&self, lo: u64, hi: u64) -> String {
        use std::fmt::Write;
        let (live, gone) = self.over(lo, hi, 8);
        let mut out = String::new();
        if live.is_empty() && gone.is_empty() {
            let _ = writeln!(
                out,
                "    {lo:#x}..{hi:#x}: no reported binding ever held it ({} binds, {} unbinds, the last {} unbound kept)",
                self.binds,
                self.unbinds,
                self.gone.len()
            );
            // r1o (run 1132: nothing held 0x81880000): the nearest bindings
            // ending at or below it and starting at or above it, live or
            // unbound, so an access just past an object's end shows as one.
            let (below, above) = self.nearest(lo, hi);
            if let Some(b) = below {
                let end = b.base.saturating_add(b.size);
                let _ = writeln!(
                    out,
                    "      nearest below ({:#x} bytes before it): {}",
                    lo - end,
                    b.say()
                );
            }
            if let Some(b) = above {
                let _ = writeln!(
                    out,
                    "      nearest above ({:#x} bytes after it): {}",
                    b.base - hi,
                    b.say()
                );
            }
            let internal = self.live.values().flatten().filter(|b| b.internal).count();
            let _ = writeln!(
                out,
                "      (live bindings: {}, of them driver-internal: {internal})",
                self.live.values().map(Vec::len).sum::<usize>()
            );
            return out;
        }
        for b in &live {
            let _ = writeln!(out, "    {lo:#x}..{hi:#x}: held by {}", b.say());
        }
        for b in &gone {
            let _ = writeln!(out, "    {lo:#x}..{hi:#x}: was {}", b.say());
        }
        out
    }

    /// The binding (live or unbound) whose end is highest at or below `lo`,
    /// and the one whose base is lowest at or above `hi`.
    pub fn nearest(&self, lo: u64, hi: u64) -> (Option<Binding>, Option<Binding>) {
        let all = self.live.values().flatten().chain(self.gone.iter());
        let (mut below, mut above): (Option<Binding>, Option<Binding>) = (None, None);
        for b in all {
            let end = b.base.saturating_add(b.size);
            if end <= lo && below.is_none_or(|x| x.base.saturating_add(x.size) < end) {
                below = Some(*b);
            }
            if b.base >= hi && above.is_none_or(|x| x.base > b.base) {
                above = Some(*b);
            }
        }
        (below, above)
    }

    pub fn counts(&self) -> (u64, u64, u64) {
        (self.binds, self.unbinds, self.unmatched)
    }

    #[cfg(test)]
    fn over_nearest_for_tests(&self, lo: u64, hi: u64) -> (Option<Binding>, Option<Binding>) {
        self.nearest(lo, hi)
    }
}

static HISTORY: Mutex<Option<History>> = Mutex::new(None);
static START: OnceLock<Instant> = OnceLock::new();

/// Milliseconds since the first report (the clock of every time it
/// prints; vk-w24a's graveyard uses it too).
pub fn now_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// The report for one fault range, from the process's history.
pub fn describe(lo: u64, hi: u64) -> String {
    match &*HISTORY.lock().unwrap_or_else(|e| e.into_inner()) {
        Some(h) => h.describe(lo, hi),
        None => "    (no address binding report: VICTORY_VK_ADDR_REPORT=1 turns it on)\n".into(),
    }
}

/// `(live, unbound)` bindings over `[lo, hi)` (tests).
pub fn over(lo: u64, hi: u64) -> (Vec<Binding>, Vec<Binding>) {
    HISTORY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|h| h.over(lo, hi, 64))
        .unwrap_or_default()
}

/// The messenger callback for `DEVICE_ADDRESS_BINDING` messages.
pub(crate) unsafe extern "system" fn on_binding(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if !kind.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        return vk::FALSE;
    }
    // SAFETY: the loader passes a valid callback structure for the call; its
    // chain is valid structures, each starting with sType and pNext.
    let Some(d) = (unsafe { data.as_ref() }) else {
        return vk::FALSE;
    };
    let mut next = d.p_next.cast::<vk::BaseInStructure<'_>>();
    let mut report = None;
    while !next.is_null() {
        // SAFETY: as above.
        let s = unsafe { &*next };
        if s.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            // SAFETY: the sType names this structure.
            report = Some(unsafe { *next.cast::<vk::DeviceAddressBindingCallbackDataEXT<'_>>() });
            break;
        }
        next = s.p_next;
    }
    let Some(r) = report else {
        return vk::FALSE;
    };
    let (object, handle) = if d.object_count > 0 && !d.p_objects.is_null() {
        // SAFETY: `object_count` entries at `p_objects`.
        let o = unsafe { &*d.p_objects };
        (o.object_type, o.object_handle)
    } else {
        (vk::ObjectType::UNKNOWN, 0)
    };
    let at = now_ms();
    let mut h = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    let h = h.get_or_insert_with(History::default);
    if r.binding_type == vk::DeviceAddressBindingTypeEXT::BIND {
        h.bind(Binding {
            base: r.base_address,
            size: r.size,
            object,
            handle,
            internal: r
                .flags
                .contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT),
            bound_ms: at,
            unbound_ms: None,
        });
    } else {
        h.unbind(r.base_address, object, handle, at);
    }
    vk::FALSE
}

/// Starts the history (the first report's time is 0).
pub(crate) fn start() {
    let _ = START.get_or_init(Instant::now);
    HISTORY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(History::default);
}

/// `(binds, unbinds, unmatched unbinds)` so far.
pub fn counts() -> (u64, u64, u64) {
    HISTORY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or((0, 0, 0), History::counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(base: u64, size: u64, handle: u64, at: u64) -> Binding {
        Binding {
            base,
            size,
            object: vk::ObjectType::BUFFER,
            handle,
            internal: false,
            bound_ms: at,
            unbound_ms: None,
        }
    }

    #[test]
    fn vk_cpu_a_fault_address_is_named_by_its_live_and_former_bindings() {
        let mut h = History::default();
        h.bind(b(0x1000, 0x1000, 1, 0));
        h.bind(b(0x5e2d_0000, 0x10_0000, 2, 5));
        h.unbind(0x5e2d_0000, vk::ObjectType::BUFFER, 2, 9);
        h.bind(b(0x5e2d_0000, 0x2000, 3, 12));
        // Live: the newer, smaller object does not reach 0x5e2d6000; the
        // former one did.
        let (live, gone) = h.over(0x5e2d_6000, 0x5e2d_7000, 8);
        assert!(live.is_empty(), "{live:?}");
        assert_eq!(gone.len(), 1);
        assert_eq!(
            (gone[0].handle, gone[0].unbound_ms),
            (2, Some(9)),
            "{gone:?}"
        );
        let text = h.describe(0x5e2d_6000, 0x5e2d_7000);
        assert!(text.contains("was BUFFER 0x2"), "{text}");
        assert!(text.contains("unbound at 0.009 s"), "{text}");
        // Held now.
        let (live, _) = h.over(0x5e2d_1000, 0x5e2d_1001, 8);
        assert_eq!(live.iter().map(|b| b.handle).collect::<Vec<_>>(), [3]);
        // Nothing ever: the neighbours are named (run 1132).
        let text = h.describe(0x9000_0000, 0x9000_1000);
        assert!(text.contains("no reported binding ever held it"), "{text}");
        assert!(
            text.contains("nearest below (0x31c30000 bytes before it): BUFFER 0x2"),
            "{text}"
        );
        assert!(!text.contains("nearest above"), "{text}");
        let (below, above) = h.over_nearest_for_tests(0x3000, 0x3001);
        assert_eq!(
            (below.map(|b| b.handle), above.map(|b| b.base)),
            (Some(1), Some(0x5e2d_0000))
        );
        // An unbind we never saw bound is counted, not a panic.
        h.unbind(0x7000, vk::ObjectType::IMAGE, 9, 20);
        assert_eq!(h.counts(), (3, 2, 1));
    }

    #[test]
    fn vk_cpu_the_unbound_history_keeps_only_the_newest() {
        let mut h = History::default();
        for i in 0..(GONE_KEPT as u64 + 10) {
            h.bind(b(i << 16, 0x1000, i, 0));
            h.unbind(i << 16, vk::ObjectType::BUFFER, i, 1);
        }
        assert_eq!(h.gone.len(), GONE_KEPT);
        assert_eq!(h.gone.front().map(|b| b.handle), Some(10));
        assert!(h.live.is_empty());
    }

    /// The driver reports our buffer's card address range while it lives and
    /// as unbound after it is freed (needs VK_EXT_device_address_binding_report).
    #[test]
    fn vk_gpu_the_driver_reports_a_buffers_card_range_bound_and_unbound() {
        FORCE.store(true, Ordering::Relaxed);
        let made = crate::device::Device::new(crate::device::Options {
            heap: false,
            ..Default::default()
        });
        FORCE.store(false, Ordering::Relaxed);
        let d = match made {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipped: {e}");
                return;
            }
        };
        if !d
            .enabled
            .iter()
            .any(|e| e == "VK_EXT_device_address_binding_report")
        {
            eprintln!("skipped: no VK_EXT_device_address_binding_report");
            return;
        }
        let buf = d
            .buffer(
                1 << 20,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .expect("a buffer");
        let (lo, hi) = (buf.address, buf.address + (1 << 20));
        let (live, _) = over(lo, hi);
        assert!(
            !live.is_empty(),
            "a live buffer's card range {lo:#x}..{hi:#x} is reported bound"
        );
        d.free(&buf);
        let (live_after, gone) = over(lo, hi);
        assert!(
            gone.iter().any(|g| live
                .iter()
                .any(|l| l.handle == g.handle && l.base == g.base)),
            "freed: {live:?} reported unbound; gone {gone:?}, live now {live_after:?}"
        );
        let text = describe(lo, lo + 0x1000);
        assert!(text.contains("was "), "{text}");
    }
}
